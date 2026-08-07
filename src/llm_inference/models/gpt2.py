import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from llm_inference.hub.config import resolve_repo_id


class LayerNorm(nn.Module):
    def __init__(self, n_embd: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.bias = nn.Parameter(torch.zeros(n_embd))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight + self.bias


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=True)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        d_head = C // self.n_head
        q = q.view(B, T, self.n_head, d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, d_head).transpose(1, 2)

        if cache is not None:
            assert B == 1, "KV cache는 batch size 1을 가정합니다"
            k_cache, v_cache = cache
            k_cache[:, start_pos:start_pos + T] = k[0]
            v_cache[:, start_pos:start_pos + T] = v[0]
            cur_len = start_pos + T
            k_full = k_cache[:, :cur_len].unsqueeze(0)
            v_full = v_cache[:, :cur_len].unsqueeze(0)
        else:
            k_full = k
            v_full = v
            cur_len = T

        if T > 1:
            mask = torch.tril(torch.ones(cur_len, cur_len, dtype=torch.bool, device=x.device))
            mask = mask[-T:].view(1, 1, T, cur_len)
        else:
            mask = None

        att = (q @ k_full.transpose(-2, -1)) * (d_head ** -0.5)
        if mask is not None:
            att = att.masked_fill(~mask, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v_full
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=True)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=True)

    @staticmethod
    def gelu_new(x: torch.Tensor) -> torch.Tensor:
        coeff = torch.sqrt(torch.tensor(2.0 / torch.pi, device=x.device))
        return 0.5 * x * (1.0 + torch.tanh(coeff * (x + 0.044715 * x ** 3)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu_new(self.c_fc(x)))


class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, eps: float):
        super().__init__()
        self.ln_1 = LayerNorm(n_embd, eps)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln_2 = LayerNorm(n_embd, eps)
        self.mlp = MLP(n_embd)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), start_pos, cache)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2Model(nn.Module):
    CONV1D_KEYS = {"attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"}

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        vocab_size = config["vocab_size"]
        n_embd = config["n_embd"]
        n_head = config["n_head"]
        n_layer = config["n_layer"]
        n_positions = config["n_positions"]
        eps = config.get("layer_norm_epsilon", 1e-5)

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(n_positions, n_embd)
        self.h = nn.ModuleList([
            TransformerBlock(n_embd, n_head, eps) for _ in range(n_layer)
        ])
        self.ln_f = LayerNorm(n_embd, eps)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        B, T = input_ids.shape
        n_positions = self.config["n_positions"]
        assert start_pos + T <= n_positions, (
            f"Sequence position {start_pos}+{T} exceeds max position {n_positions}"
        )
        pos = torch.arange(start_pos, start_pos + T, dtype=torch.long, device=input_ids.device)
        pos = pos.unsqueeze(0).expand(B, -1)
        tok_emb = self.wte(input_ids)
        pos_emb = self.wpe(pos)
        x = tok_emb + pos_emb
        if cache is None:
            for block in self.h:
                x = block(x)
        else:
            for block, block_cache in zip(self.h, cache):
                x = block(x, start_pos, block_cache)
        x = self.ln_f(x)
        logits = x @ self.wte.weight.T
        return logits

    def new_cache(self, max_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        device = self.wte.weight.device
        dtype = self.wte.weight.dtype
        cache = []
        for block in self.h:
            n_head = block.attn.n_head
            d_head = block.attn.n_embd // block.attn.n_head
            cache.append((
                torch.zeros(n_head, max_len, d_head, device=device, dtype=dtype),
                torch.zeros(n_head, max_len, d_head, device=device, dtype=dtype),
            ))
        return cache

    def load_weights(self, repo_id: str):
        repo_id = resolve_repo_id(repo_id)
        weight_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")

        state_dict = self.state_dict()
        loaded = {}

        CONV1D_KEYS = {"attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"}

        with safe_open(weight_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key not in state_dict:
                    continue
                tensor = f.get_tensor(key)
                if any(sub in key for sub in CONV1D_KEYS) and tensor.dim() == 2:
                    tensor = tensor.T
                assert tensor.shape == state_dict[key].shape, (
                    f"Shape mismatch for '{key}': "
                    f"HF {tuple(tensor.shape)} vs model {tuple(state_dict[key].shape)}"
                )
                loaded[key] = tensor

        missing = set(state_dict.keys()) - set(loaded.keys())
        if missing:
            raise KeyError(f"Missing keys in HF weights: {missing}")

        self.load_state_dict(loaded)
        return self
