import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from llm_inference.hub.config import resolve_repo_id


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x / rms * self.weight


def precompute_freqs_cis(
    dim: int,
    max_position: int,
    theta: float = 10000.0,
    rope_scaling: dict | None = None,
):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

    if rope_scaling and rope_scaling.get("rope_type") == "llama3":
        factor = rope_scaling["factor"]
        low_freq_factor = rope_scaling["low_freq_factor"]
        high_freq_factor = rope_scaling["high_freq_factor"]
        old_context_len = rope_scaling["original_max_position_embeddings"]

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor

        wavelen = 2 * torch.pi / freqs
        inv_freq_llama = torch.where(wavelen > low_freq_wavelen, freqs / factor, freqs)

        smooth_factor = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed_inv_freq = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
        is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
        freqs = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

    t = torch.arange(max_position, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    T = x.shape[-2]
    head_dim = x.shape[-1]
    half = head_dim // 2
    cos = torch.cat([freqs_cis[:T].real, freqs_cis[:T].real], dim=-1)
    sin = torch.cat([freqs_cis[:T].imag, freqs_cis[:T].imag], dim=-1)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    x_shifted = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + x_shifted * sin


class GroupedQueryAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, head_dim: int, max_position: int, rope_theta: float, rope_scaling: dict | None = None):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        freqs_cis = precompute_freqs_cis(head_dim, max_position, rope_theta, rope_scaling)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        freqs = self.freqs_cis[start_pos:start_pos + T]
        q = apply_rotary_emb(q, freqs)
        k = apply_rotary_emb(k, freqs)

        if cache is not None:
            assert B == 1, "KV cache는 batch size 1을 가정합니다"
            k_cache, v_cache = cache
            k_cache[:, start_pos:start_pos + T] = k[0]
            v_cache[:, start_pos:start_pos + T] = v[0]
            cur_len = start_pos + T
            k_full = k_cache[:, :cur_len].repeat_interleave(self.n_heads // self.n_kv_heads, dim=0).unsqueeze(0)
            v_full = v_cache[:, :cur_len].repeat_interleave(self.n_heads // self.n_kv_heads, dim=0).unsqueeze(0)
        else:
            k_full = k.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
            v_full = v.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
            cur_len = T

        if T > 1:
            mask = torch.tril(torch.ones(cur_len, cur_len, dtype=torch.bool, device=x.device))
            mask = mask[-T:].view(1, 1, T, cur_len)
        else:
            mask = None

        att = (q @ k_full.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if mask is not None:
            att = att.masked_fill(~mask, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v_full
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.o_proj(y)
        return y


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, head_dim: int, hidden_dim: int, eps: float, max_position: int, rope_theta: float, rope_scaling: dict | None = None):
        super().__init__()
        self.input_layernorm = RMSNorm(dim, eps)
        self.self_attn = GroupedQueryAttention(dim, n_heads, n_kv_heads, head_dim, max_position, rope_theta, rope_scaling)
        self.post_attention_layernorm = RMSNorm(dim, eps)
        self.mlp = SwiGLU(dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), start_pos, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class LLaMAModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        vocab_size = config["vocab_size"]
        dim = config["hidden_size"]
        n_layers = config["num_hidden_layers"]
        n_heads = config["num_attention_heads"]
        n_kv_heads = config.get("num_key_value_heads", n_heads)
        head_dim = config.get("head_dim", dim // n_heads)
        hidden_dim = config["intermediate_size"]
        max_position = config.get("max_position_embeddings", 131072)
        eps = config.get("rms_norm_eps", 1e-6)
        rope_theta = config.get("rope_theta", 500000.0)
        rope_scaling = config.get("rope_scaling")

        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([
            TransformerBlock(dim, n_heads, n_kv_heads, head_dim, hidden_dim, eps, max_position, rope_theta, rope_scaling)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim, eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        if cache is None:
            for layer in self.layers:
                h = layer(h)
        else:
            for layer, layer_cache in zip(self.layers, cache):
                h = layer(h, start_pos, layer_cache)
        h = self.norm(h)
        logits = h @ self.embed_tokens.weight.T
        return logits

    def new_cache(self, max_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        device = self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype
        cache = []
        for layer in self.layers:
            n_kv_heads = layer.self_attn.n_kv_heads
            head_dim = layer.self_attn.head_dim
            cache.append((
                torch.zeros(n_kv_heads, max_len, head_dim, device=device, dtype=dtype),
                torch.zeros(n_kv_heads, max_len, head_dim, device=device, dtype=dtype),
            ))
        return cache

    def load_weights(self, repo_id: str):
        repo_id = resolve_repo_id(repo_id)
        weight_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")

        state_dict = self.state_dict()
        loaded = {}

        with safe_open(weight_path, framework="pt", device="cpu") as f:
            for hf_key in f.keys():
                key = hf_key
                if key.startswith("model."):
                    key = key[6:]
                if key not in state_dict:
                    continue
                tensor = f.get_tensor(hf_key)
                assert tensor.shape == state_dict[key].shape, (
                    f"Shape mismatch for '{hf_key}': "
                    f"HF {tuple(tensor.shape)} vs model {tuple(state_dict[key].shape)}"
                )
                loaded[key] = tensor

        missing = set(state_dict.keys()) - set(loaded.keys())
        if missing:
            raise KeyError(f"Missing keys in HF weights: {missing}")

        self.load_state_dict(loaded)
        return self
