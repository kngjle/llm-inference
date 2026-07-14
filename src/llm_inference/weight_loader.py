import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from llm_inference.hub.config import resolve_repo_id


def download_weights(repo_id: str) -> str:
    return hf_hub_download(repo_id=repo_id, filename="model.safetensors")


def load_gpt2_weights(
    model: torch.nn.Module,
    repo_id: str = "openai-community/gpt2",
) -> torch.nn.Module:
    repo_id = resolve_repo_id(repo_id)
    weight_path = download_weights(repo_id)

    state_dict = model.state_dict()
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

    model.load_state_dict(loaded)
    print(f"Loaded {len(loaded)} tensors into GPT-2 model")
    return model
