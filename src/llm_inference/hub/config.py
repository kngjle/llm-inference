import json
from huggingface_hub import hf_hub_download


MODEL_ALIASES = {
    "gpt2": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large": "openai-community/gpt2-large",
    "gpt2-xl": "openai-community/gpt2-xl",
}


def resolve_repo_id(model: str) -> str:
    return MODEL_ALIASES.get(model, model)


def load_config_dict(repo_id: str) -> dict:
    path = hf_hub_download(repo_id=repo_id, filename="config.json")
    with open(path) as f:
        return json.load(f)
