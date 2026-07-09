import torch
from llm_inference.model import GPT2Model, GPTConfig
from llm_inference.weight_loader import load_gpt2_weights
from llm_inference.tokenizer import GPT2Tokenizer
from llm_inference.sampler import sample_greedy, sample_top_k, sample_top_p
from llm_inference.hub.config import load_config_dict, resolve_repo_id


class LLM:
    def __init__(self, model_name: str = "gpt2", device: str = "cpu"):
        self.device = device

        repo_id = resolve_repo_id(model_name)
        config_dict = load_config_dict(repo_id)
        config = GPTConfig.from_hf_config(config_dict)

        self.model = GPT2Model(config)
        self.model = load_gpt2_weights(self.model, repo_id=repo_id)
        self.model.to(device)
        self.model.eval()

        self.tokenizer = GPT2Tokenizer()

    def generate(
        self,
        prompt: str,
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> str:
        input_ids = self.tokenizer.encode(prompt)
        max_seq_len = self.model.config.n_positions

        for _ in range(max_tokens):
            x = torch.tensor([input_ids[-max_seq_len:]], device=self.device)
            with torch.no_grad():
                logits = self.model(x)
            logits = logits[0, -1]

            if temperature == 0:
                next_id = logits.argmax(dim=-1).item()
            else:
                logits = logits / temperature

                if top_p is not None:
                    next_id = sample_top_p(logits, p=top_p).item()
                elif top_k is not None:
                    next_id = sample_top_k(logits, k=top_k).item()
                else:
                    next_id = sample_greedy(logits).item()

            input_ids.append(next_id)
            if next_id == self.tokenizer.eot_token_id:
                break

        return self.tokenizer.decode(input_ids)

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)
