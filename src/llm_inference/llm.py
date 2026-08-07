from collections.abc import Generator

import torch
from transformers import AutoTokenizer

from llm_inference.hub.config import load_config_dict, resolve_repo_id
from llm_inference.models import MODEL_REGISTRY
from llm_inference.sampler import sample_greedy, sample_top_k, sample_top_p


class LLM:
    def __init__(self, model_name: str = "gpt2", device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

        repo_id = resolve_repo_id(model_name)
        config_dict = load_config_dict(repo_id)
        model_type = config_dict["model_type"]
        entry = MODEL_REGISTRY[model_type]

        self.model = entry["model_cls"](config_dict)
        self.model.load_weights(repo_id)
        self.model.to(self.device)
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)

    def _sample(self, logits: torch.Tensor, temperature: float, top_k: int | None, top_p: float | None) -> int:
        if temperature == 0:
            return logits.argmax(dim=-1).item()

        logits = logits / temperature

        if top_p is not None:
            return sample_top_p(logits, p=top_p).item()
        elif top_k is not None:
            return sample_top_k(logits, k=top_k).item()
        else:
            return sample_greedy(logits).item()

    def _normalize_stop(self, stop: str | list[str] | None) -> list[str] | None:
        if stop is None:
            return None
        if isinstance(stop, str):
            return [stop]
        return stop

    def generate(
        self,
        prompt: str,
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
    ) -> str:
        input_ids = self.tokenizer.encode(prompt)
        max_seq_len = self.model.config.get("n_positions", self.model.config.get("max_position_embeddings", 2048))
        stop_strings = self._normalize_stop(stop)

        for tok in self._iter_tokens(input_ids, max_seq_len, max_tokens, temperature, top_k, top_p):
            if tok == self.tokenizer.eos_token_id:
                break
            if stop_strings and any(s in self.tokenizer.decode(input_ids) for s in stop_strings):
                break

        return self.tokenizer.decode(input_ids)

    def generate_stream(
        self,
        prompt: str,
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
    ) -> Generator[str, None, None]:
        input_ids = self.tokenizer.encode(prompt)
        max_seq_len = self.model.config.get("n_positions", self.model.config.get("max_position_embeddings", 2048))
        stop_strings = self._normalize_stop(stop)
        all_ids = input_ids.copy()

        for tok in self._iter_tokens(all_ids, max_seq_len, max_tokens, temperature, top_k, top_p):
            decoded_before = self.tokenizer.decode(all_ids[:-1])
            decoded_now = self.tokenizer.decode(all_ids)
            delta = decoded_now[len(decoded_before):]

            if stop_strings and any(s in decoded_now for s in stop_strings):
                return

            yield delta

            if tok == self.tokenizer.eos_token_id:
                return

    def _iter_tokens(
        self,
        ids: list[int],
        max_seq_len: int,
        max_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
    ) -> Generator[int, None, None]:
        use_cache = hasattr(self.model, "new_cache") and len(ids) + max_tokens < max_seq_len
        cache = self.model.new_cache(min(max_seq_len, len(ids) + max_tokens + 1)) if use_cache else None

        for step in range(max_tokens):
            with torch.no_grad():
                if use_cache and step > 0:
                    logits = self.model(
                        torch.tensor([[ids[-1]]], device=self.device),
                        start_pos=len(ids) - 1, cache=cache,
                    )
                elif use_cache:
                    logits = self.model(
                        torch.tensor([ids[-max_seq_len:]], device=self.device),
                        start_pos=0, cache=cache,
                    )
                else:
                    logits = self.model(torch.tensor([ids[-max_seq_len:]], device=self.device))

            tok = self._sample(logits[0, -1], temperature, top_k, top_p)
            ids.append(tok)
            yield tok

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)
