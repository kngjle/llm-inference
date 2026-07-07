import torch
from llm_inference.model import GPT2Model
from llm_inference.tokenizer import GPT2Tokenizer
from llm_inference.sampler import sample_greedy, sample_top_k, sample_top_p


def generate(
    model: GPT2Model,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> str:
    model.eval()
    input_ids = tokenizer.encode(prompt)
    max_seq_len = model.config.n_positions

    for _ in range(max_tokens):
        x = torch.tensor([input_ids[-max_seq_len:]])
        with torch.no_grad():
            logits = model(x)
        logits = logits[0, -1] / temperature

        if top_p is not None:
            next_id = sample_top_p(logits, p=top_p).item()
        elif top_k is not None:
            next_id = sample_top_k(logits, k=top_k).item()
        else:
            next_id = sample_greedy(logits).item()

        input_ids.append(next_id)
        if next_id == tokenizer.eot_token_id:
            break

    return tokenizer.decode(input_ids)
