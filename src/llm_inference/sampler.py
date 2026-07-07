import torch


def sample_greedy(logits: torch.Tensor) -> torch.Tensor:
    return logits.argmax(dim=-1)


def sample_top_k(logits: torch.Tensor, k: int = 40) -> torch.Tensor:
    top_k_values, top_k_indices = torch.topk(logits, k, dim=-1)
    probs = torch.nn.functional.softmax(top_k_values, dim=-1)
    idx = torch.multinomial(probs, num_samples=1)
    return torch.gather(top_k_indices, -1, idx)


def sample_top_p(logits: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cum_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cum_probs > p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False
    indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
    logits[indices_to_remove] = float('-inf')
    probs = torch.nn.functional.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
