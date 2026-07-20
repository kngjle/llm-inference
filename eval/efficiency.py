import argparse
import json
import platform
import resource

import torch

from llm_inference.llm import LLM


PROMPTS = {
    "short": "Hello",
    "medium": ("The history of artificial intelligence is a fascinating journey "
               "that began in the mid-20th century") * 5,
    "long": "The history of " * 50,
}

MAX_TOKENS = 50


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / 1024 / 1024
    return rss / 1024


def _measure_gpu_mem(device: str) -> float | None:
    if device == "mps" and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 1_048_576
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.memory_reserved(device) / 1_048_576
    return None


def eval_efficiency(
    llm: LLM | None = None,
    model: str = "gpt2",
) -> dict:
    if llm is None:
        llm = LLM(model)

    for label, prompt in PROMPTS.items():
        _ = llm.generate(prompt, max_tokens=MAX_TOKENS, temperature=0)

    return {
        "peak_rss_mb": _peak_rss_mb(),
        "peak_gpu_mem_mb": round(_measure_gpu_mem(llm.device), 1) if _measure_gpu_mem(llm.device) is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate resource efficiency")
    parser.add_argument("--model", default="gpt2")
    args = parser.parse_args()
    llm = LLM(args.model)
    result = eval_efficiency(llm, model=args.model)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
