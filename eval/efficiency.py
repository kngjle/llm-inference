import argparse
import json
import platform
import resource

from llm_inference.llm import LLM


PROMPTS = {
    "short": "Hello",
    "medium": ("The history of artificial intelligence is a fascinating journey "
               "that began in the mid-20th century") * 5,
    "long": "The history of " * 50,
}

MAX_TOKENS = 50


def _peak_memory_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / 1024 / 1024
    return rss / 1024


def eval_efficiency(model: str) -> dict:
    llm = LLM(model)

    for label, prompt in PROMPTS.items():
        _ = llm.generate(prompt, max_tokens=MAX_TOKENS, temperature=0)

    return {
        "model": model,
        "peak_memory_mb": _peak_memory_mb(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate resource efficiency")
    parser.add_argument("--model", default="gpt2")
    args = parser.parse_args()
    result = eval_efficiency(args.model)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
