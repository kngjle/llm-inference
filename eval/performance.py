import argparse
import json
import time

from llm_inference.llm import LLM


PROMPTS = [
    "The history of artificial intelligence began",
    "Machine learning is a subset of",
    "In the future, computers will",
]

NUM_RUNS = 3


def eval_performance(model: str, max_tokens: int = 50) -> dict:
    llm = LLM(model)

    _ = llm.generate(PROMPTS[0], max_tokens=10, temperature=0)

    all_tokens_per_sec = []

    for _ in range(NUM_RUNS):
        start = time.perf_counter()
        run_tokens = 0
        for prompt in PROMPTS:
            output = llm.generate(prompt, max_tokens=max_tokens, temperature=0)
            run_tokens += len(llm.tokenizer.encode(output))
        elapsed = time.perf_counter() - start
        all_tokens_per_sec.append(run_tokens / elapsed)

    return {
        "tokens_per_sec_avg": sum(all_tokens_per_sec) / NUM_RUNS,
        "tokens_per_sec_all": all_tokens_per_sec,
        "max_tokens": max_tokens,
        "num_prompts": len(PROMPTS),
        "num_runs": NUM_RUNS,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate generation performance")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--max-tokens", type=int, default=50)
    args = parser.parse_args()
    result = eval_performance(args.model, max_tokens=args.max_tokens)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
