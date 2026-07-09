import argparse
import json
from pathlib import Path

from llm_inference.llm import LLM


GOLDEN_DIR = Path(__file__).parent / "golden"

PROMPTS = [
    "The capital of France is",
    "Once upon a time",
    "The meaning of life is",
    "In the beginning",
    "Hello, how are",
]


def eval_correctness(model: str, update_golden: bool = False) -> dict:
    golden_path = GOLDEN_DIR / f"{model}.json"

    if update_golden:
        llm = LLM(model)
        outputs = []
        for prompt in PROMPTS:
            output = llm.generate(prompt, max_tokens=50, temperature=0)
            outputs.append(output)
        golden = {"model": model, "prompts": PROMPTS, "outputs": outputs}
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        with open(golden_path, "w") as f:
            json.dump(golden, f, indent=2, ensure_ascii=False)
        return {"action": "golden_updated", "model": model, "num_prompts": len(PROMPTS)}

    if not golden_path.exists():
        return {
            "error": f"No golden file for '{model}'. Use --update-golden to create one."
        }

    with open(golden_path) as f:
        golden = json.load(f)

    llm = LLM(model)
    matches = 0
    results = []

    for prompt, expected in zip(golden["prompts"], golden["outputs"]):
        output = llm.generate(prompt, max_tokens=50, temperature=0)
        is_match = output == expected
        if is_match:
            matches += 1
        results.append(
            {
                "prompt": prompt,
                "match": is_match,
                "expected": expected,
                "actual": output,
            }
        )

    total = len(golden["prompts"])
    return {
        "match_rate": matches / total if total > 0 else 0.0,
        "matches": matches,
        "total": total,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate generation correctness")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--update-golden", action="store_true")
    args = parser.parse_args()
    result = eval_correctness(args.model, update_golden=args.update_golden)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
