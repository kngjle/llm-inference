import argparse
import json
from pathlib import Path

import torch

from llm_inference.llm import LLM


GOLDEN_DIR = Path(__file__).parent / "golden"

PROMPTS = [
    "The capital of France is",
    "Once upon a time",
    "The meaning of life is",
    "In the beginning",
    "Hello, how are",
]

MAX_TOKENS = 50


def _generate_reference_golden(model: str) -> dict:
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    hf_tokenizer = AutoTokenizer.from_pretrained(model)
    hf_model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).to(device)
    hf_model.eval()

    outputs = []
    for prompt in PROMPTS:
        input_ids = hf_tokenizer.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = hf_model.generate(
                input_ids,
                do_sample=False,
                max_new_tokens=MAX_TOKENS,
                pad_token_id=hf_tokenizer.eos_token_id,
            )
        full_output = hf_tokenizer.decode(output_ids[0])
        outputs.append(full_output)

    return {
        "model": model,
        "reference_model": "transformers",
        "prompts": PROMPTS,
        "outputs": outputs,
    }


def _compare_with_golden(llm: LLM, golden: dict) -> dict:
    matches = 0
    results = []

    for prompt, expected in zip(golden["prompts"], golden["outputs"]):
        output = llm.generate(prompt, max_tokens=MAX_TOKENS, temperature=0)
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


def eval_correctness(
    llm: LLM | None = None,
    model: str = "gpt2",
    update_golden: bool = False,
) -> dict:
    golden_path = GOLDEN_DIR / f"{model.replace('/', '-')}.json"
    golden_exists = golden_path.exists()

    if update_golden or not golden_exists:
        golden = _generate_reference_golden(model)
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        with open(golden_path, "w") as f:
            json.dump(golden, f, indent=2, ensure_ascii=False)
        golden_source = "reference_refreshed" if golden_exists else "reference_created"
    else:
        with open(golden_path) as f:
            golden = json.load(f)
        golden_source = "cached"

    if llm is None:
        llm = LLM(model)
    result = _compare_with_golden(llm, golden)
    result["golden_source"] = golden_source
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate generation correctness")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--update-golden", action="store_true",
                        help="Force regenerate golden from reference model (transformers)")
    args = parser.parse_args()
    llm = LLM(args.model)
    result = eval_correctness(llm, args.model, update_golden=args.update_golden)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
