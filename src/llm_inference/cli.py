import argparse
import time
from llm_inference.model import GPT2Model, GPTConfig
from llm_inference.weight_loader import load_gpt2_weights
from llm_inference.tokenizer import GPT2Tokenizer
from llm_inference.generate import generate
from llm_inference.hub.config import load_config_dict, resolve_repo_id


def main():
    parser = argparse.ArgumentParser(description="GPT-2 inference engine")
    parser.add_argument("--model", type=str, default="gpt2",
                        help="Model name (gpt2, gpt2-medium, gpt2-large, gpt2-xl, or HF repo ID)")
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    args = parser.parse_args()

    repo_id = resolve_repo_id(args.model)
    print(f"Loading config from {repo_id}...")
    config_dict = load_config_dict(repo_id)
    config = GPTConfig.from_hf_config(config_dict)
    print(f"  {config.n_layer} layers, {config.n_embd} dim, {config.n_head} heads, "
          f"{config.vocab_size} vocab")

    model = GPT2Model(config)
    model = load_gpt2_weights(model, repo_id=repo_id)

    tokenizer = GPT2Tokenizer()

    sampling = "greedy"
    if args.top_p:
        sampling = f"top-p (p={args.top_p})"
    elif args.top_k:
        sampling = f"top-k (k={args.top_k})"
    print(f"Generating ({sampling}, temp={args.temperature})...\n")
    start = time.time()
    output = generate(
        model, tokenizer, args.prompt, args.max_tokens,
        args.temperature, args.top_k, args.top_p,
    )
    elapsed = time.time() - start

    print(output)
    eol = "\n" if output.endswith("\n") else ""
    print(f"{eol}--- {args.max_tokens} tokens in {elapsed:.1f}s ({args.max_tokens / elapsed:.1f} tok/s) ---")


if __name__ == "__main__":
    main()
