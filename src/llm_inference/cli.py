import argparse
import sys
import time
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")

from llm_inference.llm import LLM


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        return _serve_main()

    parser = argparse.ArgumentParser(description="LLM inference engine")
    parser.add_argument("--model", type=str, default="gpt2",
                        help="Model name (gpt2, gpt2-medium, gpt2-large, gpt2-xl, meta-llama/Llama-3.2-1B, or HF repo ID)")
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    args = parser.parse_args()

    print(f"Loading model {args.model}...")
    llm = LLM(args.model)

    sampling = "greedy"
    if args.top_p:
        sampling = f"top-p (p={args.top_p})"
    elif args.top_k:
        sampling = f"top-k (k={args.top_k})"
    print(f"Generating ({sampling}, temp={args.temperature})...\n")
    start = time.time()
    output = llm.generate(
        args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    elapsed = time.time() - start

    print(output)
    eol = "\n" if output.endswith("\n") else ""
    print(f"{eol}--- {args.max_tokens} tokens in {elapsed:.1f}s ({args.max_tokens / elapsed:.1f} tok/s) ---")


def _serve_main():
    parser = argparse.ArgumentParser(description="Start OpenAI-compatible API server")
    parser.add_argument("--model", type=str, default="gpt2",
                        help="Model name (gpt2, gpt2-medium, gpt2-large, gpt2-xl, meta-llama/Llama-3.2-1B, or HF repo ID)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default=None)
    args, _ = parser.parse_known_args(sys.argv[2:])

    import uvicorn

    from llm_inference.server import create_app

    print(f"Loading model {args.model}...")
    app = create_app(args.model, device=args.device)
    print(f"Server starting at http://{args.host}:{args.port}")
    print(f"API docs at http://{args.host}:{args.port}/docs")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
