import argparse
import json
import statistics
import time

from llm_inference.llm import LLM


_SEED_TEXT = (
    "The history of artificial intelligence is a fascinating journey "
    "that began in the mid-twentieth century "
)


def _build_prompt(tokenizer, target_tokens: int) -> str:
    seed_len = len(tokenizer.encode(_SEED_TEXT))
    repeats = max(1, target_tokens // seed_len + 2)
    text = _SEED_TEXT * repeats
    tokens = tokenizer.encode(text)[:target_tokens]
    return tokenizer.decode(tokens)


def _percentiles(sorted_data, ps: list[int]) -> dict[int, float]:
    n = len(sorted_data)
    if n == 0:
        return {p: 0.0 for p in ps}
    result = {}
    for p in ps:
        k = (p / 100.0) * (n - 1)
        f = int(k)
        c = k - f
        if f + 1 < n:
            result[p] = sorted_data[f] * (1 - c) + sorted_data[f + 1] * c
        else:
            result[p] = sorted_data[f]
    return result


def eval_performance(
    llm: LLM | None = None,
    model: str = "gpt2",
    max_tokens: int = 50,
    num_warmup: int = 3,
    num_runs: int = 10,
    prompt_tokens: int = 100,
) -> dict:
    if llm is None:
        llm = LLM(model)

    prompt = _build_prompt(llm.tokenizer, prompt_tokens)
    prompt_token_count = len(llm.tokenizer.encode(prompt))

    for _ in range(num_warmup):
        list(llm.generate_stream(prompt, max_tokens=10, temperature=0))

    all_ttft: list[float] = []
    all_latency: list[float] = []
    all_output_tokens: list[int] = []
    all_itls: list[float] = []

    for _ in range(num_runs):
        itls: list[float] = []
        prev_time: float | None = None
        token_count = 0

        start = time.perf_counter()
        for i, _delta in enumerate(
            llm.generate_stream(prompt, max_tokens=max_tokens, temperature=0)
        ):
            now = time.perf_counter()
            if i == 0:
                all_ttft.append(now - start)
            else:
                itls.append(now - prev_time)
            prev_time = now
            token_count += 1
        end = time.perf_counter()

        all_latency.append(end - start)
        all_output_tokens.append(token_count)
        all_itls.extend(itls)

    result: dict = {}

    result["ttft_ms"] = round(statistics.mean(all_ttft) * 1000, 1)
    result["request_latency_ms"] = round(statistics.mean(all_latency) * 1000, 1)

    if all_itls:
        sorted_itls = sorted(all_itls)
        ps = _percentiles(sorted_itls, [50, 90, 99])
        result["itl_ms"] = {
            "avg": round(statistics.mean(all_itls) * 1000, 1),
            "p50": round(ps[50] * 1000, 1),
            "p90": round(ps[90] * 1000, 1),
            "p99": round(ps[99] * 1000, 1),
        }
    else:
        result["itl_ms"] = {}

    total_output = sum(all_output_tokens)
    total_latency = sum(all_latency)
    total_ttft = sum(all_ttft)
    total_decode_time = total_latency - total_ttft
    total_prompt = prompt_token_count * num_runs

    result["output_tokens_per_sec"] = (
        round(total_output / total_decode_time, 1) if total_decode_time > 0 else 0.0
    )
    result["total_tokens_per_sec"] = (
        round((total_prompt + total_output) / total_latency, 1)
        if total_latency > 0
        else 0.0
    )

    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate generation performance")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--num-warmup", type=int, default=3)
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=100,
        help="Number of tokens in the prompt (default: 100)",
    )
    args = parser.parse_args()

    llm = LLM(args.model)
    result = eval_performance(
        llm=llm,
        max_tokens=args.max_tokens,
        num_warmup=args.num_warmup,
        num_runs=args.num_runs,
        prompt_tokens=args.prompt_tokens,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
