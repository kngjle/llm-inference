import argparse
import json

from eval.correctness import eval_correctness
from eval.performance import eval_performance
from eval.efficiency import eval_efficiency


def main():
    parser = argparse.ArgumentParser(
        description="LLM inference engine evaluation"
    )
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--update-golden", action="store_true",
                        help="Update golden outputs for correctness")
    parser.add_argument("--max-tokens", type=int, default=50)
    args = parser.parse_args()

    result = {"model": args.model}

    print(f"\n═══ Evaluation: {args.model} ═══════════════════\n")

    correctness = eval_correctness(args.model, update_golden=args.update_golden)
    result["correctness"] = correctness
    rate = correctness["match_rate"]
    m = correctness["matches"]
    t = correctness["total"]
    golden_source = correctness.get("golden_source", "cached")
    if golden_source == "reference_created":
        print(f"  correctness  golden auto-created from reference → {m}/{t} ({rate:.0%})")
    elif golden_source == "reference_refreshed":
        print(f"  correctness  golden refreshed from reference → {m}/{t} ({rate:.0%})")
    else:
        print(f"  correctness  {m}/{t} ({rate:.0%})")

    performance = eval_performance(args.model, max_tokens=args.max_tokens)
    result["performance"] = performance
    p = performance
    itl = p["itl_ms"]
    print(f"  performance  out {p['output_tokens_per_sec']} tok/s")
    print(f"               total {p['total_tokens_per_sec']} tok/s")
    print(f"               latency {p['request_latency_ms']}ms")
    print(f"               TTFT {p['ttft_ms']}ms")
    print(f"               ITL avg={itl['avg']}ms p50={itl['p50']}ms p90={itl['p90']}ms p99={itl['p99']}ms")

    efficiency = eval_efficiency(args.model)
    result["efficiency"] = efficiency
    print(f"  efficiency   {efficiency['peak_memory_mb']:.1f} MB peak")

    print(f"\n═══ JSON ────────────────────────────────────")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
