import argparse
import json
from pathlib import Path

from eval.correctness import eval_correctness
from eval.performance import eval_performance
from eval.efficiency import eval_efficiency
from llm_inference.llm import LLM


RESULTS_DIR = Path(__file__).parent / "results"


def _prev_path(model: str) -> Path:
    return RESULTS_DIR / f"{model.replace('/', '-')}.json"


def _load_prev(model: str) -> dict | None:
    path = _prev_path(model)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def _save_result(model: str, result: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _prev_path(model)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))


def _pct_str(new: float, old: float) -> str:
    if old == 0:
        return ""
    return f"{(new - old) / old * 100:+.1f}%"


def _print_diff(prev: dict, curr: dict):
    model = curr["model"]
    print()
    print(f"═══ Diff vs previous ({model}) ═══════════════════════════════════")

    p_cor = prev["correctness"]
    c_cor = curr["correctness"]
    p_rate = p_cor["match_rate"]
    c_rate = c_cor["match_rate"]
    pp = c_rate - p_rate
    m, t = c_cor["matches"], c_cor["total"]
    print(f"  correctness\tmatch_rate\t{p_rate:.0%} → {c_rate:.0%}  ({pp:+.0%})")

    pp = prev["performance"]
    cp = curr["performance"]
    perf_items = [
        ("out tok/s",   pp["output_tokens_per_sec"], cp["output_tokens_per_sec"], ""),
        ("total tok/s", pp["total_tokens_per_sec"],  cp["total_tokens_per_sec"],  ""),
        ("latency",     pp["request_latency_ms"],    cp["request_latency_ms"],    "ms"),
        ("TTFT",        pp["ttft_ms"],               cp["ttft_ms"],               "ms"),
        ("ITL avg",     pp["itl_ms"]["avg"],         cp["itl_ms"]["avg"],         "ms"),
        ("ITL p50",     pp["itl_ms"]["p50"],         cp["itl_ms"]["p50"],         "ms"),
        ("ITL p90",     pp["itl_ms"]["p90"],         cp["itl_ms"]["p90"],         "ms"),
        ("ITL p99",     pp["itl_ms"]["p99"],         cp["itl_ms"]["p99"],         "ms"),
    ]
    for i, (label, old_v, new_v, unit) in enumerate(perf_items):
        delta = new_v - old_v
        pct = _pct_str(new_v, old_v)
        prefix = "  performance" if i == 0 else "             "
        print(f"{prefix}\t{label:<12}\t{old_v} → {new_v} {unit}  ({delta:+.1f} {unit} / {pct})")

    p_rss = prev["efficiency"]["peak_rss_mb"]
    c_rss = curr["efficiency"]["peak_rss_mb"]
    delta = c_rss - p_rss
    pct = _pct_str(c_rss, p_rss)
    print(f"  efficiency\tpeak rss\t{p_rss:.1f} → {c_rss:.1f} MB  ({delta:+.1f} MB / {pct})")
    p_gpu = prev["efficiency"].get("peak_gpu_mem_mb")
    c_gpu = curr["efficiency"].get("peak_gpu_mem_mb")
    if c_gpu is not None or p_gpu is not None:
        p_display = f"{p_gpu:.1f}" if p_gpu is not None else "null"
        c_display = f"{c_gpu:.1f}" if c_gpu is not None else "null"
        delta = (c_gpu or 0) - (p_gpu or 0)
        pct = _pct_str(c_gpu or 0, p_gpu or 0)
        print(f"             \tpeak gpu\t{p_display} → {c_display} MB  ({delta:+.1f} MB / {pct})")


def main():
    parser = argparse.ArgumentParser(
        description="LLM inference engine evaluation"
    )
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to use (mps, cpu, cuda; default: auto-detect)")
    parser.add_argument("--update-golden", action="store_true",
                        help="Update golden outputs for correctness")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--save", action="store_true",
                        help="Save result as new baseline")
    args = parser.parse_args()

    result = {"model": args.model}

    print(f"\n═══ Evaluation: {args.model} ═══════════════════\n")

    llm = LLM(args.model, device=args.device)
    result["device"] = llm.device

    correctness = eval_correctness(llm, args.model, update_golden=args.update_golden)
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

    performance = eval_performance(llm, max_tokens=args.max_tokens, num_warmup=0)
    result["performance"] = performance
    p = performance
    itl = p["itl_ms"]
    print(f"  performance  out {p['output_tokens_per_sec']} tok/s")
    print(f"               total {p['total_tokens_per_sec']} tok/s")
    print(f"               latency {p['request_latency_ms']}ms")
    print(f"               TTFT {p['ttft_ms']}ms")
    print(f"               ITL avg={itl['avg']}ms p50={itl['p50']}ms p90={itl['p90']}ms p99={itl['p99']}ms")

    efficiency = eval_efficiency(llm, model=args.model)
    result["efficiency"] = efficiency
    rss = efficiency["peak_rss_mb"]
    gpu = efficiency.get("peak_gpu_mem_mb")
    if gpu is not None:
        print(f"  efficiency   rss={rss:.1f} MB  gpu={gpu:.1f} MB")
    else:
        print(f"  efficiency   rss={rss:.1f} MB peak")

    if args.save:
        _save_result(args.model, result)
        print(f"\nresults saved to eval/results/{args.model}.json")
        print()
        return

    prev = _load_prev(args.model)
    if prev:
        _print_diff(prev, result)
    else:
        print(f"\nno previous baseline to compare")
    print()


if __name__ == "__main__":
    main()
