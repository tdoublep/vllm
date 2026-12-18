# AgentX comparison (as in vllm#73684's PR body): one table, rows = arms, mean of 3 runs per arm.
# Speed-ups relative to main; cached share absolute. The note gives the run-to-run spread.
import json, statistics, sys
from pathlib import Path

G = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
ARMS = [("main", "main"), ("pr73684", "#73684"), ("new", "new (label from template: kept)"),
        ("new-ad", "new (label set by client: always_dropped)")]
METRICS = [("tput", "Total tokens per second", +1), ("inter", "P90 interactivity", +1),
           ("ttft", "Mean TTFT", -1), ("ttft90", "p90 TTFT", -1), ("reqs", "Requests completed", +1)]


def run(label):
    f = G / label / "profile_export_aiperf.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    n = d["request_count"]["avg"]
    return {"tput": d["total_token_throughput"]["avg"], "inter": d["e2e_normalized_interactivity_p90"]["avg"],
            "ttft": d["time_to_first_token"]["avg"], "ttft90": d["time_to_first_token"]["p90"], "reqs": n,
            "cache": d["usage_prompt_cache_read_tokens"]["avg"] * n / d["total_isl"]["avg"]}


runs = {a: [r for r in (run(f"x-{a}-r{i}") for i in (1, 2, 3)) if r] for a, _ in ARMS}
mean = {a: {k: statistics.fmean(r[k] for r in rs) for k in rs[0]} for a, rs in runs.items() if rs}
m = mean["main"]
out = ["### Qwen4-35B-A3B, AgentX (Claude Code traces), 28 users, full GPU memory\n",
       "| Arm | Runs | " + " | ".join(t for _, t, _ in METRICS) + " | Cached share of prompt tokens |",
       "|---|---|" + "---|" * len(METRICS) + "---|"]
for a, name in ARMS:
    if a not in mean:
        continue
    cells = ["baseline" if a == "main" else f"{100 * (mean[a][k] / m[k] - 1):+.1f}%" for k, _, _ in METRICS]
    out.append(f"| {name} | {len(runs[a])} | " + " | ".join(cells) + f" | {100 * mean[a]['cache']:.1f}% |")
spread = []
for a, name in ARMS:
    rs = runs.get(a) or []
    if len(rs) > 1:
        t = [r["tput"] for r in rs]
        spread.append(f"{name.split(' (')[0] if a != 'new-ad' else 'new (always_dropped)'} {100 * (max(t) / min(t) - 1):.1f}%")
out.append(f"\nMean of the runs per arm; changes relative to main (positive = better for throughput, "
           f"interactivity and requests; negative = better for TTFT). Main's absolute values: "
           f"{m['tput']:,.0f} total tokens per second, P90 interactivity {m['inter']:.1f} tokens per second per user, "
           f"mean TTFT {m['ttft'] / 1e3:.2f} s, p90 TTFT {m['ttft90'] / 1e3:.2f} s, {m['reqs']:,.0f} requests. "
           f"Spread of total tokens per second between an arm's fastest and slowest run: " + ", ".join(spread) + ".")
print("\n".join(out))
