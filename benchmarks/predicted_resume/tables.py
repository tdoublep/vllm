# One table per scenario, rows = arms, one number per cell. Repeats are pooled (requests of both
# repeats together; token counts averaged); the repeat-to-repeat spread is printed under the table.
import json, random, statistics, sys
from pathlib import Path

G = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
ARMS = [("main", "main"), ("pr73684", "#73684"), ("new", "new")]


def ci(d, n=2000):
    rng = random.Random(0)
    m = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def chat_load(label, rep):
    d = G / label
    if not (d / "summary.json").exists():
        return None
    rows = [json.loads(l) for l in open(d / "requests.jsonl")]
    s = json.loads((d / "summary.json").read_text())
    user = {(rep, r["session"], r["question"]): r["ttft"] for r in rows if r["kind"] == "new_question"}
    return {"tokens": sum((r["prompt_tokens"] or 0) - (r["cached_tokens"] or 0) for r in rows),
            "all": [r["ttft"] for r in rows if r["ttft"] is not None], "user": user, "all_map": {},
            "rpm": len(rows) / s["elapsed_s"] * 60}


def replay_load(label):
    rows = {(r["trace"], r["pos"]): r for r in map(json.loads, open(G / label / "requests.jsonl"))
            if r.get("err") is None and r.get("ttft") is not None}
    span = max(r["t_start"] + r["e2e"] for r in rows.values()) - min(r["t_start"] for r in rows.values())
    return rows, len(rows) / span * 60


def rel_ci(base, other, keys, n=2000):
    """Relative change of the mean over paired keys, with a 95% bootstrap CI, in percent."""
    rng = random.Random(0)
    keys = list(keys)
    def rel(ks):
        return 100 * (sum(other[k] for k in ks) / sum(base[k] for k in ks) - 1)
    boots = sorted(rel(rng.choices(keys, k=len(keys))) for _ in range(n))
    return rel(keys), boots[int(0.025 * n)], boots[int(0.975 * n)]


def p90(xs):
    xs = sorted(xs)
    return xs[int(0.9 * (len(xs) - 1))]


def table(title, data, note, rpm=True):
    """data: arm -> dict(tokens, all, user, rpm); user/all_map = {key: ttft}."""
    m = data["main"]
    kind = "user turns" if m["user"] else "all requests"
    out = [f"### {title}\n",
           f"| Arm | Computed prompt tokens | Mean TTFT, {kind} (95% CI) | p90 TTFT, {kind} |"
           + (" Requests per minute |" if rpm else ""),
           "|---|---|---|---|" + ("---|" if rpm else "")]
    for key, name in ARMS:
        if key not in data:
            continue
        r = data[key]
        if key == "main":
            out.append(f"| {name} | baseline | baseline | baseline |" + (" baseline |" if rpm else ""))
            continue
        mb, rb = (m["user"], r["user"]) if m["user"] else (m["all_map"], r["all_map"])
        ks = sorted(set(mb) & set(rb))
        c, lo, hi = rel_ci(mb, rb, ks)
        out.append(f"| {name} | {100 * (r['tokens'] / m['tokens'] - 1):+.1f}% | {c:+.1f}% ({lo:+.1f}% to {hi:+.1f}%) | "
                   f"{100 * (p90([rb[k] for k in ks]) / p90([mb[k] for k in ks]) - 1):+.1f}% |"
                   + (f" {100 * (r['rpm'] / m['rpm'] - 1):+.1f}% |" if rpm else ""))
    mb = m["user"] or m["all_map"]
    out.append(f"\nChanges are relative to main (negative = less work or faster"
               + (", except requests per minute, where positive = more throughput" if rpm else "")
               + f"). Main's absolute values: {m['tokens'] / 1e6:.2f} M computed prompt tokens, mean TTFT "
               f"{statistics.fmean(mb.values()):.3f} s, p90 TTFT {p90(list(mb.values())):.3f} s"
               + (f", {m['rpm']:.0f} requests per minute" if rpm else "") + f". {note}"
               + (" Requests per minute: every arm sends the same request sequence, so completing more of it "
                  "in the 30 minutes means a faster server." if rpm else "") + "\n")
    return "\n".join(out)


def chat_scenario(prefix, reps):
    data, spread = {}, []
    for key, _ in ARMS:
        runs = [chat_load(f"{prefix}-{key}{rep}", rep) for rep in reps]
        runs = [r for r in runs if r]
        if not runs:
            continue
        data[key] = {"tokens": statistics.fmean(r["tokens"] for r in runs),
                     "all": [t for r in runs for t in r["all"]],
                     "user": {k: v for r in runs for k, v in r["user"].items()}, "all_map": {},
                     "rpm": statistics.fmean(r["rpm"] for r in runs)}
        if len(runs) == 2:
            spread.append(f"{key}: {abs(runs[0]['tokens'] / runs[1]['tokens'] - 1) * 100:.1f}%")
    return data, ("Two repeats pooled. Difference in computed tokens between the two repeats of the "
                  "same arm: " + ", ".join(spread) + ".") if spread else "One run per arm."


def replay_scenario(prefix, user_turns):
    loaded = {k: replay_load(f"{prefix}-{k}") for k, _ in ARMS}
    keys = set.intersection(*(set(r) for r, _ in loaded.values()))
    data = {}
    for k, (rows, rpm) in loaded.items():
        data[k] = {"tokens": sum(rows[x]["in"] - (rows[x]["cached"] or 0) for x in keys),
                   "all": [rows[x]["ttft"] for x in keys],
                   "all_map": {x: rows[x]["ttft"] for x in keys},
                   "user": {x: rows[x]["ttft"] for x in keys if rows[x].get("strip_at") is not None}
                   if user_turns else {},
                   "rpm": rpm}
    if not user_turns:
        note = (f"Compared on the {len(keys)} requests every arm completed; this mode models no user "
                "turns, so TTFT is over all requests.")
    else:
        note = (f"Compared on the {len(keys)} requests every arm completed; user turns = the "
                f"{len(data['main']['user'])} stripped user turns among them.")
    return data, note


S = [
    ("1. Qwen4-35B-A3B, Q&A tool loop, strip template, 1.6× memory", chat_scenario("q-chat-strip-1.6x", ["-r1", "-r2"])),
    ("2. Qwen4-35B-A3B, Q&A tool loop, strip template, full GPU memory", chat_scenario("q-chat-strip-full", [""])),
    ("3. Qwen4-35B-A3B, Claude Code trace replay, strip, 1.6× memory", replay_scenario("q-rep-strip30-1.6R", True)),
    ("4. Qwen4-35B-A3B, Claude Code trace replay, strip, 2.0× memory", replay_scenario("q-rep-strip30-2.0R", True)),
    ("5. Qwen4-35B-A3B, Claude Code trace replay, recorded (always_dropped), 1.3× memory", replay_scenario("q-rep-recorded-1.3R", False)),
    ("6. Nemotron-3-Super-120B-A12B-FP8, Q&A tool loop, strip template, 1.3× memory", chat_scenario("s-chat-strip-1.3x", ["-r1", "-r2"])),
]
print("\n".join(table(t, d, n, rpm="replay" in t) for t, (d, n) in S))
