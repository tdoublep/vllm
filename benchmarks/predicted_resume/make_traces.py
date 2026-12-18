# Writes traces.json (used by replay.py and prompts.py) from the public Claude Code trace corpus
# semianalysisai/cc-traces-weka-062126-256k: one entry per trace with its id, hash block size and
# requests.
import json, os
from datasets import load_dataset

ds = load_dataset("semianalysisai/cc-traces-weka-062126-256k", split="train")
traces = [{"id": r["id"], "bs": r["block_size"],
           "reqs": [json.loads(q) if isinstance(q, str) else q for q in r["requests"]]} for r in ds]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces.json")
json.dump(traces, open(out, "w"))
print(f"wrote {out}: {len(traces)} traces, {sum(len(t['reqs']) for t in traces)} requests")
