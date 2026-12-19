# Benchmarks for "protect the predicted resume state at finish" (Mamba prefix caching)

Clients, raw results and the analysis behind the PR's tables. Hardware: one GB200 per server,
Python 3.13.18, torch 2.14.0+cu132.

**Builds**:
- main = nightly `40406961f5`;
- #73684 = main + `583a8c7ba8`;
- PR = main + `23d1e75a82` (branch `mamba-predicted-resume`).

Every arm ran with `VLLM_USE_RUST_FRONTEND=0`.

The results were recorded when the request field was called `prior_reasoning`, with values `kept`,
`dropped_at_user` and `always_dropped`. It is now `reasoning_reuse`, with values `always`,
`within_tool_loop` and `never`; the commands below use the new names. The rename changes no
behaviour.

## Files

| File | Purpose |
|---|---|
| `prepare_docs.py` | builds `docs.json` for `chat_bench.py`: 96 documents of ~16k tokens from PG-19, each with 4 questions |
| `chat_bench.py` | Q&A tool loop over `/v1/chat/completions` with two tools; assistant messages are sent back as returned |
| `make_traces.py` | builds `traces.json` from `semianalysisai/cc-traces-weka-062126-256k` |
| `prompts.py`, `replay.py` | Claude Code trace replay over `/v1/completions`, with model outputs spliced into later prompts |
| `tables.py` | the PR's tables 1–4 from `results/` (`python tables.py results`) |
| `agentx_tables.py` | the PR's table 5 from `results/x-*` (`python agentx_tables.py results`) |
| `results/<run>/` | `requests.jsonl` (one row per request) and, for `chat_bench.py`, `summary.json`; for AgentX runs (`x-*`), AgentX's `profile_export_aiperf.json` and `profile_export_console.txt` |

Run names are `<model q|s>-<client>-<mode>-<memory>-<build>[-<repeat>]`. Builds are `main`,
`pr73684` and `new` (this PR). Model `q` is Qwen4-35B-A3B, `s` is Nemotron-3-Super-120B-A12B-FP8.

## Server

```bash
VLLM_USE_RUST_FRONTEND=0 vllm serve Qwen/Qwen4-35B-A3B --max-model-len 262144 \
  --enable-prefix-caching --gpu-memory-utilization 0.90 --trust-remote-code \
  --enable-prompt-tokens-details --max-num-seqs 256 --language-model-only \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
  --num-gpu-blocks-override <blocks>
```

For Nemotron, use `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` with
`--reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder`, without `--language-model-only`.

`<blocks>` is a multiple of the working set (the peak blocks in use with main at full memory):

| Run | Working set | Multiple | `<blocks>` |
|---|---|---|---|
| `q-chat-strip-1.6x` | 674 | 1.6× | 1,078 |
| `q-chat-strip-full` | – | full memory | omit the flag |
| `q-rep-strip30-1.6R` | 1,573 | 1.6× | 2,517 |
| `q-rep-strip30-2.0R` | 1,573 | 2.0× | 3,146 |
| `q-rep-recorded-1.3R` | 1,573 | 1.3× | 2,045 |
| `s-chat-strip-1.3x` | 249 | 1.3× | 324 |

## Clients

```bash
python prepare_docs.py
python make_traces.py

# q-chat-*: the template drops reasoning at each new user message
python chat_bench.py --port 8000 --model Qwen/Qwen4-35B-A3B --out OUT --answer-style long \
  --chat-template-kwargs '{"preserve_thinking": false}'
# s-chat-*: same, with --model nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8 \
#   --chat-template-kwargs '{"truncate_history_thinking": true}'

# q-rep-strip30-*: 16 sessions, 30 min, idle gaps <= 60 s; a user turn is a recorded idle gap
#   > 30 s, at which the prompt keeps the trace only up to the end of the tool loop's first prompt
python replay.py --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B --conc 16 --duration 1800 \
  --seed 0 --idle-gap-cap 60 --strip-idle 30 --reasoning-reuse within_tool_loop --out OUT/requests.jsonl

# q-rep-recorded-*: recorded responses instead of model outputs
python replay.py --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B --conc 16 --duration 1800 \
  --seed 0 --idle-gap-cap 60 --no-substitute --reasoning-reuse never --out OUT/requests.jsonl
```

`--reasoning-reuse` was passed only to the PR build. With `chat_bench.py`, the PR's frontend sets
the field from the chat template itself.

## AgentX (table 5)

Setup as in vllm#73684: `agentx-harness==1.0.14`, 28 users, full KV cache, 30 min, 3 runs per arm,
the four arms side by side on one node, with the GPU placement rotated between repeats. Runs are
`x-<arm>-r<repeat>`; arm `new-ad` is this PR with the client setting `reasoning_reuse`.

```bash
VLLM_USE_RUST_FRONTEND=0 vllm serve Qwen/Qwen4-35B-A3B --max-model-len 262144 \
  --enable-prefix-caching --gpu-memory-utilization 0.90 --language-model-only \
  --enable-prompt-tokens-details --max-num-seqs 256 --trust-remote-code

agentx profile --url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model Qwen/Qwen4-35B-A3B --tokenizer <Qwen4-35B-A3B snapshot>/tokenizer-compat \
  --public-dataset semianalysis_cc_traces_weka_062126_256k --concurrency 28 \
  --benchmark-duration 1800 --trace-idle-gap-cap-seconds 60 --random-seed 0 \
  --output-artifact-dir ./aiperf_artifacts --ui none
# arm new-ad only: add --extra-inputs reasoning_reuse:never
```
