# [RFC]: Chat-template-aware retention for hybrid prefix caching

### Motivation.

A hybrid model (attention + Mamba) can resume a cached prefix only at a position where a Mamba state was cached. With the default `prefix_cache_retention_interval=0`, each request caches at most two such states per Mamba group:

- the **prompt state**, at the last block boundary of the prompt;
- the **output state**, at the last block boundary of the output (only if the output crossed one).

The next request can resume only from a state inside the part of its prompt that repeats the earlier request token for token. Which state that is depends on two things the KV cache manager does not know:

- **the chat template**: whether the next prompt re-renders the earlier output (including its reasoning) verbatim;
- **how the output ended**: with a tool call (the next prompt adds a tool result, and the *tool loop* continues) or with a final answer (the next prompt adds a new user message). A tool loop is the run of requests that answers one user message.

| Chat template | Output ends in | Next request resumes from |
|---|---|---|
| keeps reasoning | anything | the output state |
| drops reasoning at each new user message | tool call | the output state |
| drops reasoning at each new user message | final answer | the prompt state of the tool loop's **first** request |
| always drops reasoning | anything | the request's own prompt state |

Qwen3, Qwen4 with `preserve_thinking: false` and Nemotron-3 (default `truncate_history_thinking: true`) drop reasoning at each new user message. Trace replays and agent harnesses that send recorded responses instead of the model's outputs behave like a template that always drops it.

LRU eviction treats all states the same, so under memory pressure it:

- keeps output states that the next prompt can never hit;
- evicts the tool loop's first prompt state, the oldest state of the loop, before the next question arrives. The next question then recomputes the whole tool loop back to the last state that survived, often a shared system prompt or document.

Snapshot prefix caching ([#74749](https://github.com/vllm-project/vllm/pull/74749), [RFC #74727](https://github.com/vllm-project/vllm/issues/74727)), which #74749 now proposes as the default on supported layouts, orders evictions by recency too and has the same blind spot.

The server knows the chat template, and the engine sees how the output ended. Today neither reaches the KV cache manager.

### Proposed Change.

**1. Two request fields**, in `SamplingParams` and accepted as vLLM extensions on `/v1/chat/completions` and `/v1/completions`:

- `prior_reasoning: Literal["kept", "dropped_at_user", "always_dropped"] | None`: how the next prompt will render this request's output. `None` means unknown.
- `tool_call_end_token_ids: list[int] | None`: the token(s) that end a tool call for this request's tool parser (for example `</tool_call>`). `[]` means the request has no tools, so every output is a final answer. `None` means unknown, which is treated as a tool call.

A client can set both itself (needed on `/v1/completions`, where the server sees no template). Unset fields mean today's behaviour.

**2. The chat frontend fills them in** for hybrid models with prefix caching enabled, unless the client set them:

- `prior_reasoning`: render a short probe conversation, and its tool-result and new-user-message follow-ups, through the model's renderer, and check whether the earlier reasoning and answer reappear verbatim. This runs once per chat template, `chat_template_kwargs` and `reasoning_effort`, and the result is cached. It goes through the renderer rather than Jinja, because some models (Qwen4) use a native encoder.
- `tool_call_end_token_ids`: from the tool parser's end marker (a new `Parser.tool_call_end_token`).

**3. One eviction rule in the KV cache manager.** At a normal finish (stopped, length-capped, repetition), keep the state the next request is predicted to resume from, and deprioritize the request's other states. A tool call is detected by finding one of `tool_call_end_token_ids` among the last few output tokens, a constant cost. Tool loops are tracked through the existing superseded-state table (#69626): a request continues the previous one if its prompt starts with that request's prompt and output.

| `prior_reasoning` | Prompt state | Output state | Tool loop's first prompt state |
|---|---|---|---|
| `None`, `kept` | refreshed at finish ([#73684](https://github.com/vllm-project/vllm/pull/73684)) | normal LRU | – |
| `always_dropped` | refreshed | deprioritized | – |
| `dropped_at_user`, tool call | deprioritized once an output state exists | normal LRU | refreshed, never deprioritized |
| `dropped_at_user`, final answer | deprioritized | deprioritized | refreshed, never deprioritized |

- `kept` behaves like `None`. In simulation, deprioritizing a superseded prompt state under `kept` cost up to 16% more recompute than #73684, because clients often edit, truncate or regenerate the last turn.
- States are deprioritized, not skipped: a retry or regenerate can still hit them, and they are evicted right after uncached blocks.
- Preempted and aborted requests are unchanged. A preempted request resumes itself verbatim whatever the template, so its own latest state is the most certain reuse in the cache.

**4. Both prefix-caching modes.** The fields and the frontend check are mode-independent. The eviction rule needs one implementation per mode:

- **Block-based lookup** (main today; `--prefix-caching-mode block` after #74749): `MambaManager.cache_blocks_on_free`. Implemented in draft [#75697](https://github.com/vllm-project/vllm/pull/75697), on top of #73684.
- **Snapshot mode**: refresh the tool loop's first snapshot at finish for `dropped_at_user`, and demote dropped outputs' snapshots. Snapshot mode can also free those outputs' attention KV at finish, which block-based lookup cannot. A prototype of the refresh on an earlier #74749 head exists (results below). Since #74749 proposes snapshot mode as the default on supported layouts, this is the implementation most users would get.

#### Results so far

One GB200 per server, Qwen4-35B-A3B unless noted, Python frontend (`VLLM_USE_RUST_FRONTEND=0`) in every arm. *Computed prompt tokens* are prompt tokens not served from the prefix cache. The KV cache is limited to a multiple of the workload's working set (peak blocks held by running requests), so cached history competes for the rest. Full setup, all experiments, repeats and reproduction commands are in [#75697](https://github.com/vllm-project/vllm/pull/75697).

**Block-based lookup, Q&A tool loop.** A synthetic agent client: 96 sessions over a 16k-token document, four questions each, answered with two tools; `preserve_thinking: false`, so the frontend sets `dropped_at_user`. KV cache 1.6× the working set.

| Build | Computed prompt tokens | Mean TTFT, new questions | p90 TTFT, new questions |
|---|---|---|---|
| #73684 | −1.7% | +0.6% | +2.2% |
| #75697 | **−33.2%** | **−14.3%** | **−18.6%** |

Changes vs main. Main: 8.47 M computed prompt tokens, mean TTFT 0.453 s. Two runs per arm, which differ by up to 2.8%.

**Block-based lookup, Claude Code trace replay, reasoning dropped at user turns.** Recorded sessions over `/v1/completions`, 16 at a time, the model's own outputs spliced into later prompts; at a modelled user turn the prompt keeps only the tool loop's first prompt. The client sets `dropped_at_user`. KV cache 2.0× the working set.

| Build | Computed prompt tokens | Mean TTFT, user turns | p90 TTFT, user turns |
|---|---|---|---|
| #73684 | −1.8% | −14.1% | −14.3% |
| #75697 | **−20.4%** | **−50.8%** | **−45.8%** |

Changes vs main. Main: 25.58 M computed prompt tokens, mean TTFT for user turns 0.877 s.

**Block-based lookup, AgentX on the Claude Code traces.** 28 users, full KV cache, three runs per arm. AgentX sends recorded responses, so `always_dropped` describes this traffic, but the template check reads Qwen4's default template as `kept`.

| Build | Total tokens per second | P90 interactivity | Mean TTFT |
|---|---|---|---|
| #73684 | +13.0% | +38.4% | −21.3% |
| #75697, label from the template (`kept`) | +10.9% | +36.3% | −17.9% |
| #75697, label set by the client (`always_dropped`) | **+15.7%** | **+47.1%** | **−26.2%** |

Changes vs main. Main: 140,657 total tokens per second, mean TTFT 1.09 s. Runs of one arm vary by up to 4.1% in throughput. With `kept`, #75697 runs the same code as #73684.

**Block-based lookup, large blocks: Nemotron-3-Super-120B-A12B-FP8**, Q&A tool loop as above, 8,320-token blocks, KV cache 1.3× the working set.

| Build | Computed prompt tokens | Mean TTFT, new questions |
|---|---|---|
| #73684 | −3.2% | −0.5% |
| #75697 | −0.6% | −0.1% |

Changes vs main. Two runs per arm, which differ by up to 5.2%, so all builds are within noise. 83% of tool loops stay inside one block, where the loop's first prompt state is also every later request's prompt state, and only 3% of outputs cross a block boundary.

**Snapshot mode, Q&A tool loop** (#74749 at `8dce7f2224` with the tool-loop refresh; `dropped_at_user` from the frontend; KV cache 1.6× the working set; one run per arm).

| Build | Computed prompt tokens | Share of prompt tokens from cache, new questions |
|---|---|---|
| #74749 | baseline | 0.199 |
| #74749 + template-aware refresh | **−16.7%** | **0.366** |

#74749: 7.41 M computed prompt tokens.

### Feedback Period.

Two weeks.

### CC List.

_To fill in._

### Any Other Things.

**Questions for reviewers**

1. **Where the fields live.** Neither is a sampling parameter. Should they go in `SamplingParams` (as in #75697), or in a separate per-request cache hint that the KV cache manager reads?
2. **Field shape.** `prior_reasoning` states a fact about the template, not a cache instruction, so clients can set it without knowing cache internals, and the engine can change its policy later. Is that the right level, or should clients state where the next request will resume?
3. **Detection by probing.** Rendering a probe conversation is cheap and cached but heuristic. Alternatives: a per-model declaration (for example in the reasoning parser), or client-only. A wrong `dropped_at_user` label on traffic that does repeat outputs cost up to 8% more recompute than main in simulation; a wrong `kept` costs nothing, because `kept` is a no-op.
4. **Clients that rewrite history.** The template check describes the template, not the client. Agent harnesses that resend recorded responses (AgentX above) need to set `always_dropped` themselves. Is that acceptable, or should the server learn from observed hits?
5. **Rust frontend.** `vllm serve` now uses the Rust frontend by default, which forwards neither field. It needs a pass-through first, so client-set values are not silently dropped, and then the template check through its chat renderer. Who should own that?
6. **Snapshot mode.** With #74749 proposed as the default, should the rule land in #74749's `SnapshotIndex` first, with the block-based version (#75697) following, or in parallel?

**Alternatives considered**

- **Skip caching the output state** when the template drops it. Rejected for deprioritizing, which never loses a hit and still serves retries.
- **Refresh the tool loop's first prompt state without template knowledge.** In snapshot mode it reduced computed prompt tokens by 17% under a template that drops reasoning at user messages, but increased them by 11% under one that keeps reasoning, where nothing resumes from that state.
- **Cost guards** on keeping the tool loop's first prompt state (keep it only if the next-older cached state is far enough back): no gain in simulation, so dropped.
- **Related work, different mechanism:** #66881, #67562, #68966, #72435, #72485 and #70939 change which Mamba states are kept or how they are ordered, but none uses how the next prompt will render the output.

**Not covered yet**

- Preempting workloads: none of the runs preempted, so the rule for preempted requests is untested.
- Tool calls that the template re-renders differently from the generated tokens: the follow-up then diverges inside the output and resumes from an earlier state. The probe compares reasoning and answer text only.
- Real traces through the chat endpoint: the trace replays above model the template on the client.

**Proposed PR sequence**

1. [#73684](https://github.com/vllm-project/vllm/pull/73684): refresh a finished request's prompt state. Template-independent, helps whenever outputs are not replayed.
2. [#75697](https://github.com/vllm-project/vllm/pull/75697): the two fields, the Python frontend check, and the block-based rule. Can be split into fields + engine rule, then frontend detection.
3. Rust frontend: forward the fields, then detect the template class.
4. Snapshot mode: the same rule in `SnapshotIndex`, plus freeing dropped outputs' attention KV at finish.
