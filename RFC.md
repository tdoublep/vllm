# [RFC]: Reasoning-aware prefix-cache retention

### Motivation.

In a multi-turn chat or agent session, the next request reuses the cached prefix only as far as its prompt repeats the earlier request token for token. How far that is depends on two things the KV cache manager does not know:

- **what happens to earlier reasoning**: whether the next prompt repeats the earlier output, including its reasoning, verbatim. The chat template decides this when the server renders the conversation; a client that builds its own prompts, or rewrites its history before sending it, decides it itself;
- **how the output ended**: with a tool call (the next prompt adds a tool result, and the *tool loop* continues) or with a final answer (the next prompt adds a new user message). A tool loop is the run of requests that answers one user message.

| Chat template (or client) | Output ends in | Next request reuses the cache up to |
|---|---|---|
| keeps reasoning | anything | the end of the output |
| drops reasoning at each new user message | tool call | the end of the output |
| drops reasoning at each new user message | final answer | the end of the prompt of the tool loop's **first** request |
| always drops reasoning | anything | the end of the request's own prompt |

The first column is usually decided by the chat template; a client that builds or rewrites its own history decides it instead.

Qwen3, Qwen4 with `preserve_thinking: false` and Nemotron-3 (default `truncate_history_thinking: true`) have templates that drop reasoning at each new user message. Clients can drop it regardless of the template: agent harnesses that strip reasoning from their history, compact it, or resend recorded responses instead of the model's outputs (as trace replays do) never repeat it.

Everything cached past that point can never be hit, but LRU eviction cannot tell. Under memory pressure this wastes cache in two ways.

**1. Unreachable output is kept, on every model.** After a final answer, when reasoning is dropped at each new user message, all KV the tool loop added past its first prompt is unreachable: every reasoning, tool-call and answer token. These blocks were freed most recently, so they outlive other sessions' older prefixes that would still be hit. On a dense model this is the whole output's KV, often thousands of tokens per turn. On a hybrid model (attention + Mamba) it is the output's attention KV plus its Mamba states.

**2. The resume point is evicted, on hybrid models.** A hybrid model can resume only where a Mamba state was cached. With the default `prefix_cache_retention_interval=0`, each request caches at most two per Mamba group: the **prompt state** at the last block boundary of the prompt, and the **output state** at the last block boundary of the output. After a final answer the next question resumes from the tool loop's first prompt state. That state is the loop's oldest, and LRU evicts it before the next question arrives. The next question then recomputes the whole tool loop back to the last state that survived, often a shared system prompt or document. Dense models do not have this problem: every block is a resume point, and each request of the loop hits the shared prefix and refreshes it.

Snapshot prefix caching ([#74749](https://github.com/vllm-project/vllm/pull/74749), [RFC #74727](https://github.com/vllm-project/vllm/issues/74727)), which #74749 now proposes as the default on supported layouts, also orders evictions by recency and has the same blind spot.

The client knows what it will do with the reasoning, the server knows the chat template, and the engine sees how the output ended. Today none of this reaches the KV cache manager.

### Proposed Change.

**1. Two request fields**, in `SamplingParams` and accepted as vLLM extensions on `/v1/chat/completions` and `/v1/completions`:

- `prior_reasoning: Literal["kept", "dropped_at_user", "always_dropped"] | None`: whether later prompts repeat this request's output, reasoning included, verbatim: always (`kept`), within the tool loop but not after a new user message (`dropped_at_user`), or never (`always_dropped`). `None` means unknown.
- `tool_call_end_token_ids: list[int] | None`: the token(s) that end a tool call for this request's tool parser (for example `</tool_call>`). `[]` means the request has no tools, so every output is a final answer. `None` means unknown, which is treated as a tool call.

Both state facts about the conversation, not cache instructions, so the same fields serve every model and both prefix-caching modes. **The client is the primary source**: it knows how it builds later prompts, including on `/v1/completions`, where the server sees no template. Unset fields mean today's behaviour.

**2. The chat frontend supplies a default** from the chat template when prefix caching is enabled and the client set nothing. This makes the common case (a client that sends its history back unchanged) work without client changes:

- `prior_reasoning`: render a short probe conversation, and its tool-result and new-user-message follow-ups, through the model's renderer, and check whether the earlier reasoning and answer reappear verbatim. This runs once per chat template, `chat_template_kwargs` and `reasoning_effort`, and the result is cached. It goes through the renderer rather than Jinja, because some models (Qwen4) use a native encoder.
- `tool_call_end_token_ids`: from the tool parser's end marker (a new `Parser.tool_call_end_token`).

**3. One rule in the KV cache manager.** At a normal finish (stopped, length-capped, repetition), keep what the next request is predicted to reuse and deprioritize what it cannot reach. A tool call is detected by finding one of `tool_call_end_token_ids` among the last few output tokens, at constant cost. Tool loops are tracked through the existing superseded-state table (#69626): a request continues the previous one if its prompt starts with that request's prompt and output.

The rule has two parts:

- **(a) Deprioritize unreachable output (all models).** For `always_dropped`, everything past the request's prompt; for a `dropped_at_user` final answer, everything past the tool loop's first prompt. This covers Mamba output states and, where the cache can tell what is still shared, attention KV.
- **(b) Keep the resume point fresh (hybrid models).** Refresh the prompt state the next request resumes from at finish. For a `dropped_at_user` final answer that is the tool loop's first prompt state, which is never deprioritized while the loop runs.

For the Mamba states, with the block-based lookup:

| `prior_reasoning` | Prompt state | Output state | Tool loop's first prompt state |
|---|---|---|---|
| `None`, `kept` | refreshed at finish ([#73684](https://github.com/vllm-project/vllm/pull/73684)) | normal LRU | – |
| `always_dropped` | refreshed | deprioritized | – |
| `dropped_at_user`, tool call | deprioritized once an output state exists | normal LRU | refreshed, never deprioritized |
| `dropped_at_user`, final answer | deprioritized | deprioritized | refreshed, never deprioritized |

- `kept` behaves like `None`. In simulation, deprioritizing a superseded prompt state under `kept` cost up to 16% more recompute than #73684, because clients often edit, truncate or regenerate the last turn.
- Content is deprioritized, not skipped: a retry or regenerate can still hit it, and it is evicted right after uncached blocks.
- Preempted and aborted requests are unchanged. A preempted request resumes itself verbatim whatever the template, so its own latest state is the most certain reuse in the cache.

**4. Where each part applies.** The fields and the frontend check are shared. The rule needs one implementation per prefix-caching mode:

| Mode | Hybrid models | Dense models |
|---|---|---|
| Block-based lookup (main today; `--prefix-caching-mode block` after #74749) | (a) for Mamba states and (b): draft [#75697](https://github.com/vllm-project/vllm/pull/75697). Output attention KV left in normal LRU. | (a) for output KV blocks: possible, not implemented |
| Snapshot mode | (a) for output snapshots and their unshared attention KV, and (b): prototype of (b) on an earlier #74749 head | (a) for output snapshots and their unshared KV: not implemented |

Snapshot mode is the natural home for (a): its tree knows which attention blocks a live prefix still shares, so it can free or demote the rest of an unreachable output. In #74749's default (`auto`) mode, a model with a single full-attention group keeps the block-based path, so dense models get snapshot behaviour only with `--prefix-caching-mode snapshot`.

#### Results so far

All results are on hybrid models; there are no dense-model measurements yet. One GB200 per server, Qwen4-35B-A3B unless noted, Python frontend (`VLLM_USE_RUST_FRONTEND=0`) in every arm. *Computed prompt tokens* are prompt tokens not served from the prefix cache. The KV cache is limited to a multiple of the workload's working set (peak blocks held by running requests), so cached history competes for the rest. Full setup, all experiments, repeats and reproduction commands are in [#75697](https://github.com/vllm-project/vllm/pull/75697).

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

**Block-based lookup, AgentX on the Claude Code traces.** 28 users, full KV cache, three runs per arm. AgentX sends recorded responses, so `always_dropped` describes this traffic, but the template check reads Qwen4's default template as `kept`. This is the case for a client-set label: only the client knows it rewrites its history.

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

**Snapshot mode, Q&A tool loop** (#74749 at `8dce7f2224` with part (b) only; `dropped_at_user` from the frontend; KV cache 1.6× the working set; one run per arm).

| Build | Computed prompt tokens | Share of prompt tokens from cache, new questions |
|---|---|---|
| #74749 | baseline | 0.199 |
| #74749 + refresh gated on the label | **−16.7%** | **0.366** |

#74749: 7.41 M computed prompt tokens.

### Feedback Period.

Two weeks.

### CC List.

_To fill in._

### Any Other Things.

**Questions for reviewers**

1. **Where the fields live.** Neither is a sampling parameter. Should they go in `SamplingParams` (as in #75697), or in a separate per-request cache hint that the KV cache manager reads?
2. **Field shape.** `prior_reasoning` states a fact about the conversation, not a cache instruction, so clients can set it without knowing cache internals, and the engine can change its policy per model and mode. Is that the right level, or should clients state where the next request will resume?
3. **Server-side default by probing.** Rendering a probe conversation is cheap and cached but heuristic. Alternatives: a per-model declaration (for example in the reasoning parser), or no server-side default at all (client-set only). A wrong `dropped_at_user` label on traffic that does repeat outputs cost up to 8% more recompute than main in simulation; a wrong `kept` costs nothing, because `kept` is a no-op.
4. **Learning instead of declaring.** Should the server also infer the label from observed hits when neither the client nor the template check provides one?
5. **Rust frontend.** `vllm serve` now uses the Rust frontend by default, which forwards neither field. It needs a pass-through first, so client-set values are not silently dropped, and then the template check through its chat renderer. Who should own that?
6. **Snapshot mode first?** With #74749 proposed as the default on supported layouts, should the rule land in its `SnapshotIndex` first, with the block-based version following, or in parallel?
7. **Dense models with the block-based lookup.** Part (a) would mean deprioritizing an unreachable output's KV blocks at finish, which only needs the tool loop's start position. Is that worth doing there, or should dense models get it only through snapshot mode?

**Alternatives considered**

- **Skip caching unreachable output** instead of deprioritizing it. Rejected: deprioritizing never loses a hit and still serves retries.
- **Refresh the tool loop's first prompt state without the label.** In snapshot mode it reduced computed prompt tokens by 17% when reasoning was dropped at user messages, but increased them by 11% when it was kept, where nothing resumes from that state.
- **Cost guards** on keeping the tool loop's first prompt state (keep it only if the next-older cached state is far enough back): no gain in simulation, so dropped.
- **Related work, different mechanism:** #66881, #67562, #68966, #72435, #72485 and #70939 change which Mamba states are kept or how they are ordered, but none uses how the next prompt will render the output.

**Not covered yet**

- Dense models: no implementation and no measurements.
- Unreachable output attention KV on hybrid models: not handled with the block-based lookup.
- Preempting workloads: none of the runs preempted, so the rule for preempted requests is untested.
- Tool calls that the template re-renders differently from the generated tokens: the follow-up then diverges inside the output and reuses less. The probe compares reasoning and answer text only.
- Real traces through the chat endpoint: the trace replays above model the template on the client.

**Proposed PR sequence**

Each PR is a no-op unless the field is set, and each adds a field together with its first consumer.

1. **`prior_reasoning` and `always_dropped`.** The field, client-set only, on both endpoints. In `MambaManager`: refresh the prompt state and deprioritize the output state at finish. Evidence: AgentX with the client setting `always_dropped` (+15.7% throughput vs main) and trace replay with recorded responses (−28% computed prompt tokens). It settles the field's name and values on the smallest change.
2. **`dropped_at_user`.** `tool_call_end_token_ids`, tool-loop tracking in the superseded-state table, and keeping the loop's first prompt state. Evidence: trace replay with the client setting the field (−20% computed prompt tokens).
3. **Python frontend default.** The probe check and `Parser.tool_call_end_token`. Turns 1–2 on for clients that set nothing. Evidence: the Q&A tool loop (−33%).
4. **Rust frontend.** Forward the fields (after 1), then the template default (after 3).
5. **Snapshot mode** (after #74749): parts (a) and (b) in `SnapshotIndex`, for hybrid and dense models.
6. **Unknown label** ([#73684](https://github.com/vllm-project/vllm/pull/73684)): refresh the prompt state at finish when no label is set. Independent of 1–5; it is the only piece that helps deployments that set no label, including all Rust-frontend ones until 4 lands.
