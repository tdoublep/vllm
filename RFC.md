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

- `kept` behaves like `None`. Deprioritizing a superseded prompt state under `kept` increased recompute in simulation, because clients often edit, truncate or regenerate the last turn.
- Content is deprioritized, not skipped: a retry or regenerate can still hit it, and it is evicted right after uncached blocks.
- Preempted and aborted requests are unchanged. A preempted request resumes itself verbatim whatever the template, so its own latest state is the most certain reuse in the cache.

**4. Where each part applies.** The fields and the frontend check are shared by all models and modes. The rule is implemented once per prefix-caching mode:

| Mode | Hybrid models | Dense models |
|---|---|---|
| Block-based lookup (main today; `--prefix-caching-mode block` after #74749) | (a) deprioritize the output's Mamba states and its free attention KV blocks past the predicted reuse point; (b) the Mamba state table above | (a) deprioritize the output's free KV blocks past the predicted reuse point |
| Snapshot mode | (a) demote the output's snapshots and free or demote the attention KV no live prefix shares; (b) refresh the tool loop's first snapshot | (a) as for hybrid models |

Snapshot mode does (a) most precisely: its tree knows which attention blocks a live prefix still shares. The block-based lookup knows only which of the request's blocks are free, which is enough because blocks past the reuse point hold this conversation's unreachable output. In #74749's default (`auto`) mode, a model with a single full-attention group keeps the block-based path, so both rows matter for dense models.

**5. PR sequence.** Draft [#75697](https://github.com/vllm-project/vllm/pull/75697) implements the block-based part for hybrid models in one change and carries the measurements. For review it is split along the following lines.

Principles:

- **The API is decided first.** The field names and values are the only part that is hard to change later: they are on public endpoints, and clients will start setting them. This RFC settles them before any PR adds them.
- **Every PR is opt-in.** Behaviour changes only for requests that carry a label. Each PR can be reviewed and benchmarked on its own with a client that sets the label, and nothing changes for existing deployments until the frontend default lands.
- **A field lands with its first consumer.** `prior_reasoning` comes with `always_dropped`, and `tool_call_end_token_ids` with `dropped_at_user`, so no PR adds API that does nothing.
- **The engine rule lands before the default that switches it on.** The frontend default turns the rule on for every client that sends nothing, so it comes after the behaviour it enables has been reviewed and measured with client-set labels.
- **Smallest engine change first.** `always_dropped` needs only a refresh and a deprioritize at finish. `dropped_at_user` adds tool-loop tracking, the largest piece of engine code, and gets its own review.
- **One signal, several consumers.** The fields and the frontend default are shared, so each later consumer (attention KV, snapshot mode) is engine-only.

The PRs:

1. **`prior_reasoning` with `always_dropped`** (block-based lookup, hybrid models). Adds the field to `SamplingParams` and both endpoints, `BlockPool.refresh_blocks`, and in `MambaManager` the `always_dropped` row of the table above: refresh the prompt state and deprioritize the output state at finish. It is the smallest change that gives the field a consumer, and it serves clients that need no server-side detection at all: trace replays and harnesses that resend recorded responses. Validated with such clients setting the label.
2. **`dropped_at_user`** (block-based lookup, hybrid models; after 1). Adds `tool_call_end_token_ids`, tool-loop tracking in the existing superseded-state table, and the `dropped_at_user` rows: keep the tool loop's first prompt state fresh, and deprioritize the loop's other states after a final answer. Validated with a client that sets the label on agentic traffic whose reasoning is dropped at user turns.
3. **Python frontend default** (after 2). The probe check, cached per template, `chat_template_kwargs` and `reasoning_effort`; `Parser.tool_call_end_token`; a client-set value always wins. Runs only when prefix caching is on and the model has a consumer for the label. This turns 1–2 on for unmodified clients. Validated by classification tests over the templates of popular models, the probe's cost, and an unmodified chat client.
4. **Rust frontend.** (a) Forward both fields, right after 1: small, and without it client-set labels are silently dropped on `vllm serve`'s default frontend. (b) The template default through the Rust chat renderer, after 3; needs the Rust frontend owners.
5. **Unreachable output KV, block-based lookup** (after 2, which provides the tool loop's start). Part (a) for attention KV: at finish, deprioritize the request's free KV blocks past the predicted reuse point. This is the first consumer for dense models, and it also covers the attention layers of hybrid models. Validated on a dense model with agentic traffic.
6. **Snapshot mode** (after 1 and #74749, in coordination with its author). Parts (a) and (b) in `SnapshotIndex`, for hybrid and dense models, with no new API. Because #74749 proposes snapshot mode as the default on supported layouts, this is the version most users would run, so it can proceed in parallel with 2–5.
7. **Unknown label** ([#73684](https://github.com/vllm-project/vllm/pull/73684), independent). Refresh the prompt state at finish when no label is set. It is the only piece that changes behaviour for unlabelled traffic, on a heuristic rather than on the signal, so it is reviewed on its own merits. Until 3 and 4(b) land, it is the only part that helps deployments whose clients send no label.

Dependencies: 1 → 2 → 3 → 4(b); 1 → 4(a); 2 → 5; 1 and #74749 → 6; 7 independent.

### Feedback Period.

Two weeks.

### CC List.

_To fill in._

### Any Other Things.

**Questions for reviewers**

1. **Where the fields live.** Neither is a sampling parameter. Should they go in `SamplingParams` (as in #75697), or in a separate per-request cache hint that the KV cache manager reads?
2. **Field shape.** `prior_reasoning` states a fact about the conversation, not a cache instruction, so clients can set it without knowing cache internals, and the engine can change its policy per model and mode. Is that the right level, or should clients state where the next request will resume?
3. **Server-side default by probing.** Rendering a probe conversation is cheap and cached but heuristic. Alternatives: a per-model declaration (for example in the reasoning parser), or no server-side default at all (client-set only). A wrong `dropped_at_user` label on traffic that does repeat outputs costs some recompute; a wrong `kept` costs nothing, because `kept` is a no-op.
4. **Learning instead of declaring.** Should the server also infer the label from observed hits when neither the client nor the template check provides one?
5. **Rust frontend.** `vllm serve` now uses the Rust frontend by default, which forwards neither field. It needs a pass-through first, so client-set values are not silently dropped, and then the template check through its chat renderer. Who should own that?
6. **Snapshot mode first?** With #74749 proposed as the default on supported layouts, should the rule land in its `SnapshotIndex` first, with the block-based version following, or in parallel?
**Alternatives considered**

- **Skip caching unreachable output** instead of deprioritizing it. Rejected: deprioritizing never loses a hit and still serves retries.
- **Refresh the tool loop's first prompt state without the label.** It helps when reasoning is dropped at user messages but costs recompute when it is kept, where nothing resumes from that state.
- **Cost guards** on keeping the tool loop's first prompt state (keep it only if the next-older cached state is far enough back): no gain in simulation, so dropped.
- **Related work, different mechanism:** #66881, #67562, #68966, #72435, #72485 and #70939 change which Mamba states are kept or how they are ordered, but none uses how the next prompt will render the output.

**Open design points**

- **Preemption priority.** A preempted request's own latest state should outrank the protected tool-loop state, since its reuse is near-certain and preemption happens under memory pressure.
- **Re-rendered tool calls.** If the template renders a parsed tool call differently from the generated tokens, the follow-up diverges inside the output and reuses less than predicted. The probe compares reasoning and answer text only.
