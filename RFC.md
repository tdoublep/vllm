# [RFC]: Reasoning-aware prefix-cache retention

### Motivation.

A follow-up request reuses the prefix cache only as far as its prompt repeats the earlier request token for token. We call that position the **reuse point**. It depends on two facts:

- **What later prompts do with earlier reasoning.** Some chat templates keep it, some always drop it, and many drop it only when a new user message arrives. The chat template decides this when the server renders the conversation. A client that builds or rewrites its own history decides it itself.
- **How the output ended.** This decides what the next prompt adds, and so, for templates that drop reasoning at each new user message, whether the reasoning survives. After a tool call, the next prompt adds a tool result: the **tool loop**, the run of requests that answers one user message, continues, and the reasoning is kept. After a final answer, the next prompt adds a new user message, and the reasoning of the whole tool loop is dropped.

| Chat template (or client) | Output ends in | Reuse point of the next request |
|---|---|---|
| keeps reasoning | anything | end of the output |
| drops reasoning at each new user message | tool call | end of the output |
| drops reasoning at each new user message | final answer | end of the prompt of the tool loop's **first** request |
| always drops reasoning | anything | end of the request's own prompt |

For example, Qwen3, Qwen4 with `preserve_thinking: false` and Nemotron-3 drop reasoning at each new user message. Agent harnesses that strip, compact or replace their history drop it whatever the template does.

The KV cache manager knows neither fact, so eviction ignores the reuse point. Under memory pressure this wastes cache in two ways:

1. **Unreachable output survives (all models).** Cached content past the reuse point can never be hit. It was freed last, so LRU evicts it last, after other sessions' prefixes that would be hit. On a dense model this is all of the output's KV, often thousands of tokens per turn. On a hybrid model (attention + Mamba) it is the output's attention KV and Mamba states.
2. **The resume point is evicted (hybrid models).** A hybrid model can resume only where a Mamba state is cached. With the default `prefix_cache_retention_interval=0`, a request caches at most two per Mamba group: the **prompt state**, at the prompt's last block boundary, and the **output state**, at the output's last block boundary. After a final answer, the next question resumes from the tool loop's first prompt state. That is the loop's oldest state, so LRU evicts it first, and the next question recomputes the whole tool loop. Dense models do not have this problem: every block is a resume point, and every request in the loop refreshes the shared prefix.

Snapshot prefix caching ([#74749](https://github.com/vllm-project/vllm/pull/74749), [RFC #74727](https://github.com/vllm-project/vllm/issues/74727)), which #74749 proposes as the default on supported layouts, also evicts by recency and has both problems.

The client knows what it does with reasoning. The server knows the chat template. The engine sees how the output ended. None of this reaches the KV cache manager today.

### Proposed Change.

Pass the two facts to the engine as request fields. Fill them in from the chat template when the client does not set them. At finish, use them to keep what the next request will reuse and deprioritize the rest.

**1. Request fields.** Added to `SamplingParams` and accepted on `/v1/chat/completions` and `/v1/completions`:

- `prior_reasoning: Literal["kept", "dropped_at_user", "always_dropped"] | None`: whether later prompts repeat this output, reasoning included, verbatim: always (`kept`), only until the next user message (`dropped_at_user`), or never (`always_dropped`). `None` means unknown. We call this value the request's **label**.
- `tool_call_end_token_ids: list[int] | None`: the tokens that close a tool call for this request's tool parser, for example `</tool_call>`. `[]` means the request has no tools, so its output is a final answer. `None` means unknown and is treated as a tool call.

The fields describe the conversation, not the cache, so they apply to every model and both prefix-caching modes. The client is the primary source, and the only one on `/v1/completions`. Unset fields keep today's behaviour.

**2. Template default.** When the client sets neither field and prefix caching is on, the chat frontend fills them in:

- `prior_reasoning`: render a probe conversation and two follow-ups, one after a tool result and one after a new user message, through the model's renderer. Check whether the earlier reasoning and answer reappear verbatim. The result is cached per chat template, `chat_template_kwargs` and `reasoning_effort`. The check uses the renderer, not Jinja, because some models (Qwen4) use a native encoder.
- `tool_call_end_token_ids`: the tool parser's end marker, from a new `Parser.tool_call_end_token`.

**3. Engine rule.** At a normal finish (stopped, length-capped, repetition), the KV cache manager:

- **(a) deprioritizes unreachable output** (all models): everything it cached past the reuse point;
- **(b) refreshes the resume point** (hybrid models): the prompt state the next request resumes from.

*Deprioritize* moves blocks to the evict-first end of the free queue, right after uncached blocks. *Refresh* moves them to the evict-last end, as if just freed.

A tool call is detected as one of `tool_call_end_token_ids` among the last few output tokens, at constant cost. Tool loops are tracked in the existing superseded-state table (#69626): a request continues the previous one if its prompt starts with that request's prompt and output.

Mamba states under block-based lookup:

| Label | Prompt state | Output state | Tool loop's first prompt state |
|---|---|---|---|
| `None`, `kept` | refreshed ([#73684](https://github.com/vllm-project/vllm/pull/73684)) | normal LRU | – |
| `always_dropped` | refreshed | deprioritized | – |
| `dropped_at_user`, tool call | deprioritized once an output state exists | normal LRU | refreshed, never deprioritized |
| `dropped_at_user`, final answer | deprioritized | deprioritized | refreshed, never deprioritized |

- Within a tool loop, the output state supersedes the request's prompt state: the next request resumes from the output state, so the prompt state is deprioritized.
- `kept` is treated as `None`. Clients often edit, truncate or regenerate the last turn, and deprioritizing the superseded prompt state increased recompute in simulation.
- Unreachable output is deprioritized, not skipped, so a retry can still hit it.
- Preempted and aborted requests are unchanged. A preempted request resumes itself verbatim, whatever the template.

**4. Scope.** The fields and the template default are shared. The rule is implemented per prefix-caching mode:

| Mode | Hybrid models | Dense models |
|---|---|---|
| Block-based lookup (main; `--prefix-caching-mode block` after #74749) | (a) the output's Mamba states and free attention KV blocks past the reuse point; (b) the table above | (a) the output's free KV blocks past the reuse point |
| Snapshot mode | (a) the output's snapshots and the attention KV no live prefix shares; (b) the tool loop's first snapshot | (a) as for hybrid models |

Snapshot mode is the more precise of the two, because its tree knows which blocks a live prefix still shares. Under block-based lookup, blocks past the reuse point hold only this conversation's output, so the request's own free blocks suffice. #74749's `auto` mode keeps block-based lookup for models with a single full-attention group, so dense models need both rows.

**5. PR sequence.** Draft [#75697](https://github.com/vllm-project/vllm/pull/75697) implements PRs 1–3 and 7 in one change. For review, it is split as follows.

| PR | Change | After | Applies to |
|---|---|---|---|
| 1 | Add `prior_reasoning`. Act on `always_dropped`. | – | hybrid models, block-based lookup |
| 2 | Add `tool_call_end_token_ids`. Act on `dropped_at_user`. | 1 | hybrid models, block-based lookup |
| 3 | Python frontend: fill in both fields from the chat template. | 2 | all models |
| 4a | Rust frontend: forward both fields. | 1 | all models |
| 4b | Rust frontend: fill in both fields from the chat template. | 3 | all models |
| 5 | Deprioritize unreachable attention KV. | 2 | all models, block-based lookup |
| 6 | Rules (a) and (b) in snapshot mode. | 1, #74749 | all models, snapshot mode |
| 7 | Refresh the prompt state when no label is set ([#73684](https://github.com/vllm-project/vllm/pull/73684)). | – | hybrid models, block-based lookup |

Why this order:

- **The API is settled first.** The fields are public. This RFC fixes their names and values before PR 1 adds them.
- **Each PR is opt-in.** It changes behaviour only for requests with a label, and can be benchmarked with a client that sets the fields.
- **Each field lands with its first use.** PR 1 adds `prior_reasoning`; PR 2 adds `tool_call_end_token_ids`.
- **The smallest engine change comes first.** `always_dropped` needs only a refresh and a deprioritize at finish. `dropped_at_user` also needs tool-loop tracking.
- **The default comes after the rule.** PR 3 turns PRs 1–2 on for every client, so it lands after they are reviewed and measured.
- **The Rust frontend forwards the fields early.** It is the default frontend of `vllm serve`. Without PR 4a, it silently drops client-set fields.
- **Later PRs are engine-only.** PRs 5 and 6 need no API or frontend changes. PR 6 can run in parallel with PRs 2–5; it matters most if #74749 makes snapshot mode the default.
- **PR 7 is independent.** It changes behaviour for all unlabelled traffic, on a heuristic, so it is reviewed on its own.

### Feedback Period.

Two weeks.

### CC List.

_To fill in._

### Any Other Things.

**Questions for reviewers**

1. **Placement.** Neither field is a sampling parameter. Should they live in `SamplingParams` or in a separate per-request cache hint?
2. **Level.** `prior_reasoning` states a fact, and the engine chooses the policy. Should clients state the reuse point directly instead?
3. **Template default.** Probing is cheap and cached, but heuristic. Alternatives: a per-model declaration (for example in the reasoning parser), or client-set fields only. Errors are asymmetric: a wrong `dropped_at_user` costs recompute; a wrong `kept` costs nothing.
4. **Learning.** Should the server infer the label from observed hits when nothing else provides it?
5. **Rust frontend.** Who should own PR 4?
6. **Order of modes.** Snapshot mode first, block-based lookup first, or both in parallel?

**Alternatives considered**

- **Skip caching unreachable output.** Rejected: deprioritizing never loses a hit and still serves retries.
- **Refresh the tool loop's first prompt state without a label.** It helps when reasoning is dropped at user messages. It costs recompute when reasoning is kept, because nothing resumes there.
- **Cost guard:** keep the tool loop's first prompt state only if the next-older cached state is far enough back. No gain in simulation.
- **Related work:** #66881, #67562, #68966, #72435, #72485 and #70939 change which Mamba states are kept or their eviction order. None uses the reuse point.

**Open design points**

- **Preemption priority.** A preempted request's own latest state should outrank the tool loop's first prompt state. Its reuse is near-certain, and preemption happens under memory pressure.
- **Re-rendered tool calls.** If the template renders a parsed tool call differently from the generated tokens, the follow-up diverges inside the output. The template check compares only the reasoning and answer text.
