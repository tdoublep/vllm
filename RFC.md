# [RFC]: Reasoning-aware prefix-cache eviction

### Motivation.

#### Tool loops

A **tool loop** is the run of requests that answers one user message. Each tool call adds a request, and a final answer ends the loop. If the model answers without calling a tool, the loop is a single request. Each request's prompt is the conversation so far:

```
user1   request 1 → tool call    → tool result   ┐
        request 2 → tool call    → tool result   │ tool loop 1
        request 3 → final answer                 ┘
user2   request 4 → final answer                 ─ tool loop 2 (a single request)
```

#### Where the common prefix ends

A follow-up request can hit the prefix cache only within its **longest common prefix** with the earlier request: the tokens its prompt repeats verbatim. Where that prefix ends depends on two facts:

- **What later prompts do with earlier reasoning.** Chat templates differ. Some keep the reasoning of earlier outputs in later prompts. Some drop it once a new user message follows. Some always drop it. A client that builds or rewrites its own history decides this itself.
- **How the output ended.** A tool call is followed by a tool result. A final answer is followed by a new user message. For templates that drop reasoning at each new user message, this decides whether the reasoning survives.

Together, the two facts give four cases. The table shows where the common prefix with the next request ends in each:

| Chat template (or client) | Output ends in | Common prefix with the next request ends at |
|---|---|---|
| keeps reasoning | anything | end of the output |
| drops reasoning at each new user message | tool call | end of the output |
| drops reasoning at each new user message | final answer | end of the prompt of the tool loop's **first** request |
| always drops reasoning | anything | end of the request's own prompt |

The diagrams below show the same cases as token sequences of consecutive requests. `│` marks the end of each prompt; the model's output follows it. `think` is reasoning, `call` a tool call, `result` a tool result.

```
Template keeps reasoning

request 1  sys user1 │ think1 answer1
request 2  sys user1 think1 answer1 user2 │ …
           ════════════════════════  common prefix: all of request 1
```

```
Template drops reasoning at each new user message
(request 2 follows a tool call, request 3 a final answer)

request 1  sys user1 │ think1 call1
request 2  sys user1 think1 call1 result1 │ think2 answer2
           ══════════════════════  common prefix: all of request 1
request 3  sys user1 call1 result1 answer2 user2 │ …
           ═════════  common prefix: request 1's prompt
```

```
Template always drops reasoning

request 1  sys user1 │ think1 answer1
request 2  sys user1 answer1 user2 │ …
           ═════════  common prefix: request 1's prompt
```

#### How popular models treat earlier reasoning

Popular models differ, even within one family:

| Model | Earlier reasoning, by default | Changed by |
|---|---|---|
| Qwen3-8B, Qwen3-30B-A3B-Thinking-2507, Qwen3.5-9B | dropped at each new user message | – |
| Qwen4-35B-A3B | kept | `preserve_thinking: false`: dropped at each new user message |
| DeepSeek-R1-0528 | always dropped | – |
| DeepSeek-V3.2, `thinking: true` | dropped at each new user message | – |
| DeepSeek-V4.1-Flash | kept if the request has tools; otherwise dropped at each new user message | `drop_thinking: false`: kept |
| gpt-oss-120b | dropped at each new user message | – |
| Kimi-K2.5 | dropped at each new user message | – |
| Kimi-K3 | kept | – |
| GLM-4.7-Flash | dropped at each new user message | `clear_thinking: false`: kept |
| GLM-5.3-Flash | kept | `clear_thinking: true`: dropped at each new user message |
| MiniMax-M2.5 | dropped at each new user message | – |
| MiniMax-M3 | kept | – |
| Nemotron-3-Super-120B-A12B | dropped at each new user message | `truncate_history_thinking: false`: kept |
| Gemma-4-31B-it, `enable_thinking: true` | dropped at each new user message | – |
| Magistral-Small-2509 | kept | – |
| Seed-OSS-36B-Instruct | kept | – |
| Olmo-3-7B-Think | always dropped | – |
| Step-3.5-Flash | dropped at each new user message | – |

Found by rendering a conversation with reasoning, a tool call, a tool result and a new user message through each model's vLLM renderer and reading the result.

Clients can override the template: agent harnesses that strip, compact or replace their history drop reasoning whatever the template does.

#### What LRU eviction gets wrong

The KV cache manager knows neither what later prompts do with earlier reasoning nor how an output ended, so eviction ignores where the common prefix ends. Under memory pressure this wastes cache in two ways:

1. **Unreachable output survives (all models).** Cached content past the common prefix can never be hit. Yet it is the most recently used content in the cache: the request's blocks are all freed when it finishes. LRU evicts the oldest content first, so it evicts older cached prefixes, which might still be hit, before this output, which cannot be. On an attention-only model (no Mamba layers) this is all of the output's KV, often thousands of tokens per turn. On a hybrid model (attention + Mamba) it is the output's attention KV and Mamba states.
2. **The resume point is evicted (hybrid models).** A hybrid model can resume only where a Mamba state is cached. With the default `prefix_cache_retention_interval=0`, a request caches at most two per Mamba group: the **prompt state**, at the prompt's last block boundary, and the **output state**, at the output's last block boundary. After a final answer, the next question resumes from the tool loop's first prompt state. That is the loop's oldest state, so LRU evicts it first, and the next question recomputes the whole tool loop. Attention-only models do not have this problem. There the next question needs only the KV blocks of the tool loop's first prompt. Every later request in the loop starts with those blocks, hits them, and so keeps them recently used. On a hybrid model, those requests resume from a later Mamba state and never touch the first prompt state.

   For example, a tool loop of three requests caches these Mamba states, from first to last:

   ```
   tool loop:      request 1 ──── request 2 ──── request 3 (final answer)
   Mamba states:   P1  O1         P2  O2         P3  O3
                   ▲
                   the next question resumes here; it is the oldest, so LRU evicts it first
   ```
   `P` is a request's prompt state, `O` its output state.

Snapshot prefix caching ([#74749](https://github.com/vllm-project/vllm/pull/74749), [RFC #74727](https://github.com/vllm-project/vllm/issues/74727)), which #74749 proposes as the default on supported layouts, also evicts by recency and has both problems.

The client knows what it does with reasoning. The server knows the chat template. The engine sees how the output ended. None of this reaches the KV cache manager today.

### Proposed Change.

Add two request fields: whether later prompts will repeat this request's reasoning, and which tokens end a tool call, so the engine can tell how the output ended. Fill them in from the chat template when the client does not set them. At finish, use them to keep what the next request will reuse and deprioritize the rest.

**1. Request fields.** Added to `SamplingParams` and accepted on `/v1/chat/completions` and `/v1/completions`:

- `reasoning_reuse: Literal["always", "within_tool_loop", "never"] | None`: whether later requests reuse this request's output, reasoning included, verbatim: `always`; `within_tool_loop`, until a new user message ends the tool loop; or `never`. `None` means unknown. We call this value the request's **label**.
- `tool_call_end_token_ids: list[int] | None`: the tokens that close a tool call for this request's tool parser, for example `</tool_call>`. `[]` means the request has no tools, so its output is a final answer. `None` means unknown and is treated as a tool call.

The fields describe the conversation, not the cache, so they apply to every model and both prefix-caching modes. The client is the primary source, and the only one on `/v1/completions`. An unset label is treated like `always`.

**2. Template default.** When the client sets neither field and prefix caching is on, the chat frontend fills them in:

- `reasoning_reuse`: render a probe conversation and two follow-ups, one after a tool result and one after a new user message, through the model's renderer. Check whether the earlier reasoning and answer reappear verbatim. The result is cached per chat template, `chat_template_kwargs`, `reasoning_effort` and whether the request has tools. The check uses the renderer, not Jinja, because some models (Qwen4) use a native encoder.
- `tool_call_end_token_ids`: the tool parser's end marker, from a new `Parser.tool_call_end_token`.

**3. Engine rule.** At a normal finish (stopped, length-capped, repetition), the KV cache manager:

- **deprioritizes unreachable output** (all models): everything it cached past the next request's common prefix;
- **refreshes the prompt state the next request may resume from** (hybrid models): the tool loop's first prompt state after a `within_tool_loop` final answer, otherwise the request's own.

*Deprioritize* moves blocks to the evict-first end of the free queue, right after uncached blocks. *Refresh* moves them to the evict-last end, as if just freed.

A tool call is detected as one of `tool_call_end_token_ids` among the last few output tokens, at constant cost. Tool loops are tracked in the existing superseded-state table (#69626): a request continues the previous one if its prompt starts with that request's prompt and output.

For the attention KV blocks the request holds (all models):

| Label | Up to the end of the tool loop's first prompt | Rest of the prompt | Output |
|---|---|---|---|
| `None`, `always` | normal LRU | normal LRU | normal LRU |
| `never` | normal LRU | normal LRU | deprioritized |
| `within_tool_loop`, tool call | normal LRU | normal LRU | normal LRU |
| `within_tool_loop`, final answer | normal LRU | deprioritized | deprioritized |

For a request that is not part of a longer tool loop, the tool loop's first prompt is its own prompt, so the rest of the prompt is empty.

For the Mamba states (hybrid models):

| Label | Prompt state | Output state | Tool loop's first prompt state |
|---|---|---|---|
| `None`, `always` | refreshed | normal LRU | – |
| `never` | refreshed | deprioritized | – |
| `within_tool_loop`, tool call | deprioritized once an output state exists | normal LRU | refreshed, never deprioritized |
| `within_tool_loop`, final answer | deprioritized | deprioritized | refreshed, never deprioritized |

- Within a tool loop, the output state supersedes the request's prompt state: the next request resumes from the output state, so the prompt state is deprioritized.
- The prompt state is freed once decode moves past it, so at finish it has aged by the whole decode. Refreshing it matters because it is the resume point when the output crosses no block boundary, and for retries and edits.
- `always` is treated as `None`. Clients often edit, truncate or regenerate the last turn, and deprioritizing the prompt state under `always` increased recompute in simulation.
- Unreachable output is deprioritized, not skipped, so a retry can still hit it.
- Preempted and aborted requests are unchanged. A preempted request resumes itself verbatim, whatever the template.

**4. Scope.** The fields and the template default are shared. The rule is implemented per prefix-caching mode:

| Mode | Hybrid models | Attention-only models |
|---|---|---|
| Block-based lookup (main; `--prefix-caching-mode block` after #74749) | Deprioritize the request's free Mamba states and attention KV blocks past the common prefix. Refresh prompt states as in the Mamba table above. | Deprioritize the request's free KV blocks past the common prefix. |
| Snapshot mode | Demote the request's snapshots past the common prefix, and free or demote the attention KV that no live prefix shares. Refresh the snapshot at the end of the tool loop's first prompt. | Demote the request's snapshots past the common prefix, and free or demote the attention KV that no live prefix shares. |

Snapshot mode is the more precise of the two, because its tree knows which blocks a live prefix still shares. Under block-based lookup, blocks past the common prefix hold only this conversation's output, so the request's own free blocks suffice. #74749's `auto` mode keeps block-based lookup for models with a single full-attention group, so attention-only models need both rows.

**5. PR sequence.** Draft [#75697](https://github.com/vllm-project/vllm/pull/75697) implements PRs 1–3 in one change. It names the field `prior_reasoning`, with values `kept`, `dropped_at_user` and `always_dropped`. For review, it is split as follows.

| PR | Change | After | Applies to |
|---|---|---|---|
| 1 | Add `reasoning_reuse`. Refresh the prompt state at finish. Act on `never`. | – | hybrid models, block-based lookup |
| 2 | Add `tool_call_end_token_ids`. Act on `within_tool_loop`. | 1 | hybrid models, block-based lookup |
| 3 | Python frontend: fill in both fields from the chat template. | 2 | all models |
| 4a | Rust frontend: forward both fields. | 1 | all models |
| 4b | Rust frontend: fill in both fields from the chat template. | 3 | all models |
| 5 | Deprioritize unreachable attention KV. | 2 | all models, block-based lookup |
| 6 | The engine rule in snapshot mode. | 1, #74749 | all models, snapshot mode |

In detail, the PRs change the following.

**PR 1: the `reasoning_reuse` field, and outputs that are never reused**
- Changes:
  - Adds `reasoning_reuse` to `SamplingParams`, `/v1/chat/completions` and `/v1/completions`. Clients can set it; nothing fills it in yet.
  - Adds `BlockPool.refresh_blocks`, which moves free blocks to the evict-last end of the free queue.
  - In `MambaManager.cache_blocks_on_free`, at a normal finish, refreshes the request's prompt state. With `never`, it also deprioritizes the output state.
  - `within_tool_loop` behaves like `always` until PR 2.
- Helps: hybrid models. Every request gets the prompt-state refresh. Clients that resend recorded responses, such as agent harnesses and trace replays, set `never`.
- Validated by: unit tests of the free-queue order; trace replay with recorded responses, and AgentX, with the client setting `never`.

**PR 2: tool loops**
- Changes:
  - Adds `tool_call_end_token_ids` to the same places.
  - Tracks tool loops in the existing superseded-state table. A request continues the previous one if its prompt starts with that request's prompt and output; each entry records the loop's first prompt state.
  - At finish, for `within_tool_loop`, tells a tool call from a final answer by the last few output tokens, and applies those rows of the Mamba table.
- Helps: agentic traffic on hybrid models whose templates drop reasoning at each new user message, when the client sets both fields.
- Validated by: unit tests of tool-loop tracking; trace replay with reasoning dropped at user turns, with the client setting both fields.

**PR 3: fill in the fields from the chat template (Python frontend)**
- Changes:
  - Adds the template check: renders a probe conversation and two follow-ups through the model's renderer, and caches the result.
  - Adds `Parser.tool_call_end_token` to the tool parsers.
  - Sets both fields on chat requests that do not set them, when prefix caching is on and the engine uses them for this model.
- Helps: unmodified clients on the Python frontend.
- Validated by: classification tests over the templates in the model table, the check's cost, and a Q&A tool loop with an unmodified client.

**PR 4a: forward the fields (Rust frontend)**
- Changes: adds both fields to the Rust request types and to the engine client's `SamplingParams`, with a forwarding test.
- Helps: clients that set the fields on `vllm serve`'s default frontend, which today drops them silently.

**PR 4b: fill in the fields from the chat template (Rust frontend)**
- Changes: runs the template check of PR 3 through the Rust chat renderer.
- Helps: unmodified clients on the Rust frontend.

**PR 5: unreachable attention KV (block-based lookup)**
- Changes: at finish, deprioritizes the request's free attention KV blocks past the next request's common prefix, as in the attention table. Uses the tool-loop start that PR 2 tracks.
- Helps: attention-only models, and the attention layers of hybrid models.
- Validated by: an attention-only model on agentic traffic.

**PR 6: snapshot mode**
- Changes: applies the same rule in `SnapshotIndex`. Demotes the request's snapshots past the common prefix, frees or demotes the attention KV that no live prefix shares, and refreshes the snapshot at the end of the tool loop's first prompt.
- Helps: all models under snapshot mode, which #74749 proposes as the default on supported layouts.
- Validated by: the workloads of PRs 1, 2 and 5, run in snapshot mode.

Why this order:

- **The API is settled first.** The fields are public. This RFC fixes their names and values before PR 1 adds them.
- **Unlabelled requests change once.** PR 1 refreshes their prompt state at finish. Every other change applies only to requests with a label, and can be benchmarked with a client that sets the fields.
- **Each field lands with its first use.** PR 1 adds `reasoning_reuse`; PR 2 adds `tool_call_end_token_ids`.
- **The smallest engine change comes first.** For `never`, the engine needs only a refresh and a deprioritize at finish. For `within_tool_loop`, it also needs tool-loop tracking.
- **The default comes after the rule.** PR 3 turns PRs 1–2 on for every client, so it lands after they are reviewed and measured.
- **The Rust frontend forwards the fields early.** It is the default frontend of `vllm serve`. Without PR 4a, it silently drops client-set fields.
- **Later PRs are engine-only.** PRs 5 and 6 need no API or frontend changes. PR 6 can run in parallel with PRs 2–5; it matters most if #74749 makes snapshot mode the default.

### Feedback Period.

Two weeks.

### CC List.

_To fill in._

### Any Other Things.

**Questions for reviewers**

1. **Placement.** Neither field is a sampling parameter. Should they live in `SamplingParams` or in a separate per-request cache hint?
2. **Level.** `reasoning_reuse` states a fact, and the engine chooses the policy. Should clients state the expected cache hit length directly instead?
3. **Template default.** Probing is cheap and cached, but heuristic. On the models above, the probe in #75697 is wrong or fails in 5 of 42 settings, each for a fixable reason (a cache key that ignores tools, a non-standard end-of-reasoning marker, a template that reorders tool-call content, the gpt-oss Harmony renderer, a template that crashes on tool-call history). Alternatives: a per-model declaration (for example in the reasoning parser), or client-set fields only. Errors are asymmetric: a wrong `within_tool_loop` costs recompute; a wrong `always` costs no more than no label, because the two behave the same.
4. **Learning.** Should the server infer the label from observed hits when nothing else provides it?
5. **Rust frontend.** Who should own PR 4?
6. **Order of modes.** Snapshot mode first, block-based lookup first, or both in parallel?

**Alternatives considered**

- **Skip caching unreachable output.** Rejected: deprioritizing never loses a hit and still serves retries.
- **Refresh the tool loop's first prompt state without a label.** It helps when reasoning is dropped at user messages. It costs recompute when reasoning is kept, because nothing resumes there.
- **Cost guard:** keep the tool loop's first prompt state only if the next-older cached state is far enough back. No gain in simulation.
- **Related work:** #66881, #67562, #68966, #72435, #72485 and #70939 change which Mamba states are kept or their eviction order. None uses where the next request's common prefix ends.

**Open design points**

- **Preemption priority.** A preempted request's own latest state should outrank the tool loop's first prompt state. Its reuse is near-certain, and preemption happens under memory pressure.
- **Re-rendered tool calls.** If the template renders a parsed tool call differently from the generated tokens, the follow-up diverges inside the output. The template check compares only the reasoning and answer text.
