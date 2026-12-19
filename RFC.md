# [RFC]: Reasoning-aware prefix-cache eviction

**TL;DR:** In multi-turn chat and agent sessions, how much of each prompt the prefix cache can serve depends on the chat template and on tool calls, and the KV cache manager knows neither. This RFC adds a request field that says whether later requests reuse this request's reasoning, fills it in from the chat template by default, and uses it at finish to keep the cache the next request will hit and deprioritize the rest.

### Motivation.

#### Tool loops

A **tool loop** is a run of requests that answers one user message. Each tool call adds a request, and a final answer ends the loop. If the model answers without calling a tool, the loop is a single request. Each request's prompt is the conversation so far:

```
user1   request 1 → tool call    → tool result   ┐
        request 2 → tool call    → tool result   │ tool loop 1
        request 3 → final answer                 ┘
user2   request 4 → final answer                 ─ tool loop 2 (a single request)
```

#### Prefix reuse across requests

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

The diagram below shows the least obvious case as token sequences. `│` marks the end of each prompt; the model's output follows it. `think` is reasoning, `call` a tool call, `result` a tool result.

```
Template drops reasoning at each new user message
(request 2 follows a tool call, request 3 a final answer)

request 1  sys user1 │ think1 call1
request 2  sys user1 think1 call1 result1 │ think2 answer2
           ══════════════════════  common prefix: all of request 1
request 3  sys user1 call1 result1 answer2 user2 │ …
           ═════════  common prefix: request 1's prompt
```

#### Do popular chat templates keep reasoning?

Popular models differ, even within one family:

- **Kept:** Qwen4-35B-A3B, Kimi-K3, GLM-5.3-Flash, MiniMax-M3, Magistral-Small-2509, Seed-OSS-36B-Instruct.
- **Dropped at each new user message:** Qwen3, Qwen3.5, DeepSeek-V3.2 (thinking on), gpt-oss, Kimi-K2.5, GLM-4.7-Flash, MiniMax-M2.5, Nemotron-3-Super, Gemma-4 (thinking on), Step-3.5-Flash.
- **Always dropped:** DeepSeek-R1-0528, Olmo-3-7B-Think.

Template settings flip the default for Qwen4 (`preserve_thinking`), GLM (`clear_thinking`), Nemotron-3 (`truncate_history_thinking`) and DeepSeek-V4.1 (`drop_thinking`). DeepSeek-V4.1 keeps reasoning only when the request has tools. Clients can also override the template: agent harnesses that strip, compact or replace their history drop reasoning whatever the template does.

#### Problems with LRU eviction

The KV cache manager knows neither what later prompts do with earlier reasoning nor how an output ended, so eviction ignores where the common prefix ends. Under memory pressure this wastes cache in two ways:

1. **Unreachable output survives (all models).** When the next prompt drops a finished request's reasoning, everything the request cached past their common prefix can never be hit. On an attention-only model (no Mamba layers), that is typically the output's KV, often thousands of tokens per turn. On a hybrid model (attention + Mamba), it is the output's attention KV and Mamba states. The request frees all its blocks when it finishes, so this unreachable content is the newest in the cache. LRU evicts the oldest content first, so other cached prefixes, which might still be hit, are evicted before it.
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

For attention KV (all models), the engine deprioritizes the request's blocks past the next request's common prefix. With `never`, that is the output. After a `within_tool_loop` final answer, it is everything after the tool loop's first prompt. Otherwise nothing is deprioritized.

For the Mamba states (hybrid models):

| Label | Tool loop's first prompt state | Prompt state | Output state |
|---|---|---|---|
| `None`, `always` | – | refreshed | normal LRU |
| `never` | – | refreshed | deprioritized |
| `within_tool_loop`, tool call | refreshed, never deprioritized | deprioritized once an output state exists | normal LRU |
| `within_tool_loop`, final answer | refreshed, never deprioritized | deprioritized | deprioritized |

- With `within_tool_loop`, the request's own prompt state is deprioritized. After a tool call, the next request resumes from the output state; after a final answer, from the tool loop's first prompt state.
- With `None`, `always` or `never`, the prompt state is refreshed. It is freed when decode moves past it, so by the finish it is already old, yet it is still the resume point for short outputs, which leave no output state, and for retries and edits.
- `always` is treated as `None`. Clients often edit, truncate or regenerate the last turn, and deprioritizing the prompt state under `always` increased recompute in simulation.
- Preempted and aborted requests are unchanged. A preempted request resumes itself verbatim, whatever the template.

**4. Scope.** The fields and the template default are shared. The rule is implemented once per prefix-caching mode. Snapshot mode is the more precise of the two, because its tree knows which blocks a live prefix still shares. Under block-based lookup, blocks past the common prefix hold only this conversation's output, so the request's own free blocks suffice. #74749's `auto` mode keeps block-based lookup for models with a single full-attention group, so attention-only models need the rule in both modes.

**5. Simulated gains.** To illustrate the potential, we drove vLLM's real `KVCacheManager`, with no model, through recorded Claude Code agent traces: 16 sessions and 8,000 requests, with each label's traffic modelled on the trace. The cache holds 1.3×, 1.6× or 2.0× the peak memory of the running requests on main, so cached history competes for the rest. Each cell is the change in recomputed prompt tokens against main, for the draft implementation in #75697 (negative is better).

Outputs repeated verbatim (`always`):

| Model (block size) | 1.3× | 1.6× | 2.0× |
|---|---|---|---|
| Qwen4-35B-A3B (1,088) | −7.5% | −5.5% | −0.2% |
| Nemotron-3-Nano (2,112) | −12.7% | −6.4% | −0.4% |
| Nemotron-3-Super FP8 (8,320) | −9.2% | −6.9% | −1.0% |

Reasoning dropped at each new user message (`within_tool_loop`):

| Model (block size) | 1.3× | 1.6× | 2.0× |
|---|---|---|---|
| Qwen4-35B-A3B (1,088) | −19.3% | −19.4% | −10.2% |
| Nemotron-3-Nano (2,112) | −14.7% | −16.5% | −13.7% |
| Nemotron-3-Super FP8 (8,320) | −5.9% | −3.9% | −5.3% |

Recorded responses, outputs never reused (`never`):

| Model (block size) | 1.3× | 1.6× | 2.0× |
|---|---|---|---|
| Qwen4-35B-A3B (1,088) | −34.7% | −11.8% | −3.3% |
| Nemotron-3-Nano (2,112) | −34.9% | −16.7% | −4.9% |
| Nemotron-3-Super FP8 (8,320) | −21.0% | −15.4% | −4.3% |

A second seed at 1.6× gives the same sign in every cell but one: Nemotron-3-Super with `within_tool_loop`, +0.7%. Large blocks leave little to gain there, because most tool loops fit inside one block. GPU measurements are in #75697.

**6. PR sequence.** Draft [#75697](https://github.com/vllm-project/vllm/pull/75697) implements PRs 1–3 in one change. It names the field `prior_reasoning`, with values `kept`, `dropped_at_user` and `always_dropped`. For review, it is split as follows.

| PR | Change | After | Applies to |
|---|---|---|---|
| 1 | Add `reasoning_reuse`, set by the client. At finish, refresh every request's prompt state; for `never`, also deprioritize the output state. | – | hybrid models, block-based lookup |
| 2 | Add `tool_call_end_token_ids` and track tool loops. For `within_tool_loop`, keep the loop's first prompt state, and deprioritize the loop's other states after a final answer. | 1 | hybrid models, block-based lookup |
| 3 | Python frontend: fill in both fields from the chat template when the client does not set them. | 2 | all models |
| 4a | Rust frontend: forward both fields to the engine; today it drops them. | 1 | all models |
| 4b | Rust frontend: fill in both fields from the chat template, as PR 3 does. | 3 | all models |
| 5 | At finish, deprioritize attention KV blocks past the next request's common prefix. | 2 | all models, block-based lookup |
| 6 | Apply the same engine rule in snapshot mode (`SnapshotIndex`). | 1, #74749 | all models, snapshot mode |


### Feedback Period.

Two weeks.

### CC List.

@NickLucche @ZJY0516 @njhill @WoosukKwon @benchislett @ivanium 

### Any Other Things.

**Questions for reviewers**

1. **Placement.** Neither field affects sampling, but `SamplingParams` already carries a prefix-cache field, `skip_reading_prefix_cache`. Is `SamplingParams` the right home?
2. **Template default.** Probing is cheap and cached, but heuristic. On the models above, the probe in #75697 is wrong or fails in 5 of 42 settings, each for a fixable reason. Alternatives: a per-model declaration (for example in the reasoning parser), or client-set fields only. Errors are asymmetric: a wrong `within_tool_loop` costs recompute; a wrong `always` costs no more than no label, because the two behave the same.
3. **Order of modes.** Snapshot mode first, block-based lookup first, or both in parallel?

**Alternatives considered**

- **Skip caching unreachable output.** Rejected: deprioritizing never loses a hit and still serves retries.
- **Refresh the tool loop's first prompt state without a label.** It helps when reasoning is dropped at user messages. It costs recompute when reasoning is kept, because nothing resumes there.
- **Related work:** #66881, #67562, #68966, #72435, #72485 and #70939 change which Mamba states are kept or their eviction order. None uses where the next request's common prefix ends.

---

🤖 Written together with [Claude Code](https://claude.com/claude-code)
