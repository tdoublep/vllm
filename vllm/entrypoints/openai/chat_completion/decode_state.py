# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decide per chat request whether the engine should cache the Mamba state at
the end of the output, from how the chat template renders earlier reasoning.

A follow-up prompt can reuse that state only if it repeats the output
verbatim. Templates that drop earlier reasoning at a new user message make the
state of a final answer unreusable; during a tool loop they keep it.
"""

import asyncio
import enum
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.renderers.params import ChatParams
from vllm.sampling_params import SamplingParams

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.parser.abstract_parser import Parser
    from vllm.renderers.base import BaseRenderer

logger = init_logger(__name__)


class TemplateBehaviour(enum.Enum):
    KEEPS_REASONING = "keeps_reasoning"
    STRIPS_AT_USER = "strips_at_user"
    ALWAYS_STRIPS = "always_strips"
    UNKNOWN = "unknown"


_REASONING = "dsprobe reasoning text"
_ANSWER = "dsprobe answer text"
_RESULT = "dsprobe tool result"
_QUESTION = "dsprobe second question"
PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "dsprobe_lookup",
        "description": "Look up a term.",
        "parameters": {
            "type": "object",
            "properties": {"term": {"type": "string"}},
            "required": ["term"],
        },
    },
}
_CALL = {
    "id": "call_dsprobe",
    "type": "function",
    "function": {"name": "dsprobe_lookup", "arguments": '{"term": "x"}'},
}

Rendered = str | Sequence[int]


def _remainder(
    prompt: Rendered, followup: Rendered, decode: Callable[[Sequence[int]], str]
) -> str | None:
    """The follow-up's text after the prompt, or `None` if the prompt is not
    a prefix of it."""
    if isinstance(prompt, str) and isinstance(followup, str):
        return followup[len(prompt) :] if followup.startswith(prompt) else None
    prompt, followup = list(prompt), list(followup)
    if followup[: len(prompt)] != prompt:
        return None
    return decode(followup[len(prompt) :])


def _in_order(text: str, parts: Sequence[str]) -> bool:
    pos = 0
    for part in parts:
        pos = text.find(part, pos)
        if pos < 0:
            return False
        pos += len(part)
    return True


def _output_fields(
    prompt_text: str, markers: tuple[str, str], parses_reasoning: bool
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The assistant message a client sends back for the output, as the server
    returned it, and the parts a follow-up must repeat."""
    start, end = markers
    tail = prompt_text.rstrip()
    if tail.endswith(end):
        return {"content": _ANSWER}, (_ANSWER,)
    if parses_reasoning:
        return {"reasoning": _REASONING, "content": _ANSWER}, (_REASONING, _ANSWER)
    if tail.endswith(start):
        return {"content": f"{start}{_REASONING}{end}{_ANSWER}"}, (_REASONING, _ANSWER)
    return {"content": _ANSWER}, (_ANSWER,)


async def classify_template(
    render: Callable[[list[dict[str, Any]]], Awaitable[Rendered]],
    decode: Callable[[Sequence[int]], str],
    markers: tuple[str, str] = ("<think>", "</think>"),
    parses_reasoning: bool = True,
) -> TemplateBehaviour:
    """Render a short conversation and its follow-ups to find out whether the
    template repeats an assistant output verbatim after a user message, only
    after a tool result, or never."""
    base = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "dsprobe first question"},
    ]
    reusable = {"tool": False, "user": False}
    try:
        prompt = await render(base)
        prompt_text = prompt if isinstance(prompt, str) else decode(prompt[-32:])
        fields, parts = _output_fields(prompt_text, markers, parses_reasoning)
        for nxt, marker in (("tool", _RESULT), ("user", _QUESTION)):
            assistant: dict[str, Any] = {"role": "assistant", **fields}
            if nxt == "tool":
                assistant["tool_calls"] = [_CALL]
                message = {
                    "role": "tool",
                    "tool_call_id": _CALL["id"],
                    "content": marker,
                }
            else:
                message = {"role": "user", "content": marker}
            followup = await render([*base, assistant, message])
            rest = _remainder(prompt, followup, decode)
            reusable[nxt] = rest is not None and _in_order(rest, (*parts, marker))
    except Exception as e:
        logger.debug("Chat template check failed: %s", e)
        return TemplateBehaviour.UNKNOWN
    if reusable["user"]:
        return TemplateBehaviour.KEEPS_REASONING
    if reusable["tool"]:
        return TemplateBehaviour.STRIPS_AT_USER
    return TemplateBehaviour.ALWAYS_STRIPS


def select_rule(
    behaviour: TemplateBehaviour,
    tools: list[Any] | None,
    tool_choice: Any,
    end_token_id: int | None,
) -> str:
    """The `decode_state_caching` value for a request."""
    if behaviour == TemplateBehaviour.ALWAYS_STRIPS:
        return "never"
    if behaviour != TemplateBehaviour.STRIPS_AT_USER:
        return "always"
    if not tools or tool_choice == "none":
        return "never"
    # Forced calls are plain JSON without the end token.
    if tool_choice != "auto" or end_token_id is None:
        return "always"
    return "if_tool_call"


class DecodeStateCaching:
    """Sets `decode_state_caching` on chat requests from a cached check of the
    chat template, unless the client set it."""

    _MAX_TEMPLATES = 32

    def __init__(self, renderer: "BaseRenderer") -> None:
        self._renderer = renderer
        self._behaviours: dict[str, asyncio.Task[TemplateBehaviour]] = {}
        self._end_token_id: int | None = None
        self._end_token_resolved = False

    async def _render(
        self, chat_params: ChatParams, messages: list[dict[str, Any]]
    ) -> Rendered:
        _, prompt = await self._renderer.render_messages_async(
            messages,  # type: ignore[arg-type]
            chat_params,
        )
        return prompt.get("prompt_token_ids") or prompt["prompt"]  # type: ignore[typeddict-item]

    def _decode(self, token_ids: Sequence[int]) -> str:
        return self._renderer.get_tokenizer().decode(list(token_ids))

    def _end_token(self, parser: "Parser | None") -> int | None:
        if not self._end_token_resolved and parser is not None:
            token = parser.tool_call_end_token
            vocab = self._renderer.get_tokenizer().get_vocab()
            self._end_token_id = vocab.get(token) if token else None
            self._end_token_resolved = True
        return self._end_token_id

    def _behaviour(
        self, request: "ChatCompletionRequest", parser: "Parser | None"
    ) -> "asyncio.Task[TemplateBehaviour]":
        # Server defaults are fixed, so the request fields that pick the
        # render identify the check.
        key = json.dumps(
            [
                request.chat_template,
                request.chat_template_kwargs,
                request.reasoning_effort,
            ],
            sort_keys=True,
            default=str,
        )
        if (task := self._behaviours.get(key)) is not None:
            return task
        chat_params = self._renderer.resolve_chat_params(
            request.build_chat_params(), template_kwargs={"tools": [PROBE_TOOL]}
        )
        reasoning_parser = getattr(parser, "reasoning_parser", None)
        source = reasoning_parser or parser
        start = getattr(source, "reasoning_start_str", None)
        end = getattr(source, "reasoning_end_str", None)
        markers = (start, end) if start and end else ("<think>", "</think>")
        if len(self._behaviours) >= self._MAX_TEMPLATES:
            self._behaviours.pop(next(iter(self._behaviours)))
        task = asyncio.ensure_future(
            classify_template(
                lambda messages: self._render(chat_params, messages),
                self._decode,
                markers,
                parses_reasoning=reasoning_parser is not None or bool(start),
            )
        )
        self._behaviours[key] = task
        return task

    async def apply(
        self,
        request: "ChatCompletionRequest",
        sampling_params: SamplingParams,
        parser: "Parser | None",
    ) -> None:
        if (
            request.decode_state_caching is not None
            or not request.add_generation_prompt
            or request.continue_final_message
        ):
            return
        # Shielded: the check is shared, so one cancelled request must not end it.
        behaviour = await asyncio.shield(self._behaviour(request, parser))
        end_token_id = self._end_token(parser)
        rule = select_rule(behaviour, request.tools, request.tool_choice, end_token_id)
        sampling_params.decode_state_caching = rule  # type: ignore[assignment]
        if rule == "if_tool_call":
            sampling_params.decode_state_cache_token_ids = [end_token_id]  # type: ignore[list-item]
