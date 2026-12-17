# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Template check and caching rule for `decode_state_caching`: a wrong answer
only costs performance, so each case pins the answer that saves the most."""

import asyncio

import jinja2
import pytest

from vllm.entrypoints.openai.chat_completion.decode_state import (
    DecodeStateCaching,
    TemplateBehaviour,
    classify_template,
    select_rule,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.renderers.hf import HfRenderer
from vllm.tokenizers import cached_tokenizer_from_config

from .test_serving_chat import MockModelConfig, MockParallelConfig, MockVllmConfig

_MESSAGES = """
{%- set ns = namespace(last_user=-1) %}
{%- for m in messages %}{% if m.role == 'user' %}{% set ns.last_user = loop.index0 %}
{%- endif %}{% endfor %}
{%- for m in messages %}<|{{ m.role }}|>
{%- if m.role != 'assistant' %}{{ m.content }}
{%- elif KEEP %}{% if m.reasoning %}<think>{{ m.reasoning }}</think>
{%- endif %}{{ m.content }}
{%- else %}PAST{{ m.content.split('</think>')[-1] }}{% endif %}
{%- for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}</tool_call>
{%- endfor %}<|end|>{% endfor %}
{%- if add_generation_prompt %}<|assistant|>GEN{% endif %}"""


def _template(keep: str, gen: str = "<think>", past: str = "") -> str:
    return _MESSAGES.replace("KEEP", keep).replace("GEN", gen).replace("PAST", past)


TEMPLATES = {
    TemplateBehaviour.KEEPS_REASONING: _template("true"),
    TemplateBehaviour.STRIPS_AT_USER: _template("loop.index0 > ns.last_user"),
    TemplateBehaviour.ALWAYS_STRIPS: _template("false"),
    TemplateBehaviour.UNKNOWN: "{{ raise_exception('unsupported') }}",
}


def _classify(template: str, **kwargs) -> TemplateBehaviour:
    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    compiled = jinja2.Environment().from_string(template)

    async def render(messages):
        return compiled.render(
            messages=messages,
            add_generation_prompt=True,
            raise_exception=raise_exception,
        )

    return asyncio.run(classify_template(render, lambda ids: "", **kwargs))


@pytest.mark.parametrize("expected", list(TEMPLATES))
def test_classify_template(expected):
    assert _classify(TEMPLATES[expected]) == expected


def test_classify_template_closed_reasoning_checks_the_answer_alone():
    """With reasoning closed in the prompt the output is the answer alone, which
    this template repeats after a user message even though it drops reasoning."""
    template = _template("false", gen="<think></think>", past="<think></think>")
    assert _classify(template) == TemplateBehaviour.KEEPS_REASONING


def test_classify_template_without_reasoning_parser_checks_the_answer_alone():
    """Without a reasoning parser or an open reasoning block in the prompt, the
    output is the answer alone."""
    template = _template("false", gen="")
    assert _classify(template, parses_reasoning=False) == (
        TemplateBehaviour.KEEPS_REASONING
    )
    assert _classify(template) == TemplateBehaviour.ALWAYS_STRIPS


def test_classify_template_without_reasoning_parser_sends_reasoning_inline():
    """Without a reasoning parser the reasoning comes back inside the content,
    which this template splits off at each new user message."""
    template = TEMPLATES[TemplateBehaviour.STRIPS_AT_USER]
    assert _classify(template, parses_reasoning=False) == (
        TemplateBehaviour.STRIPS_AT_USER
    )


TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]


@pytest.mark.parametrize(
    "behaviour,tools,tool_choice,end_token_id,rule",
    [
        (TemplateBehaviour.KEEPS_REASONING, TOOLS, "auto", 7, "always"),
        (TemplateBehaviour.STRIPS_AT_USER, TOOLS, "auto", 7, "if_tool_call"),
        (TemplateBehaviour.STRIPS_AT_USER, None, "none", 7, "never"),
        (TemplateBehaviour.STRIPS_AT_USER, TOOLS, "none", 7, "never"),
        (TemplateBehaviour.STRIPS_AT_USER, TOOLS, "required", 7, "always"),
        (TemplateBehaviour.STRIPS_AT_USER, TOOLS, {"function": {}}, 7, "always"),
        (TemplateBehaviour.STRIPS_AT_USER, TOOLS, "auto", None, "always"),
        (TemplateBehaviour.ALWAYS_STRIPS, TOOLS, "auto", 7, "never"),
        (TemplateBehaviour.UNKNOWN, TOOLS, "auto", 7, "always"),
    ],
)
def test_select_rule(behaviour, tools, tool_choice, end_token_id, rule):
    assert select_rule(behaviour, tools, tool_choice, end_token_id) == rule


QWEN3 = "Qwen/Qwen3-0.6B"
QWEN3_TOOL_CALL_END = 151658
LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}


class Qwen3ModelConfig(MockModelConfig):
    model = QWEN3
    tokenizer = QWEN3


@pytest.fixture(scope="module")
def qwen3():
    model_config = Qwen3ModelConfig()
    tokenizer = cached_tokenizer_from_config(model_config)
    renderer = HfRenderer(MockVllmConfig(model_config, MockParallelConfig()), tokenizer)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="hermes",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    return renderer, parser_cls(tokenizer, [LOOKUP])


@pytest.mark.parametrize(
    "fields,rule,token_ids",
    [
        ({"tools": [LOOKUP]}, "if_tool_call", [QWEN3_TOOL_CALL_END]),
        ({}, "never", None),
        ({"tools": [LOOKUP], "tool_choice": "required"}, "always", None),
        ({"tools": [LOOKUP], "decode_state_caching": "always"}, "always", None),
    ],
)
def test_apply_with_qwen3_template(qwen3, fields, rule, token_ids):
    """Qwen3 drops reasoning at each new user message and keeps it during a
    tool loop, so only outputs ending in a tool call keep their state."""
    renderer, parser = qwen3
    caching = DecodeStateCaching(renderer)
    request = ChatCompletionRequest(
        model=QWEN3, messages=[{"role": "user", "content": "hi"}], **fields
    )
    params = request.to_sampling_params(100, {})

    asyncio.run(caching.apply(request, params, parser))

    assert params.decode_state_caching == rule
    assert params.decode_state_cache_token_ids == token_ids


def test_apply_survives_cancelling_the_request_that_started_the_check(qwen3):
    """Requests share one template check, so cancelling the request that
    started it must leave the check usable by the others."""
    renderer, parser = qwen3
    caching = DecodeStateCaching(renderer)

    async def run():
        request = ChatCompletionRequest(
            model=QWEN3, messages=[{"role": "user", "content": "hi"}], tools=[LOOKUP]
        )
        first = asyncio.ensure_future(
            caching.apply(request, request.to_sampling_params(100, {}), parser)
        )
        await asyncio.sleep(0)
        first.cancel()
        params = request.to_sampling_params(100, {})
        await caching.apply(request, params, parser)
        return params

    assert asyncio.run(run()).decode_state_caching == "if_tool_call"
