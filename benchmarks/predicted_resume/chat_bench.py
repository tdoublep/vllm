"""Agent-style chat benchmark over /v1/chat/completions with real tool calls.

Each session: a system prompt holding one ~16k-token document (numbered
sections) and two tools, then 4 user questions. The model answers each
question through a tool loop; the client answers every tool call with a
~300-token section of the document. Assistant messages go back exactly as the
server returned them (reasoning, content, tool_calls). All waits and question
orders come from the seed, the same in every run.

Writes <out>/requests.jsonl (one row per request), <out>/metrics.jsonl (polled
/metrics) and <out>/summary.json.

Usage:
  python chat_bench.py --port 8100 --out DIR [--sessions 96] [--concurrency 32]
      [--chat-template-kwargs '{"preserve_thinking": false}']
      [--decode-state-caching always]
"""

import argparse
import asyncio
import json
import random
import re
import statistics
import time
from pathlib import Path

import aiohttp

HERE = Path(__file__).parent
MAX_TOOL_CALLS = 8
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Return the section of the document where a term "
            "first appears.",
            "parameters": {
                "type": "object",
                "properties": {"term": {"type": "string"}},
                "required": ["term"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_section",
            "description": "Return the text of the numbered document section.",
            "parameters": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            },
        },
    },
]
SYSTEM = (
    "You are a careful research assistant. The user asks questions about the "
    "document below, which is split into numbered sections. Before answering, "
    "always check the document with the tools: call lookup for each name in "
    "the question and read_section for any section you rely on. Then answer "
    "in a few sentences.\n\n"
)


LONG_ANSWER = (
    "Write a detailed answer of 600 to 900 words that quotes the passages you "
    "rely on.\n\n"
)


def system_prompt(sections: list[str], answer_style: str = "short") -> str:
    head = SYSTEM + (LONG_ANSWER if answer_style == "long" else "")
    return head + "\n\n".join(
        f"[Section {n}]\n{text}" for n, text in enumerate(sections)
    )


def run_tool(sections: list[str], name: str, arguments: str) -> str:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return "Error: arguments are not valid JSON."
    if name == "read_section":
        try:
            n = int(args.get("n"))
        except (TypeError, ValueError):
            return "Error: n must be an integer."
        if 0 <= n < len(sections):
            return f"[Section {n}]\n{sections[n]}"
        return f"Error: there are sections 0 to {len(sections) - 1}."
    if name == "lookup":
        term = str(args.get("term", "")).strip()
        for n, text in enumerate(sections):
            if term and re.search(re.escape(term), text, re.IGNORECASE):
                return f"[Section {n}]\n{text}"
        return f"'{term}' does not appear in the document."
    return f"Error: unknown tool {name}."


async def chat(http, url, body):
    """One streamed request. Returns the assistant message and request stats."""
    t0 = time.perf_counter()
    ttft = None
    content, reasoning = [], []
    reasoning_key = None
    calls: dict[int, dict] = {}
    usage, finish, token_ids = {}, None, []
    async with http.post(url, json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
        buf = b""
        async for chunk in resp.content.iter_any():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for choice in ev.get("choices", []):
                    delta = choice.get("delta", {})
                    token_ids.extend(choice.get("token_ids") or [])
                    got = False
                    for key in ("reasoning", "reasoning_content"):
                        if delta.get(key):
                            reasoning_key = reasoning_key or key
                            reasoning.append(delta[key])
                            got = True
                    if delta.get("content"):
                        content.append(delta["content"])
                        got = True
                    for tc in delta.get("tool_calls") or []:
                        got = True
                        c = calls.setdefault(
                            tc.get("index", 0),
                            {"id": None, "type": "function",
                             "function": {"name": "", "arguments": ""}},
                        )
                        c["id"] = tc.get("id") or c["id"]
                        fn = tc.get("function") or {}
                        c["function"]["name"] += fn.get("name") or ""
                        c["function"]["arguments"] += fn.get("arguments") or ""
                    if got and ttft is None:
                        ttft = time.perf_counter() - t0
                    finish = choice.get("finish_reason") or finish
    message = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        message[reasoning_key] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    details = usage.get("prompt_tokens_details") or {}
    stats = {
        "t_start": t0,
        "latency": time.perf_counter() - t0,
        "ttft": ttft,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "finish_reason": finish,
        "tail_token_ids": token_ids[-8:],
    }
    return message, stats


async def session(args, http, url, sess, rng, log, done):
    messages = [{
        "role": "system",
        "content": system_prompt(sess["sections"], args.answer_style),
    }]
    extra = {}
    if args.chat_template_kwargs:
        extra["chat_template_kwargs"] = json.loads(args.chat_template_kwargs)
    if args.decode_state_caching:
        extra["decode_state_caching"] = args.decode_state_caching
    for q, question in enumerate(sess["questions"]):
        if q > 0:
            await asyncio.sleep(rng.uniform(0, 60))
        messages.append({"role": "user", "content": question})
        for step in range(MAX_TOOL_CALLS + 1):
            body = {
                "model": args.model,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto" if step < MAX_TOOL_CALLS else "none",
                "temperature": 0,
                "max_tokens": args.max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "return_token_ids": True,
                **extra,
            }
            message, stats = await chat(http, url, body)
            messages.append(message)
            calls = message.get("tool_calls") or []
            log.write(json.dumps({
                "session": sess["session"], "question": q, "step": step,
                "kind": "new_question" if step == 0 else "tool_loop",
                "tool_calls": len(calls), **stats,
            }) + "\n")
            log.flush()
            if not calls:
                break
            for call in calls:
                fn = call["function"]
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": run_tool(sess["sections"], fn["name"], fn["arguments"]),
                })
            await asyncio.sleep(rng.uniform(0, 5))
    done.append(sess["session"])


async def poll_metrics(http, base, out, stop):
    with open(out, "w") as f:
        while not stop.is_set():
            try:
                async with http.get(f"{base}/metrics") as resp:
                    text = await resp.text()
                row = {"t": time.perf_counter()}
                for name in ("vllm:kv_cache_usage_perc", "vllm:num_requests_running",
                             "vllm:num_requests_waiting", "vllm:num_preemptions_total"):
                    vals = [float(m) for m in re.findall(
                        rf"^{re.escape(name)}(?:\{{[^}}]*\}})? ([0-9.eE+-]+)$",
                        text, re.MULTILINE)]
                    row[name.split(":")[1]] = sum(vals) if vals else None
                f.write(json.dumps(row) + "\n")
                f.flush()
            except aiohttp.ClientError:
                pass
            try:
                await asyncio.wait_for(stop.wait(), timeout=1.0)
            except TimeoutError:
                pass


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--sessions", type=int, default=96)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chat-template-kwargs", default=None)
    ap.add_argument("--decode-state-caching", default=None)
    ap.add_argument("--answer-style", choices=["short", "long"], default="short")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sessions = json.loads((HERE / "docs.json").read_text())["sessions"][: args.sessions]
    base = f"http://127.0.0.1:{args.port}"
    url = f"{base}/v1/chat/completions"
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    sem = asyncio.Semaphore(args.concurrency)
    done: list[int] = []
    stop = asyncio.Event()
    t0 = time.perf_counter()

    async with aiohttp.ClientSession(timeout=timeout) as http:
        poller = asyncio.create_task(poll_metrics(http, base, out / "metrics.jsonl", stop))
        with open(out / "requests.jsonl", "w") as log:

            async def one(sess):
                async with sem:
                    rng = random.Random(args.seed * 1_000_003 + sess["session"])
                    await session(args, http, url, sess, rng, log, done)

            await asyncio.gather(*(one(s) for s in sessions))
        stop.set()
        await poller

    rows = [json.loads(l) for l in open(out / "requests.jsonl")]
    elapsed = time.perf_counter() - t0
    summary = {"args": vars(args), "elapsed_s": elapsed, "sessions_done": len(done),
               "requests": len(rows)}
    for kind in ("new_question", "tool_loop"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        prompt = sum(r["prompt_tokens"] or 0 for r in rs)
        cached = sum(r["cached_tokens"] or 0 for r in rs)
        ttfts = sorted(r["ttft"] for r in rs if r["ttft"] is not None)
        summary[kind] = {
            "requests": len(rs),
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "cached_share": cached / prompt if prompt else None,
            "ttft_mean": statistics.fmean(ttfts) if ttfts else None,
            "ttft_p90": ttfts[int(0.9 * (len(ttfts) - 1))] if ttfts else None,
        }
    outs = sorted(r["output_tokens"] or 0 for r in rows)
    summary["output_tokens"] = {
        "mean": statistics.fmean(outs), "median": statistics.median(outs),
        "p90": outs[int(0.9 * (len(outs) - 1))],
        "capped_share": sum(r["finish_reason"] == "length" for r in rows) / len(rows),
    }
    summary["computed_prompt_tokens"] = sum(
        (r["prompt_tokens"] or 0) - (r["cached_tokens"] or 0) for r in rows)
    summary["requests_per_min"] = len(rows) / elapsed * 60
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
