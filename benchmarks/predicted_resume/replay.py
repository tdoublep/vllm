# Token-level replay of the AgentX Claude Code traces (cc-traces-weka-062126-256k) against a vLLM
# /v1/completions endpoint, with the model's generated output spliced into later prompts.
# Prompt construction (shared with sim.py) is in prompts.py.
# --prior-reasoning sends `prior_reasoning`; for
# dropped_at_user, a request whose stream's next request follows within 30 s idle is a tool call
# (tool_call_end_token_ids unset = unknown, treated as a tool call by the engine), any other a final
# answer (tool_call_end_token_ids = []).
#
# Output length is forced to the trace's `out` (min_tokens = max_tokens, ignore_eos), capped.
# Requests of a trace (main stream + subagents) run sequentially in timestamp order; CONC traces
# run concurrently, in a seeded order identical for every config. Records carry `pos`, the
# request's index in that order. With --idle-gap-cap S, the recorded idle
# time before each request (t - previous t - previous api_time), clipped to [0, S], is waited
# first; without it there is no idle time.
import argparse, asyncio, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import TracePrompts, VOCAB_HI, VOCAB_LO, common, flatten, trace_order  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--url', required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--traces', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'traces.json'))
ap.add_argument('--conc', type=int, default=8)
ap.add_argument('--duration', type=float, default=1800)
ap.add_argument('--max-out', type=int, default=4096)
ap.add_argument('--max-len', type=int, default=262144)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--no-substitute', action='store_true', help='AgentX behaviour (control)')
ap.add_argument('--idle-gap-cap', type=float, default=None,
                help='wait the recorded idle gap before each request, capped at this many s')
ap.add_argument('--strip-at-user', action='store_true', help='same as --strip-idle 30')
ap.add_argument('--strip-idle', type=float, default=None,
                help='emulate a template that strips model content at a new user message, '
                     'modelling a user turn as a request after a recorded idle gap > this many s '
                     '(see prompts.py)')
ap.add_argument('--dry-run', action='store_true',
                help='no server: random outputs, no waits; records prompt overlaps for checking')
ap.add_argument('--out', required=True)
ap.add_argument('--prior-reasoning', default='none',
                choices=['none', 'kept', 'dropped_at_user', 'always_dropped'])
ap.add_argument('--tool-idle', type=float, default=30.0,
                help='dropped_at_user: next same-stream request within this many s = tool call')
a = ap.parse_args()
if a.strip_at_user and a.strip_idle is None:
    a.strip_idle = 30.0

T = json.load(open(a.traces))
order = trace_order(len(T), a.seed)


def tool_call_positions(tr, max_idle):
    reqs = flatten(tr)
    idle = [0.0] + [max(0.0, r['t'] - p['t'] - p['api_time'])
                    for (_, _, p), (_, _, r) in zip(reqs, reqs[1:])]
    last, calls = {}, set()
    for pos, (_, si, _) in enumerate(reqs):
        if si in last and idle[pos] <= max_idle:
            calls.add(last[si])
        last[si] = pos
    return calls


async def run_trace(sess, ti, deadline, rec):
    P = TracePrompts(T[ti], ti, a.seed, substitute=not a.no_substitute, strip_idle=a.strip_idle)
    tool_calls = tool_call_positions(T[ti], a.tool_idle)
    sent = {}          # dry run: stream -> (prompt tokens, output tokens) of its last request
    ls_toks = {}       # dry run: stream -> prompt tokens of its loop start
    for pos, si, r, raw_idle in P.requests():
        if time.time() > deadline:
            return
        idle = 0.0 if a.idle_gap_cap is None else min(raw_idle, a.idle_gap_cap)
        n_in = r['in']
        out_n = min(r['out'], a.max_out)
        if n_in + out_n + 8 > a.max_len or n_in == 0:
            P.skip(si, r, raw_idle); continue
        toks, meta = P.build(si, r, raw_idle)
        if a.dry_run:
            ps = sent.get(si); lt = ls_toks.get(si)
            gen = [random.randint(VOCAB_LO, VOCAB_HI) for _ in range(out_n)]
            rec.write(json.dumps({'trace': ti, 'pos': pos, 'stream': si, 'in': n_in,
                                  'substituted': meta['substituted'], 'strip_at': meta['strip_at'],
                                  'prev_in': len(ps[0]) if ps else 0,
                                  'common_prev_seq': common(ps[0] + ps[1], toks) if ps else 0,
                                  'loop_in': len(lt) if lt else 0,
                                  'common_loop': common(lt, toks) if lt else 0}) + '\n')
            sent[si] = (toks, gen)
            if meta['new_loop']:
                ls_toks[si] = toks
            P.done(si, r, gen)
            continue
        if idle > 0:
            if time.time() + idle > deadline:
                return
            await asyncio.sleep(idle)
        body = {'model': a.model, 'prompt': toks, 'max_tokens': out_n, 'min_tokens': out_n,
                'ignore_eos': True, 'temperature': 0.0, 'stream': True, 'return_token_ids': True,
                'stream_options': {'include_usage': True}}
        if a.prior_reasoning != 'none':
            body['prior_reasoning'] = a.prior_reasoning
            if a.prior_reasoning == 'dropped_at_user' and pos not in tool_calls:
                body['tool_call_end_token_ids'] = []
        t0 = time.time(); ttft = None; gen = []; usage = None; err = None
        try:
            async with sess.post(a.url + '/v1/completions', json=body) as resp:
                if resp.status != 200:
                    err = f'{resp.status} {(await resp.text())[:300]}'
                else:
                    buf = b''
                    async for piece in resp.content.iter_any():
                        buf += piece
                        *lines, buf = buf.split(b'\n')
                        for line in lines:
                            line = line.strip()
                            if not line.startswith(b'data:') or line == b'data: [DONE]':
                                continue
                            d = json.loads(line[5:])
                            if d.get('usage'):
                                usage = d['usage']
                            for c in d.get('choices', []):
                                if c.get('token_ids'):
                                    if ttft is None:
                                        ttft = time.time() - t0
                                    gen.extend(c['token_ids'])
                    # (stream ends with a newline-terminated [DONE]; nothing left in buf)
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        t1 = time.time()
        cached = ((usage or {}).get('prompt_tokens_details') or {}).get('cached_tokens')
        rec.write(json.dumps({'trace': ti, 'pos': pos, 'stream': si, 't_start': t0, 'e2e': t1 - t0,
                              'ttft': ttft, 'in': n_in, 'prompt_tokens': (usage or {}).get('prompt_tokens'),
                              'cached': cached, 'out': len(gen), 'out_trace': r['out'],
                              'substituted': meta['substituted'], 'live_at': meta['live_at'],
                              'live_len': meta['live_len'], 'idle': idle,
                              'strip_at': meta['strip_at'], 'new_loop': meta['new_loop'],
                              'tool_call': pos in tool_calls, 'err': err}) + '\n')
        rec.flush()
        P.done(si, r, gen if (err is None and len(gen) == out_n) else None)


async def main():
    deadline = time.time() + a.duration
    q = asyncio.Queue()
    for ti in order:
        q.put_nowait(ti)
    rec = open(a.out, 'w')
    if a.dry_run:
        for ti in order:
            await run_trace(None, ti, float('inf'), rec)
        rec.close()
        return
    import aiohttp
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as sess:
        async def worker():
            while time.time() < deadline and not q.empty():
                await run_trace(sess, q.get_nowait(), deadline, rec)
        await asyncio.gather(*(worker() for _ in range(a.conc)))
    rec.close()

asyncio.run(main())
