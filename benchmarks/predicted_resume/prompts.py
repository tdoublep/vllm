# Prompt construction for replaying the AgentX Claude Code traces (cc-traces-weka-062126-256k),
# shared by replay.py (GPU serving runs) and sim.py (KVCacheManager simulation), so both send
# identical prompts.
#
# - Each 64-token hash block id maps to 64 deterministic random token ids (per trace and block
#   position), as in AgentX. A trie over hash chains remembers the tokens chosen for each prefix,
#   so requests sharing a prefix in the trace share it token-for-token.
# - substitute: when a request extends its same-stream predecessor's whole prompt and its new
#   tokens cover the predecessor's whole output, the tokens right after the predecessor's prompt
#   are the output tokens actually generated for it (AgentX sends recorded tokens instead).
# - strip_idle S: emulate a chat template that strips model content at a new user message. A
#   user turn is modelled as a request after a recorded idle gap > S seconds (an assumption: the
#   traces have no roles). Its prompt keeps the trace's tokens only up to the end of the prompt of
#   the current loop's first request (the first request after the previous user turn); everything
#   after is re-rendered, i.e. new tokens. Later requests sharing the user turn's hash chain are
#   redirected to the same new tokens.
import random

VOCAB_LO, VOCAB_HI = 1000, 200000


def flatten(tr):
    """A trace's requests (main stream 0 + sub-agent streams) in timestamp order: (t, stream, r)."""
    streams = [[r for r in tr['reqs'] if 'hash_ids' in r]] + \
              [sa['requests'] for sa in tr['reqs'] if 'requests' in sa]
    return sorted(((r['t'], si, r) for si, S in enumerate(streams) for r in S), key=lambda x: x[0])


def common(x, y):
    m = 0; n = min(len(x), len(y))
    while m < n and x[m] == y[m]:
        m += 1
    return m


def trace_order(num_traces, seed):
    order = list(range(num_traces))
    random.Random(seed).shuffle(order)
    return order


class TracePrompts:
    def __init__(self, tr, ti, seed, substitute=True, strip_idle=None):
        self.tr, self.ti, self.seed = tr, ti, seed
        self.bs = tr['bs']
        self.substitute, self.strip_idle = substitute, strip_idle
        self.trie = {}         # hash-chain trie; node['_tok'] = token chunk sent; '_redir' = strip
        self.last = {}         # stream -> (request, generated output token ids or None)
        self.prev = None       # previous request of this trace, any stream
        self.loop_start = {}   # stream -> first request since the stream's last user turn

    def requests(self):
        """Yield (pos, stream, request, recorded idle gap before it in seconds)."""
        for pos, (_, si, r) in enumerate(flatten(self.tr)):
            p = self.prev
            self.prev = r
            yield pos, si, r, (0.0 if p is None else max(0.0, r['t'] - p['t'] - p['api_time']))

    def build(self, si, r, raw_idle):
        """Prompt token ids for request r of stream si, plus metadata. Call in requests() order."""
        bs, h, n_in = self.bs, r['hash_ids'], r['in']
        ls, new_loop = self._advance_loop(si, r, raw_idle)
        strip_b = None
        if new_loop and ls is not None:
            if common(ls['hash_ids'], h) * bs >= ls['in'] and n_in > ls['in']:
                strip_b = ls['in'] // bs
        live_at, live = None, None
        p = self.last.get(si)
        if p is not None and self.substitute and strip_b is None:
            pr, plive = p
            if plive and common(pr['hash_ids'], h) * bs >= pr['in'] - bs and n_in - pr['in'] >= pr['out']:
                live_at, live = pr['in'], plive
        toks = []; node = self.trie
        for b, hid in enumerate(h):
            node = node.setdefault(hid, {})
            salt = ()
            while '_redir' in node:
                node = node['_redir']; salt += (-1,)
            if b == strip_b:
                node['_redir'] = {}
                node = node['_redir']; salt += (-1,)
            chunk = node.get('_tok')
            if chunk is None:
                rng = random.Random(hash((self.seed, self.ti, b, hid) + salt))
                chunk = [rng.randint(VOCAB_LO, VOCAB_HI) for _ in range(bs)]
                if live is not None:
                    lo, hi = b * bs, b * bs + bs
                    s, e = max(lo, live_at), min(hi, live_at + len(live))
                    if s < e:
                        chunk = chunk[:s - lo] + live[s - live_at:e - live_at] + chunk[e - lo:]
                node['_tok'] = chunk
            toks.extend(chunk)
        return toks[:n_in], {'substituted': live is not None, 'live_at': live_at,
                             'live_len': len(live) if live else 0,
                             'strip_at': strip_b * bs if strip_b is not None else None,
                             'new_loop': new_loop}

    def _advance_loop(self, si, r, raw_idle):
        """(loop start before r, whether r starts a new loop) and update the loop start."""
        ls = self.loop_start.get(si)
        new_loop = ls is None or (self.strip_idle is not None and raw_idle > self.strip_idle)
        if new_loop:
            self.loop_start[si] = r
        return ls, new_loop

    def skip(self, si, r, raw_idle):
        """Request not sent (too long): later requests of the stream get no live region from it."""
        self._advance_loop(si, r, raw_idle)
        self.last[si] = (r, None)

    def done(self, si, r, gen):
        """Record the generated output token ids (None if the request failed or was cut short)."""
        self.last[si] = (r, gen)
