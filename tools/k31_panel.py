#!/usr/bin/env python3
"""k31_panel.py: the control panel's side of the front (Expert Atlas K3.1-Pro; the page is k31_panel.html).

The engine's rank 0, started with K31_XLIVE=1, sends the front two more events (host/serve.h): XROWS, the 16 experts
every row of a decode / verify step picked in the 92 MoE layers, and XCHUNK, each expert's picks in a prompt segment.
This module keeps them (totals since the start, a ring of the newest rows, a ring of the newest prompt segments) and
answers the panel with the shapes of the GLM-5.3 Expert Atlas panel API (its API.md),
sized for K3.1 (layers 1 .. 92, 896 experts, 16 picks a row, so ids are u16), plus what K3.1 alone has: every
expert has the same bits, and what the operator re-sorts by use is the PLACE of an expert, the TP ranks or a PEX node.

  GET  /panel                         the page (no key, as Expert Atlas: the page holds no data)
  GET  /v1/experts/usage              totals {decode, prompt} (u64 LE [92 x 896], base64; totals=0 leaves them out), rows,
                                      and each place's share of the picks
  GET  /v1/experts/recent?after&max   the newest decode rows: {seq, t, job, conv, pos, kept, ids: base64 u16 [92 x 16]};
                                      kept false = a rejected draft's row (computed, not part of the reply, not in totals)
  GET  /v1/experts/prefill?after&max  the newest prompt segments: {seq, t, ms, job, conv, pos, rows, done, counts: u32}
  GET  /v1/experts/placement          where every expert is: place i8 (-1 TP, 0.. PEX node), order u16 (its place on the
                                      ring: TP first, each side by its weight when the placement was made), base f32 (that
                                      weight as picks a row), homes; bits u8 (4 = MXFP4, 3 = EXL3-3, 0 = not
                                      known), bits_from (mix: the mixed set's file, format: one form for all), mix (its name)
                                      pack=1: u32 LE JSON header length, padded JSON, then order, base, place and bits bytes
  GET  /v1/experts/swap               whether the engine can exchange experts while running (the front's --swap), and
                                      the last exchange: state idle | waiting | running | done | failed, done / pairs, ms
  GET  /v1/progress                   the requests (waiting / prefill / decode / done; prompt, reused = read from the
                                      cache, computed; out = thinking | answer while it generates), the pool
                                      cache's summary, context = the front's --context, and stream cursors for this run.
                                      live=1 omits the changing clock fields while idle for conditional requests.
  GET  /v1/experts/text?after=SEQ&max=N  the replies' text as the front writes it (the rim's sign, as
                                      Expert Atlas GLM-5.3's marquee): {seq, records: [{seq, t, job, out: thinking | answer, text,
                                      hit: its token was a DSpark draft the engine accepted}]}
  GET / POST /v1/schedule             the engine's schedule while running, as Expert Atlas GLM-5.3's:
                                      {decode_share 0..100, short_prompt rows, short_preempt bool} (POST: any of them) ->
                                      the values in use, measured, lanes and start (host/serve.h SCHED); 404 NoSchedule
                                      from an engine without it
  POST /v1/experts/usage/save         {name, note?} the
                                      learning data loaded at the start plus this run's counts to <panel dir>/usage/<name>.json, a
                                      new name only (409 Exists); the panel's 学習データ保存. Nothing is saved at a stop any more
  POST /v1/experts/usage/reset        {scope: run | all} the counts begun again from
                                      0 in the front's memory (no file written or moved): run = this run's counts (the learning
                                      data loaded at the start kept), all = that learning data too (as a start with none) ->
                                      {scope, unix, epoch, was}; the reads (usage, learn) carry the epoch and the last reset
  GET  /v1/experts/learn              the learning data loaded at the start (the launcher's LEARN, one or none) {name, error,
                                      rows, total {decode, prompt}} (was every saved run summed); the panel adds this run's totals
  POST /v1/experts/mixsel             {from: learn | run | both, basis: both | decode | prompt, save?} -> a new choice of the experts
                                      in MXFP4 by those counts, as many on each place (TP, every Pendant) as the set in use has
                                      (the same memory: a live swap is pairs on one node): up / down, the 4 bit share of the picks
                                      before / after; save: <panel dir>/mixes/<name>.u8 + .json (the launcher reads them as sets)
 with an engine that can exchange the bits (--bits-swap): only where
                                      that place's table of the layer holds both forms, at least one of each kept; apply:
                                      saved, then the engine exchanges the pairs while it runs (beside the jobs);
 apply with expect (the name of the choice shown): 409 Changed {est} when the
                                      counts now choose another set (nothing is exchanged)
  GET  /v1/experts/bitswap           the last bit exchange: state idle | preparing | running | done | refused | failed,
                                      done / pairs, secs, name (the set it goes to), available
  POST /v1/launch/resort              {basis: both | decode | prompt, detail?} -> the estimate of a re-sort by use;
                                      with apply: the engine exchanges those pairs (PEX <-> TP) when no job runs
  GET  /v1/launch/allocs, /v1/launch/alloc?name=; POST /v1/launch/allocs/save | delete | rename
  GET / POST /v1/panel/settings       the page's settings (colour theme ...), one file for every browser
  GET  /v1/launch/weights             what the engine was started with, part by part (expert / non-expert /
                                      head / drafter: format, source, ...): <panel dir>/weights.json as the start wrote
                                      it (the start script now, the launcher later); 404 NoWeights without it

Re-sort: in each layer the experts on PEX from the most called down and the
experts on TP from the least called up are paired, and a pair changes places while the PEX one's score is over
MARGIN (1.25) times the TP one's and it has MIN_PICKS (8) picks; an expert that goes to PEX takes a place a leaving one
freed, the heaviest first to the node with the lightest load. So TP and every PEX node keep their counts (and memory).
Score = the expert's share of its layer's picks, decode 0.7 + prompt 0.3 (basis both; a source without rows drops out).
A saved allocation is <dir>/allocs/NAME.json and NAME.pexmap (the engine's K31_PEX format) + NAME.pexmap.w.f32 (the
weights the ring is ordered by). Standard library only; one lock; nothing here touches the engine."""
import os, json, time, struct, base64, threading, re, shutil, hashlib
from array import array
from collections import deque
from itertools import islice
try:
    import numpy as _np
except ImportError:
    _np = None

LAYERS, E, K = 92, 896, 16                  # MoE layers 1 .. 92, experts a layer, picks a row
NM = LAYERS * E
EV_XROWS, EV_XCHUNK, EV_XTP2 = 6, 7, 13     # host/serve.h K31_SV_XROWS, K31_SV_XCHUNK, K31_SV_XTP2
ROW_BYTES = LAYERS * K * 2
MARGIN, MIN_PICKS = 1.25, 8
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")


def b64(b):
    return base64.b64encode(bytes(b)).decode()



def choose_bits(sc, old, place, live):
    """ the experts in MXFP4 again
    by the scores sc [NM]: as many on each place (TP all ranks together, every Pendant of `place` [NM]) as `old` [NM] (4 / 3
    bits) has there; live: a (layer, place) of one form in old stays, every other keeps one of each form. -> bytearray [NM]"""
    pl = place
    key = lambda i: "tp" if pl[i] < 0 else "p%d" % pl[i]
    # an engine that exchanges the bits while running: a (layer, place) whose table holds one form
    # only (a Pendant with few experts in a layer) stays as it is, and every other keeps at least one of each form
    # (its table stays a mixed one, as a start with that set would build it)
    grp = lambda i: (i // E, key(i))
    n4, nall = {}, {}
    for i in range(NM):
        g = grp(i); nall[g] = nall.get(g, 0) + 1
        if old[i] == 4:
            n4[g] = n4.get(g, 0) + 1
    free = lambda i: not live or 0 < n4.get(grp(i), 0) < nall[grp(i)]
    new = bytearray(NM)
    room, cap = {}, {}
    for i in range(NM):
        if not free(i):
            new[i] = 1 if old[i] == 4 else 0
        elif old[i] == 4:
            room[key(i)] = room.get(key(i), 0) + 1
    def take(i):
        k, g = key(i), grp(i)
        if room.get(k, 0) <= 0 or (live and cap.get(g, 0) >= nall[g] - 1):
            return False
        new[i] = 1; room[k] -= 1; cap[g] = cap.get(g, 0) + 1
        return True
    for i in sorted(range(NM), key=lambda i: (-sc[i], i)):
        if sc[i] <= 0:
            break
        if free(i):
            take(i)
    for i in range(NM):      # the room left: the set in use's own first, then by the number
        if free(i) and old[i] == 4 and not new[i]:
            take(i)
    for i in range(NM):
        if free(i) and not new[i]:
            take(i)
    if live:                 # a group left without MXFP4: its best one in, the least of a group with two or more out
        for g in sorted(nall):
            if not (0 < n4.get(g, 0) < nall[g]) or cap.get(g, 0) > 0:
                continue
            L, k = g
            ins = max((L * E + e for e in range(E) if key(L * E + e) == k), key=lambda i: (sc[i], -i))
            outs = [i for i in range(NM) if new[i] and free(i) and key(i) == k and cap.get(grp(i), 0) > 1]
            if not outs:
                continue
            o = min(outs, key=lambda i: (sc[i], -i))
            new[o] = 0; cap[grp(o)] -= 1
            new[ins] = 1; cap[g] = 1
    return new

def _pack_rows10(raw_list):
    """Pack uint16 LE expert IDs (0..895, 92*16=1472 per row) into 10-bit little-endian (4 IDs -> 5 bytes, 1840 B/row)."""
    if not raw_list:
        return b""
    if _np is not None:
        arr = _np.frombuffer(b"".join(raw_list), dtype="<u2").reshape(-1, 4).astype(_np.uint64)
        w = (arr[:, 0] & 0x3FF) | ((arr[:, 1] & 0x3FF) << 10) | ((arr[:, 2] & 0x3FF) << 20) | ((arr[:, 3] & 0x3FF) << 30)
        return w.view(_np.uint8).reshape(-1, 8)[:, :5].tobytes()
    out = bytearray()
    for raw in raw_list:
        ids = struct.unpack(f"<{len(raw) >> 1}H", raw)
        for i in range(0, len(ids), 4):
            w = (ids[i] & 0x3FF) | ((ids[i + 1] & 0x3FF) << 10) | ((ids[i + 2] & 0x3FF) << 20) | ((ids[i + 3] & 0x3FF) << 30)
            out += w.to_bytes(5, "little")
    return bytes(out)


class Panel:
    def __init__(self, pex_map="", panel_dir="", page="", swap=None, sched=None, context=0, expert_format="", bits_mix="", mix_name="",
                 bitswap=None, base_map="", placement="", learn=""):
        self.lock = threading.Lock()
        # sched(share, short, preempt) -> the engine's schedule (k31_openai.engine_sched), None without it; context: --context
        self.sched_fn, self.context = sched, int(context or 0)
        self.texts = deque(maxlen=4096); self.tseq = 0      # the replies' text as written: (seq, ms, job, out, text, position, engine job)
        # engine job -> the positions of its accepted drafts (XROWS rows after the first, kept). By the engine's
        # job, not the request's: a fold shortens the reply, and a later part writes the same positions again
        self.hits = {}
        # this front's run: the cursors (seq) of /v1/experts/{text,recent,prefill} start again with it
        self.inst = "%x-%x" % (int(time.time() * 1000), os.getpid())
        self.alias = {}     # a later part's job -> (the reply's first job, its tokens before the part)
        # swap(pairs, progress) -> (state, value): the engine's exchange (k31_openai.engine_swap), None when it has none
        self.swap_fn = swap
        self.sw = {"available": swap is not None, "seq": 0, "state": "idle", "done": 0, "pairs": 0, "ms": 0, "error": "", "moved": 0}
        self.swapped = False
        self.t0 = time.time()
        self.dir = panel_dir
        self.page = page or os.path.join(os.path.dirname(os.path.abspath(__file__)), "k31_panel.html")
        self.dec = array("Q", bytes(8 * NM)); self.pre = array("Q", bytes(8 * NM))
        self.rows = {"decode": 0, "prompt": 0, "rejected": 0}
        self.recent = deque(maxlen=4096); self.seq = 0
        self.chunks = deque(maxlen=64); self.cseq = 0
        self.bp_cache = None      # usage's sums by node: (seq, chunk_seq, the placement, sums) (they change with these only)
        self.reqs = {}; self.req_ids = deque()
        # each request done:
        # (decode tokens, its decode seconds: first token -> end, prompt rows computed, their chunks' seconds)
        self.avg_hist = deque(maxlen=200)
        self.bad = 0
        self.map_path, self.map_name = pex_map, os.path.basename(pex_map) if pex_map else ""
        self.place = array("b", [-1]) * NM       # -1 TP, 0 .. n - 1 PEX node
        self.weights = None                      # the weights the placement was made by (shares of a layer), or None
        self.n_pex, self.homes, self.map_error = 0, [], ""
        if pex_map:
            try:
                self._load_map(pex_map)
            except (OSError, ValueError, struct.error) as e:
                self.map_error = f"{pex_map}: {e}"
        self._order()
        # the experts part's own map (a placement moves experts against it) and the
        # placement in use ("" = that map)
        self.place_name = placement or ""
        self.base_place = array("b", self.place)
        if base_map:
            try:
                rb = open(base_map, "rb").read()
                nb = struct.unpack_from("<i", rb, 8)[0]
                if rb[:8] == b"PEXMAP1\0" and nb == self.n_pex and len(rb) == 12 + 4 * nb + 93 * E:
                    self.base_place = array("b"); self.base_place.frombytes(rb[12 + 4 * nb + E:])
            except (OSError, struct.error):
                pass
        # every expert's bits: the experts part's form for all, the
        # mixed set's u8 (the engine's K31_XMIX, [93][896], 1 = MXFP4) over it
        base = {"exl3-1": 1, "exl3-2": 2, "exl3-3": 3, "mxfp4": 4}.get((expert_format or "").lower(), 0)
        self._expert_fmt_init = (expert_format or "").lower()
        self.bits = array("B", [base]) * NM
        self.bits_from, self.mix_name, self.bits_error = ("format" if base else ""), mix_name or "", ""
        self.mix_rec = None      # the set in use (its json beside the u8: base, mx, aid, extra bytes)
        if bits_mix:
            try:
                self.mix_rec = json.load(open(os.path.splitext(bits_mix)[0] + ".json"))
            except (OSError, ValueError):
                self.mix_rec = None
            try:
                b = open(bits_mix, "rb").read()
                if len(b) != 93 * E or any(v > 1 for v in b):
                    raise ValueError(f"{len(b)} bytes, not the K31_XMIX form")
                self.bits = array("B", (4 if v else (base or 3) for v in b[E:]))
                self.bits_from = "mix"
            except (OSError, ValueError) as e:
                self.bits_error = f"{bits_mix}: {e}"
        # bitswap(pairs, progress)
        # -> (state, value): the engine's 3 / 4 bit exchange while running (k31_openai.engine_bits), None when it has none
        self.bitswap_fn = bitswap
        # mix_unsaved: the bits in use came from an optimisation not saved yet (its source and share for 保存); last_est: the last choice
        self.mix_unsaved, self.mix_src, self.mix_share, self.last_est = False, None, None, None
        # the counts since the start begin with the loaded data (dec0 / pre0 / rows0, added to this run's own dec / pre for エキスパート
        # 最適化, the ring and 学習データ保存). That data is the learning data the start chose (below)
        self.dec0, self.pre0, self.rows0, self.usage0 = array("Q", bytes(8 * NM)), array("Q", bytes(8 * NM)), {"decode": 0, "prompt": 0}, ""
        # the counts the run begins with are the learning data the start chose (the launcher's LEARN: <panel dir>/usage/<name>.json,
        # one or none), not the mixed set's own <set>.usage any more: the ring's order (GET /v1/experts/learn) and エキスパート
        # 最適化 both read it plus this run's counts. Nothing is written at a stop: POST /v1/experts/usage/save (the panel's
        # 学習データ保存) writes it plus this run's counts under a new name
        self.learn_error = ""
        if learn:
            try:
                if not NAME_RE.match(learn):
                    raise ValueError("not a name")
                self.rows0, self.dec0, self.pre0, _ = self._read_usage(os.path.join(self._adir("usage", make=False), learn + ".json"))
                self.usage0 = learn
            except (OSError, ValueError, TypeError, KeyError) as e:
                self.learn_error = f"{learn}: {e}"
        # the counts' start (the start, or the last リセット), the resets so far (the
        # reads carry it: a page sees another page's reset) and the last one
        self.t_counts, self.uepoch, self.reset_rec = self.t0, 0, None
        # the counts the set in use was chosen by:
        # the learning data loaded at the start, the counts an optimisation
        # chose by once it is swapped in. 保存 (the set) writes these as the set's <set>.usage (a record: a start reads LEARN only)
        self.mix_data = (dict(self.rows0), array("Q", self.dec0), array("Q", self.pre0), self.usage0) if (self.rows0["decode"] or self.rows0["prompt"]) else None
        self.bx = {"available": bitswap is not None and self.bits_from == "mix", "seq": 0, "state": "idle", "done": 0, "pairs": 0,
                   "secs": 0.0, "error": "", "name": "", "from": "", "swapped": False}
        self.arq_on = False
        self.arq_swap_seq = 0
        self.arq_swaps = deque(maxlen=2048)
        self.tp2_seq = 0
        self.tp2_events = deque(maxlen=256)
        self.tp2_bits = array("B", bytes(NM))
        self._arq_live_path = ""
        self._arq_live_mtime = 0
        self._arq_live_last_chk = 0.0
        self._arq_live = None
        self._init_arq()

    # ---- the placement (K31_PEX map: "PEXMAP1\0", int32 n, int32 home[n], int8 owner[93][896]) and its ring order
    def _load_map(self, path):
        raw = open(path, "rb").read()
        if raw[:8] != b"PEXMAP1\0":
            raise ValueError("not a PEXMAP1 file")
        n = struct.unpack_from("<i", raw, 8)[0]
        if not 0 < n <= 8 or len(raw) != 12 + 4 * n + 93 * E:
            raise ValueError(f"bad size ({len(raw)} bytes, {n} nodes)")
        self.n_pex, self.homes = n, list(struct.unpack_from(f"<{n}i", raw, 12))
        own = array("b"); own.frombytes(raw[12 + 4 * n + E:])                 # layer 0 has no experts
        self.place = own
        wp = path + ".w.f32"
        if os.path.exists(wp):
            w = array("f"); w.frombytes(open(wp, "rb").read())
            if len(w) == 93 * E:
                self.weights = w[E:]

    def _order(self):
        """order[e] = the expert's place on the ring (TP first, each side from the heaviest), base[e] = picks a row then"""
        self.order = array("H", bytes(2 * NM)); self.base = array("f", bytes(4 * NM))
        w = self.weights
        for L in range(LAYERS):
            o = L * E
            key = (lambda e: (-w[o + e], e)) if w is not None else (lambda e: e)
            tp = sorted((e for e in range(E) if self.place[o + e] < 0), key=key)
            px = sorted((e for e in range(E) if self.place[o + e] >= 0), key=key)
            for i, e in enumerate(tp + px):
                self.order[o + e] = i
            if w is not None:
                for e in range(E):
                    self.base[o + e] = w[o + e] * K

    def _counts(self):
        tp = sum(1 for e in range(E) if self.place[e] < 0)
        return {"tp": tp, "pex": [sum(1 for e in range(E) if self.place[e] == p) for p in range(self.n_pex)]}

    # ---- live ARQ / LIVE_MIX (EXL3-3 <-> MXFP4) Soft-Pin cache tracker (mirrors host/arq.cpp, host/livemix.cpp & host/pex.cu)
    def _init_arq(self):
        if _np is None:
            return
        cfg = {k: v for k, v in os.environ.items() if k.startswith("K31_")}
        is_lm = (cfg.get("K31_LIVE_MIX") == "1") and (self.bits_from == "mix")
        sp_path = (cfg.get("K31_LIVE_MIX_SOFTPIN") if is_lm else cfg.get("K31_ARQ_SOFTPIN_FILE")) or ""
        if not sp_path or not os.path.isfile(sp_path):
            return
        try:
            raw = open(sp_path, "rb").read()
            nm_all = 93 * E
            if len(raw) != 16 + 3 * nm_all * 4:
                return
            mg, nl, ne = struct.unpack_from("<8sII", raw, 0)
            if mg != b"ARQSP001" or nl != 93 or ne != E:
                return
            arrs = _np.frombuffer(raw, dtype="<f4", offset=16).reshape(3, 93, E)
            w_hit = arrs[0, 1:93].reshape(NM).copy()
            rank_sc = arrs[1, 1:93].reshape(NM).copy()
            seed_sc = arrs[2, 1:93].reshape(NM).copy()
        except OSError:
            return

        self.arq_mode = "livemix" if is_lm else "arq"
        if is_lm:
            self.arq_base_bpw = 3.005
            self.arq_hit_bpw = 4.250
            self.arq_add_bpw = round(self.arq_hit_bpw - self.arq_base_bpw, 3)
            self._arq_decay = _np.float32(float(cfg.get("K31_LIVEMIX_DECAY") or 0.99))
        else:
            codec = (cfg.get("K31_ARQ_CODEC") or "pair_tcq").lower()
            is_ptcq = codec in ("pair_tcq", "ptcq")
            is_tr2 = codec in ("trellis_r2", "r2")
            s8_bb = int(cfg.get("K31_S8_BASE_BITS") or (1 if getattr(self, "_expert_fmt_init", "") == "exl3-1" else 2))
            self.arq_base_bpw = (1.011 if s8_bb == 1 else 2.005) if is_tr2 else 3.005
            self.arq_add_bpw = round(4.007 - self.arq_base_bpw, 3) if is_tr2 else (1.251 if is_ptcq else 1.001)
            self.arq_hit_bpw = round(self.arq_base_bpw + self.arq_add_bpw, 3)
            self._arq_decay = _np.float32(0.98)
        self._arq_live_path = cfg.get("K31_ARQ_LIVE_FILE") or ""

        kl_path = os.environ.get("K31_ARQ_KL_FILE") or os.path.join(os.path.dirname(sp_path), "kl_w2_pp.bin")
        w2_pp = kl_pp = None
        if os.path.isfile(kl_path):
            try:
                kraw = open(kl_path, "rb").read()
                if len(kraw) == 16 + 2 * 93 * E * 4 and struct.unpack_from("<8sII", kraw, 0) == (b"ARQKL001", 93, E):
                    ka = _np.frombuffer(kraw, dtype="<f4", offset=16).reshape(2, 93, E)
                    w2_pp = ka[0, 1:93].reshape(NM).astype(_np.float64)
                    kl_pp = ka[1, 1:93].reshape(NM).astype(_np.float64)
            except OSError:
                pass
        if kl_pp is None:
            kl_pp = _np.power(_np.maximum(w_hit, 0.1), 1.0 / 0.35).astype(_np.float64)
            w2_pp = _np.ones(NM, dtype=_np.float64)

        pl_np = _np.frombuffer(self.place.tobytes(), dtype=_np.int8)
        self._arq_is_tp = pl_np < 0
        self._arq_whit = w_hit
        self._arq_w2 = w2_pp
        self._arq_kl = kl_pp
        self._arq_lbase = (_np.arange(LAYERS, dtype=_np.int32) * E)[:, None]

        if is_lm:
            tp_per = max(1, int(cfg.get("K31_LIVEMIX_PERIOD") or 2))
            tp_age = max(1, int(cfg.get("K31_LIVEMIX_MIN_AGE") or 16))
            tp_hits = max(1, int(cfg.get("K31_LIVEMIX_ADMIT_HITS") or 2))
            tp_hyst = float(cfg.get("K31_LIVEMIX_EVICT_RATIO") or 1.50)
            tp_asc = float(cfg.get("K31_LIVEMIX_ADMIT_SCORE") or 2.10)
            tp_pfb = max(1, min(32, int(cfg.get("K31_LIVEMIX_PF_BATCH") or 24)))
            self._lm_pf_on = int(cfg.get("K31_LIVEMIX_PREFILL") or 0) > 0

            px_per = max(1, int(cfg.get("K31_PEX_LIVEMIX_PERIOD") or 5))
            px_age = max(1, int(cfg.get("K31_PEX_LIVEMIX_MIN_AGE") or 24))
            px_hits = max(1, int(cfg.get("K31_PEX_LIVEMIX_ADMIT_HITS") or 2))
            px_hyst = float(cfg.get("K31_PEX_LIVEMIX_EVICT_RATIO") or 1.80)
            px_asc = float(cfg.get("K31_PEX_LIVEMIX_ADMIT_SCORE") or 2.20)
            px_lper = max(1, int(cfg.get("K31_PEX_LIVEMIX_PF_LPERIOD") or 8))
            px_pfb = max(1, LAYERS // px_lper)

            self._lm_pools = [
                {"ov": -1, "pmask": self._arq_is_tp, "period": tp_per, "min_age": tp_age,
                 "admit_hits": tp_hits, "hyst": tp_hyst, "admit_sc": tp_asc,
                 "pf_batch": tp_pfb, "flight": None, "from_pf": False, "hstep": 0}
            ]
            for p in range(self.n_pex):
                self._lm_pools.append(
                    {"ov": p, "pmask": pl_np == p, "period": px_per, "min_age": px_age,
                     "admit_hits": px_hits, "hyst": px_hyst, "admit_sc": px_asc,
                     "pf_batch": px_pfb, "flight": None, "from_pf": False, "hstep": 0}
                )
            res = (_np.frombuffer(self.bits.tobytes(), dtype=_np.uint8) == 4).copy()
            init_seed = _np.where(seed_sc > 0.0, seed_sc, 2.0)
        else:
            exp_b = 645952 if is_ptcq else 516928
            tp_mb = float(cfg.get("K31_ARQ_BUDGET_MB") or 8800)
            tp_prom = max(1, int(cfg.get("K31_ARQ_PROMOTE_PER_STEP") or 4))
            tp_max = max(1, int((tp_mb * 1024 * 1024) // exp_b))
            cap_tp = max(1, tp_max - 2 * tp_prom) if tp_max >= 32 else tp_max
            tp_hyst = float(cfg.get("K31_ARQ_EVICT_RATIO") or 1.35)
            tp_age = int(cfg.get("K31_ARQ_MIN_AGE") or 8)

            px_mb = float(cfg.get("K31_PEX_ARQ_BUDGET_MB") or 3200)
            px_prom = max(1, int(cfg.get("K31_PEX_ARQ_PROMOTE_PER_STEP") or 1))
            px_max = max(1, int((px_mb * 1024 * 1024) // (8 * exp_b)))
            cap_px = max(1, px_max - 2 * px_prom) if px_max >= 32 else px_max
            px_hyst = float(cfg.get("K31_PEX_ARQ_EVICT_RATIO") or 1.50)
            px_age = int(cfg.get("K31_PEX_ARQ_MIN_AGE") or 12)

            self._arq_admit_hits = max(1, int(cfg.get("K31_ARQ_ADMIT_HITS") or 2))
            self._arq_admit_sc = float(cfg.get("K31_ARQ_ADMIT_SCORE") or 1.90)

            self._arq_pools = [(-1, self._arq_is_tp, cap_tp, tp_prom, tp_hyst, tp_age)]
            for p in range(self.n_pex):
                self._arq_pools.append((p, pl_np == p, cap_px, px_prom, px_hyst, px_age))

            res = _np.zeros(NM, dtype=bool)
            idx_all = _np.arange(NM, dtype=_np.int32)
            for _ov, pmask, cap, _pr, _hy, _ma in self._arq_pools:
                idxs = idx_all[pmask]
                if idxs.size == 0:
                    continue
                order = _np.lexsort((idxs, -rank_sc[idxs]))
                res[idxs[order[:min(cap, idxs.size)]]] = True
            init_seed = _np.maximum(seed_sc, 0.01)

        self.arq_res = res
        self.arq_init_res = res.copy()
        self.arq_init_total = int(res.sum())
        self.arq_init_tp_total = int((res & self._arq_is_tp).sum())
        self.arq_init_px_total = self.arq_init_total - self.arq_init_tp_total
        self.arq_init_ev_tp = 0
        self.arq_init_ev_px = 0
        self.arq_score = _np.where(res, init_seed, 0.0).astype(_np.float32)
        self.arq_hits = _np.zeros(NM, dtype=_np.int32)
        self.arq_pstep = _np.zeros(NM, dtype=_np.int32)
        self.arq_step = 0
        self.arq_promotes = 0
        self.arq_pf_promotes = 0
        self.arq_evictions = 0
        self.arq_ver = 1
        self.arq_swap_seq = 0
        self.arq_swaps = deque(maxlen=2048)
        self._arq_win = deque()
        self._arq_win_max = 1000
        self._arq_wsum = [0.0] * 10      # cnt_h, cnt_t, tp_h, tp_t, px_h, px_t, w2_h, w2_t, kl_h, kl_t
        self._arq_tsum = [0.0] * 10
        self._arq_pfsum = [0.0] * 4      # pf_cnt_h, pf_cnt_t, pf_kl_h, pf_kl_t

        init_b = 1 if self.arq_base_bpw < 1.5 else (2 if self.arq_base_bpw < 2.5 else 3)
        self.bits = array("B", _np.where(res, 4, init_b).astype(_np.uint8).tobytes())
        self.bits_from = "mix"
        if not is_lm:
            self.mix_name = ("ARQ 1/2/3/4bit · Soft-Pin" if self.arq_base_bpw < 1.5
                             else ("ARQ 2/3/4bit · Soft-Pin" if self.arq_base_bpw < 2.5 else "ARQ v4.0 · Soft-Pin"))
        self.bx["available"] = False
        self.arq_on = True
        self._sync_arq_live_file(force=True)

    def _sync_arq_live_file(self, force=False):
        lp = getattr(self, "_arq_live_path", "")
        if not lp or _np is None:
            return False
        now = time.time()
        if not force and (now - self._arq_live_last_chk) < 0.25:
            return self._arq_live is not None
        self._arq_live_last_chk = now
        try:
            st = os.stat(lp)
            if not force and st.st_mtime_ns == self._arq_live_mtime:
                return self._arq_live is not None
            raw = open(lp, "rb").read()
        except OSError:
            return self._arq_live is not None
        if len(raw) != 104 + 93 * E or raw[:8] != b"ARQLIVE1":
            return self._arq_live is not None
        self._arq_live_mtime = st.st_mtime_ns
        bb, is_234, n_tot, n_r2, cap_r2, n_r1, cap_r1, _pad = struct.unpack_from("<8I", raw, 8)
        step_n, h_r2, h_r1, h_base, prom, upg, dem, ev = struct.unpack_from("<8Q", raw, 40)
        raw_b = _np.frombuffer(raw, dtype=_np.uint8, offset=104 + E, count=NM)
        b_np = (raw_b & 0x07).copy()
        tp2_np = _np.where((raw_b & 0x10) != 0, b_np, 0).astype(_np.uint8)
        prev_b = _np.frombuffer(self.bits.tobytes(), dtype=_np.uint8)
        prev_tp2 = _np.frombuffer(self.tp2_bits.tobytes(), dtype=_np.uint8)
        if not _np.array_equal(prev_b, b_np) or not _np.array_equal(prev_tp2, tp2_np):
            self.bits = array("B", b_np.tobytes())
            self.tp2_bits = array("B", tp2_np.tobytes())
            self.arq_res = (b_np >= (2 if int(bb) == 1 else (int(bb) + 1)))
            self.arq_ver += 1
        if int(bb) == 1 and self.arq_base_bpw > 1.5:
            self.arq_base_bpw = 1.011
            self.arq_add_bpw = 2.996
            self.arq_hit_bpw = 4.007
        self.arq_step = int(step_n)
        self.arq_promotes = int(prom + upg)
        self.arq_evictions = int(ev)
        self.arq_init_total = int(n_r2)
        world_lv = int((_pad >> 24) & 0xFF) or 8
        n_vram_lv = int(_pad & 0x00FFFFFF) or int(n_tot)
        n_nvme_lv = max(0, int(n_tot) - n_vram_lv)
        is_x1 = (int(bb) == 1)
        x2_pool_n = 0
        x2_pool_cap = 0
        hits_1b = 0
        x2_prom = 0
        tp2_n4 = int((tp2_np == 4).sum())
        tp2_n3 = int((tp2_np == 3).sum())
        if is_x1 and raw[104 + 16:104 + 24] == b"X1POOL01":
            x2_pool_n, x2_pool_cap, hits_1b, x2_prom = struct.unpack_from("<2I2Q", raw, 104 + 24)
        if is_x1 and raw[104 + 48:104 + 56] == b"TP2PRM01":
            tp2_n4, tp2_n3 = struct.unpack_from("<2I", raw, 104 + 56)
        if is_x1:
            n_4b_lv = int(n_r2)
            n_3b_lv = int(n_r1)
            n_2b_all = int((b_np == 2).sum())
            n_1b_all = int((b_np == 1).sum())
            n_2b_vram = n_2b_all
            n_nvme_lv = 0
            n_vram_lv = int(n_tot)
            hits_2b = int(h_base)
        else:
            n_4b_lv = int(n_r2)
            n_3b_lv = int(n_r1)
            n_2b_all = max(0, int(n_tot) - int(n_r2) - int(n_r1))
            n_2b_vram = max(0, n_vram_lv - int(n_r2) - int(n_r1))
            n_1b_all = 0
            hits_2b = int(h_base)
            hits_1b = 0
        self._arq_live = {
            "world": world_lv,
            "base_bits": int(bb),
            "is_234": bool(is_234),
            "is_1234": is_x1,
            "n_total": int(n_tot),
            "n_vram": n_vram_lv,
            "n_nvme": n_nvme_lv,
            "n_4b": n_4b_lv,
            "cap_4b": int(cap_r2),
            "n_3b": n_3b_lv,
            "cap_3b": int(cap_r1),
            "n_2b": n_2b_all,
            "n_2b_vram": n_2b_vram,
            "n_1b": n_1b_all,
            "x2_pool_n": int(x2_pool_n),
            "x2_pool_cap": int(x2_pool_cap),
            "x2_promotes": int(x2_prom),
            "n_tp2_4b": int(tp2_n4),
            "n_tp2_3b": int(tp2_n3),
            "hits_r2": int(h_r2),
            "hits_r1": int(h_r1),
            "hits_base": int(h_base),
            "hits_2b": int(hits_2b),
            "hits_1b": int(hits_1b),
            "promotes": int(prom),
            "upgrades": int(upg),
            "demotes": int(dem),
            "evictions": int(ev),
        }
        return True

    def _record_arq_swap(self, ck, vk):
        oU = (ck // E) * E
        scU = self.arq_score[oU:oU + E]
        resU = self.arq_res[oU:oU + E]
        ru = int(_np.count_nonzero(resU & (scU > self.arq_score[ck])))
        oD = (vk // E) * E
        scD = self.arq_score[oD:oD + E]
        resD = self.arq_res[oD:oD + E]
        rd = int(_np.count_nonzero(resD | (scD > self.arq_score[vk])))
        self.arq_swap_seq += 1
        self.arq_swaps.append((self.arq_swap_seq, ck, vk, ru, rd))

    def _commit_arq_swap(self, ck, vk, ov, st_i, was_pf=False):
        self.arq_res[vk] = False
        self.arq_hits[vk] = 0
        self.bits[vk] = 3
        if self.arq_init_res[vk]:
            self.arq_init_res[vk] = False
            if ov < 0:
                self.arq_init_ev_tp += 1
            else:
                self.arq_init_ev_px += 1
        self.arq_res[ck] = True
        self.arq_pstep[ck] = st_i
        self.bits[ck] = 4
        self.arq_promotes += 1
        if was_pf:
            self.arq_pf_promotes += 1
        self.arq_evictions += 1
        self._record_arq_swap(ck, vk)

    def _livemix_advance_pools(self, st_i, from_pf=False):
        changed = False
        res = self.arq_res
        sc = self.arq_score
        pstep = self.arq_pstep
        for pool in self._lm_pools:
            if pool["flight"] and st_i >= pool["hstep"]:
                pairs = pool["flight"]
                was_pf = pool["from_pf"]
                pool["flight"] = None
                pool["from_pf"] = False
                for ck, vk in pairs:
                    self._commit_arq_swap(ck, vk, pool["ov"], st_i, was_pf=was_pf)
                    changed = True
            if pool["flight"] is None and (from_pf or (st_i % pool["period"]) == 0):
                pmask = pool["pmask"]
                cold_idx = _np.flatnonzero((~res) & pmask & (self.arq_hits >= pool["admit_hits"]) & (sc >= pool["admit_sc"]))
                if cold_idx.size == 0:
                    continue
                warm_idx = _np.flatnonzero(res & pmask & ((st_i - pstep) >= pool["min_age"]))
                if warm_idx.size == 0:
                    continue
                max_b = pool["pf_batch"] if from_pf else 1
                if max_b == 1:
                    ck = int(cold_idx[int(_np.argmax(sc[cold_idx]))])
                    vk = int(warm_idx[int(_np.argmin(sc[warm_idx]))])
                    if float(sc[ck]) >= pool["hyst"] * float(sc[vk]):
                        pool["flight"] = [(ck, vk)]
                        pool["from_pf"] = from_pf
                        pool["hstep"] = st_i + pool["period"]
                else:
                    nb = min(max_b, cold_idx.size, warm_idx.size)
                    c_ord = cold_idx[_np.lexsort((cold_idx, -sc[cold_idx]))[:nb]]
                    w_ord = warm_idx[_np.lexsort((warm_idx, sc[warm_idx]))[:nb]]
                    batch = []
                    for bi in range(nb):
                        ck = int(c_ord[bi])
                        vk = int(w_ord[bi])
                        if float(sc[ck]) < pool["hyst"] * float(sc[vk]):
                            break
                        batch.append((ck, vk))
                    if batch:
                        pool["flight"] = batch
                        pool["from_pf"] = True
                        pool["hstep"] = st_i + max(pool["period"], 8 if len(batch) > 1 else pool["period"])
        if changed:
            self.arq_ver += 1

    def _livemix_on_prefill_chunk(self, c_arr, rows):
        if not self.arq_on or getattr(self, "arq_mode", "arq") != "livemix" or rows <= 0:
            return
        c_np = _np.frombuffer(c_arr, dtype=_np.uint32)
        if c_np.size != NM:
            return
        res = self.arq_res
        c_f = c_np.astype(_np.float64)
        self._arq_pfsum[0] += float(c_f[res].sum())
        self._arq_pfsum[1] += float(c_f.sum())
        self._arq_pfsum[2] += float((c_f[res] * self._arq_kl[res]).sum())
        self._arq_pfsum[3] += float((c_f * self._arq_kl).sum())
        if not getattr(self, "_lm_pf_on", True) or rows <= 16:
            return
        eff_steps = min(16.0, max(1.0, float(rows) / 96.0))
        wdec = float(self._arq_decay) ** eff_steps
        hscale = min(1.0, (4.0 * eff_steps) / float(rows))
        self.arq_score *= _np.float32(wdec)
        self.arq_score += (c_np.astype(_np.float32) * _np.float32(hscale)) * self._arq_whit
        self.arq_hits += c_np.astype(_np.int32)
        self.arq_step += int(round(eff_steps))
        self._livemix_advance_pools(self.arq_step, from_pf=True)

    def _arq_on_step(self, step_raws):
        if not self.arq_on or not step_raws:
            return
        if self._sync_arq_live_file():
            lbase = self._arq_lbase
            w2 = self._arq_w2
            kl = self._arq_kl
            b_np = _np.frombuffer(self.bits.tobytes(), dtype=_np.uint8)
            bb = float(self.arq_base_bpw)
            lut = _np.array([bb, 1.011, 2.005, 3.006, 4.007], dtype=_np.float64)
            span = max(4.007 - bb, 1e-6)
            for raw, kept in step_raws:
                if not kept:
                    continue
                arr = _np.frombuffer(raw, dtype="<u2").reshape(LAYERS, K)
                ks = (lbase + arr).ravel()
                eb = lut[_np.clip(b_np[ks], 0, 4)]
                frac = (eb - bb) / span
                item = (
                    float(frac.sum()), float(ks.size),
                    float(frac.sum()), float(ks.size),
                    0.0, 0.0,
                    float((w2[ks] * frac).sum()), float(w2[ks].sum()),
                    float((kl[ks] * frac).sum()), float(kl[ks].sum()),
                )
                ws = self._arq_wsum
                ts = self._arq_tsum
                if len(self._arq_win) >= self._arq_win_max:
                    old = self._arq_win.popleft()
                    for j in range(10):
                        ws[j] -= old[j]
                self._arq_win.append(item)
                for j in range(10):
                    ws[j] += item[j]
                    ts[j] += item[j]
            return
        self.arq_step += 1
        st_i = self.arq_step
        self.arq_score *= self._arq_decay

        lbase = self._arq_lbase
        res = self.arq_res
        is_tp = self._arq_is_tp
        w2 = self._arq_w2
        kl = self._arq_kl
        ks_list = []

        for raw, kept in step_raws:
            arr = _np.frombuffer(raw, dtype="<u2").reshape(LAYERS, K)
            ks = (lbase + arr).ravel()
            ks_list.append(ks)
            if kept:
                hm = res[ks]
                tp_m = is_tp[ks]
                px_m = ~tp_m
                item = (
                    float(hm.sum()), float(ks.size),
                    float((hm & tp_m).sum()), float(tp_m.sum()),
                    float((hm & px_m).sum()), float(px_m.sum()),
                    float(w2[ks[hm]].sum()), float(w2[ks].sum()),
                    float(kl[ks[hm]].sum()), float(kl[ks].sum()),
                )
                ws = self._arq_wsum
                ts = self._arq_tsum
                if len(self._arq_win) >= self._arq_win_max:
                    old = self._arq_win.popleft()
                    for j in range(10):
                        ws[j] -= old[j]
                self._arq_win.append(item)
                for j in range(10):
                    ws[j] += item[j]
                    ts[j] += item[j]

        ks_all = ks_list[0] if len(ks_list) == 1 else _np.concatenate(ks_list)
        _np.add.at(self.arq_score, ks_all, self._arq_whit[ks_all])
        _np.add.at(self.arq_hits, ks_all, 1)

        if getattr(self, "arq_mode", "arq") == "livemix":
            self._livemix_advance_pools(st_i, from_pf=False)
            return

        cold = ks_all[~res[ks_all]]
        if cold.size == 0:
            return
        cold = _np.unique(cold)
        cold = cold[(self.arq_score[cold] >= self._arq_admit_sc) & (self.arq_hits[cold] >= self._arq_admit_hits)]
        if cold.size == 0:
            return

        changed = False
        sc = self.arq_score
        pstep = self.arq_pstep
        for ov, pmask, _cap, prom, hyst, min_age in self._arq_pools:
            if st_i < min_age:
                continue
            pc = cold[pmask[cold]]
            if pc.size == 0:
                continue
            if pc.size > 1:
                pc = pc[_np.lexsort((pc, -sc[pc]))[:prom]]
            elig = _np.flatnonzero(res & pmask & ((st_i - pstep) >= min_age))
            if elig.size == 0:
                continue
            kv = min(pc.size, elig.size)
            if elig.size > kv:
                part = _np.argpartition(sc[elig], kv - 1)[:kv]
                cand_v = elig[part]
                vics = cand_v[_np.lexsort((cand_v, sc[cand_v]))]
            else:
                vics = elig[_np.lexsort((elig, sc[elig]))]
            for ci in range(kv):
                ck = int(pc[ci])
                vk = int(vics[ci])
                if float(sc[ck]) < hyst * float(sc[vk]):
                    break
                self._commit_arq_swap(ck, vk, ov, st_i)
                changed = True
        if changed:
            self.arq_ver += 1

    def _arq_summary(self):
        if not self.arq_on:
            return None
        self._sync_arq_live_file()
        ws = self._arq_wsum
        ts = self._arq_tsum
        use = ws if ws[1] > 0 else ts
        b0, db = self.arq_base_bpw, self.arq_add_bpw
        cnt_hr = (use[0] / use[1] * 100.0) if use[1] > 0 else None
        tp_hr = (use[2] / use[3] * 100.0) if use[3] > 0 else None
        px_hr = (use[4] / use[5] * 100.0) if use[5] > 0 else None
        w2_hr = (use[6] / use[7] * 100.0) if use[7] > 0 else None
        kl_hr = (use[8] / use[9] * 100.0) if use[9] > 0 else None
        tot_cnt_hr = (ts[0] / ts[1] * 100.0) if ts[1] > 0 else None
        tot_kl_hr = (ts[8] / ts[9] * 100.0) if ts[9] > 0 else None
        pfs = getattr(self, "_arq_pfsum", [0.0, 0.0, 0.0, 0.0])
        pf_cnt_hr = (pfs[0] / pfs[1] * 100.0) if pfs[1] > 0 else None
        pf_kl_hr = (pfs[2] / pfs[3] * 100.0) if pfs[3] > 0 else None
        if cnt_hr is None and pf_cnt_hr is not None:
            cnt_hr = pf_cnt_hr
            kl_hr = pf_kl_hr
        init_ev = self.arq_init_ev_tp + self.arq_init_ev_px
        tl_out = self._arq_live
        if tl_out:
            if tl_out.get("is_1234"):
                h2 = tl_out.get("hits_2b", 0)
                h1 = tl_out.get("hits_1b", 0)
                ht = tl_out["hits_r2"] + tl_out["hits_r1"] + h2 + h1
                if ht > 0:
                    tl_out = dict(
                        tl_out,
                        hit_4b_pct=round(100.0 * tl_out["hits_r2"] / ht, 2),
                        hit_3b_pct=round(100.0 * tl_out["hits_r1"] / ht, 2),
                        hit_2b_pct=round(100.0 * h2 / ht, 2),
                        hit_1b_pct=round(100.0 * h1 / ht, 2),
                        eng_count_bpw=round((4.007 * tl_out["hits_r2"] + 3.006 * tl_out["hits_r1"] + 2.005 * h2 + 1.011 * h1) / ht, 3),
                    )
            else:
                ht = tl_out["hits_r2"] + tl_out["hits_r1"] + tl_out["hits_base"]
                if ht > 0:
                    tl_out = dict(
                        tl_out,
                        hit_4b_pct=round(100.0 * tl_out["hits_r2"] / ht, 2),
                        hit_3b_pct=round(100.0 * tl_out["hits_r1"] / ht, 2),
                        hit_2b_pct=round(100.0 * tl_out["hits_base"] / ht, 2),
                        hit_1b_pct=0.0,
                        eng_count_bpw=round((4.007 * tl_out["hits_r2"] + 3.006 * tl_out["hits_r1"] + 2.005 * tl_out["hits_base"]) / ht, 3),
                    )
        return {
            "on": True,
            "mode": getattr(self, "arq_mode", "arq"),
            "ver": self.arq_ver,
            "swap_seq": self.arq_swap_seq,
            "steps": self.arq_step,
            "win_rows": len(self._arq_win),
            "base_bpw": b0,
            "b2_bpw": 2.005 if (tl_out and (tl_out.get("is_234") or tl_out.get("is_1234"))) else None,
            "mid_bpw": 3.006 if (tl_out and (tl_out.get("is_234") or tl_out.get("is_1234"))) else None,
            "hit_bpw": 4.007 if (tl_out and (tl_out.get("is_234") or tl_out.get("is_1234"))) else self.arq_hit_bpw,
            "n_resident": self.arq_init_total,
            "n_tp_resident": self.arq_init_tp_total,
            "n_pex_resident": self.arq_init_px_total,
            "promotes": self.arq_promotes,
            "pf_promotes": getattr(self, "arq_pf_promotes", 0),
            "init_evicted": init_ev,
            "init_turn_pct": round(100.0 * init_ev / max(self.arq_init_total, 1), 1),
            "tp_turn_pct": round(100.0 * self.arq_init_ev_tp / max(self.arq_init_tp_total, 1), 1),
            "pex_turn_pct": round(100.0 * self.arq_init_ev_px / max(self.arq_init_px_total, 1), 1),
            "count_hit_pct": round(cnt_hr, 2) if cnt_hr is not None else None,
            "count_bpw": round(b0 + db * cnt_hr / 100.0, 3) if cnt_hr is not None else None,
            "tp_hit_pct": round(tp_hr, 2) if tp_hr is not None else None,
            "pex_hit_pct": round(px_hr, 2) if px_hr is not None else None,
            "w2_hit_pct": round(w2_hr, 2) if w2_hr is not None else None,
            "w2_bpw": round(b0 + db * w2_hr / 100.0, 3) if w2_hr is not None else None,
            "kl_hit_pct": round(kl_hr, 2) if kl_hr is not None else None,
            "kl_bpw": round(b0 + db * kl_hr / 100.0, 3) if kl_hr is not None else None,
            "total_count_bpw": round(b0 + db * tot_cnt_hr / 100.0, 3) if tot_cnt_hr is not None else None,
            "total_kl_bpw": round(b0 + db * tot_kl_hr / 100.0, 3) if tot_kl_hr is not None else None,
            "pf_hit_pct": round(pf_cnt_hr, 2) if pf_cnt_hr is not None else None,
            "pf_count_bpw": round(b0 + db * pf_cnt_hr / 100.0, 3) if pf_cnt_hr is not None else None,
            "pf_kl_bpw": round(b0 + db * pf_kl_hr / 100.0, 3) if pf_kl_hr is not None else None,
            "is_234": bool(tl_out and tl_out.get("is_234")),
            "is_1234": bool(tl_out and tl_out.get("is_1234")),
            "hit_4b_pct": tl_out.get("hit_4b_pct") if tl_out else None,
            "hit_3b_pct": tl_out.get("hit_3b_pct") if tl_out else None,
            "hit_2b_pct": tl_out.get("hit_2b_pct") if tl_out else None,
            "hit_1b_pct": tl_out.get("hit_1b_pct") if tl_out else None,
            "eng_count_bpw": tl_out.get("eng_count_bpw") if tl_out else None,
            "tier_live": tl_out,
        }

    def _tp2_pack_b64(self):
        if _np is not None:
            tb = _np.frombuffer(self.tp2_bits.tobytes(), dtype=_np.uint8)
            nz = _np.flatnonzero(tb)
            if nz.size == 0:
                return ""
            words = (nz.astype(_np.uint32) | (tb[nz].astype(_np.uint32) << 24))
            return b64(words.tobytes())
        words = array("I", (i | (b << 24) for i, b in enumerate(self.tp2_bits) if b))
        return b64(words.tobytes()) if words else ""

    def arq_json(self, want_bits=True):
        with self.lock:
            if not self.arq_on:
                return {"on": False}
            r = self._arq_summary()
            r["tp2_seq"] = self.tp2_seq
            if want_bits:
                r["bits_pack"] = b64(_np.packbits(self.arq_res, bitorder="little").tobytes())
                if r.get("is_234") or r.get("is_1234"):
                    r["bits_u8"] = b64(self.bits.tobytes())
                    r["tp2_items"] = self._tp2_pack_b64()
            return r

    def on_tp2_promote(self, jid, lane, count, payload):
        with self.lock:
            jid = self.alias.get(jid, (jid,))[0]
            if count < 0:
                self.tp2_bits = array("B", bytes(NM))
                if self._arq_live is not None:
                    self._arq_live["n_tp2_4b"] = 0
                    self._arq_live["n_tp2_3b"] = 0
                self.tp2_seq += 1
                self.tp2_events.append((self.tp2_seq, self.seq, jid, 1, b""))
                self.arq_ver += 1
                self._sync_arq_live_file(force=True)
                return
            if count == 0 or len(payload) != count * 4:
                if len(payload) != max(0, count) * 4:
                    self.bad += 1
                return
            words = array("I"); words.frombytes(payload)
            for w in words:
                idx = w & 0xFFFFFF
                if idx >= NM:
                    continue
                tp2_b = (w >> 24) & 0x07
                eff_b = (w >> 28) & 0x0F
                self.tp2_bits[idx] = tp2_b
                if eff_b <= 4:
                    self.bits[idx] = eff_b
            if self._arq_live is not None:
                if _np is not None:
                    tb = _np.frombuffer(self.tp2_bits.tobytes(), dtype=_np.uint8)
                    bb = _np.frombuffer(self.bits.tobytes(), dtype=_np.uint8)
                    self._arq_live["n_tp2_4b"] = int((tb == 4).sum())
                    self._arq_live["n_tp2_3b"] = int((tb == 3).sum())
                    self._arq_live["n_4b"] = int((bb == 4).sum())
                    self._arq_live["n_3b"] = int((bb == 3).sum())
                    self._arq_live["n_2b"] = int((bb == 2).sum())
                    self._arq_live["n_1b"] = int((bb == 1).sum())
                    self.arq_res = (bb >= 2) if self._arq_live.get("base_bits") == 1 else (bb >= 3)
            self.tp2_seq += 1
            self.tp2_events.append((self.tp2_seq, self.seq, jid, 0, bytes(payload)))
            self.arq_ver += 1

    # ---- from the engine (the front's reader thread)
    def on_rows(self, jid, lane, R, payload):
        if R < 1 or len(payload) != R * (8 + ROW_BYTES):
            self.bad += 1; return
        t = int((time.time() - self.t0) * 1000)
        with self.lock:
            real = jid
            jid = self.alias.get(jid, (jid,))[0]      # a later part's rows are its reply's
            q = self.reqs.get(jid)
            arq_rows = [] if self.arq_on else None
            for r in range(R):
                pos, flags = struct.unpack_from("<ii", payload, r * 8)
                raw = payload[R * 8 + r * ROW_BYTES: R * 8 + (r + 1) * ROW_BYTES]
                ids = struct.unpack(f"<{LAYERS * K}H", raw)
                if max(ids) >= E:
                    self.bad += 1; continue
                kept = bool(flags & 1)
                draft1 = bool(flags & 2)
                if draft1:
                    if kept:
                        self.seq += 1
                        self.recent.append((self.seq, t, jid, lane, pos, 2, raw))
                    continue
                if arq_rows is not None:
                    arq_rows.append((raw, kept))
                if kept and r >= 1:      # row 0 is the token the step started from; a kept row after it is a draft the engine accepted
                    self.hits.setdefault(real, set()).add(pos)
                if kept:
                    d, i = self.dec, 0
                    for o in range(0, NM, E):
                        for _k in range(K):
                            d[o + ids[i]] += 1; i += 1
                    self.rows["decode"] += 1
                else:
                    self.rows["rejected"] += 1
                self.seq += 1
                self.recent.append((self.seq, t, jid, lane, pos, 1 if kept else 0, raw))
            if arq_rows:
                self._arq_on_step(arq_rows)
            if q is not None:
                q["lane"] = lane; q["steps"] += 1

    def on_chunk(self, jid, lane, rows, secs, payload):
        if rows < 1 or len(payload) != 8 + NM * 4:
            self.bad += 1; return
        pos, flags = struct.unpack_from("<ii", payload, 0)
        c = array("I"); c.frombytes(payload[8:])
        t = int((time.time() - self.t0) * 1000)
        with self.lock:
            p = self.pre
            for i, v in enumerate(c):
                if v:
                    p[i] += v
            if self.arq_on and getattr(self, "arq_mode", "arq") == "livemix":
                self._livemix_on_prefill_chunk(c, rows)
            self.rows["prompt"] += rows
            self.cseq += 1
            part = jid in self.alias      # a later part's prompt (the reply so far, from the cache but a few rows): not the request's prefill
            jid = self.alias.get(jid, (jid,))[0]
            self.chunks.append((self.cseq, t, round(secs * 1000, 1), jid, lane, pos, rows, bool(flags & 1), bytes(payload[8:])))
            q = None if part else self.reqs.get(jid)
            if q is not None:
                if q["state"] == "waiting":
                    q["state"], q["reused"] = "prefill", pos      # the first computed row's position = what came from the cache
                q["lane"] = lane; q["computed"] += rows; q["prefill_s"] += secs
                # when the segment ended on the front's clock (now_ms's) and its
                # speed: the panel runs the prefill's arc on from there at that speed (the 1 s poll's lateness taken out)
                q["chunk_at_ms"], q["chunk_rows"], q["chunk_ms"] = t, rows, round(secs * 1000, 1)

    def on_start(self, jid, lane, cached, n_prompt):
        """ the engine's XSTART: a lane starts the job's prompt, `cached` positions from the cache; the panel
        shows the request in prefill (its cached part and the arc) from here, not from the first segment's end"""
        t = int((time.time() - self.t0) * 1000)
        with self.lock:
            if jid in self.alias:      # a later part of a reply: not the request's prefill (as on_chunk)
                return
            q = self.reqs.get(jid)
            if q is not None and q["state"] == "waiting":
                q["state"], q["reused"], q["lane"], q["start_at_ms"] = "prefill", cached, lane, t
                if n_prompt > 0:
                    q["prompt"] = n_prompt

    def on_submit(self, jid, n_prompt, of=None, base=0, parts=False):
        """a job sent (the front calls it before the job's bytes go out, so that no event of the job comes first:
        review B19); parts: the reply may run in parts (k31_think), its end comes from on_final"""
        with self.lock:
            if of is not None:      # a later part of the reply of job `of`: the panel keeps one request
                if of in self.reqs:      # not for a request already dropped from the list: nothing would clear it
                    self.alias[jid] = (of, base)
                return
            self.reqs[jid] = {"job": jid, "lane": -1, "state": "waiting", "out": None, "prompt": n_prompt, "reused": None, "computed": 0,
                              "prefill_s": 0.0, "tokens": 0, "steps": 0, "reason": None, "t": time.time(), "t_done": None}
            if parts:
                self.reqs[jid]["parts"] = True
            self.req_ids.append(jid)
            while len(self.req_ids) > 32:
                # the oldest request that has ended goes first; a running one only when all 33 run
                old = next((j for j in self.req_ids if (self.reqs.get(j) or {}).get("state") in ("done", "error", None)), self.req_ids[0])
                self.req_ids.remove(old); self._forget(old)

    def _forget(self, old):      # a request off the list: its parts and their drafts with it (self.lock held)
        self.reqs.pop(old, None); self.hits.pop(old, None)
        for k in [k for k, v in self.alias.items() if v[0] == old]:
            del self.alias[k]
            self.hits.pop(k, None)

    def on_submit_failed(self, jid):      # the job's bytes did not go out: as if never sent
        with self.lock:
            if self.alias.pop(jid, None) is None and jid in self.reqs:
                try:
                    self.req_ids.remove(jid)
                except ValueError:
                    pass
                self._forget(jid)

    def parts(self, jid):      # the reply of job jid may run in parts: its end comes from on_final
        with self.lock:
            q = self.reqs.get(jid)
            if q is not None:
                q["parts"] = True

    def on_final(self, jid, reason, tokens):      # the end of a reply run in parts (R_STOP .. R_CONTEXT as the engine's)
        with self.lock:
            q = self.reqs.get(jid)
            if q is not None:
                q["state"], q["t_done"], q["tokens"] = "done" if reason != 3 else "error", time.time(), tokens
                q["reason"] = ("stop", "length", "cancel", "error", "context")[reason] if 0 <= reason < 5 else str(reason)
                if reason != 3:
                    self._avg_take(q)

    def _avg_take(self, q):      # (lock held) a request done: its decode and prefill for the averages
        td = q.get("t_dec")
        self.avg_hist.append((max(0, (q.get("tokens") or 0) - 1), (q["t_done"] - td) if td else 0.0, q.get("computed") or 0, q.get("prefill_s") or 0.0))

    def _avg(self, n=20):      # (lock held) the last n requests done: decode tokens / decode seconds, prompt rows / chunk seconds
        h = list(self.avg_hist)[-n:]
        dec = [x for x in h if x[0] > 0 and x[1] > 0]; pre = [x for x in h if x[2] > 0 and x[3] > 0]
        dt, ds = sum(x[0] for x in dec), sum(x[1] for x in dec); pt, ps = sum(x[2] for x in pre), sum(x[3] for x in pre)
        return {"n": len(h), "decode": round(dt / ds, 2) if ds > 0 else None, "prefill": round(pt / ps, 1) if ps > 0 else None,
                "decode_tokens": dt, "prefill_tokens": pt}

    def on_text(self, jid, kind, val="", g=None, n=None):
        """ the reply's text: reasoning -> thinking, content / tool_call -> answer; g: its token's index in the
        reply's context (the part's), n: the reply's tokens the client has got with this one (k31_openai n_out)"""
        out = "thinking" if kind == "reasoning" else "answer"
        # a tool call's text comes as it is written (k31_openai "call_text", its name first): the whole call at its
        # end adds nothing more
        text = val if isinstance(val, str) else ""
        with self.lock:
            real = jid
            jid = self.alias.get(jid, (jid,))[0]
            q = self.reqs.get(jid)
            if q is not None and q["out"] != out:
                if out == "answer" and q["out"] == "thinking":
                    # the thinking's tokens: the reply's tokens before the answer began. From the front's count
                    q["think_tokens"] = n - 1 if n is not None else q["tokens"]
                q["out"] = out
            if text:      # the token's position in the sequence: the prompt's tokens, then the reply's (token g at prompt + g)
                self.tseq += 1
                self.texts.append((self.tseq, int((time.time() - self.t0) * 1000), jid, out, text, q["prompt"] + g if q is not None and g is not None else None, real))

    def on_channel(self, jid, kind):      # (a caller without the text)
        self.on_text(jid, kind, "")

    def _page(self, buf, latest, after, mx):
        """ the records after `after` (the last mx when None), at most mx; seq = the last one returned
        (else `after`, or the newest when none was asked), more: some remain after it, latest: the newest, inst: this run's
        id. A cursor past the newest (a front started again) reads as None"""
        if after is not None and after > latest:
            after = None
        more = False
        if after is None:
            recs = list(islice(reversed(buf), mx))
            recs.reverse()
        else:
            # Each stream appends consecutive sequence numbers. Read from the nearer end of the ring.
            start = min(len(buf), max(0, after - buf[0][0] + 1)) if buf else 0
            tail = len(buf) - start
            take = min(tail, mx)
            more = tail > mx
            if not take:
                recs = []
            elif tail - take < start:
                recs = list(islice(reversed(buf), tail - take, tail))
                recs.reverse()
            else:
                recs = list(islice(buf, start, start + take))
        seq = recs[-1][0] if recs else (latest if after is None else after)
        return recs, {"seq": seq, "more": more, "latest": latest, "inst": self.inst}

    def text_json(self, after, mx):
        with self.lock:
            recs, head = self._page(self.texts, self.tseq, after, mx)
            return dict(head, records=[{"seq": a, "t": t, "job": j, "out": o, "text": x, "hit": ps is not None and ps in self.hits.get(rj, ())}
                                       for a, t, j, o, x, ps, rj in recs])

    def on_event(self, ty, a, b, jid, lane, t):      # PREFILLED 1, TOKEN 2, DONE 3, ERROR 4 (host/serve.h)
        with self.lock:
            if jid in self.alias:      # a later part of a reply: its tokens count on; its start and end are not the request's
                of, base = self.alias[jid]
                q = self.reqs.get(of)
                if q is not None:
                    if lane >= 0:
                        q["lane"] = lane
                    if ty == 2:
                        q["tokens"] = base + b + 1
                    if q["state"] in ("waiting", "prefill") and ty in (1, 2):
                        q["state"] = "decode"; q.setdefault("t_dec", time.time())
                return
            q = self.reqs.get(jid)
            if q is None:
                return
            if ty in (3, 4) and q.get("parts"):      # the front ends it (on_final)
                return
            if lane >= 0:
                q["lane"] = lane
            if ty == 1:
                q["state"], q["reused"], q["prompt"], q["prefill_wall_s"] = "decode", a, b, round(t, 3)
                q.setdefault("t_dec", time.time())
            elif ty == 2:
                q["tokens"] = b + 1
            elif ty in (3, 4):
                q["state"], q["t_done"] = "done" if ty == 3 else "error", time.time()
                if ty == 3:
                    q["reason"], q["tokens"], q["decode_s"] = ("stop", "length", "cancel", "error", "context")[a] if 0 <= a < 5 else str(a), b, round(t, 3)
                    self._avg_take(q)

    # ---- answers
    def _by_place(self, tot):
        out = [0] * (self.n_pex + 1)
        pl = self.place
        for i, v in enumerate(tot):
            if v:
                out[pl[i] + 1] += v
        return out

    @staticmethod
    def _read_usage(path):
        """a k31-usage file -> (rows, decode counts, prompt counts, its name)"""
        j = json.load(open(path))
        out = []
        for k in ("decode", "prompt"):
            v = array("Q"); v.frombytes(base64.b64decode((j.get("total") or {}).get(k) or ""))
            if len(v) != NM:
                raise ValueError("size")
            out.append(v)
        r = j.get("rows") or {}
        return {"decode": int(r.get("decode") or 0), "prompt": int(r.get("prompt") or 0)}, out[0], out[1], j.get("name") or ""

    def _since(self):
        """(rows, decode, prompt): the counts since the start, the learning data loaded at the start included (call under the lock)"""
        dec, pre = array("Q", self.dec0), array("Q", self.pre0)
        for i, x in enumerate(self.dec):
            if x:
                dec[i] += x
        for i, x in enumerate(self.pre):
            if x:
                pre[i] += x
        return {"decode": self.rows0["decode"] + self.rows["decode"], "prompt": self.rows0["prompt"] + self.rows["prompt"]}, dec, pre

    def usage(self, totals=True):
        """ + inst (this run's id, as the reads'); the sums by node kept until a row, a segment or the placement changes
        (were summed over the 164,864 counts at every read, the panel's every 2 s, under the lock)"""
        with self.lock:
            c = self.bp_cache
            if c is None or c[0] != self.seq or c[1] != self.cseq or c[2] is not self.place:
                c = self.bp_cache = (self.seq, self.cseq, self.place, self._by_place(self.dec), self._by_place(self.pre))
            r = {"layers": [1, LAYERS], "experts": E, "picks": K, "seq": self.seq, "chunk_seq": self.cseq, "rows": dict(self.rows), "inst": self.inst,
                 "by_place": {"decode": list(c[3]), "prompt": list(c[4])},
                 "since_unix": int(self.t0), "bad_events": self.bad,
                 "preloaded": {"name": self.usage0, "rows": dict(self.rows0)},      # the learning data loaded at the start
                 "epoch": self.uepoch, "counts_since_unix": int(self.t_counts), "reset": self.reset_rec}      # リセット
            if totals:
                r["total"] = {"decode": b64(self.dec.tobytes()), "prompt": b64(self.pre.tobytes())}
            return r

    def recent_json(self, after, mx, safter=None, pafter=None):
        with self.lock:
            first = self.recent[0][0] if self.recent else self.seq + 1
            dropped = max(0, first - 1 - after) if after is not None and after <= self.seq else 0
            recs, head = self._page(self.recent, self.seq, after, mx)
            out = {**head, "layers": [1, LAYERS], "dropped": dropped,
                   "records": [{"seq": s, "t": t, "job": j, "conv": ln, "pos": p, "kept": bool(k), "draft1": (k == 2), "ids": b64(raw)}
                               for s, t, j, ln, p, k, raw in recs]}
            if self.arq_on:
                out["swap_seq"] = self.arq_swap_seq
                if safter is not None and safter >= 0:
                    if safter > self.arq_swap_seq:
                        safter = self.arq_swap_seq
                    sfirst = self.arq_swaps[0][0] if self.arq_swaps else self.arq_swap_seq + 1
                    out["swap_dropped"] = max(0, sfirst - 1 - safter)
                    out["swaps"] = [[ck, vk, ru, rd] for s, ck, vk, ru, rd in self.arq_swaps if s > safter]
                out["tp2_seq"] = self.tp2_seq
                if pafter is not None and pafter >= 0:
                    if pafter > self.tp2_seq:
                        pafter = self.tp2_seq
                    pfirst = self.tp2_events[0][0] if self.tp2_events else self.tp2_seq + 1
                    out["tp2_dropped"] = max(0, pfirst - 1 - pafter)
                    out["tp2"] = [[at_s, j, rst, b64(pl)] for ps, at_s, j, rst, pl in self.tp2_events if ps > pafter]
            return out

    def recent_pack(self, after, mx, safter=None, pafter=None):
        with self.lock:
            first = self.recent[0][0] if self.recent else self.seq + 1
            dropped = max(0, first - 1 - after) if after is not None and after <= self.seq else 0
            recs, head = self._page(self.recent, self.seq, after, mx)
            out = {**head, "dropped": dropped,
                   "rows": [[s, j, int(k)] for s, _t, j, _ln, _p, k, _raw in recs]}
            kept_raws = [raw for _s, _t, _j, _ln, _p, k, raw in recs if k]
            if self.arq_on:
                out["swap_seq"] = self.arq_swap_seq
                if safter is not None and safter >= 0:
                    if safter > self.arq_swap_seq:
                        safter = self.arq_swap_seq
                    sfirst = self.arq_swaps[0][0] if self.arq_swaps else self.arq_swap_seq + 1
                    out["swap_dropped"] = max(0, sfirst - 1 - safter)
                    out["swaps"] = [[ck, vk, ru, rd] for s, ck, vk, ru, rd in self.arq_swaps if s > safter]
                out["tp2_seq"] = self.tp2_seq
                if pafter is not None and pafter >= 0:
                    if pafter > self.tp2_seq:
                        pafter = self.tp2_seq
                    pfirst = self.tp2_events[0][0] if self.tp2_events else self.tp2_seq + 1
                    out["tp2_dropped"] = max(0, pfirst - 1 - pafter)
                    out["tp2"] = [[at_s, j, rst, b64(pl)] for ps, at_s, j, rst, pl in self.tp2_events if ps > pafter]
        hb = json.dumps(out, separators=(",", ":")).encode("utf-8")
        pb = _pack_rows10(kept_raws)
        return struct.pack("<I", len(hb)) + hb + pb

    def prefill_json(self, after, mx):
        with self.lock:
            first = self.chunks[0][0] if self.chunks else self.cseq + 1
            dropped = max(0, first - 1 - after) if after is not None and after <= self.cseq else 0
            recs, head = self._page(self.chunks, self.cseq, after, mx)
            return {**head, "layers": [1, LAYERS], "experts": E, "dropped": dropped,
                    "records": [{"seq": s, "t": t, "ms": ms, "job": j, "conv": ln, "pos": p, "rows": n, "done": d, "counts": b64(raw)}
                                for s, t, ms, j, ln, p, n, d, raw in recs]}

    def placement(self, packed=False):
        with self.lock:
            r = {"name": self.map_name, "path": self.map_path, "error": self.map_error, "swapped": self.swapped, "layers": [1, LAYERS], "experts": E,
                 "pex": {"n": self.n_pex, "homes": self.homes}, "counts": self._counts(), "has_weights": self.weights is not None,
                 "placement": self.place_name,      # the placement in use ("" = the experts part's map)
                 "bits_from": self.bits_from, "mix": self.mix_name, "bits_error": self.bits_error,
                 "mix_unsaved": bool(getattr(self, "mix_unsaved", False))}
            if self.arq_on:
                r["arq"] = self._arq_summary()
                r["tp2_seq"] = self.tp2_seq
                r["tp2_items"] = self._tp2_pack_b64()
            fields = ("order", "base", "place", "bits")
            data = [getattr(self, field).tobytes() for field in fields]
        if not packed:
            return dict(r, **{field: b64(raw) for field, raw in zip(fields, data)})
        r["pack"] = 1
        head = json.dumps(r, separators=(",", ":")).encode("utf-8")
        head += b" " * (-len(head) % 4)
        return b"".join((struct.pack("<I", len(head)), head, *data))

    def progress(self, pool=None, engine=None, live=False):
        with self.lock:
            now = time.time()
            active = bool(engine and (engine.get("running") or engine.get("waiting")))
            active = active or any(q["state"] in ("waiting", "prefill", "decode") for q in self.reqs.values())
            timed = not live or active
            rq = []
            for jid in list(self.req_ids)[-16:]:
                q = self.reqs.get(jid)
                if q is None:
                    continue
                d = {k: v for k, v in q.items() if k not in ("t", "t_done", "t_dec")}
                if timed:
                    d["age_s"] = round(now - q["t"], 1)
                d["prefill_s"] = round(q["prefill_s"], 3)
                rq.append(d)
            r = {"requests": rq, "rows": dict(self.rows), "context": self.context, "avg": self._avg(), "usage_epoch": self.uepoch,
                 "inst": self.inst, "dseq": self.seq, "tseq": self.tseq, "cseq": self.cseq, "bseq": self.bx["seq"]}
            if timed:
                r["now_ms"] = int((now - self.t0) * 1000)
            if self.arq_on:
                r["arq"] = self._arq_summary()
                r["tp2_seq"] = self.tp2_seq
        if engine is not None:
            r["engine"] = engine
        if pool:
            r["pool"] = {k: pool.get(k) for k in ("block_positions", "pages", "free_pages", "shared_pages", "snapshots", "plans", "continued",
                                                 "shared", "new", "cold", "evicted_slots", "evicted_blocks", "reused_tokens", "prompt_tokens",
                                                 "snapshot_buffers", "points_on", "miss_shallow", "miss_deep", "miss_tokens", "branches",
                                                 "evicted_points", "park_fails")}
            # per session its points ([position, role, buffer]), the shared points with the
            # sessions on them, the last plans (kind continue / shallow / deep, the cached rows computed again)
            r["pool"]["convs"] = [{k: c.get(k) for k in ("id", "positions", "blocks", "shared_blocks", "prompt_end", "idle_plans", "active", "busy", "points")}
                                  for c in pool.get("convs", [])]
            r["pool"]["shared_points"] = pool.get("shared_points") or []
            r["pool"]["log"] = (pool.get("log") or [])[-32:]      # all the engine keeps: the panel's miss depth
        return r

    # ---- the schedule: the GPU split and the priority prompt while the engine runs
    def schedule(self, body=None):
        if self.sched_fn is None:
            return 404, {"error": "NoSchedule"}
        kw = {}
        if body is not None:
            ds, sp, pe, st, tp2 = body.get("decode_share"), body.get("short_prompt"), body.get("short_preempt"), body.get("spec_tree"), body.get("two_pass")
            top = self.context or (1 << 20)
            if (ds is not None and (type(ds) is not int or not 0 <= ds <= top)) or (sp is not None and (type(sp) is not int or not 0 <= sp <= top)) \
                    or (pe is not None and type(pe) is not bool) or (st is not None and st not in ("off", "on", "config", "auto")) \
                    or (tp2 is not None and type(tp2) is not bool) or (ds is not None and ds > 100):
                return 400, {"error": "BadValue", "why": f"decode_share 0..100, short_prompt 0..{top}, short_preempt true / false, spec_tree auto / config / on / off, two_pass true / false"}
            if ds is None and sp is None and pe is None and st is None and tp2 is None:
                return 400, {"error": "NothingToSet"}
            kw = {"share": ds, "short": sp, "preempt": pe, **({"spec_tree": st} if st is not None else {}), **({"two_pass": tp2} if tp2 is not None else {})}
        try:
            r = self.sched_fn(**kw)
        except ValueError:
            return 400, {"error": "BadValue"}
        except (OSError, ConnectionError, TimeoutError) as e:
            return 503, {"error": "EngineGone", "why": str(e)[:200]}
        if r is None or "now" not in r:
            return 404, {"error": "NoSchedule", "why": "this engine has no schedule while running (built before 2026-11-24)"}
        out = dict(r["now"])
        out["lanes"] = r.get("lanes", 0)
        if "start" in r:
            out["start"] = r["start"]
        return 200, out

    # ---- the re-sort by use
    def resort(self, basis="both", detail=False):
        if basis not in ("both", "decode", "prompt"):
            return 400, {"error": "BadBasis"}
        with self.lock:
            dec, pre, rows = array("Q", self.dec), array("Q", self.pre), dict(self.rows)
        use_d, use_p = basis != "prompt" and rows["decode"] > 0, basis != "decode" and rows["prompt"] > 0
        info = {"source": basis, "rows": rows["decode"], "prompt_rows": rows["prompt"], "decode_used": use_d, "prompt_used": use_p}
        if not self.n_pex:
            return 412, {"error": "NoPex", "why": "the front has no placement (--pex-map)", "basis": info}
        if not use_d and not use_p:
            return 412, {"error": "NoUsage", "why": "no rows of that source yet", "basis": info}
        wd, wp = (0.7, 0.3) if use_d and use_p else ((1.0, 0.0) if use_d else (0.0, 1.0))
        n, place = self.n_pex, self.place
        tgt = array("b", place); order = array("H", bytes(2 * NM)); wts = array("f", bytes(4 * NM))
        moved = layers = 0
        before = after = 0.0
        for L in range(LAYERS):
            o = L * E
            sd, sp = sum(dec[o:o + E]), sum(pre[o:o + E])
            sc = [(wd * dec[o + e] / sd if wd and sd else 0.0) + (wp * pre[o + e] / sp if wp and sp else 0.0) for e in range(E)]
            pk = [(dec[o + e] if use_d else 0) + (pre[o + e] if use_p else 0) for e in range(E)]
            tp = sorted((e for e in range(E) if place[o + e] < 0), key=lambda e: (sc[e], -self.order[o + e]))      # the coldest first
            px = sorted((e for e in range(E) if place[o + e] >= 0), key=lambda e: (-sc[e], self.order[o + e]))    # the hottest first
            before += sum(sc[e] for e in px)
            k = 0
            while k < min(len(tp), len(px)) and sc[px[k]] > MARGIN * sc[tp[k]] and pk[px[k]] >= MIN_PICKS:
                k += 1
            if k:
                layers += 1; moved += k
                free, load = [0] * n, [0.0] * n
                for e in px[:k]:
                    free[place[o + e]] += 1; tgt[o + e] = -1
                for e in px[k:]:
                    load[place[o + e]] += sc[e]
                for e in reversed(tp[:k]):                   # the heaviest of those going out first, to the lightest node with room
                    p = min((q for q in range(n) if free[q] > 0), key=lambda q: (load[q], q))
                    free[p] -= 1; load[p] += sc[e]; tgt[o + e] = p
            hot = lambda e: (-sc[e], self.order[o + e])
            a = sorted((e for e in range(E) if tgt[o + e] < 0), key=hot)
            b = sorted((e for e in range(E) if tgt[o + e] >= 0), key=hot)
            for i, e in enumerate(a + b):
                order[o + e] = i
            after += sum(sc[e] for e in b)
            for e in range(E):
                wts[o + e] = sc[e]
        pairs = []                               # (engine layer, node, a on that node, b on TP): a b takes the place an a of its node frees
        for L in range(LAYERS):
            o = L * E
            for q in range(n):
                As = [e for e in range(E) if place[o + e] == q and tgt[o + e] < 0]
                Bs = [e for e in range(E) if place[o + e] < 0 and tgt[o + e] == q]
                pairs.extend((L + 1, q, a_, b_) for a_, b_ in zip(As, Bs))
        r = {"changed": moved * 2, "to_tp": moved, "to_pex": moved, "layers": layers, "est_ms": None, "applied": False,
             "pex_share": {"before": round(before / LAYERS * 100, 2), "after": round(after / LAYERS * 100, 2)},
             "basis": info, "rule": {"margin": MARGIN, "min_picks": MIN_PICKS, "decode_weight": wd, "prompt_weight": wp}}
        if detail:
            r["target_place"], r["target_order"] = b64(tgt.tobytes()), b64(order.tobytes())
        return 200, r, (tgt, order, wts, dec, pre, rows, pairs)

    # ---- the exchange while running: the re-sort's pairs to the engine, then this side's placement follows
    def swap_start(self, basis):
        if self.swap_fn is None:
            return 400, {"error": "NoSwap", "why": "this engine reads the placement at its start: save the allocation and start with its map"}
        with self.lock:
            if self.sw["state"] in ("waiting", "running"):
                return 409, {"error": "Busy", "why": "an exchange is under way"}
        res = self.resort(basis)
        if res[0] != 200:
            return res[0], res[1]
        est, (tgt, order, wts, _d, _p, _r, pairs) = res[1], res[2]
        if not pairs:
            return 412, dict(est, error="NothingToMove")
        with self.lock:
            self.sw.update(seq=self.sw["seq"] + 1, state="waiting", done=0, pairs=len(pairs), ms=0, error="", moved=0)
        threading.Thread(target=self._swap_run, args=(pairs, tgt, order, wts), daemon=True).start()
        return 200, dict(est, applied=True, swap={"seq": self.sw["seq"], "state": "waiting"})

    def _swap_run(self, pairs, tgt, order, wts):
        def progress(done, total, secs, state):
            with self.lock:
                self.sw.update(state="running" if state == 0 else self.sw["state"], done=done if state != 2 else 0, pairs=total, ms=int(secs * 1000))
        try:
            state, val = self.swap_fn(pairs, progress)
        except Exception as e:                   # the engine went away without its last word, or the wire broke
            with self.lock:
                self.sw.update(state="failed", error=(f"the engine went away during the exchange, after about {self.sw['done']} of {len(pairs)} pairs "
                                                      f"({type(e).__name__}: {e}); start the engine and the PEX daemons again (they start with the map on disk)")[:400])
            return
        with self.lock:
            if state == 1:
                self.place, self.order, self.weights = tgt, order, wts
                self.base = array("f", (w * K for w in wts))
                self.map_name, self.map_path, self.swapped = time.strftime("swap-%Y%m%d-%H%M%S"), "", True
                self.sw.update(state="done", moved=2 * len(pairs))
            elif state == 3:                     # the PEX node or a rank could not, part-way: every rank stops (host/serve.h)
                self.sw.update(state="failed", error=f"the exchange failed after {val} of {len(pairs)} pairs and the engine stopped; "
                                                     "start the engine and the PEX daemons again (they start with the map on disk)")
            else:
                self.sw.update(state="failed", error=f"the engine refused the exchange (code {val}); nothing changed")

    # ---- allocations (saved placements)
    def _adir(self, sub="allocs", make=True):
        """ made only by a save (make): a GET reads, it writes nothing"""
        if not self.dir:
            raise OSError("no panel directory (--panel-dir)")
        d = os.path.join(self.dir, sub)
        if make:
            os.makedirs(d, exist_ok=True)
        return d

    def _write(self, path, data):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def alloc_save(self, req):
        name, note, basis = req.get("name", ""), str(req.get("note", ""))[:500], req.get("basis", "both")
        if not isinstance(name, str) or not NAME_RE.match(name):
            return 400, {"error": "BadRequest", "why": "name"}
        try:
            d = self._adir()
        except OSError as e:
            return 500, {"error": "Failed", "why": str(e)}
        if any(f.lower() == (name + ".json").lower() for f in os.listdir(d)) and not req.get("replace"):
            return 409, {"error": "Exists"}
        if req.get("engine"):                    # the placement the engine has loaded, as it is
            tgt, order = self.place, self.order
            wts = self.weights if self.weights is not None else array("f", bytes(4 * NM))
            with self.lock:
                dec, pre, rows = array("Q", self.dec), array("Q", self.pre), dict(self.rows)
            src, moved, share = "engine", 0, None
        else:                                    # a re-sort by the use so far (computed again here, as Expert Atlas's apply)
            res = self.resort(basis)
            if res[0] != 200:
                return res[0], res[1]
            tgt, order, wts, dec, pre, rows = res[2][:6]
            src, moved, share = "optimise", res[1]["changed"], res[1]["pex_share"]
        now = int(time.time())
        doc = {"format": "k31-expert-alloc", "version": 1, "name": name, "saved_unix": now, "source": src, "basis": basis if src == "optimise" else "",
               "note": note, "first_layer": 1, "layers": LAYERS, "experts": E, "from": self.map_name, "moved": moved, "pex_share": share,
               "pex": {"n": self.n_pex, "homes": self.homes}, "place": b64(tgt.tobytes()), "order": b64(order.tobytes()),
               "weights": b64(wts.tobytes()),
               "usage": {"rows": rows, "total": {"decode": b64(dec.tobytes()), "prompt": b64(pre.tobytes())}}}
        try:
            self._write(os.path.join(d, name + ".json"), json.dumps(doc).encode())
            pm = b"PEXMAP1\0" + struct.pack(f"<i{self.n_pex}i", self.n_pex, *self.homes) + bytes([255]) * E + tgt.tobytes()
            self._write(os.path.join(d, name + ".pexmap"), pm)
            self._write(os.path.join(d, name + ".pexmap.w.f32"), bytes(4 * E) + wts.tobytes())
        except OSError as e:
            return 500, {"error": "Failed", "why": str(e)}
        if src == "engine":                      # the file now holds what the engine runs
            self.map_name, self.map_path, self.swapped = name + ".pexmap", os.path.join(d, name + ".pexmap"), False
        return 200, {"saved": name, "moved": moved, "map": os.path.join(d, name + ".pexmap")}

    # ---- the counts kept over runs and a new choice of the experts in MXFP4
    def usage_save(self, body=None):
        """        the learning data loaded at the start plus this run's counts to <panel dir>/usage/<name>.json under a new name (a
        name already there is not written over). The stop writes nothing (was this run's counts at every stop)"""
        body = body if isinstance(body, dict) else {}
        name, note = body.get("name"), body.get("note") or ""
        if not isinstance(name, str) or not NAME_RE.match(name) or not isinstance(note, str):
            return 400, {"error": "BadName", "why": "name: letters, digits, . _ - (64 at most)"}
        with self.lock:
            rows, dec, pre = self._since()
            run = dict(self.rows)
            frm, frm_rows, since, rst = self.usage0, dict(self.rows0), int(self.t_counts), self.reset_rec
        if not rows["decode"] and not rows["prompt"]:
            return 409, {"error": "NoCounts", "why": "no counts: nothing loaded at the start and none since"}
        try:
            path = os.path.join(self._adir("usage"), name + ".json")
            if os.path.exists(path):
                return 409, {"error": "Exists", "why": f"{name} is there already"}
            doc = {"format": "k31-usage", "version": 1, "name": name, "kind": "learn", "note": note[:200], "saved_unix": int(time.time()),
                   "from": frm, "from_rows": frm_rows, "run": {"since_unix": since, "rows": run},
                   "reset": {k: rst[k] for k in ("scope", "unix")} if rst else None,      # run.since_unix: the last リセット's
                   "mix": self.mix_name, "layers": [1, LAYERS], "experts": E, "rows": rows,
                   "total": {"decode": b64(dec.tobytes()), "prompt": b64(pre.tobytes())}}
            self._write(path, json.dumps(doc).encode())
        except OSError as e:
            return 500, {"error": "Failed", "why": str(e)}
        return 200, {"saved": name, "rows": rows, "from": frm}

    def usage_reset(self, body=None):
        """ the counts begun again from 0, in the front's memory only (nothing is
        written, no file moved): scope run = this run's counts (the learning data loaded at the start kept), all = that
        learning data too (as a start with none). The ring's order, expert最適化 and 学習データ保存 read the counts from
        here on. Kept: what the set in use was chosen by (mix_data, 保存's record), the newest rows and prompt segments (the
        lights, 4 bit の選択 Now) and the requests"""
        body = body if isinstance(body, dict) else {}
        scope = body.get("scope", "run")
        if scope not in ("run", "all"):
            return 400, {"error": "BadScope", "why": "scope: run | all"}
        now = time.time()
        with self.lock:
            was = {"run": dict(self.rows), "learn": self.usage0, "learn_rows": dict(self.rows0)}
            self.dec = array("Q", bytes(8 * NM)); self.pre = array("Q", bytes(8 * NM))
            self.rows = {"decode": 0, "prompt": 0, "rejected": 0}
            if self.arq_on:
                self._arq_tsum = [0.0] * 10
                self._arq_pfsum = [0.0] * 4
            if scope == "all":
                self.dec0, self.pre0 = array("Q", bytes(8 * NM)), array("Q", bytes(8 * NM))
                self.rows0, self.usage0, self.learn_error = {"decode": 0, "prompt": 0}, "", ""
            self.bp_cache = None      # the sums by node (kept by seq, which a reset does not move)
            self.t_counts = now; self.uepoch += 1
            self.reset_rec = {"scope": scope, "unix": int(now), "epoch": self.uepoch, "was": was}
            return 200, dict(self.reset_rec)

    def learn(self, live=False):
        """ the learning data loaded at the start (the launcher's LEARN; none: zeros): the ring's order adds this
        run's counts to it. live is not read any more (every saved run was summed, this run's own file left out).
        Read under the lock (a リセット (all) changes it: new arrays, never written in place, so they are encoded after it)"""
        with self.lock:
            name, err, rows, ep, rst, d0, p0 = self.usage0, self.learn_error, dict(self.rows0), self.uepoch, self.reset_rec, self.dec0, self.pre0
        return {"name": name, "error": err, "rows": rows, "runs": [{"name": name, "rows": rows}] if name else [],
                "epoch": ep, "reset": rst,      # the last リセット (was.learn: the learning data it took off)
                "total": {"decode": b64(d0.tobytes()), "prompt": b64(p0.tobytes())}}

    def mixsel(self, body):
        """a new choice of the experts in MXFP4 (k31_mix.py select --like the set in use): the counts, a decode row 0.7 and a
        prompt row 0.3 (basis), from the learning data, this run or both; the most scored taken while their place
        (TP all ranks together, every Pendant) has room for as many as the set in use has there; room left (experts never
        counted) kept by the set in use's own, then by the number"""
        # the counts since the start (the learning data loaded at the start included, _since); "from" is not read
        src, basis = "run", body.get("basis", "both")
        # set: a set saved in <panel dir>/mixes by name instead of a new choice (e.g. back to the
        # set of before); it must have as many MXFP4 on each place as now (and, live, the same layers of one form)
        target = body.get("set") or ""
        if basis not in ("both", "decode", "prompt") or \
                (target and not (isinstance(target, str) and NAME_RE.match(target))):
            return 400, {"error": "BadRequest"}
        if self.bits_from != "mix" or not self.mix_rec:
            return 409, {"error": "NoMix", "why": "the engine runs no mixed set"}
        wd, wp = {"both": (0.7, 0.3), "decode": (1.0, 0.0), "prompt": (0.0, 1.0)}[basis]
        with self.lock:
            rows_s, dec_s, pre_s = self._since()
        arrs = [(dec_s, pre_s)]
        # a weight a row, not a share a source: a decode row 0.7, a prompt row 0.3 (a source's share weighed 45 smoke
        # rows of decode as much as 337,665 rows of prompt). Every layer has 16 picks a row, so the layers compare
        sc = [0.0] * NM
        for dec, pre in arrs:
            for a, w in ((dec, wd), (pre, wp)):
                if not w:
                    continue
                for i, x in enumerate(a):
                    if x:
                        sc[i] += w * x
        tot = sum(sc)
        if not tot and not target:
            return 409, {"error": "NoUsage", "why": "no counts since the start (or the last reset)"}
        old, pl = self.bits, self.place
        live = self.bitswap_fn is not None
        key = lambda i: "tp" if pl[i] < 0 else "p%d" % pl[i]
        grp = lambda i: (i // E, key(i))
        n4, nall = {}, {}
        for i in range(NM):
            g = grp(i); nall[g] = nall.get(g, 0) + 1
            if old[i] == 4:
                n4[g] = n4.get(g, 0) + 1
        free = lambda i: not live or 0 < n4.get(grp(i), 0) < nall[grp(i)]
        new = choose_bits(sc, old, pl, live)
        tdoc = None
        if target:
            try:
                d = self._adir("mixes", make=False)
                tb = open(os.path.join(d, target + ".u8"), "rb").read()
                tdoc = json.load(open(os.path.join(d, target + ".json")))
            except (OSError, ValueError):
                return 404, {"error": "NoSuchSet", "why": f"{target} is not in the panel's mixes"}
            if len(tb) != 93 * E or any(v > 1 for v in tb) or any(tb[:E]):
                return 400, {"error": "BadSet", "why": "not a K31_XMIX u8"}
            new = bytearray(tb[E:])
            c_old, c_new = {}, {}
            for i in range(NM):
                c_old[key(i)] = c_old.get(key(i), 0) + (old[i] == 4)
                c_new[key(i)] = c_new.get(key(i), 0) + new[i]
            if c_old != c_new:
                return 409, {"error": "Places", "why": f"MXFP4 a place: now {c_old}, the set {c_new}"}
            if live:
                g4 = {}
                for i in range(NM):
                    g4[grp(i)] = g4.get(grp(i), 0) + new[i]
                    if not free(i) and new[i] != (old[i] == 4):
                        return 409, {"error": "NotLive", "why": f"layer {i // E + 1} on {key(i)} holds one form: it cannot change while running"}
                if any(0 < n4.get(g, 0) < nall[g] and not 0 < g4.get(g, 0) < nall[g] for g in nall):
                    return 409, {"error": "NotLive", "why": "a layer would be left with one form"}
        up = sum(1 for i in range(NM) if new[i] and old[i] != 4)
        down = sum(1 for i in range(NM) if not new[i] and old[i] == 4)
        before = sum(sc[i] for i in range(NM) if old[i] == 4) / tot if tot else 0.0
        after = sum(sc[i] for i in range(NM) if new[i]) / tot if tot else 0.0
        layers = sum(1 for L in range(LAYERS) if any(bool(new[L * E + e]) != (old[L * E + e] == 4) for e in range(E)))
        u8 = bytes(E) + bytes(new)
        sha = hashlib.sha256(u8).hexdigest()
        n = sum(new)
        name = target or "mix-%d-%s" % (n, sha[:8])
        r = {"from": src, "basis": basis, "like": self.mix_name, "n_mx": n, "up": up, "down": down, "layers": layers,
             "share_before": round(before * 100, 2), "share_after": round(after * 100, 2),
             "bpw_before": round(3 + before, 3), "bpw_after": round(3 + after, 3), "name": name, "same": up == 0 and down == 0}
        r["live"] = live
        apply = bool(body.get("apply"))
        if apply:
            if not live:
                return 409, {"error": "NoBitSwap", "why": "this engine reads the bits at its start"}
            if r["same"]:
                return 409, {"error": "Same", "why": "nothing to exchange"}
            # expect: the name of the
            # choice the panel showed; the counts may have grown since, and then the choice is told again and nothing is exchanged
            expect = body.get("expect")
            if expect is not None and expect != name:
                return 409, {"error": "Changed", "why": "the counts changed since the choice was shown", "est": r}
            with self.lock:
                if self.bx["state"] in ("preparing", "waiting", "running"):
                    return 409, {"error": "Busy", "why": "a bit exchange is running"}
                # not while a request waits or computes (the engine
                # still starts an exchange only when no job runs and holds new ones meanwhile, host/serve.h BITS)
                if any(q.get("state") in ("waiting", "prefill", "decode") for q in self.reqs.values()):
                    return 409, {"error": "Inference", "why": "推論中は最適化できません"}
        source = {"kind": "set", "like": self.mix_name} if target else \
            {"kind": "optimise", "from": ([self.usage0] if self.usage0 else []) + ["since the start " + time.strftime("%Y%m%d-%H%M%S", time.localtime(self.t0))],
             "rows": rows_s, "decode": wd, "prompt": wp, "like": self.mix_name, "made_by": "panel", "made_unix": int(time.time())}
        data = (rows_s, dec_s, pre_s, self.usage0)      # the counts this choice was made by
        with self.lock:      # the last choice: 保存 with est names it for a start (an engine that cannot swap)
            self.last_est = (bytes(new), source, after, data)
        if not apply:
            if body.get("save") and not r["same"] and not target:      # (the API of before: saved under the sha's name)
                try:
                    self._mix_write(name, *self._mix_doc(new, name, source, after))
                except (OSError, ValueError) as e:
                    return 500, {"error": "Failed", "why": str(e)}
                r["saved"] = name
            return 200, r
        # the pairs: on each place, every expert that goes up with one that goes down, of the same layer where there is one;
        # in the engine's order (host/bits.cpp bits_batches: Lu, place, u, Ld, d), which the panel's sweep follows
        ups, downs = {}, {}
        for i in range(NM):
            if new[i] and old[i] != 4:
                ups.setdefault(pl[i], []).append(i)
            elif not new[i] and old[i] == 4:
                downs.setdefault(pl[i], []).append(i)
        pairs = []
        for p in sorted(set(ups) | set(downs)):
            U, D = ups.get(p, []), downs.get(p, [])
            if len(U) != len(D):
                return 500, {"error": "Unbalanced", "why": f"place {p}: {len(U)} up, {len(D)} down"}
            dl = {}
            for i in D:
                dl.setdefault(i // E, []).append(i)
            rest = []
            for i in U:
                q = dl.get(i // E)
                if q:
                    pairs.append((p, i // E + 1, i % E, i // E + 1, q.pop(0) % E))
                else:
                    rest.append(i)
            left = sorted(i for q in dl.values() for i in q)
            for i, j in zip(rest, left):
                pairs.append((p, i // E + 1, i % E, j // E + 1, j % E))
        pairs.sort(key=lambda q: (q[1], q[0], q[2], q[3], q[4]))
        with self.lock:
            # preparing until the engine's first word: its
            # plan (every node's index and file headers, the Pendants' checks, the read buffers) comes first, a second or so
            self.bx.update(seq=self.bx["seq"] + 1, state="preparing", done=0, pairs=len(pairs), secs=0.0, error="", name=target, **{"from": self.mix_name})
            seq = self.bx["seq"]
            self.bx_pairs = [list(q) for q in pairs]      # a page opened meanwhile asks for them (GET /v1/experts/bitswap?pairs=1)
        threading.Thread(target=self._bits_run, args=(pairs, bytes(new), target, source, after, seq, None if target else data), daemon=True).start()
        r["applied"] = True
        r["bitswap"] = {"seq": seq, "state": "preparing", "pairs": len(pairs)}
        r["pairs"] = [list(q) for q in pairs]
        return 200, r

    def _bits_run(self, pairs, new, target, source, share, seq, data=None):
        def progress(done, n, secs, state):      # the first event comes when the engine begins (no job running)
            with self.lock:
                if self.bx["seq"] == seq:
                    self.bx.update(done=done, pairs=n, secs=round(secs, 1), state="running" if state == 0 else self.bx["state"])
        try:
            state, val = self.bitswap_fn(pairs, progress)
        except Exception as e:      # the engine went away (or never answered)
            with self.lock:
                self.bx.update(state="failed", error=str(e)[:200])
            return
        with self.lock:
            if state == 1:
                self.bits = array("B", (4 if v else 3 for v in new))
                self.bits_from, self.mix_name, self.mix_src, self.mix_share = "mix", target, source, share
                self.mix_unsaved = not target      # an optimisation is not saved by itself: 保存 names it
                if target:      # a saved set: its own optimisation data, if it has one
                    self.mix_data = None
                    for d in ("mixes",):
                        try:
                            r_, d_, p_, n_ = self._read_usage(os.path.join(self._adir(d, make=False), target + ".usage"))
                            self.mix_data = (r_, d_, p_, n_)
                        except (OSError, ValueError, TypeError, KeyError):
                            pass
                else:
                    self.mix_data = data
                self.bx.update(state="done", swapped=True)
            elif state == 2:
                self.bx.update(state="refused", error="code %d" % val)
            else:
                self.bx.update(state="failed", error="the engine stopped after %d pairs" % val)

    # ---- a set to <panel dir>/mixes
    def _mix_doc(self, new, name, source, share=None):
        m = self.mix_rec or {}
        nodes = {}
        for i in range(NM):
            if new[i]:
                k = "tp" if self.place[i] < 0 else "p%d" % self.place[i]
                nodes.setdefault(k, {"mx": 0})["mx"] += 1
        xb = int(m.get("extra_bytes_an_expert") or 0)
        for v in nodes.values():
            v["extra_bytes"] = v["mx"] * xb
        if "tp" in nodes:
            nodes["tp"]["extra_bytes_a_rank"] = nodes["tp"]["extra_bytes"] // 8
        u8 = bytes(E) + bytes(new)
        doc = {"schema": 1, "name": name, "kind": "mix", "base": m.get("base"), "mx": m.get("mx"), "aid": m.get("aid"), "n_mx": sum(new),
               "sha256": hashlib.sha256(u8).hexdigest(), "extra_bytes_an_expert": xb, "nodes": nodes,
               "layers_mixed": sum(1 for L in range(LAYERS) if 0 < sum(new[L * E:(L + 1) * E]) < E), "source": source}
        if share is not None:
            doc["usage_share"] = round(share, 4)
        return u8, doc

    def _mix_write(self, name, u8, doc):
        d = self._adir("mixes")
        pu, pj = os.path.join(d, name + ".u8"), os.path.join(d, name + ".json")
        if os.path.exists(pu):
            if open(pu, "rb").read() == u8:
                return False      # the same set under that name: nothing to write
            raise ValueError(f"{name} is another set already")
        self._write(pu, u8)
        self._write(pj, (json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode())
        return True

    def place_plan(self, body):
        """ {target: % of the picks on the Pendants, save?, name?, note?}: a placement
        by tools/k31_place.compute on the counts since the start (a decode row 0.7, a prompt row 0.3), from the placement in
        use, against the experts part's map; its first table: as many MXFP4 on each place as now, chosen as expert最適化
        chooses (a start with it and an optimisation at once change nothing). save: <panel dir>/placements/<name>.json + .map
        and the table <panel dir>/mixes/<name>.cd (+ .usage: these counts); the launcher lists them at the start"""
        import k31_place as K
        t, name, note = body.get("target"), body.get("name", ""), body.get("note", "")
        save = bool(body.get("save"))
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not 1 <= t <= 99 or not isinstance(note, str) or len(note) > 200 or \
                (save and not (isinstance(name, str) and NAME_RE.match(name))):
            return 400, {"error": "BadRequest"}
        if not self.n_pex:
            return 412, {"error": "NoPex", "why": "the engine has no Pendants"}
        if self.bits_from != "mix" or not self.mix_rec:
            return 409, {"error": "NoMix", "why": "a placement goes with a mixed set (an EXL3-3 part and an MXFP4 part)"}
        with self.lock:
            rows_s, dec_s, pre_s = self._since()
            old, cur_flat, base_flat = array("B", self.bits), array("b", self.place), array("b", self.base_place)
        sc = [0.0] * E + [0.7 * dec_s[i] + 0.3 * pre_s[i] for i in range(NM)]
        if not any(sc):
            return 409, {"error": "NoUsage", "why": "no counts since the start"}
        n = self.n_pex
        grid = lambda f: [[-1] * E] + [list(f[L * E:(L + 1) * E]) for L in range(LAYERS)]
        base, cur = grid(base_flat), grid(cur_flat)
        try:
            own, st = K.compute(base, cur, sc, t / 100.0, n)
            arr = K.arrivals(base, own, n)
        except ValueError as e:
            return 409, {"error": "Placement", "why": str(e)}
        new_flat = array("b", [own[L][e] for L in range(1, 93) for e in range(E)])
        key = lambda pl, i: "tp" if pl[i] < 0 else "p%d" % pl[i]
        room = {}
        for i in range(NM):
            if old[i] == 4:
                room[key(cur_flat, i)] = room.get(key(cur_flat, i), 0) + 1
        s0 = sc[E:]
        plain = bytearray(NM)
        for i in sorted(range(NM), key=lambda i: (-s0[i], i)):
            k = key(new_flat, i)
            if room.get(k, 0) > 0:
                room[k] -= 1; plain[i] = 1
        tab = plain
        for _ in range(6):
            nxt = choose_bits(s0, [4 if v else 3 for v in tab], new_flat, True)
            if nxt == tab:
                break
            tab = nxt
        tot = sum(s0)
        b4 = (sum(s0[i] for i in range(NM) if old[i] == 4) / tot, sum(s0[i] for i in range(NM) if tab[i]) / tot)
        moved_now = sum(1 for i in range(NM) if (new_flat[i] >= 0) != (cur_flat[i] >= 0))
        pc = lambda v: round(v * 100, 2) if v is not None else None
        sh_now = K.shares(cur, sc)
        sh_now = [x for x in sh_now if x is not None]
        r = {"target": t, "share_now": pc(sum(sh_now) / len(sh_now)) if sh_now else None, "share_after": pc(st["share"]["after"]),
             "share_min": pc(st["share"]["after_min"]), "share_max": pc(st["share"]["after_max"]),
             "reach_min": pc(sum(st["reach_min"]) / len(st["reach_min"])) if st["reach_min"] else None,
             "reach_max": pc(sum(st["reach_max"]) / len(st["reach_max"])) if st["reach_max"] else None,
             "unreachable": st["unreachable"], "moved_now": moved_now, "to_tp": len(arr["tp"]), "to_pendant": sum(len(arr[p]) for p in range(n)),
             "to_each_pendant": [len(arr[p]) for p in range(n)], "layers": sum(1 for L in range(1, 93) if own[L] != cur[L]),
             "balance": round(st["balance_worst"], 3) if st["balance_worst"] else None, "picks4_now": pc(b4[0]), "picks4_after": pc(b4[1]),
             "rows": rows_s, "placement_now": self.place_name, "place": b64(new_flat.tobytes())}
        if not save:
            return 200, r
        m = self.mix_rec
        mb = K.map_bytes(n, self.homes, own)
        msha = hashlib.sha256(mb).hexdigest()
        tname = name + ".cd"
        u8 = bytes(E) + bytes(tab)
        nodes = {}
        for i in range(NM):
            if tab[i]:
                nodes.setdefault(key(new_flat, i), {"mx": 0})["mx"] += 1
        xb = int(m.get("extra_bytes_an_expert") or 0)
        for v in nodes.values():
            v["extra_bytes"] = v["mx"] * xb
        if "tp" in nodes:
            nodes["tp"]["extra_bytes_a_rank"] = nodes["tp"]["extra_bytes"] // 8
        now = int(time.time())
        frm = ([self.usage0] if self.usage0 else []) + ["since the start " + time.strftime("%Y%m%d-%H%M%S", time.localtime(self.t0))]
        tdoc = {"schema": 1, "name": tname, "kind": "mix", "base": m.get("base"), "mx": m.get("mx"), "aid": m.get("aid"), "n_mx": sum(tab),
                "sha256": hashlib.sha256(u8).hexdigest(), "extra_bytes_an_expert": xb, "nodes": nodes,
                "layers_mixed": sum(1 for L in range(LAYERS) if 0 < sum(tab[L * E:(L + 1) * E]) < E),
                "source": {"kind": "placement", "placement": name, "from": frm, "rows": rows_s, "decode": 0.7, "prompt": 0.3, "made_by": "panel", "made_unix": now},
                "usage_share": round(b4[1], 4), "placement": name, "note": note, "saved_unix": now}
        prec = {"schema": 1, "name": name, "kind": "placement", "label": "", "note": note, "base": m.get("base"), "mx": m.get("mx"), "aid": m.get("aid"),
                "map_sha256": msha, "n_pex": n, "homes": list(self.homes), "target": t,
                "share": {"before": r["share_now"], "after": r["share_after"], "after_min": r["share_min"], "after_max": r["share_max"]},
                "reach": {"min": r["reach_min"], "max": r["reach_max"]}, "unreachable": r["unreachable"],
                "moved": r["to_tp"] + r["to_pendant"], "to_tp": r["to_tp"], "to_pendant": {"p%d" % p: len(arr[p]) for p in range(n)},
                "balance": {"worst": r["balance"]}, "first": tname, "first_share4": r["picks4_after"],
                "usage": frm, "from_placement": self.place_name, "made_by": "panel", "made_unix": now, "saved_unix": now}
        try:
            pd, md = self._adir("placements"), self._adir("mixes")
            for p_ in (os.path.join(pd, name + ".json"), os.path.join(pd, name + ".map"), os.path.join(md, tname + ".u8")):
                if os.path.exists(p_):
                    return 409, {"error": "Exists", "why": f"{name} is there already"}
            self._write(os.path.join(md, tname + ".u8"), u8)
            self._write(os.path.join(md, tname + ".json"), (json.dumps(tdoc, ensure_ascii=False, indent=1) + "\n").encode())
            ud = {"format": "k31-usage", "version": 1, "name": tname, "kind": "set", "since_unix": int(self.t0), "saved_unix": now, "mix": tname,
                  "layers": [1, LAYERS], "experts": E, "rows": rows_s, "from": self.usage0,
                  "total": {"decode": b64(dec_s.tobytes()), "prompt": b64(pre_s.tobytes())}}
            self._write(os.path.join(md, tname + ".usage"), json.dumps(ud).encode())
            self._write(os.path.join(pd, name + ".map"), mb)
            self._write(os.path.join(pd, name + ".json"), (json.dumps(prec, ensure_ascii=False, indent=1) + "\n").encode())
        except OSError as e:
            return 500, {"error": "Failed", "why": str(e)}
        r["saved"] = name
        r["table"] = tname
        return 200, r

    def mixsave(self, body):
        """{name, note?, est?}: the set in use (est: the last choice, for a start) to <panel dir>/mixes/<name>.u8 + .json;
        the launcher lists it at the start (EXPERTS_MIX)"""
        name, note = body.get("name", ""), body.get("note", "")
        if not isinstance(name, str) or not NAME_RE.match(name) or not isinstance(note, str) or len(note) > 200:
            return 400, {"error": "BadRequest"}
        with self.lock:
            if self.bits_from != "mix":
                return 409, {"error": "NoMix", "why": "the engine runs no mixed set"}
            if body.get("est"):
                if not getattr(self, "last_est", None):
                    return 409, {"error": "NoChoice", "why": "no choice to save"}
                new, source, share, data = self.last_est
            else:
                data = self.mix_data
                new = bytes(1 if b == 4 else 0 for b in self.bits)
                source = getattr(self, "mix_src", None) if getattr(self, "mix_unsaved", False) else \
                    {"kind": "engine", "like": self.mix_name, "made_by": "panel", "made_unix": int(time.time())}
                share = getattr(self, "mix_share", None) if getattr(self, "mix_unsaved", False) else None
        u8, doc = self._mix_doc(new, name, dict(source or {}), share)
        doc["note"] = note
        doc["saved_unix"] = int(time.time())
        try:
            wrote = self._mix_write(name, u8, doc)
            # its optimisation data: the counts it was chosen by (the optimisation's, else the loaded set's); a
            # start with this set begins with them, and an optimisation at once changes nothing
            if data and (data[0]["decode"] or data[0]["prompt"]):
                rows_s, dec_s, pre_s, frm = data
                ud = {"format": "k31-usage", "version": 1, "name": name, "kind": "set", "since_unix": int(self.t0), "saved_unix": int(time.time()),
                      "mix": name, "layers": [1, LAYERS], "experts": E, "rows": rows_s, "from": frm,
                      "total": {"decode": b64(dec_s.tobytes()), "prompt": b64(pre_s.tobytes())}}
                self._write(os.path.join(self._adir("mixes"), name + ".usage"), json.dumps(ud).encode())
        except ValueError as e:
            return 409, {"error": "Exists", "why": str(e)}
        except OSError as e:
            return 500, {"error": "Failed", "why": str(e)}
        if not body.get("est"):
            with self.lock:
                self.mix_name, self.mix_unsaved, self.mix_rec = name, False, dict(self.mix_rec or {}, **{k: doc[k] for k in ("name", "sha256", "n_mx", "nodes")})
        return 200, {"saved": name, "wrote": wrote, "n_mx": doc["n_mx"]}

    def allocs(self):
        out = []
        try:
            d = self._adir(make=False)
            for f in (os.listdir(d) if os.path.isdir(d) else []):
                if not f.endswith(".json"):
                    continue
                try:
                    a = json.load(open(os.path.join(d, f)))
                    out.append({k: a.get(k) for k in ("name", "saved_unix", "source", "basis", "note", "from", "moved", "pex_share")} |
                               {"rows": a.get("usage", {}).get("rows"), "in_use": a.get("name", "") + ".pexmap" == self.map_name})
                except (OSError, ValueError):
                    pass
        except OSError as e:
            return {"allocs": [], "error": str(e), "loaded": self.map_name}
        out.sort(key=lambda a: -(a.get("saved_unix") or 0))
        return {"allocs": out, "loaded": self.map_name}

    def alloc_move(self, req, delete):
        name = req.get("name", "")
        if not isinstance(name, str) or not NAME_RE.match(name):
            return 400, {"error": "BadRequest"}
        try:
            d = self._adir()
            if not os.path.exists(os.path.join(d, name + ".json")):
                return 404, {"error": "NoSuchAlloc"}
            if name + ".pexmap" == self.map_name:
                return 409, {"error": "InUse"}
            if delete:
                tr = self._adir("trash")
                stamp = int(time.time())
                for ext in (".json", ".pexmap", ".pexmap.w.f32"):
                    if os.path.exists(os.path.join(d, name + ext)):
                        shutil.move(os.path.join(d, name + ext), os.path.join(tr, f"{name}-{stamp}{ext}"))
                return 200, {"deleted": name}
            to = req.get("to", "")
            if not isinstance(to, str) or not NAME_RE.match(to):
                return 400, {"error": "BadRequest", "why": "to"}
            if any(f.lower() == (to + ".json").lower() for f in os.listdir(d)) and to.lower() != name.lower():
                return 409, {"error": "Exists"}
            a = json.load(open(os.path.join(d, name + ".json"))); a["name"] = to
            self._write(os.path.join(d, to + ".json"), json.dumps(a).encode())
            if to != name:
                os.remove(os.path.join(d, name + ".json"))
            for ext in (".pexmap", ".pexmap.w.f32"):
                if os.path.exists(os.path.join(d, name + ext)) and to != name:
                    os.replace(os.path.join(d, name + ext), os.path.join(d, to + ext))
            return 200, {"renamed": to}
        except (OSError, ValueError) as e:
            return 500, {"error": "Failed", "why": str(e)}

    def settings(self, body=None):
        if not self.dir:
            return 404, {"error": "NoPanelDir"}
        p = os.path.join(self.dir, "panel-settings.json")
        if body is None:
            try:
                a = json.load(open(p))
                return 200, {"settings": a.get("settings", {}), "saved_unix": a.get("saved_unix", 0)}
            except (OSError, ValueError):
                return 200, {"settings": {}, "saved_unix": 0}
        if not isinstance(body, dict) or not isinstance(body.get("settings"), dict):
            return 400, {"error": "BadRequest"}
        now = int(time.time())
        try:
            os.makedirs(self.dir, exist_ok=True)
            self._write(p, json.dumps({"format": "k31-panel-settings", "version": 1, "saved_unix": now, "settings": body["settings"]}).encode())
        except OSError as e:
            return 500, {"error": "Failed", "why": str(e)}
        return 200, {"saved_unix": now}

    # ---- the front's routes: (code, object) or None when the path is not the panel's
    def get(self, path, q, pool=None, engine=None):
        def num(k, dflt, hi):
            try:
                return max(1, min(hi, int(q.get(k, [dflt])[0])))
            except ValueError:
                return dflt
        after = None
        if "after" in q:
            try:
                after = int(q["after"][0])
            except ValueError:
                return 400, {"error": "BadRequest", "why": "after"}
        if path == "/v1/experts/usage":
            return 200, self.usage(q.get("totals", ["1"])[0] != "0")
        if path == "/v1/experts/recent":
            safter = None
            if "safter" in q:
                try:
                    safter = int(q["safter"][0])
                except ValueError:
                    return 400, {"error": "BadRequest", "why": "safter"}
            pafter = None
            if "pafter" in q:
                try:
                    pafter = int(q["pafter"][0])
                except ValueError:
                    return 400, {"error": "BadRequest", "why": "pafter"}
            mx = num("max", 256, 4096)
            if q.get("pack", ["0"])[0] == "1":
                return 200, self.recent_pack(after, mx, safter, pafter)
            return 200, self.recent_json(after, mx, safter, pafter)
        if path == "/v1/experts/text":
            return 200, self.text_json(after, num("max", 256, 4096))
        if path == "/v1/experts/prefill":
            return 200, self.prefill_json(after, num("max", 4, 64))
        if path == "/v1/experts/placement":
            return 200, self.placement(packed=q.get("pack", ["0"])[0] == "1")
        if path == "/v1/experts/arq":
            return 200, self.arq_json(q.get("bits", ["1"])[0] != "0")
        if path == "/v1/experts/swap":
            with self.lock:
                return 200, dict(self.sw, why="" if self.swap_fn else "this engine reads the placement at its start (K31_PEX)")
        if path == "/v1/progress":
            return 200, self.progress(pool, engine, live=q.get("live", ["0"])[0] == "1")
        if path == "/v1/experts/learn":
            return 200, self.learn(q.get("live", ["0"])[0] == "1")
        if path == "/v1/experts/bitswap":
            with self.lock:
                r = dict(self.bx)
                if q.get("pairs", ["0"])[0] == "1" and r["state"] in ("preparing", "waiting", "running"):
                    r["pair_list"] = getattr(self, "bx_pairs", None)
                return 200, r
        if path == "/v1/launch/allocs":
            return 200, self.allocs()
        if path == "/v1/launch/alloc":
            name = q.get("name", [""])[0]
            if not NAME_RE.match(name):
                return 400, {"error": "BadRequest"}
            try:
                return 200, json.load(open(os.path.join(self._adir(make=False), name + ".json")))
            except (OSError, ValueError):
                return 404, {"error": "NoSuchAlloc"}
        if path == "/v1/panel/settings":
            return self.settings()
        if path == "/v1/launch/weights":      # the start's record of the weights, for the page's [ WEIGHTS ]
            try:
                return 200, json.load(open(os.path.join(self.dir, "weights.json")))
            except (OSError, ValueError):
                return 404, {"error": "NoWeights"}
        if path == "/v1/schedule":
            return self.schedule()
        return None

    def post(self, path, body):
        if path == "/v1/launch/resort":
            if body.get("apply"):
                return self.swap_start(body.get("basis", "both"))
            return self.resort(body.get("basis", "both"), bool(body.get("detail")))[:2]
        if path == "/v1/experts/usage/save":
            return self.usage_save(body)
        if path == "/v1/experts/usage/reset":
            return self.usage_reset(body)
        if path == "/v1/experts/mixsel":
            return self.mixsel(body or {})
        if path == "/v1/experts/mixsave":
            return self.mixsave(body or {})
        if path == "/v1/experts/place":
            return self.place_plan(body or {})
        if path == "/v1/launch/allocs/save":
            return self.alloc_save(body)
        if path == "/v1/launch/allocs/delete":
            return self.alloc_move(body, True)
        if path == "/v1/launch/allocs/rename":
            return self.alloc_move(body, False)
        if path == "/v1/panel/settings":
            return self.settings(body)
        if path == "/v1/schedule":
            return self.schedule(body if isinstance(body, dict) else {})
        return None
