#!/usr/bin/env python3
"""k31_openai.py: OpenAI-compatible HTTP front of the K3.1 engine's serve mode (host/serve.h).

Routes: GET /v1/models, GET /health, POST /v1/chat/completions (streamed or not; tools, tool_choice, reasoning_content,
reasoning_effort, stop strings, usage). The engine runs up to K31_LANES requests at once
 and queues the rest; SSE pings while waiting and during
the prefill, so that clients with header / chunk timeouts keep the connection.

Structured output
a request with response_format (json_object / json_schema), with tool_choice "required" or a named function,
or with both, gets one grammar for its whole answer (tools/k31_gram.py), checked here before any header of the reply
and sent with the answer's job; the engine masks its tokens with it (host/gram.h). With thinking, the front runs the
thinking as jobs without a grammar, closes it itself and submits the answer as a job of its own. Class Structured
has the request kinds and what each one gets; a request that names none of these is sent as before, byte for byte.

The prompt is rendered by the model's own encoder (encoding_k3.build_chat_segments through the tokenizer's
apply_chat_template, XTML). The reply is parsed token by token on the four XTML control tokens (<|open|> <|close|>
<|sep|> <|end_of_msg|>): think -> reasoning_content, response -> content, tools/call/argument -> tool_calls (an
argument's type tells how its text maps to JSON: "string" is the text itself, every other type is a JSON literal).

Run inside the fleet image on the head (host network, next to rank 0):
  python3 tools/k31_openai.py --model /w/ep8/mine --engine 127.0.0.1:8132 --port 8131 --context 1048576 [--api-key KEY]
Standard library only, plus the model repo's tokenizer (tiktoken, transformers from /w/pylib*)."""
import sys, os, json, time, struct, socket, threading, argparse, codecs, re, uuid, hashlib, traceback, queue, gzip
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_panel      # the control panel's routes and records (GET /panel, /v1/experts/*, /v1/launch/*)
import k31_think      # [ REASONING CONTROL ]: the thinking's limit and its summaries (GET / POST /v1/thinking)
import k31_vision     # MoonViT + PatchMergerV2 multimodal image preprocessing & KVS1 wire packing
# structured output: the schema check, the grammar library, the grammar text. Imported by Structured
# (load_modules) only when K31_STRUCTURED is not 0 (IMPL.md 14.3 j): a package without them starts with the switch at 0,
# and with it at 1 the feature is "not available" (one log line), never a front that does not start
k31_schema = k31_llg = k31_gram = None

# K31_PYLIB (":"-separated) names the extra library directories; the package's
# start gives it empty (the image's own transformers / tiktoken only). Unset: the two of before
for p in (os.environ["K31_PYLIB"].split(":") if "K31_PYLIB" in os.environ else ["/w/pylib166", "/w/pylib"]):
    if p and os.path.isdir(p):
        sys.path.insert(0, p)

MAGIC = 0x3156534B
GEN, SHUTDOWN, CANCEL, SWAP, SCHED = 1, 2, 3, 4, 5      # SWAP: n_ids = 4 x pairs, then int32 {layer, PEX node, a, b} a pair; SCHED: the schedule (host/serve.h)
BITS = 6                                                # the 3 / 4 bit exchange: n_ids = 5 x pairs, int32 {place, Lu, u, Ld, d} (host/bits.h)
EV_PREFILLED, EV_TOKEN, EV_DONE, EV_ERROR, EV_POOL = 1, 2, 3, 4, 5      # EV_POOL: a = bytes of the pool JSON that follows
EV_XROWS, EV_XCHUNK, EV_XSWAP = 6, 7, 8      # K31_XLIVE=1 on rank 0: the picks for the panel, a = the bytes that follow (k31_panel.py)
EV_SCHED = 9                                 # SCHED's answer: a = decode share, b = priority prompt rows, t = measured, lane = bits
EV_XSTART = 10                               # K31_XLIVE=1: a lane starts a job's prompt, a = cached positions, b = prompt (host/serve.h)
EV_XBITS = 11                                # BITS's progress: a = pairs done, b = pairs, t = seconds, lane = state (host/serve.h)
R_STOP, R_LENGTH, R_CANCEL, R_ERROR, R_CONTEXT = 0, 1, 2, 3, 4
JOB = struct.Struct("<IIiifffiQii16iii")    # 120 bytes, host/serve.h k31_sv_job (job_id, rsv at the end)
EV = struct.Struct("<IIiiiid")               # 32 bytes, k31_sv_ev (job_id, lane before t)
# GRAM: the vocabulary command, a bare job that asks
# what the engine has (flags bit 0 clear), or one whose rsv bytes are the vocabulary table (bit 0 set); its answer is
# GRAMINFO, a = 32 bytes that follow: int32 state (0 no library on rank 0, 1 library and no table, 2 ready, 3 failed),
# int32 version, uint64 table hash, int32 bad, int32 world, 2 x int32. A GEN with flags bit 3 has a grammar: rsv bytes
# follow its ids (k31_gram.job_blob). R_GRAM_RETRY: the ranks' masks differed (may pass when sent again); R_GRAM_FAIL:
# no token was allowed, or the library failed (the same request fails again). ERROR a = 6: a grammar the engine did
# not take, b = 1 its size, 2 its head, 3 the engine is not ready for grammars, 4 the stop ids lack <|end_of_msg|>
GRAM = 7
EV_GRAMINFO = 12
EV_XTP2 = 13
R_GRAM_RETRY, R_GRAM_FAIL = 5, 6
R_KNOWN = (R_STOP, R_LENGTH, R_CANCEL, R_CONTEXT)      # the ends of a job that are not a failure
GRAMINFO = struct.Struct("<iiQii2i")
# the vocabulary command's id: the jobs' ids stop at 2^31 - 2 (Engine.submit), so it takes none of theirs and a
# request's job has the id it had before this command existed
GRAM_JID = 2**31 - 1
EFFORT = {"low": "low", "minimal": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def version_text(v):
    """a grammar library's version as the engine and k31_llg carry it (major << 16 | minor << 8 | patch)"""
    return f"{v >> 16}.{v >> 8 & 255}.{v & 255}" if v else "unknown"


def switch(name, default, lo=0, hi=1, kind=int):
    """ a switch of the front's environment: unset -> its default; a
    value that is empty, not a number of its kind or outside lo..hi takes the default too, with one log line, and
    never ends the front (a launcher passes `-e NAME=` for a setting it does not set; float("") ended the front at
    its start, and an infinite wait made every constrained request fail)"""
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        x = kind(v.strip())
        if lo <= x <= hi:      # (NaN fails both)
            return x
    except ValueError:
        pass
    log(f"structured output: {name}={v!r} is not " + ("0 or 1" if (kind, lo, hi) == (int, 0, 1) else f"a number from {lo:g} to {hi:g}")
        + f": its default {default:g} is taken")
    return default


# ---------------------------------------------------------------------------------------------------------- engine
class EngineBusyError(Exception):
    pass


class GrammarNotReady(Exception):
    """ a job with a grammar met a connection whose engine has not confirmed the
    vocabulary table (the engine was started again since the request was checked): the job is not sent"""


class Engine:
    """The one connection to rank 0, shared by every request
 . submit -> a job id; next_event(id) until DONE; cancel(id) any time; done(id).
    A reader thread hands the events to their job's queue."""

    def __init__(self, addr):
        self.addr = addr
        self.sock = None
        self.wlock = threading.Lock()         # writes (jobs / cancels) and the connection
        self.qs = {}                          # job id -> queue of events
        self.next_id = 1
        self.nlock = threading.Lock()         # the counters below
        self.waiting = 0                      # jobs sent, no PREFILLED yet
        self.running = 0                      # jobs prefilled, no DONE yet
        # the connection state for /health: not_connected -> connected -> disconnected (-> connected again
        # when a later submit reconnects). The engine dying used to leave /health at "ok" (found in t51, 11-19 02:44 JST)
        self.state, self.state_t, self.last_error = "not_connected", time.time(), ""
        # The grammar feature belongs to a connection: every new one is
        # asked what its engine has (an engine started again has no table, an older engine does not know the
        # command), from a thread of its own and outside wlock, so that no job waits for the answer.
        # sg: the front's side (Structured; None: K31_STRUCTURED=0, nothing is asked); g_state: asking -> ready | off
        self.sg = None
        self.g_lock = threading.Lock()        # the fields below (taken inside wlock, never around it)
        self.g_sock, self.g_q, self.g_done = None, None, threading.Event()
        self.g_state, self.g_why, self.g_info, self.g_t0 = "off", "not connected to the engine", None, time.time()

    def _connect(self):
        if self.sock is None:
            h, p = self.addr.rsplit(":", 1)
            s = socket.create_connection((h, int(p)), timeout=10)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(None)
            self.sock = s
            self.state, self.state_t, self.last_error = "connected", time.time(), ""
            threading.Thread(target=self._reader, args=(s,), daemon=True).start()
            if self.sg is not None:
                q, done = queue.Queue(), threading.Event()
                with self.g_lock:
                    self.g_sock, self.g_q, self.g_done = s, q, done
                    self.g_state, self.g_why, self.g_info, self.g_t0 = "asking", "", None, time.time()
                threading.Thread(target=self._gram_hello, args=(s, q, done), daemon=True).start()

    def _drop(self, sock=None):
        with self.wlock:
            if sock is not None and sock is not self.sock:
                return
            try:
                if self.sock:
                    self.sock.close()
            finally:
                if self.sock is not None:
                    self.state, self.state_t = "disconnected", time.time()
                    with self.g_lock:         # the feature's state went with the connection; who waits for it goes on
                        self.g_state, self.g_why, self.g_sock = "off", "not connected to the engine", None
                        self.g_done.set()
                        if self.g_q is not None:
                            self.g_q.put(None)
                self.sock = None
            for q in list(self.qs.values()):
                q.put(None)                   # every job waiting: the connection is gone

    # ---- the vocabulary command (IMPL.md 5.3, design 3.2)
    def _gram_send(self, sock, table):
        """the query (table empty) or the table itself, on the connection `sock` only"""
        with self.wlock:
            if self.sock is not sock:
                raise OSError("the connection was replaced")
            sock.sendall(JOB.pack(MAGIC, GRAM, 0, 0, 0.0, 0.0, 0.0, 0, 0, 0, 1 if table else 0, *([0] * 16), GRAM_JID, len(table)) + table)

    def _gram_hello(self, sock, q, done):
        """One connection's exchange: ask; a ready engine with the front's table and the front's library version is
        taken as it is (the front was started again); an engine with a library and another table, or none, gets the
        table, once; everything else is "off" with its reason. It waits for the engine's answers without a limit
        (rank 0 reads the front between its work items, and the table waits until no job runs): what is bounded is
        how long a request waits for this exchange (gram_ready; submit holds every job for it, so the table of a
        fresh engine goes out before the first job). An answer after that still counts."""
        sg = self.sg

        def settle(state, why="", quiet=False):
            with self.g_lock:
                if self.g_sock is sock:
                    self.g_state, self.g_why = state, why
            done.set()
            if not quiet:
                log(f"structured: engine {state}" + (f": {why}" if why else f" (llguidance {version_text(sg.version)}, vocabulary table {sg.hash:#018x})"))

        try:
            why = sg.front_why()
            if why:      # (sg.err: the front can never check a grammar, and its start said why, once: IMPL.md 14.3 j)
                return settle("off", why, quiet=bool(sg.err))
            self._gram_send(sock, b"")
            sent = False
            while True:
                a = q.get()
                if a is None:                 # the connection is gone (_drop said so)
                    return
                if a[0] == "error":
                    return settle("off", "the engine does not know the vocabulary command (an engine from before structured output)" if a[1] == 1
                                  else f"the engine answered the vocabulary command with error {a[1]}")
                state, version, thash, bad, world = a[1:]
                with self.g_lock:
                    if self.g_sock is sock:
                        self.g_info = {"state": state, "version": version_text(version), "table_hash": f"{thash:#018x}", "bad": bad, "world": world}
                if state == 0:
                    return settle("off", "the engine has no grammar library")
                if version != sg.version:
                    return settle("off", f"the engine's grammar library is {version_text(version)}, the front's {version_text(sg.version)}")
                if state == 2 and thash == sg.hash:
                    return settle("ready")
                if sent:
                    return settle("off", f"the engine did not take the vocabulary table (state {state}, ranks marked {bad:#x} of {world})")
                self._gram_send(sock, sg.table)
                sent = True
        except OSError as e:
            settle("off", f"the vocabulary command could not be sent ({e})")

    def gram_ready(self):
        """(ok, why): may a job with a grammar go to the engine now. Connects when there is no connection (OSError, as
        submit) and waits for the exchange above, at most until sg.wait_s seconds after the connection was made"""
        with self.wlock:
            self._connect()
            with self.g_lock:
                done, t0 = self.g_done, self.g_t0
        done.wait(max(0.0, t0 + self.sg.wait_s - time.time()))
        with self.g_lock:
            if self.g_state == "ready":
                return True, ""
            return False, self.g_why or "the engine has not answered the vocabulary command"

    def gram_refused(self, code):
        """the engine answered a job's grammar with ERROR 6: with code 3 it is not ready for grammars after all, and
        the connection counts as off from here (the next connection asks again)"""
        if code == 3:
            with self.g_lock:
                if self.g_state == "ready":
                    self.g_state, self.g_why = "off", "the engine refused a grammar as not ready"

    def gram_health(self):
        with self.g_lock:
            return {"state": self.g_state, **({"why": self.g_why} if self.g_why else {}), "since_s": round(time.time() - self.g_t0, 1),
                    **({"answer": self.g_info} if self.g_info else {})}

    def _recv(self, sock, n):
        buf = b""
        while len(buf) < n:
            c = sock.recv(n - len(buf))
            if not c:
                raise ConnectionError("engine closed the connection")
            buf += c
        return buf

    def _reader(self, sock):
        try:
            while True:
                m, ty, a, b, jid, lane, t = EV.unpack(self._recv(sock, EV.size))
                if m != MAGIC:
                    raise ConnectionError("bad event from the engine")
                if ty == EV_POOL:        # the pool summary (pool cache): its JSON text follows
                    js = self._recv(sock, a)
                    try:
                        Ctx.pool = json.loads(js.decode())
                        Ctx.pool_time = time.time()
                    except ValueError:
                        pass
                if ty == EV_XSTART:      # the panel's: a lane starts the job's prompt (a = cached, b = prompt)
                    try:
                        if Ctx.panel is not None:
                            Ctx.panel.on_start(jid, lane, a, b)
                    except Exception:
                        traceback.print_exc()
                    continue
                if ty in (EV_XROWS, EV_XCHUNK, EV_XTP2):      # the panel's records: not a job's event
                    data = self._recv(sock, a) if a > 0 else b""
                    try:
                        if Ctx.panel is not None:
                            if ty == EV_XROWS:
                                Ctx.panel.on_rows(jid, lane, b, data)
                            elif ty == EV_XCHUNK:
                                Ctx.panel.on_chunk(jid, lane, b, t, data)
                            else:
                                Ctx.panel.on_tp2_promote(jid, lane, b, data)
                    except Exception:
                        traceback.print_exc()
                    continue
                # the vocabulary command's answers go to this connection's exchange
                # (_gram_hello): GRAMINFO with its 32 bytes, or the ERROR of an engine that does not know the command
                if ty == EV_GRAMINFO or (ty == EV_ERROR and jid == GRAM_JID):
                    ans = ("error", a)
                    if ty == EV_GRAMINFO:
                        data = self._recv(sock, a)
                        ans = ("info",) + GRAMINFO.unpack(data)[:5] if a == GRAMINFO.size else ("error", -1)
                    with self.g_lock:
                        if self.g_sock is sock:
                            self.g_q.put(ans)
                    continue
                if Ctx.panel is not None and ty != EV_POOL:
                    Ctx.panel.on_event(ty, a, b, jid, lane, t)
                with self.nlock:
                    if ty == EV_PREFILLED:
                        self.waiting -= 1; self.running += 1
                q = self.qs.get(jid)
                if q is not None:
                    q.put((ty, a, b, t, lane) if ty in (EV_XSWAP, EV_SCHED, EV_XBITS) else (ty, a, b, t))
        except (OSError, ConnectionError, struct.error) as e:
            log("engine connection lost:", e)
            if sock is self.sock:
                self.last_error = str(e)[:200]
            self._drop(sock)

    def submit(self, ids, max_tokens, temperature, top_p, top_k, min_p, seed, stop_ids, cold=False, pre=0, exact=False, of=None, base=0, head=False,
               parts=False, blob=b"", vis_blob=b"", high_prec=None, no_tools=False):
        """blob: the job's grammar (k31_gram.job_blob), sent behind the ids with flags
        bit 3 and rsv = its bytes (host/serve.h). GrammarNotReady when this connection's engine has not confirmed the
        vocabulary table: rank 0 would answer ERROR 6 (and an engine from before the feature would lose the framing)"""
        st = (list(stop_ids) + [0] * 16)[:16]
        if Ctx.clock is not None:      # the GPU clocks up before the job goes (Clock)
            Ctx.clock.wake("job")
        if self.sg is not None:
            # No job goes to a new connection before its
            # vocabulary exchange has ended (gram_ready's wait: at most wait_s after the connection was made, nothing
            # once it has ended). Rank 0 keeps a table that arrives while a job runs in its queue until no lane is
            # active, with every job sent after it behind it: after an engine restart the first request's job went
            # out before the table, and a long first reply held every other request until its end (measured on the
            # stand-in). Only a fresh engine gets a table, so asked first the table always meets an idle engine
            self.gram_ready()
        with self.wlock:
            self._connect()
            if blob:
                with self.g_lock:
                    if self.g_sock is not self.sock or self.g_state != "ready":
                        raise GrammarNotReady(self.g_why or "the engine has not answered the vocabulary command")
            jid = self.next_id
            self.next_id = self.next_id + 1 if self.next_id < 2**31 - 2 else 1
            self.qs[jid] = queue.Queue()
            hp_bits = 16 if high_prec is True else (32 if high_prec is False else 0)
            payload = (blob or b"") + (vis_blob or b"")
            hdr = JOB.pack(MAGIC, GEN, len(ids), max_tokens, float(temperature), float(top_p), float(min_p), int(top_k),
                           seed & 0xFFFFFFFFFFFFFFFF, min(len(stop_ids), 16), (1 if cold else 0) | (2 if exact else 0) | (4 if head else 0) | (8 if blob else 0) | (64 if vis_blob else 0) | (128 if no_tools else 0) | hp_bits | (min(max(int(pre), 0), (1 << 23) - 1) << 8),
                           *st, jid, len(payload))
            # the counters and the panel learn of the job before its bytes go out: the reader may hand
            # on its first events (a later part from the cache: within milliseconds) before sendall returns
            with self.nlock:
                self.waiting += 1
            if Ctx.panel is not None:      # of: the reply's first job, when this job is a later part of it (k31_think); base: its tokens so far; parts: the reply may run in parts
                Ctx.panel.on_submit(jid, len(ids), of, base, parts)
            try:
                self.sock.sendall(hdr + struct.pack(f"<{len(ids)}i", *ids) + payload)
            except OSError:
                del self.qs[jid]
                with self.nlock:
                    self.waiting -= 1
                if Ctx.panel is not None:
                    Ctx.panel.on_submit_failed(jid)
                raise
        return jid

    def swap(self, pairs):
        """ ask rank 0 to exchange experts between PEX and TP (host/serve.h SWAP): pairs of (layer, node, a, b).
        Returns the id its XSWAP events carry; they come when no job runs any more."""
        flat = [int(x) for pr in pairs for x in pr]
        if Ctx.clock is not None:      # the GPU clocks up for the exchange (Clock)
            Ctx.clock.wake("swap")
        with self.wlock:
            self._connect()
            jid = self.next_id
            self.next_id = self.next_id + 1 if self.next_id < 2**31 - 2 else 1
            self.qs[jid] = queue.Queue()
            hdr = JOB.pack(MAGIC, SWAP, len(flat), 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, *([0] * 16), jid, 0)
            try:
                self.sock.sendall(hdr + struct.pack(f"<{len(flat)}i", *flat))
            except OSError:
                del self.qs[jid]
                raise
        return jid

    def bits(self, pairs):
        """ ask rank 0 for the 3 / 4 bit exchange (host/serve.h BITS): pairs of (place, Lu, u, Ld, d).
        Returns the id its XBITS events carry; it starts at once, beside the jobs."""
        flat = [int(x) for pr in pairs for x in pr]
        if Ctx.clock is not None:      # the GPU clocks up for the exchange (Clock)
            Ctx.clock.wake("bits")
        with self.wlock:
            self._connect()
            jid = self.next_id
            self.next_id = self.next_id + 1 if self.next_id < 2**31 - 2 else 1
            self.qs[jid] = queue.Queue()
            hdr = JOB.pack(MAGIC, BITS, len(flat), 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, *([0] * 16), jid, 0)
            try:
                self.sock.sendall(hdr + struct.pack(f"<{len(flat)}i", *flat))
            except OSError:
                del self.qs[jid]
                raise
        return jid

    def sched(self, share=None, short=None, preempt=None, spec_tree=None, two_pass=None, timeout=15.0):
        """ the engine's schedule (host/serve.h SCHED): set the values given (decode share 0..100, priority
        prompt rows, overtaking, spec_tree, two_pass), then -> {"start": {...}, "now": {...}, "lanes": n} as the engine answers
        (between its steps: a prompt piece of up to K31_SV_SHORT rows runs first, ~9 s at 8,192). None from an
        engine without it (ERROR a = 1); ValueError for a value it refused (ERROR a = 5); TimeoutError without an answer."""
        st_map = {"off": 0, "on": 1, "config": 2, "auto": 3}
        if spec_tree is not None and spec_tree not in st_map:
            raise ValueError("bad spec_tree")
        if two_pass is not None and type(two_pass) is not bool:
            raise ValueError("bad two_pass")
        flags = ((1 if share is not None else 0) | (2 if short is not None else 0) |
                 (4 if preempt is not None else 0) | (8 if spec_tree is not None else 0) |
                 (16 if two_pass is not None else 0))
        rsv = st_map[spec_tree] if spec_tree is not None else 0
        with self.wlock:
            self._connect()
            jid = self.next_id
            self.next_id = self.next_id + 1 if self.next_id < 2**31 - 2 else 1
            self.qs[jid] = queue.Queue()
            hdr = JOB.pack(MAGIC, SCHED, int(short or 0), int(share or 0), 0.0, 0.0, 0.0, 1 if preempt else 0, 0, 1 if two_pass else 0, flags, *([0] * 16), jid, rsv)
            try:
                self.sock.sendall(hdr)
            except OSError:
                del self.qs[jid]
                raise
        got, end = {}, time.time() + timeout
        try:
            while "now" not in got:
                left = end - time.time()
                if left <= 0:
                    raise TimeoutError("no answer from the engine")
                ev = self.next_event(jid, left)
                if ev is None:
                    continue
                if ev[0] == EV_ERROR:
                    if ev[1] == 5:
                        raise ValueError("the engine refused the value")
                    return None
                if ev[0] == EV_SCHED:
                    _ty, a, b, t, lane = ev
                    d = {"decode_share": a, "short_prompt": b, "short_preempt": bool(lane & 1),
                         "measured": None if t < 0 else int(round(t))}
                    if lane & (1 << 11):
                        d["spec_tree"] = ("off", "on", "config", "auto")[(lane >> 8) & 3]
                        d["dspark"] = bool(lane & (1 << 12))
                    if lane & (1 << 14):
                        d["two_pass_sup"] = True
                        d["two_pass"] = bool(lane & (1 << 13))
                    got["start" if lane & 2 else "now"] = d
                    got["lanes"] = (lane >> 4) & 15
            return got
        finally:
            with self.wlock:
                self.qs.pop(jid, None)

    def cancel(self, jid):
        try:
            with self.wlock:
                if self.sock:
                    self.sock.sendall(JOB.pack(MAGIC, CANCEL, 0, 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, *([0] * 16), jid, 0))
        except OSError:
            pass

    def next_event(self, jid, timeout):
        """(type, a, b, t), None when nothing came within timeout seconds; ConnectionError when the engine is gone."""
        try:
            ev = self.qs[jid].get(timeout=timeout)
        except queue.Empty:
            return None
        if ev is None:
            raise ConnectionError("engine connection lost")
        return ev

    def done(self, jid, prefilled):
        with self.wlock:
            self.qs.pop(jid, None)
        with self.nlock:
            if prefilled:
                self.running -= 1
            else:
                self.waiting -= 1


class Reply:
    """XTML reply of the assistant, token by token -> ('reasoning', text) / ('content', text) / ('tool_call', dict).
    written: a call's arguments are put together from the argument texts as the model wrote them (IMPL.md 12.4 i);
             the front sets it False for a reply without a grammar, whose arguments go through json as before
    eos:     [EOS] ends the reply as <|end_of_msg|> does: it is a stop id of every job, and its
             name went into the answer as text; False with K31_STRUCTURED=0 (as before)"""

    def __init__(self, tk, thinking, written=True, eos=True, allowed_tools=None):
        self.tk = tk
        self.OPEN, self.CLOSE, self.SEP, self.END = (tk.convert_tokens_to_ids(t) for t in
                                                     ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"))
        self.EOS = tk.convert_tokens_to_ids("[EOS]") if eos else None
        self.written = written
        self.allowed_tools = None if allowed_tools is None else frozenset(allowed_tools)
        self.stack = ["message", "think" if thinking else "response"]
        self.mode = "text"          # or "open" / "close" (reading a tag up to <|sep|>)
        self.tag = bytearray()
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.call = None
        self.arg = None
        self.json = None
        self.ncall = 0
        self.reasoning_tokens = 0
        self.dropped_calls = []
        self.dropped_chars = 0
        self.ended = False

    def _bytes(self, i):
        try:
            return self.tk.model.decode_single_token_bytes(i)
        except Exception:
            return self.tk.decode([i]).encode("utf-8")

    def _channel(self):
        return self.stack[-1] if self.stack else "message"

    def _flush(self, out):
        t = self.dec.decode(b"", final=True)
        self.dec.reset()
        if t:
            self._route(t, out)

    def _route(self, text, out):
        ch = self._channel()
        if ch == "think":
            out.append(("reasoning", text))
        elif ch == "response":
            out.append(("content", text))
        elif ch == "argument":
            if self.arg is not None and self.call is not None:
                self.arg["text"] += text; out.append(("call_text", text))
            else:
                self.dropped_chars += len(text)
        elif ch == "json":
            if self.json is not None and self.call is not None:
                self.json.append(text); out.append(("call_text", text))
            else:
                self.dropped_chars += len(text)
        elif ch in ("tools", "call"):
            if text.strip():
                self.dropped_chars += len(text)
        elif text.strip():          # text outside any channel: keep it visible
            out.append(("content", text))

    @staticmethod
    def _attrs(s):
        return {k: v.replace("&quot;", '"').replace("&amp;", "&") for k, v in re.findall(r'(\w+)="([^"]*)"', s)}

    @staticmethod
    def _no_constant(name):
        raise ValueError(name)

    def _is_json(self, text):
        """whether an argument's text can stand in the arguments as it is (NaN and Infinity are Python's, not JSON's).
        Its numbers are not converted (parse_int / parse_float str): an integer of more than 4,300 digits, which a
        grammar takes, made int() raise ValueError, and the number was given to the client as a string"""
        try:
            json.loads(text, parse_int=str, parse_float=str, parse_constant=self._no_constant)
        except ValueError:
            return False
        except RecursionError:      # nested deeper than Python's parser goes: written under a grammar, it is JSON
            pass
        return True

    def _finish_call(self, out):
        c = self.call
        self.call = None
        if c is None or not c.get("name"):
            return
        if c["json"] is not None:
            args = "".join(c["json"])
            try:
                args = json.dumps(json.loads(args), ensure_ascii=False)
            except ValueError:
                pass
        elif self.written:
            # the values as the model wrote them: a string argument
            # JSON-quoted, every other type copied as it stands. Through json.loads / json.dumps the number 1e999,
            # which a grammar takes for a JSON number, became Infinity, and the arguments were not JSON any more. A key
            # written twice keeps its last value, as before; a text that is not JSON after all is given as a string
            d = {}
            for k, ty, text in c["args"]:
                d[k] = text if ty != "string" and self._is_json(text) else json.dumps(text, ensure_ascii=False)
            args = "{" + ", ".join(json.dumps(k, ensure_ascii=False) + ": " + v for k, v in d.items()) + "}"
        else:
            d = {}
            for k, ty, text in c["args"]:
                if ty == "string":
                    d[k] = text
                else:
                    try:
                        d[k] = json.loads(text)
                    except ValueError:
                        d[k] = text
            args = json.dumps(d, ensure_ascii=False)
        self.ncall += 1
        out.append(("tool_call", {"name": c["name"], "arguments": args}))

    def _tag(self, kind, raw, out):
        s = raw.decode("utf-8", "replace").strip()
        name = s.split(" ", 1)[0] if s else ""
        if kind == "open":
            self.stack.append(name)
            a = self._attrs(s)
            # a call's text as it is
            # written, for the panel only ("call_text": the client gets the call whole at its end, as before)
            if name == "call":
                tname = a.get("tool")
                if tname and (self.allowed_tools is None or tname in self.allowed_tools):
                    self.call = {"name": tname, "args": [], "json": None}
                    out.append(("call_text", "[" + str(tname) + "] "))
                else:
                    self.call = None
                    self.dropped_calls.append(str(tname or "<unnamed>"))
            elif name == "argument":
                if self.call is not None:
                    self.arg = {"key": a.get("key", ""), "type": a.get("type", "string"), "text": ""}
                    out.append(("call_text", ("  ·  " if self.call["args"] else "") + self.arg["key"] + ": "))
                else:
                    self.arg = None
            elif name == "json":
                self.json = [] if self.call is not None else None
        else:
            if name in self.stack:          # close up to the matching open tag
                while self.stack and self.stack[-1] != name:
                    self.stack.pop()
                self.stack.pop()
            if name == "argument" and self.arg is not None:
                if self.call is not None:
                    self.call["args"].append((self.arg["key"], self.arg["type"], self.arg["text"]))
                self.arg = None
            elif name == "json" and self.json is not None:
                if self.call is not None:
                    self.call["json"] = self.json
                self.json = None
            elif name == "call":
                self._finish_call(out)

    def feed(self, i):
        out = []
        if self.ended:
            return out
        if i in (self.OPEN, self.CLOSE):
            if self.mode == "text":
                self._flush(out)
            self.mode = "open" if i == self.OPEN else "close"
            self.tag = bytearray()
        elif i == self.SEP and self.mode != "text":
            self._tag(self.mode, bytes(self.tag), out)
            self.mode = "text"
        elif i == self.END or i == self.EOS:
            self.end(out)
        elif self.mode != "text":
            self.tag += self._bytes(i)
        else:
            if self._channel() == "think":
                self.reasoning_tokens += 1
            t = self.dec.decode(self._bytes(i))
            if t:
                self._route(t, out)
        return out

    def end(self, out=None, cut=False):
        """end of the reply (end token, limit or cancel): a call whose arguments are complete is still returned. cut (an
        engine failure): a call not closed yet is dropped, its arguments may stop anywhere"""
        out = [] if out is None else out
        if self.ended:
            return out
        self.ended = True
        if self.mode == "text":
            self._flush(out)
        elif self.tag:
            self.dropped_chars += len(self.tag)
        if cut:
            self.call = self.arg = self.json = None
            return out
        if self.arg is not None and self.call is not None and self.mode == "text":
            self.call["args"].append((self.arg["key"], self.arg["type"], self.arg["text"]))
            self.arg = None
        if self.call is not None:
            self._finish_call(out)
        return out

    @staticmethod
    def _copy_call(c):
        return None if c is None else dict(c, args=list(c["args"]), json=None if c["json"] is None else list(c["json"]))

    def save(self):
        """ the parser's state, for restore: the answer's job is sent
        once more after a DONE reason 5, and the reply goes on from where it stood before that job"""
        return (list(self.stack), self.mode, bytes(self.tag), self.dec.getstate(), self._copy_call(self.call),
                None if self.arg is None else dict(self.arg), None if self.json is None else list(self.json),
                self.ncall, self.reasoning_tokens, list(self.dropped_calls), self.dropped_chars, self.ended)

    def restore(self, s):
        stack, self.mode, tag, dec, c, a, j, self.ncall, self.reasoning_tokens, dropped_calls, self.dropped_chars, self.ended = s
        self.stack, self.tag, self.call = list(stack), bytearray(tag), self._copy_call(c)
        self.dropped_calls = list(dropped_calls)
        self.dec.setstate(dec)
        self.arg = None if a is None else dict(a)
        self.json = None if j is None else list(j)


# ---------------------------------------------------------------------------------------------------------- server
class ByteResume:
    """ When the model cut a text differently from
    the tokenizer, the next turn's prompt holds the same bytes under other ids and the engine's pool cache stops there. The
    front keeps the id sequences it ran (prompt + generated, the last `cap`), compares a new prompt with the best one in ids
    and then in bytes, and where the bytes agree takes the saved ids up to the farthest point where both sides' token
    boundaries meet (the bytes the model sees do not change). mode: on (default), log (compare and log only), off."""

    def __init__(self, tk, mode="on", cap=32, window=None):
        # window None = compare the bytes to the end of the
        # saved sequence; it was 8,192 tokens, so a second differently cut answer further on stopped the reuse there
        self.tk, self.mode, self.cap, self.window = tk, mode, cap, window
        self.store = []            # array('i') sequences, oldest first
        self.tb_cache = {}
        self.n_hit = 0
        self.n_ids = 0             # ids taken from saved sequences in total
        self.lock = threading.Lock()   # (lanes) requests come from several threads at once

    def _tb(self, i):
        if i < 0:
            return struct.pack("<BBi", 0xFF, 0xFE, int(i))
        b = self.tb_cache.get(i)
        if b is None:
            try:
                b = self.tk.model.decode_single_token_bytes(i)
            except Exception:
                b = self.tk.decode([i]).encode("utf-8")
            self.tb_cache[i] = b
        return b

    @staticmethod
    def _common(a, b, w=1):
        """length of the common prefix of two buffers (w bytes an element), by blocks then a binary search (memcmp speed)"""
        n = min(len(a) // w if isinstance(a, (bytes, bytearray)) else len(a), len(b) // w if isinstance(b, (bytes, bytearray)) else len(b))
        ma, mb = memoryview(a).cast("B"), memoryview(b).cast("B")
        k = 0
        while k < n:
            e = min(n, k + 65536)
            if ma[w * k:w * e] == mb[w * k:w * e]:
                k = e
                continue
            lo, hi = k, e          # a[:lo] == b[:lo], a[:hi] != b[:hi]
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if ma[w * lo:w * mid] == mb[w * lo:w * mid]:
                    lo = mid
                else:
                    hi = mid
            return lo
        return n

    def resume(self, ids, pre):
        """ids (list) -> (ids to send, info dict or None)"""
        with self.lock:
            return self._resume(ids, pre)

    def _resume(self, ids, pre):
        if self.mode == "off" or not self.store:
            return ids, None
        P = array("i", ids)
        bi, L = -1, 0
        for i, S in enumerate(self.store):
            l = self._common(S, P, 4)
            if l > L:
                bi, L = i, l
        if bi < 0:
            return ids, None
        S = self.store[bi]
        self.store.append(self.store.pop(bi))          # used: the newest
        if L >= len(P) - 1 or L >= len(S) or L < pre:
            return ids, None
        sb = [self._tb(t) for t in (S[L:] if self.window is None else S[L:L + self.window])]
        pb = [self._tb(t) for t in (P[L:] if self.window is None else P[L:L + self.window])]
        sbytes, pbytes = b"".join(sb), b"".join(pb)
        B = self._common(sbytes, pbytes, 1)
        # the farthest offset <= B where a token boundary of S and one of P meet: S[L:L+k] and P[L:L+j] hold the same bytes
        k = j = 0; oi = oj = 0; best = (0, 0)
        while k < len(sb) and j < len(pb):
            if oi <= oj:
                oi += len(sb[k]); k += 1
            else:
                oj += len(pb[j]); j += 1
            if oi == oj:
                if oi > B:
                    break
                best = (k, j)
        k, j = best
        info = {"ids_stop": L, "bytes": B, "take": k, "replace": j, "n": len(ids)}
        if k == 0 or L + j >= len(ids):
            log(f"byteresume: ids stopped at {L} of {len(ids)}, the bytes agree {B} more, no common cut")
            return ids, None
        new = list(S[:L + k]) + ids[L + j:]
        log(f"byteresume: ids stopped at {L} of {len(ids)}, the bytes agree {B} more; {'took' if self.mode == 'on' else 'would take'} "
            f"{k} saved ids for {j} ({len(ids)} -> {len(new)} ids)")
        if self.mode != "on":
            return ids, info
        self.n_hit += 1; self.n_ids += L + k
        return new, info

    def add(self, seq):
        """a finished job's ids (prompt as sent + generated): replaces the saved sequences it extends"""
        if self.mode == "off" or not seq:
            return
        A = array("i", seq)
        with self.lock:
            self.store = [S for S in self.store if not (len(S) <= len(A) and self._common(S, A, 4) == len(S))]
            self.store.append(A)
            while len(self.store) > self.cap:
                self.store.pop(0)


class Ctx:
    tk = None
    br = None                   # ByteResume (--byte-resume)
    engine = None
    model_id = "kimi-k3.1-pro"
    context = 1048576
    keys = set()
    max_tokens_default = 196608      # was 131072
    stop_eos = []
    running = 0                 # requests on the engine (0 or 1)
    waiting = 0                 # requests waiting for it
    n_req = 0
    prompt_tokens = 0
    gen_tokens = 0
    pool = None                 # the engine's pool summary after the last job (pool cache, /v1/pool)
    panel = None                # k31_panel.Panel (the control panel)
    pool_time = 0.0
    think = None                # k31_think.Settings ([ REASONING CONTROL ], --thinking-control on)
    asks = {}                   # a summary's ask by its text (think_ask; at most ASKS_MAX, the oldest goes)
    asks_lock = threading.Lock()
    ins = None                  # the token counts of the texts REASONING CONTROL inserts (think_ins)
    sg = None                   # Structured (structured output); None: K31_STRUCTURED=0, every request as before the feature
    xtml_mask = True            # K31_XTML_MASK (default 1): enforce tool-less XTML control-token logit mask in engine
    clock = None                # Clock (--idle-clock): the GPU clocks while no inference runs
    vision = False              # Vision (MoonViT + PatchMergerV2) enabled on this endpoint
    media_cfg = None
    media_pad_id = 163605


class Clock:
    """    the fleet's GPU clocks while the engine has nothing to do, through every node's k31_clockd.py (root, k31-install.sh
    clockd install). wake before a job or an exchange goes to the engine: the clocks back up (the fleet's cap), the
    answers waited for (milliseconds). After idle_s seconds with nothing on the engine (no job running or waiting, no
    command whose answer is pending: Engine.qs empty) every node is asked down (300 MHz). A node that answers nothing
    (no daemon) is left as it is; one that went up by itself (its GPU was used) is asked down again while all stays idle.
    wake and the decision to go down meet under one lock: wake writes last, then reads downing; the loop sets
    downing, then reads last (no job can slip between the decision and the clocks going down)."""

    def __init__(self, addrs, port, idle_s):
        self.addrs, self.port, self.idle_s = list(addrs), port, idle_s
        self.lock = threading.Lock()
        self.state, self.since, self.last = "up", time.time(), time.time()
        self.downing = False
        self.nodes = {a: {} for a in self.addrs}      # each node's last answer
        self.wakes = self.downs = 0
        self.wake_ms = self.down_ms = None
        self.ev = []                                   # the last changes (at most 32)
        threading.Thread(target=self._loop, daemon=True, name="clock").start()

    def _note(self, what):
        self.ev = (self.ev + [f"{time.strftime('%H:%M:%S')} {what}"])[-32:]

    def _ask1(self, addr, cmd, timeout):
        try:
            with socket.create_connection((addr, self.port), timeout=timeout) as s:
                s.settimeout(timeout)
                s.sendall((cmd + "\n").encode())
                buf = b""
                while not buf.endswith(b"\n") and len(buf) < 8192:
                    c = s.recv(4096)
                    if not c:
                        break
                    buf += c
            r = json.loads(buf.decode())
        except (OSError, ValueError) as e:
            r = {"ok": False, "why": f"no answer ({e.__class__.__name__})", "missing": True}
        r["at"] = round(time.time(), 3)
        return r

    def _ask(self, cmd, timeout=2.0):
        out = {}
        def one(a):
            out[a] = self._ask1(a, cmd, timeout)
        ths = [threading.Thread(target=one, args=(a,), daemon=True) for a in self.addrs]
        for t in ths:
            t.start()
        for t in ths:
            t.join(timeout + 1)
        for a in self.addrs:
            self.nodes[a] = out.get(a) or {"ok": False, "why": "no answer (timeout)", "missing": True}
        return self.nodes

    @staticmethod
    def busy():
        e = Ctx.engine
        return e is not None and (e.running > 0 or e.waiting > 0 or len(e.qs) > 0)

    def wake(self, why="job"):
        self.last = time.time()
        if self.state == "up" and not self.downing:
            return
        with self.lock:
            self.last = time.time()
            if self.state == "up":
                return
            t0 = time.time()
            r = self._ask("up")
            self.state, self.since = "up", time.time()
            self.wakes += 1
            self.wake_ms = round((time.time() - t0) * 1000, 1)
            bad = [a for a, x in r.items() if not x.get("ok")]
            self._note(f"up ({why}, {self.wake_ms} ms){' no answer: ' + ','.join(bad) if bad else ''}")

    def _down(self, why):
        t0 = time.time()
        r = self._ask("down")
        self.state, self.since = "down", time.time()
        self.downs += 1
        self.down_ms = round((time.time() - t0) * 1000, 1)
        bad = [f"{a} ({x.get('why')})" for a, x in r.items() if not x.get("ok")]
        self._note(f"down ({why}, {self.down_ms} ms){' not down: ' + ', '.join(bad) if bad else ''}")

    def _loop(self):
        n = 0
        while True:
            time.sleep(1)
            n += 1
            try:
                if self.busy():
                    self.last = time.time()
                    continue
                if self.state == "up" and time.time() - self.last >= self.idle_s:
                    with self.lock:
                        self.downing = True
                        try:
                            if self.state == "up" and not self.busy() and time.time() - self.last >= self.idle_s:
                                self._down(f"idle {self.idle_s} s")
                        finally:
                            self.downing = False
                elif self.state == "down" and n % 30 == 0:      # a node up by itself (its GPU used): down again while all stays idle
                    r = self._ask("state", 1.0)
                    ups = [a for a, x in r.items() if x.get("ok") and x.get("state") == "up"]
                    if ups:
                        with self.lock:
                            self.downing = True
                            try:
                                if self.state == "down" and not self.busy() and time.time() - self.last >= self.idle_s:
                                    self._down("again: " + ",".join(ups))
                            finally:
                                self.downing = False
            except Exception:
                traceback.print_exc()

    def brief(self):
        return {"state": self.state, "since_unix": round(self.since, 3), "idle_s": self.idle_s,
                "nodes_down": sum(1 for x in self.nodes.values() if x.get("ok") and x.get("state") == "down"), "nodes": len(self.addrs)}

    def view(self):
        return dict(self.brief(), port=self.port, wakes=self.wakes, downs=self.downs, wake_ms=self.wake_ms, down_ms=self.down_ms,
                    idle_for_s=round(time.time() - self.last, 1), busy=self.busy(), events=list(self.ev),
                    node=[dict(addr=a, **{k: v for k, v in x.items() if k in ("ok", "state", "sm_mhz", "util", "power_w", "why", "missing", "at", "by", "lock_ms")})
                          for a, x in self.nodes.items()])


def think_ask(text, branch=False):
    """ the ids after the reply so far that ask the model for a summary beside its reply (Expert Atlas's step
    and branch): the thinking closed and the assistant's message ended as the template writes them, a user turn with
    the text, and an assistant turn begun with an empty thinking and its response open (+ the form's first heading for
    a branch). Taken from the model's own template: a 2-turn conversation's ids after its assistant's reasoning"""
    k = (text, branch)
    with Ctx.asks_lock:
        got = Ctx.asks.get(k)
    if got is None:
        tk = Ctx.tk
        base = [{"role": "user", "content": "x"}, {"role": "assistant", "reasoning_content": "RRRR", "content": ""}]
        r = tk.apply_chat_template(base + [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True, thinking=True)
        r = [int(i) for i in (r["input_ids"] if hasattr(r, "keys") else r)]
        rr = [int(i) for i in tk.encode("RRRR", add_special_tokens=False)]
        # the assistant's reasoning is the first RRRR (before it: the template's own text and "x"); the ask's text may hold
        # the same ids further on
        hits = [i for i in range(len(r) - len(rr) + 1) if r[i:i + len(rr)] == rr]
        if not hits:
            raise ValueError("think_ask: the template's text has no RRRR")
        at = hits[0] + len(rr)
        O, C, S = (tk.convert_tokens_to_ids(t) for t in ("<|open|>", "<|close|>", "<|sep|>"))
        enc = lambda t: [int(i) for i in tk.encode(t, add_special_tokens=False)]
        got = r[at:] + [C] + enc("think") + [S] + [O] + enc("response") + [S] + (enc(k31_think.BRANCH_HEADING) if branch else [])
        with Ctx.asks_lock:
            while len(Ctx.asks) >= ASKS_MAX:      # a request's own texts (k31_thinking) must not pile up
                Ctx.asks.pop(next(iter(Ctx.asks)))
            Ctx.asks[k] = got
    return got


ASKS_MAX = 32


def think_ins():
    """ the token counts of the texts REASONING CONTROL inserts, for its room checks: each with a line
    break of its own in front (the longer form of k31_think.inserted)"""
    if Ctx.ins is None:
        tk = Ctx.tk
        enc = lambda t: [int(i) for i in tk.encode(t, add_special_tokens=False)]
        ins = lambda t: len(enc(k31_think.inserted(t, False)))
        close = 1 + len(enc("think")) + 1      # <|close|> think <|sep|>
        end = ins(k31_think.CK_END + "\n") + ins(k31_think.CK_RESUME)
        Ctx.ins = {"cut": ins(k31_think.WRAP) + close, "close": len(enc("\n")) + close, "ck_end": end,
                   "checkpoint": ins(k31_think.CK_OPEN) + end, "branch": ins(k31_think.BRANCH_LABEL) + len(enc(k31_think.BRANCH_RESUME))}
    return Ctx.ins


def engine_swap(pairs, progress):
    """the panel's exchange (k31_panel.Panel swap=): blocks until rank 0 says done (1), refused (2) or failed and stopping
    (3); progress(done, pairs, seconds, state) on every event. ConnectionError when the engine stopped without a word."""
    eng = Ctx.engine
    jid = eng.swap(pairs)
    try:
        while True:
            ev = eng.next_event(jid, 1800)
            if ev is None:
                raise TimeoutError("no word from the engine for 30 minutes")
            if ev[0] == EV_XSWAP:
                progress(ev[1], ev[2], ev[3], ev[4])
                if ev[4] != 0:
                    return ev[4], ev[1]
    finally:
        with eng.wlock:
            eng.qs.pop(jid, None)


def engine_bits(pairs, progress):
    """ the panel's bit exchange (k31_panel.Panel bitswap=): blocks until rank 0 says done (1), refused
    (2) or failed and stopping (3); progress(done, pairs, seconds, state) on every event"""
    eng = Ctx.engine
    jid = eng.bits(pairs)
    try:
        while True:
            ev = eng.next_event(jid, 1800)
            if ev is None:
                raise TimeoutError("no word from the engine for 30 minutes")
            if ev[0] == EV_XBITS:
                progress(ev[1], ev[2], ev[3], ev[4])
                if ev[4] != 0:
                    return ev[4], ev[1]
    finally:
        with eng.wlock:
            eng.qs.pop(jid, None)


def engine_sched(share=None, short=None, preempt=None, spec_tree=None, two_pass=None):
    """the panel's schedule (k31_panel.Panel sched=, GET / POST /v1/schedule): Engine.sched on the front's engine"""
    return Ctx.engine.sched(share, short, preempt, spec_tree, two_pass)


# ------------------------------------------------------------------------------------------------ structured output
class Refuse(ValueError):
    """ a request the front answers with a 400 before any header of the reply; str is
    what the client gets. Clients sort a 400 by its words
 so a text that holds a piece of the
    request, or of another program's message, goes through clean_text, and only a refusal about tool_choice names it.
    why: what the log gets beside the text (the reason the feature is not available: IMPL.md 14.2 e)"""

    def __init__(self, text, code=None, why=""):
        ValueError.__init__(self, text)
        self.code, self.why = code, why


def unavailable_text(field):
    """(IMPL.md 14.2 e) the 400 of a request that needs the feature while it cannot be used: that it is not available
    and what to do, nothing more. The reason (with file paths: the library's place) goes to the log and /health"""
    return f"{field}: structured output is not available on this server now: send the request without {field}"


def clean_text(text):
    """a text as a client may get it: k31_schema's rule for its own refusals masks the words and numbers
    clients sort errors by, and writes what cannot be encoded as an escape"""
    return k31_schema.SchemaError("", "front", None, "", text, text).message


def refused_schema(field, msg):
    """the 400 for an answer's schema that passed the check and the grammar library does not take; a
    checker that ran out of time or died on it says nothing of the library's inside (IMPL.md 12.4 j)"""
    if msg in ("timeout", "crashed") or msg.startswith("not asked"):
        return f"{field}: the schema is too costly for the grammar library: make it smaller or simpler (fewer alternatives, patterns and counted strings)"
    # the library's first line, without the place in the grammar text it names first ("at 2(7): ")
    return clean_text(f"{field}: the grammar library does not take the schema ({re.sub(r'^at [0-9]+(?:[(][0-9]+[)])?: ', '', k31_llg.brief(msg, 200))})")


def read_format(req):
    """The field that asks for a JSON answer: response_format json_object /
    json_schema, then guided_json, then structured_outputs {"json": schema} / {"json_object": true}.
    -> None (absent, null, {"type": "text"}: no constraint) or (field, schema, what the model's encoder gets as
    response_format; None: the request's own). schema None: any JSON object. Refuse for a shape the front does not
    take and for a regex, choice or grammar constraint. name, strict and description are not read (GLM's rule: the
    schema is always enforced). Before the feature a broken shape (response_format: 5) was a 200 without a word"""
    def parsed(v, field):
        if isinstance(v, str):      # a string that holds the schema's JSON (GLM takes it too)
            try:
                return json.loads(v)
            except ValueError:
                raise Refuse(f"{field}: the schema is a string that is not JSON") from None
            except RecursionError:      # nested deeper than Python's parser goes (it was a 500 and a Traceback)
                raise Refuse(f"{field}: the schema is a string whose JSON nests too deep") from None
        return v

    rf = req.get("response_format")
    if rf is not None:
        if not isinstance(rf, dict):
            raise Refuse('response_format must be an object such as {"type": "json_object"}')
        ty = rf.get("type")
        if ty == "json_object":
            return "response_format", None, None
        if ty == "json_schema":
            js = rf.get("json_schema")
            if not isinstance(js, dict) or "schema" not in js:
                raise Refuse("response_format json_schema needs json_schema.schema (a JSON schema object)")
            s = parsed(js["schema"], "response_format")
            return "response_format", s, None if s is js["schema"] else {"type": "json_schema", "json_schema": dict(js, schema=s)}
        if ty != "text":
            raise Refuse('response_format.type must be "text", "json_object" or "json_schema"')
    if req.get("guided_json") is not None:
        s = parsed(req["guided_json"], "guided_json")
        return "guided_json", s, {"type": "json_schema", "json_schema": {"schema": s}}
    so = req.get("structured_outputs")
    if so is not None and not isinstance(so, dict):
        raise Refuse('structured_outputs must be an object such as {"json": {...}}')
    so = so or {}
    if any(req.get("guided_" + k) is not None or so.get(k) is not None for k in ("regex", "choice", "grammar")):
        raise Refuse("regex, choice and grammar constraints are not supported: use response_format json_object or json_schema")
    if so.get("json") is not None:
        s = parsed(so["json"], "structured_outputs")
        return "structured_outputs", s, {"type": "json_schema", "json_schema": {"schema": s}}
    if so.get("json_object") is True:
        return "structured_outputs", None, {"type": "json_object"}
    if any(k not in ("json", "json_object") for k in so):
        raise Refuse("structured_outputs takes json (a JSON schema) or json_object (true)")
    return None


def tool_name(t):
    """a declared tool's name: OpenAI's {"type": "function", "function": {"name": ...}} or the flat {"name": ...}, as
    k31_gram.prepare_tools reads a list"""
    fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
    return fn.get("name") if isinstance(fn, dict) else None


def read_tool_choice(tc, tools):
    """design 5.5 -> (mode, the named function): "auto" | "none" | "required" | "named". Absent or null: auto with
    tools, none without; {"type": "auto" | "none" | "required"} as the word. Before the feature every object meant
    "required" and a function's name was not read. Every refusal's text names tool_choice (opencode 2.x then sends
    the request again with "auto") and holds nothing of the request"""
    if isinstance(tc, dict) and isinstance(tc.get("type"), str) and tc["type"] in ("auto", "none", "required"):
        tc = tc["type"]
    if tc is None:
        return ("auto" if tools else "none"), None
    if isinstance(tc, dict):
        fn = tc.get("function")
        name = fn.get("name") if tc.get("type") == "function" and isinstance(fn, dict) else None
        if not isinstance(name, str) or not name:
            raise Refuse('tool_choice must be "auto", "none", "required" or {"type": "function", "function": {"name": ...}}')
        if not isinstance(tools, list) or name not in [tool_name(t) for t in tools]:
            raise Refuse("tool_choice names a function that tools does not declare")
        return "named", name
    if not isinstance(tc, str) or tc not in ("auto", "none", "required"):
        raise Refuse('tool_choice must be "auto", "none", "required" or {"type": "function", "function": {"name": ...}}')
    if tc == "required" and not tools:
        raise Refuse('tool_choice "required" needs a non-empty tools list')
    return tc, None


AS_BEFORE = "runs without a grammar, as before the feature"      # the log's words for a request of rows 4 to 7 that gets no grammar
# (IMPL.md 14.2 d) R5_IN_A_ROW jobs with a grammar in a row that end with DONE reason 5 (the ranks' masks differed),
# without a constrained reply that ended well between them, suspend the feature for R5_SUSPEND_S seconds
R5_IN_A_ROW, R5_SUSPEND_S = 3, 60.0


def load_modules():
    """(IMPL.md 14.3 j) k31_schema, k31_llg and k31_gram into this module's names -> "" or why they cannot be imported
    (missing from the package, or broken): the feature is then not available, and the front goes on"""
    global k31_schema, k31_llg, k31_gram
    if k31_gram is not None:
        return ""
    try:
        import k31_schema as sc, k31_llg as ll, k31_gram as gr
    except Exception as e:
        return f"the front's modules k31_schema, k31_llg and k31_gram cannot be imported ({type(e).__name__}: {e})"
    k31_schema, k31_llg, k31_gram = sc, ll, gr
    return ""


class Structured:
    """ What the front holds for
    constrained replies, and which request gets which grammar:

      row  the request                                                  its reply
      1    response_format, no tools                                    JSON of the schema
      2    response_format + tools, tool_choice auto or absent          that JSON and no call, or one call or more
      3    response_format + tools + tool_choice "none"                 that JSON
      4    tool_choice "required"                                       one call or more
      5    tool_choice a named function                                 one call of it
      6    response_format + "required" or a named function             an empty answer, calls as 4 / 5
      7    tools, tool_choice auto or absent, K31_STRUCTURED_AUTO=1     its calls, if any, are held to the tools
      8    anything else                                                plain reply (tool-less XTML control-token mask on engine)

    A call is held to its frame and a declared name, its arguments as far as its tool's tier goes (k31_gram). A
    response_format schema that the check or the library refuses is a 400; a tool's schema never is (what cannot be
    written is loosened, and logged once a tool list). While the feature cannot be used (no library here or on the
    engine, an engine from before it, no answer to the vocabulary command) rows 1 to 3 get a 400 that says so and
    rows 4 to 7 run as before the feature, with a log line; so does any request whose tool list gets no grammar at
    all (rows 2 and 6 too), and one that declares tools in a system message.
    Switches (the front's environment; IMPL.md 14.3 k: an empty or unreadable value is the default, with a log line):
    K31_STRUCTURED_AUTO (1), K31_STRUCTURED_DRAFTS (1: the answer's job may use drafts), K31_STRUCTURED_ROW2_TEXT (0:
    row 2 without text before the calls; 1: k31_gram's restricted form), K31_STRUCTURED_WAIT_S (15, from 1 to 120:
    seconds a request waits for the engine's answer to the vocabulary command), K31_LLG_LIB (the library file,
    k31_llg.lib_path). Tests only: K31_TEST_SUSPEND_S (R5_SUSPEND_S; 0: no suspension)."""

    def __init__(self, tk):
        self.auto = switch("K31_STRUCTURED_AUTO", 1) == 1
        self.drafts = switch("K31_STRUCTURED_DRAFTS", 1) == 1
        self.row2_text = switch("K31_STRUCTURED_ROW2_TEXT", 0) == 1
        self.wait_s = switch("K31_STRUCTURED_WAIT_S", 15.0, 1.0, 120.0, float)
        self.r5_s = switch("K31_TEST_SUSPEND_S", R5_SUSPEND_S, 0.0, 3600.0, float)
        self.lock = threading.Lock()          # the fields below
        self.logged = {}                      # a tool list's key -> how many of its log lines are written (the newest 256 lists)
        self.count = {"constrained": 0, "as_before": 0, "refused": 0, "failed_retry": 0, "failed": 0, "sent_again": 0}
        self.r5_n, self.r5_until = 0, 0.0     # (14.2 d) reason-5 endings in a row; the end of a suspension
        self.lib, self.table, self.hash, self.version, self.err, self.lib_why = None, b"", 0, 0, "", ""
        self.tok = self.frame = self.checker = self.cache = None
        self.err = load_modules()
        if self.err:
            log(f"structured output: off: {self.err}")
            return
        self.lib = k31_llg.lib_path()
        self.cache = k31_gram.Cache()
        try:
            self.tok = k31_llg.Tok.from_encoding(tk.model, tk.special_tokens)
            self.frame = k31_gram.Frame(self.tok)
            self.table = k31_llg.vocab_table(self.tok)
            self.hash = k31_llg.fnv64(self.table)
            # the checker's process is started here, before the first request, and builds its tokenizer once
            self.checker = k31_llg.Checker(self.lib, self.table)
        except (ValueError, AttributeError, k31_llg.LibError) as e:
            self.err = f"the front cannot make the vocabulary table ({e})"
        why = self.front_why()
        log(f"structured output: {'off: ' + why if why else 'on'}; library {self.lib} ({version_text(self.version)}), vocabulary table {len(self.table)} bytes "
            f"{self.hash:#018x}, auto {int(self.auto)}, drafts {int(self.drafts)}, row-2 text {int(self.row2_text)}")

    def front_why(self):
        """why the front itself cannot check a grammar ("" = it can): its table, its library, the checker's process
        (a start that failed is tried again by k31_llg after 10 s)"""
        if self.err:
            return self.err
        if not self.version:
            try:
                self.version = self.checker.start()
            except k31_llg.LibError as e:
                self.lib_why = f"the front has no usable grammar library ({k31_llg.brief(str(e), 160)})"
                return self.lib_why
        return ""

    def health(self):
        eng = Ctx.engine.gram_health() if Ctx.engine is not None else {"state": "off"}
        susp = self.suspended()
        # (IMPL.md 14.2 e) the whole reason, with the library's place, is shown here and logged: a client is not told
        why = self.err or ("" if self.version else self.lib_why or "the front has no usable grammar library") or susp or eng.get("why", "")
        ck = self.checker
        return {"state": "off" if not self.version else "suspended" if susp else eng["state"], **({"why": why} if why else {}),
                "auto": self.auto, "drafts": self.drafts, "wait_s": self.wait_s,
                "row2_text": self.row2_text, "library": {"file": self.lib, "version": version_text(self.version)},
                "vocabulary_table": {"bytes": len(self.table), "hash": f"{self.hash:#018x}"}, "engine": eng,
                "checker": {"starts": ck.starts, "crashes": ck.crashes, "timeouts": ck.timeouts} if ck is not None else None,
                "kept": len(self.cache) if self.cache is not None else 0, "requests": dict(self.count)}

    def counted(self, what):
        with self.lock:
            self.count[what] += 1

    def suspended(self):
        """(IMPL.md 14.2 d) why the feature is suspended now, or "": requests are then treated as while it is not
        available (rows 1 to 3 a 400, rows 4 to 7 as before), until the time is over and a request may try again"""
        with self.lock:
            left = self.r5_until - time.time()
        return (f"suspended for {left:.1f} s more: {R5_IN_A_ROW} or more jobs with a grammar in a row ended with DONE reason 5 "
                f"(the ranks' masks differed)") if left > 0 else ""

    def ended(self, r5):
        """(IMPL.md 14.2 d) a job with a grammar ended: r5 = with DONE reason 5 (counted; from R5_IN_A_ROW in a row on, each
        one suspends the feature for r5_s seconds from then), else well (the count starts again)"""
        with self.lock:
            if not r5:
                self.r5_n = 0
                return
            self.r5_n += 1
            if self.r5_n < R5_IN_A_ROW or self.r5_s <= 0:
                return
            new = self.r5_until <= time.time()
            self.r5_until = time.time() + self.r5_s
            n = self.r5_n
        if new:
            log(f"structured: suspended for {self.r5_s:g} s: {n} jobs with a grammar in a row ended with DONE reason 5 (the ranks' masks "
                f"differed); response_format requests get the 400 of a feature that is not available, forced tool calls run as before")

    def tool_lines(self, prepared):
        """a prepared tool list's log lines that are not written yet: its tiers once, later what a new form adds"""
        with self.lock:
            n = self.logged.pop(prepared.key, 0)
            self.logged[prepared.key] = len(prepared.notes)
            while len(self.logged) > 256:
                self.logged.pop(next(iter(self.logged)))
        return ["structured: " + x for x in prepared.notes[n:]]

    def as_before(self, row, why, notes):
        # (the line is counted where a reply logs it, Handler.chat: POST /tokenize renders a request the same way)
        notes.append(f"structured: row {row} {AS_BEFORE}: {why}")

    def unavailable(self, row, field, why, notes):
        """the feature cannot be used now: rows 1 to 3 are refused, rows 4 to 7 run as before it. The
        client is not told why (IMPL.md 14.2 e: the reason may name a file of the server); the log and /health are"""
        if row <= 3:
            raise Refuse(unavailable_text(field), why=why)
        self.as_before(row, why, notes)

    def plan(self, req, msgs, tools, mode, name, notes):
        """The request's row and what its grammar needs -> a Constraint (its text is made by Constraint.make, once
        the thinking is decided), or None: row 8, or a request that runs as before the feature (`notes` gets the
        log's line). Refuse: a 400. OSError: the engine cannot be reached"""
        fmt = read_format(req)
        if fmt is not None:
            row = 6 if mode in ("required", "named") else 2 if tools and mode == "auto" else 3 if tools else 1
        elif mode in ("required", "named"):
            row = 4 if mode == "required" else 5
        elif tools and mode == "auto" and self.auto:
            row = 7
        else:
            return None
        field = fmt[0] if fmt is not None else None
        why = self.front_why() or self.suspended()
        ok, why = (False, why) if why else Ctx.engine.gram_ready()
        if not ok:
            return self.unavailable(row, field, why, notes)
        schema = prepared = None
        if row <= 3:
            # a stop string could cut the JSON. Rows 4 to 6 take stop strings and do not apply them
            # (_run: a match in the text before a forced call ended the reply without its call), row 7 as before.
            # Only "no stop" passes here: null, "", or a list of "" (an object's keys were taken as stop strings and
            # cut the JSON; a list of numbers was a 500 after the job ran)
            st = req.get("stop")
            if not (st is None or st == "" or (isinstance(st, list) and all(s == "" for s in st))):
                raise Refuse(f"stop: stop strings cannot be combined with {field} (they could cut the JSON): leave stop out")
            try:
                schema = k31_schema.check({"type": "object"} if fmt[1] is None else fmt[1], field)
            except k31_schema.SchemaError as e:
                raise Refuse(str(e)) from None
        if row not in (1, 3):
            if not isinstance(tools, list):
                raise Refuse('tools must be a list of {"type": "function", "function": {...}} objects')
            if any(isinstance(m, dict) and m.get("role") == "system" and m.get("tools") for m in msgs):
                return self.as_before(row, "a system message declares tools (design 5.2)", notes)
            lines = []
            try:
                prepared = k31_gram.prepare_tools(tools, self.frame, self.checker, self.cache, lines)
            except ValueError as e:               # a tool without a name
                raise Refuse(clean_text(str(e))) from None
            except k31_llg.LibError as e:
                return self.unavailable(row, field, f"the checker's process failed ({k31_llg.brief(str(e), 160)})", notes)
            if prepared is None:
                notes.extend("structured: " + x for x in lines)
                return self.as_before(row, "no grammar can be made for this tool list", notes)
        return Constraint(self, row, field, schema, prepared, mode, name, req.get("parallel_tool_calls") is not False, fmt[2] if fmt is not None else None)


class Constraint:
    """ one request's constraint: its row of Structured's table and, after make,
    the grammar's text and the bytes that follow the ids of the answer's job"""

    def __init__(self, sg, row, field, schema, prepared, mode, name, parallel, encoder_format):
        self.sg, self.row, self.field, self.schema, self.prepared = sg, row, field, schema, prepared
        self.mode, self.name, self.parallel, self.encoder_format = mode, name, parallel, encoder_format
        self.text, self.blob = None, b""

    def make(self, think, notes):
        """The reply's grammar, with thinking (the answer's job starts behind the front's <|close|>think<|sep|>, so
        the text begins with <|open|>response<|sep|>) or without -> True; False: this tool list gets no grammar in
        this form, or the checker's process is gone, and the request runs as before the feature. Refuse: the
        answer's schema is refused (rows 1 to 3; a 400)"""
        sg = self.sg
        try:
            if self.prepared is None:
                text = k31_gram.answer_grammar(sg.frame, self.schema, think, sg.checker, sg.cache, self.field)
            else:
                text = k31_gram.tools_grammar(sg.frame, self.prepared, "auto" if self.row in (2, 7) else self.mode, name=self.name, parallel=self.parallel,
                                              think=think, answer_schema=self.schema, response_empty=self.row == 6, row2_text=sg.row2_text,
                                              param=self.field or "response_format")
        except k31_schema.SchemaError as e:
            raise Refuse(str(e)) from None
        except k31_llg.GrammarError as e:
            raise Refuse(refused_schema(self.field, self.regex_reason(str(e)))) from None
        except k31_llg.LibError as e:
            sg.unavailable(self.row, self.field, f"the checker's process failed ({k31_llg.brief(str(e), 160)})", notes)
            return False
        finally:
            if self.prepared is not None:
                notes.extend(sg.tool_lines(self.prepared))
        if text is None:
            sg.as_before(self.row, "no grammar can be made for this tool list in this form", notes)
            return False
        self.text, self.blob = text, k31_gram.job_blob(text, sg.drafts)
        return True

    def regex_reason(self, msg):
        """ The library's refusal of a pattern its regular expressions cannot parse (look-around, a
        backreference ...) is "regex parse error:" on its first line, then the pattern, a caret line and the reason
        ("error: look-around, including look-ahead and look-behind, is not supported"). k31_gram keeps the first line
        alone, so the 400 ended at "regex parse error:" and named nothing. For that form the answer's schema is checked
        once more for the whole message, and its reason's line (the library's own words: the pattern is not taken)
        is added to the first line. Any other message, or no answer: the message as it is"""
        if self.schema is None or not msg.rstrip().endswith("regex parse error:"):
            return msg
        try:
            ok, whole = self.sg.checker.check(k31_gram.answer_grammar(self.sg.frame, self.schema, False))
        except (k31_llg.LibError, k31_llg.GrammarError, ValueError):
            return msg
        for ln in ([] if ok else whole.split("\n")[1:]):
            if re.match(r"\s*[0-9]+ \| ", ln):      # the grammar's own lines follow the message
                break
            if ln.startswith("error: "):
                return msg.rstrip() + " " + ln[len("error: "):].strip()
        return msg


# the launcher's own routes (k31_launcher.py on this host): passed on, so
# that the panel opened on the front's port has the start / stop / settings / health check too; 404 without a launcher
LAUNCHER_ROUTES = {"/v1/launch/sets", "/v1/launch/status", "/v1/launch/start", "/v1/launch/stop", "/v1/launch/restart", "/v1/launch/settings",
                   "/v1/launch/nodes", "/v1/launch/check", "/v1/launch/dist-check", "/v1/launch/placement", "/v1/launch/inference-check",
                   "/v1/launch/links", "/v1/launch/dump", "/v1/launch/sysmap"}
PANEL_ETAGS = {"/v1/experts/placement", "/v1/experts/learn", "/v1/launch/allocs", "/v1/schedule", "/v1/progress"}
GZIP_ENCODING = re.compile(r"gzip(?:\s*;\s*q=(?:1(?:\.0*)?|0\.\d*[1-9]\d*))?", re.I)
PAGE = {}
PAGE_LOCK = threading.Lock()


def to_launcher_path(p):
    """ the launcher's routes: these, and the weights tool's /v1/weights/* (the panel's [ WEIGHTS ])"""
    p = p.rstrip("/")
    return p in LAUNCHER_ROUTES or p.startswith("/v1/weights/")


def to_launcher(method, path, body, headers):
    """Return status, headers and body from the launcher, or None when it does not answer."""
    import http.client
    try:
        c = http.client.HTTPConnection("127.0.0.1", int(os.environ.get("K31_LAUNCHER_PORT", "8141")), timeout=30)
        try:
            c.request(method, path, body=body, headers=headers)
            r = c.getresponse()
            return r.status, r.getheaders(), r.read()
        finally:
            c.close()
    except OSError:
        return None


def err_body(msg, typ="invalid_request_error", code=None):
    return {"error": {"message": msg, "type": typ, "param": None, "code": code}}


def declared_tool_names(tools, msgs, mode, named=None):
    """Set of tool names allowed to be emitted as tool_calls for this request (empty when no tools or tool_choice=none)."""
    if mode == "none":
        return frozenset()
    names = set()
    sys_tools = [m.get("tools") for m in (msgs or []) if isinstance(m, dict) and m.get("role") == "system" and m.get("tools")]
    for src in [tools] + sys_tools:
        if not isinstance(src, list):
            continue
        for t in src:
            fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
            n = fn.get("name") if isinstance(fn, dict) else None
            if isinstance(n, str) and n:
                names.add(n)
    if not names:
        return frozenset()
    if mode == "named" and named:
        return frozenset([named]) if named in names else frozenset()
    return frozenset(names)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "k31-openai/1"

    def log_message(self, fmt, *a):
        pass

    # ---- plumbing
    def _json(self, code, obj, gz=False, etag=False):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json", gz, etag)

    def _send(self, code, b, ctype, gz=False, etag=False, cache=None, compressed=None):
        vary = gz and len(b) >= 1024
        tag = None
        if etag and code == 200:
            tag = etag if isinstance(etag, str) else 'W/"%s"' % hashlib.sha1(b).hexdigest()[:20]
            tags = self.headers.get("If-None-Match", "").split(",")
            if any(t.strip().removeprefix("W/") in ("*", tag.removeprefix("W/")) for t in tags):
                self.send_response(304)
                self.send_header("ETag", tag)
                self.send_header("Cache-Control", cache or "private, no-cache")
                if vary:
                    self.send_header("Vary", "Accept-Encoding")
                self.end_headers()
                return
        encoding = self.headers.get("Accept-Encoding", "")
        use_gzip = vary and any(GZIP_ENCODING.fullmatch(part.strip()) for part in encoding.split(","))
        if use_gzip:
            b = compressed if compressed is not None else gzip.compress(b, 1, mtime=0)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if tag or cache:
            self.send_header("Cache-Control", cache or "private, no-cache")
        if tag:
            self.send_header("ETag", tag)
        if vary:
            self.send_header("Vary", "Accept-Encoding")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(b)))
        if code == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        self.wfile.write(b)

    def _auth(self):
        if not Ctx.keys:
            return True
        h = self.headers.get("Authorization", "")
        k = h[7:].strip() if h.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
        if hashlib.sha256(k.encode()).hexdigest() in Ctx.keys:
            return True
        self._json(401, err_body("invalid API key", "authentication_error"))
        return False

    def do_GET(self):
        if self.path.rstrip("/") == "/health":
            eng = Ctx.engine      # 200 only while the engine connection is up; 503 not connected / disconnected
            st = eng.state if eng is not None else "none"
            h = {"status": "ok" if st == "connected" else "error",
                 "engine": {"state": st, "since_s": round(time.time() - eng.state_t, 1) if eng is not None else None,
                            **({"last_error": eng.last_error} if eng is not None and eng.last_error else {})}}
            if Ctx.pool:
                p = Ctx.pool
                h["pool"] = {k: p.get(k) for k in ("block_positions", "pages", "free_pages", "shared_pages", "snapshots", "plans", "continued",
                                                    "shared", "new", "cold", "evicted_slots", "evicted_blocks", "reused_tokens", "prompt_tokens")}
                h["pool"]["convs"] = len(p.get("convs", []))
            if Ctx.think is not None:      # the thinking settings for the requests that start now (as Expert Atlas)
                h["thinking"] = Ctx.think.health()
            # the feature's state for the requests that start now
            h["structured"] = Ctx.sg.health() if Ctx.sg is not None else {"state": "off", "why": "K31_STRUCTURED=0"}
            h["vision"] = {"state": "ready" if (Ctx.vision and k31_vision.PIL_AVAILABLE) else "off",
                           **({"why": k31_vision.PIL_ERR} if (Ctx.vision and not k31_vision.PIL_AVAILABLE) else {})}
            h["clock"] = Ctx.clock.brief() if Ctx.clock is not None else {"state": "off"}      # Clock
            return self._json(200 if st == "connected" else 503, h)
        u = urlsplit(self.path)
        path = u.path.rstrip("/")
        if path == "/panel" and Ctx.panel is not None:      # the page itself holds no data: no key (as Expert Atlas)
            try:
                page = Ctx.panel.page
                with PAGE_LOCK:
                    st = os.stat(page)
                    key = (page, st.st_mtime_ns, st.st_size)
                    if PAGE.get("key") != key:
                        with open(page, "rb") as f:
                            b = f.read()
                        PAGE.update(key=key, raw=b, gz=gzip.compress(b, 6, mtime=0),
                                    etag='W/"%s"' % hashlib.sha1(b).hexdigest()[:20])
                    b, gz, tag = PAGE["raw"], PAGE["gz"], PAGE["etag"]
            except OSError:
                return self._json(404, err_body("the panel page is not installed"))
            return self._send(200, b, "text/html; charset=utf-8", gz=True, etag=tag, compressed=gz)
        if not self._auth():
            return
        if to_launcher_path(u.path):
            return self._launcher("GET", None)
        if u.path.rstrip("/") == "/v1/clock":      # the GPU clocks while no inference runs (Clock)
            if Ctx.clock is None:
                return self._json(200, {"state": "off", "why": "the front runs without --idle-clock (the setting IDLE_CLOCK off, or no node)"})
            return self._json(200, Ctx.clock.view())
        if u.path.rstrip("/") == "/v1/thinking":      # [ REASONING CONTROL ]'s settings
            if Ctx.think is None:
                return self._json(404, err_body("/v1/thinking: the thinking control is off (--thinking-control off)"))
            return self._json(200, Ctx.think.view(), gz=True, etag=True)
        if Ctx.panel is not None:
            eng = Ctx.engine
            query = parse_qs(u.query)
            r = Ctx.panel.get(path, query, Ctx.pool,
                              {"state": eng.state, "running": eng.running, "waiting": eng.waiting} if eng is not None else None)
            if r is not None:
                tag = path in PANEL_ETAGS or (path == "/v1/experts/usage" and query.get("totals", ["1"])[0] == "0")
                if isinstance(r[1], (bytes, bytearray)):
                    return self._send(r[0], r[1], "application/octet-stream", gz=True, etag=tag, cache=None if tag else "no-store")
                return self._json(r[0], r[1], gz=True, etag=tag)
        if self.path.rstrip("/") in ("/metrics", "/v1/metrics"):      # Prometheus text, vLLM's names
            m = Ctx.model_id
            pl = Ctx.pool or {}
            pool_m = "".join(f'k31_pool_{k}{{model_name="{m}"}} {pl.get(k, 0)}\n' for k in
                             ("free_pages", "shared_pages", "snapshots", "continued", "shared", "new", "evicted_slots", "evicted_blocks",
                              "reused_tokens", "prompt_tokens")) if pl else ""
            b = (f'vllm:num_requests_running{{model_name="{m}"}} {Ctx.engine.running}\n'
                 f'vllm:num_requests_waiting{{model_name="{m}"}} {Ctx.engine.waiting}\n'
                 f'vllm:request_success_total{{model_name="{m}"}} {Ctx.n_req}\n'
                 f'vllm:prompt_tokens_total{{model_name="{m}"}} {Ctx.prompt_tokens}\n'
                 f'vllm:generation_tokens_total{{model_name="{m}"}} {Ctx.gen_tokens}\n' + pool_m).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if self.path.rstrip("/") in ("/v1/pool", "/pool"):      # the conversations the engine keeps (pool cache)
            if Ctx.pool is None:
                return self._json(200, {"pool": None, "note": "no pool summary yet (K31_POOL off, or no job since the start)"})
            return self._json(200, dict(Ctx.pool, age_s=round(time.time() - Ctx.pool_time, 1)))
        if self.path.rstrip("/") == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": Ctx.model_id, "object": "model", "created": 1763251200,
                                                                "owned_by": "k31", "max_model_len": Ctx.context,
                                                                "vision": bool(Ctx.vision and k31_vision.PIL_AVAILABLE)}]})
        self._json(404, err_body("not found"))

    def do_POST(self):
        if not self._auth():
            return
        if self.path.rstrip("/") in ("/tokenize", "/v1/tokenize"):
            return self.tokenize()
        if to_launcher_path(urlsplit(self.path).path):
            n = int(self.headers.get("Content-Length", "0") or 0)
            return self._launcher("POST", self.rfile.read(n) if 0 < n <= 65536 else b"{}")
        if self.path.rstrip("/") == "/v1/thinking":      # [ REASONING CONTROL ]: the requests that start after it take it
            if Ctx.think is None:
                return self._json(404, err_body("/v1/thinking: the thinking control is off (--thinking-control off)"))
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}") if n <= 16384 else None
            except ValueError:
                body = None
            r = Ctx.think.post(body)
            log(f"thinking: {json.dumps(body, ensure_ascii=False)[:200]} -> {r[0]}")
            return self._json(r[0], r[1])
        # + /v1/experts/usage/save and /v1/experts/mixsel (the counts kept over runs, a new choice of the bits);
        # + /v1/experts/usage/reset ([ BITS ] の リセット)
        if Ctx.panel is not None and (self.path.startswith("/v1/launch/") or self.path.startswith("/v1/panel/") or self.path.rstrip("/") == "/v1/schedule"
                                      or self.path.rstrip("/") in ("/v1/experts/usage/save", "/v1/experts/usage/reset", "/v1/experts/mixsel",
                                                                   "/v1/experts/mixsave", "/v1/experts/place")):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 65536:
                    return self._json(400, {"error": "BadRequest", "why": "body over 64 KiB"})
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._json(400, {"error": "BadRequest"})
            r = Ctx.panel.post(urlsplit(self.path).path.rstrip("/"), body)
            return self._json(404, err_body("not found")) if r is None else self._json(r[0], r[1])
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._json(404, err_body("not found"))
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json(400, err_body("body is not JSON"))
        self.sse = None      # (the request id, its time) once a stream's headers are out (chat)
        try:
            self.chat(req)
        except BrokenPipeError:
            pass
        except Exception as e:
            traceback.print_exc()
            try:
                # after a stream's headers the error is the stream's error chunk: a second HTTP
                # reply was written into the stream, which then had no finish_reason (opencode 2.x sends such a
                # request again up to 10 times)
                if self.sse is not None:
                    self._stream_error(*self.sse, f"internal error: {e}")
                else:
                    self._json(500, err_body(f"internal error: {e}", "server_error"))
            except Exception:
                pass

    def _launcher(self, method, body):
        headers = {k: v for k, v in self.headers.items() if k.lower() in ("accept-encoding", "if-none-match")}
        if body is not None:
            headers["Content-Type"] = "application/json"
        result = to_launcher(method, self.path, body, headers)
        if result is None:
            return self._json(404, err_body("no launcher on this host"))
        code, headers, data = result
        self.send_response(code)
        for k, v in headers:
            if k.lower() in ("content-type", "cache-control", "content-encoding", "etag", "vary"):
                self.send_header(k, v)
        if code not in (204, 304):
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    # ---- vLLM's /tokenize: a prompt's ids (the tokenizer adds no special tokens), or the ids a chat request's messages
    # render to (as the chat route runs them)
    def tokenize(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            if req.get("messages"):
                ids, _thinking, _pre, _con, notes = self._prompt(req)
                for x in notes:      # a tool list's tiers are logged once a list: here too, or this route would take the lines from the list's first reply
                    log(f"tokenize: {x}")
            else:
                ids = Ctx.tk.encode(str(req.get("prompt", "")), add_special_tokens=False)
        except (ValueError, TypeError, KeyError, OSError) as e:      # OSError: a constrained request asks the engine
            return self._json(400, err_body(f"cannot tokenize: {e}"))
        self._json(200, {"count": len(ids), "max_model_len": Ctx.context, "tokens": [int(i) for i in ids]})

    # ---- chat
    def _prompt(self, req):
        raw_ids = req.get("k31_raw_ids")
        if isinstance(raw_ids, list) and raw_ids:
            req["_k31_allowed_tools"] = None
            return [int(i) for i in raw_ids], False, 0, None, []
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError("messages must be a non-empty list")
        tools = req.get("tools") or None
        # a reply whose thinking the front organized gave its thinking as the context held it
        # (reasoning_details, Expert Atlas's expertatlas-fold-1): sent back, it takes the place of reasoning_content
        msgs = list(msgs)
        for k, m in enumerate(msgs):
            if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("reasoning_details"), list):
                for d in m["reasoning_details"]:
                    if isinstance(d, dict) and d.get("type") == "reasoning.text" and d.get("format") in k31_think.FORMATS and isinstance(d.get("text"), str):
                        msgs[k] = dict(m, reasoning_content=d["text"])
                        break
        msgs, vis_items = k31_vision.prepare_multimodal_messages(msgs, Ctx.media_cfg)
        if vis_items:
            if not Ctx.vision:
                raise ValueError("vision is disabled on this endpoint (--vision off or vision.safetensors not present)")
            req["_k31_vis_items"] = vis_items
        tc = req.get("tool_choice")
        kw = {}
        sg, mode, name = Ctx.sg, None, None
        if sg is not None:
            # tool_choice read as it is written; the model is told as before
            mode, name = read_tool_choice(tc, tools)
            if mode != "auto" and tc is not None:
                kw["tool_choice"] = "none" if mode == "none" else "required"
        elif tc == "none":
            kw["tool_choice"] = "none"
        elif tc == "required" or isinstance(tc, dict):
            kw["tool_choice"] = "required"
        eff_mode = mode if mode is not None else ("none" if tc == "none" else "auto")
        req["_k31_allowed_tools"] = declared_tool_names(tools, msgs, eff_mode, name)
        thinking = True
        ctk = req.get("chat_template_kwargs") or {}
        eff = req.get("reasoning_effort") or ctk.get("reasoning_effort")
        if eff == "none" or ctk.get("enable_thinking") is False or ctk.get("thinking") in (False, {"type": "disabled"}):
            thinking = False
        if req.get("response_format"):
            kw["response_format"] = req["response_format"]
        con, notes = None, []      # (structured output) the request's constraint, and lines for the log (chat writes them with the request's id)
        if sg is not None:
            con = sg.plan(req, msgs, tools, mode, name, notes)
        if con is not None:
            # A constrained reply keeps k31_think.RESERVE tokens back from its thinking. A client
            # whose max_tokens has no room for that (a title, a classification: it sends no thinking field and could
            # not know why a 400 came) gets this one reply without thinking
            mt = req.get("max_completion_tokens") or req.get("max_tokens")
            think = thinking and int(mt if mt else Ctx.max_tokens_default) > k31_think.RESERVE
            if not con.make(think, notes):
                con = None
            else:
                if thinking and not think:
                    notes.append(f"structured: max_tokens is below {k31_think.RESERVE + 1}: this reply runs without thinking")
                thinking = think
                if con.encoder_format is not None:
                    kw["response_format"] = con.encoder_format
        if thinking:
            kw["thinking_effort"] = EFFORT.get(eff, "max") if eff else "max"
        tpl_kw = dict(kw)
        if vis_items:
            tpl_kw["image_prompts"] = [it.prompt_str for it in vis_items]
        ids = Ctx.tk.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True, thinking=thinking, **tpl_kw)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        ids = [int(i) for i in ids]
        if vis_items:
            ids = k31_vision.expand_media_pad_ids(ids, vis_items, Ctx.media_pad_id)
        pre = self._preamble(msgs, tools, thinking, kw, ids)
        # k31_reasoning_prefix: text appended after the generation prompt (inside the
        # open thinking section), so the reply continues a given partial thinking; the reply's reasoning_content is the
        # continuation only
        pfx = req.get("k31_reasoning_prefix")
        if pfx and thinking and con is not None:
            # a constrained reply's prefix stays text: the name of a control token in it would become the
            # token, and the context would be past the thinking's close while the front still holds it open
            ids = ids + [int(i) for i in Ctx.tk.encode(str(pfx), allow_special_tokens=False)]
        elif pfx and thinking:
            ids = ids + [int(i) for i in Ctx.tk.encode(str(pfx), add_special_tokens=False)]
        return ids, thinking, pre, con, notes

    @staticmethod
    def _preamble(msgs, tools, thinking, kw, ids):
        """Tokens of the common preamble (the leading system messages + the tools) at the head of ids: the pool cache saves
        the state there, so another conversation with the same preamble resumes from it (0: none or too short)."""
        lead = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                lead.append(m)
            else:
                break
        if not lead and not tools:
            return 0
        try:
            pre = Ctx.tk.apply_chat_template(lead or [{"role": "system", "content": ""}], tools=tools, tokenize=True,
                                             add_generation_prompt=False, thinking=thinking, **kw)
            if isinstance(pre, dict) or hasattr(pre, "keys"):
                pre = pre["input_ids"]
        except Exception:
            return 0
        k = 0
        for a, b in zip(pre, ids):
            if int(a) != b:
                break
            k += 1
        return k if k >= 1024 and k < len(ids) - 1 else 0

    def chat(self, req):
        try:
            ids, thinking, pre, con, notes = self._prompt(req)
            req["_k31_pre"] = pre        # the preamble's tokens, for _run
        except Refuse as e:      # every refusal of the feature comes here, before any header
            Ctx.sg.counted("refused")
            # (the text may hold a client's key: a line break in it must not make a log line; why: the reason the client is not told)
            log(f"structured: refused: {ascii(str(e))}" + (f" (not available: {ascii(e.why)})" if e.why else ""))
            return self._json(400, err_body(str(e), code=e.code))
        except OSError as e:     # a constrained request could not ask the engine whether it takes a grammar: as a job that cannot be sent
            return self._json(503, err_body(f"engine unavailable: {e}", "server_error"))
        except (ValueError, TypeError, KeyError, AssertionError) as e:
            return self._json(400, err_body(f"cannot render the messages: {e}"))
        if req.get("n", 1) != 1:
            return self._json(400, err_body("n must be 1"))
        room = Ctx.context - len(ids) - 1
        if room < 1:
            return self._json(400, err_body(f"prompt of {len(ids)} tokens does not fit the context of {Ctx.context}",
                                            code="context_length_exceeded"))
        mt = req.get("max_completion_tokens") or req.get("max_tokens")
        mt = int(mt) if mt else min(Ctx.max_tokens_default, room)
        if mt > room:
            return self._json(400, err_body(f"prompt {len(ids)} + max_tokens {mt} exceeds the context of {Ctx.context}",
                                            code="context_length_exceeded"))
        if con is not None and thinking and mt <= k31_think.RESERVE:
            # (structured output, design 7) not the client's max_tokens (_prompt took the thinking off for that) but
            # the context's room is below what a constrained reply keeps back for its answer: as the two refusals above
            return self._json(400, err_body("the prompt leaves too little of the context for a structured reply after thinking: shorten the conversation",
                                            code="context_length_exceeded"))
        temp = req.get("temperature")
        temp = 1.0 if temp is None else float(temp)
        top_p = req.get("top_p")
        top_p = 0.95 if top_p is None else float(top_p)
        top_k = int(req.get("top_k") or 0)
        min_p = float(req.get("min_p") or 0.0)
        seed = req.get("seed")
        seed = int(seed) if seed is not None else int.from_bytes(os.urandom(8), "little")
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        stream = bool(req.get("stream"))
        incl_usage = bool((req.get("stream_options") or {}).get("include_usage"))
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        # chunks: the stream's chunks written so far (pings aside), so that _run knows
        # whether any of a constrained answer reached the client before a DONE reason 5
        state = {"sent_role": False, "open": True, "content": [], "reasoning": [], "calls": [], "text": "", "chunks": 0}

        def chunk(delta, finish=None, usage=None, choices=True):
            o = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": Ctx.model_id,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else []}
            if usage is not None:
                o["usage"] = usage
            state["chunks"] += 1
            self.wfile.write(b"data: " + json.dumps(o, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.flush()
            state["t_out"] = time.time()

        def ping():
            self.wfile.write(b": ping\n\n")
            self.wfile.flush()
            state["t_out"] = time.time()

        for x in notes:
            log(f"{rid}: {x}")
            if AS_BEFORE in x:
                Ctx.sg.counted("as_before")
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.sse = (rid, created)      # from here an error is the stream's error chunk (do_POST)

        # no lock: the engine runs up to K31_LANES jobs at once and queues the rest; pings while
        # waiting come from _run's event loop
        t_wait = time.time()
        if Ctx.br is not None and not req.get("k31_raw_ids"):      # the saved sequences are those of the jobs that ended
            ids2, _info = Ctx.br.resume(ids, req.get("_k31_pre", 0))
            if ids2 is not ids and len(ids2) + mt + 1 <= Ctx.context:
                ids = ids2
        if req.get("_k31_vis_items"):
            try:
                req["_k31_vis_blob"] = k31_vision.pack_kvs1_blob(ids, req["_k31_vis_items"])
            except ValueError as e:
                if stream:
                    self._stream_error(rid, created, f"vision packing error: {e}", typ="invalid_request_error")
                    return
                return self._json(400, err_body(f"vision packing error: {e}"))
        return self._run(req, ids, thinking, mt, temp, top_p, top_k, min_p, seed, stops, stream, incl_usage, rid,
                         created, state, chunk, ping, t_wait, con)

    def _stream_error(self, rid, created, msg, usage=None, typ="server_error", code=None):
        # an error in a stream, also after text: OpenRouter's form (the error, and a choice whose
        # finish_reason is "error"), then [DONE]; the text sent stays where the client shows it.
        # typ: a failure that repeats is the request's ("invalid_request_error" and a code:
        # opencode 2.x sends a "server_error" again up to 10 times, and every time the whole thinking is paid again)
        o = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": Ctx.model_id,
             "error": err_body(msg, typ, code)["error"],
             "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]}
        if usage is not None:
            o["usage"] = usage
        self.wfile.write(b"data: " + json.dumps(o, ensure_ascii=False).encode("utf-8") + b"\n\ndata: [DONE]\n\n")
        self.wfile.flush()

    def _run(self, req, ids, thinking, mt, temp, top_p, top_k, min_p, seed, stops, stream, incl_usage, rid, created,
             state, chunk, ping, t_wait, con=None):
        """The reply: one job, or parts. A part ends at its max_tokens (where a
        thinking trigger falls), at a line break (a stop id, while waiting to insert), at the model's own close of the
        thinking (held, while organizing at the close is due) or at the end of a summary; the next part's prompt is the
        prompt + the reply in the context (+ the ask of a summary), which the engine's pool continues. The client gets
        the model's tokens and the inserted texts in order, as one reply.
        con: the reply is constrained. Its thinking runs as parts without
        a grammar that stop at <|close|>, <|open|> and both end ids, none of which is handed on: whichever comes, the
        front writes <|close|>think<|sep|> itself (the thinking counts as closed only then) and submits the answer as
        one job with the grammar from its first token, all the tokens that are left, and the two end ids as its stop
        ids. Without thinking the first job is that job. No step, fold or summary in such a reply (k31_think
        Plan.structured)."""
        def chunk_error(msg, usage=None, typ="server_error", code=None):
            self._stream_error(rid, created, msg, usage, typ, code)

        eng = Ctx.engine
        P = ids
        th = None
        if thinking and con is not None:      # always a plan, whatever the settings: it keeps the answer's tokens back
            pl = Ctx.think.plan(len(P), mt, Ctx.context, req) if Ctx.think is not None else k31_think.Plan(dict(k31_think.DEFAULTS), len(P), mt, Ctx.context, req)
            th = k31_think.Think(pl.structured(), think_ins())
        elif thinking and Ctx.think is not None:
            pl = Ctx.think.plan(len(P), mt, Ctx.context, req)
            if pl.active:
                th = k31_think.Think(pl, think_ins())
        allowed_tools = req.get("_k31_allowed_tools")
        reply = Reply(Ctx.tk, thinking, written=con is not None, eos=Ctx.sg is not None, allowed_tools=allowed_tools)
        if con is not None:
            Ctx.sg.counted("constrained")
        # the client's stop strings are not applied to the text before a forced call
        # row 7 as before, rows 1 to 3 were refused with them
        stops0 = stops
        if con is not None and con.row in (4, 5, 6):
            stops = []
        refused = None      # why the engine did not take the grammar of a reply that must have one (rows 1 to 3)
        # (IMPL.md 14.2 d) the reply as it stood before its answer's job (again), and whether that job was sent once more
        again, sent_again = None, False
        # Three counts of the reply's tokens: n_out = what the client got (the model's tokens and the
        # inserted texts; max_tokens is its limit, usage.completion_tokens); len(live) = the reply in the model's context
        # after the prompt (a part's token b is at position len(prompt) + b; a fold or a step shortens it); th.think_n =
        # the thinking written (the triggers' count: also what a fold dropped from the context)
        live = []                   # the reply in the model's context after the prompt (the next part's prompt is P + live)
        n_out = 0                   # the reply's tokens the client got (the model's and the inserted texts)
        cached = 0
        reason = R_LENGTH
        client_gone = False
        cancelled_by_stop = False
        jid = first = None
        parts = 0
        open_job = prefilled = False      # a job sent whose end (eng.done) is not handled yet; its PREFILLED came
        # the time of the last bytes written to the client (chunk / ping set it): a ping after 9 s without
        # output, also while tokens arrive that write nothing (a tool call's arguments are held until the call ends), so
        # a client that went away is noticed and the job cancelled (before, every token reset the clock: no pings)
        state["t_out"] = time.time()
        t_pre = 0.0
        # K31_FRONT_TRACE=DIR: every generated token's text appended to DIR/<request id>.txt as it comes
        # (tests: watch held tool-call arguments for loops)
        trace = None
        if os.environ.get("K31_FRONT_TRACE"):
            try:
                trace = open(os.path.join(os.environ["K31_FRONT_TRACE"], rid + ".txt"), "a", encoding="utf-8")
                trace.write(f"# {time.strftime('%H:%M:%S')} prompt {len(ids)}\n"); trace.flush()
            except OSError:
                trace = None

        def keepalive():
            nonlocal client_gone
            if stream and not client_gone and time.time() - state["t_out"] > 9:
                try:
                    ping()
                except OSError:
                    client_gone = True; eng.cancel(jid)

        def emit(evts):
            nonlocal client_gone, cancelled_by_stop
            for kind, val in evts:
                if Ctx.panel is not None:      # thinking or answering and the text (with its token's index), for the panel's rim
                    Ctx.panel.on_text(jid, kind, val, gcur[0], n_out)
                if kind == "call_text":      # a call being written: the panel's alone
                    continue
                if kind == "tool_call":
                    i = len(state["calls"])
                    call = {"index": i, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                            "function": {"name": val["name"], "arguments": val["arguments"]}}
                    state["calls"].append(call)
                    if stream and not client_gone:
                        if not state["sent_role"]:
                            chunk({"role": "assistant", "content": None}); state["sent_role"] = True
                        chunk({"tool_calls": [{"index": i, "id": call["id"], "type": "function",
                                               "function": {"name": val["name"], "arguments": ""}}]})
                        chunk({"tool_calls": [{"index": i, "function": {"arguments": val["arguments"]}}]})
                    continue
                key = "reasoning_content" if kind == "reasoning" else "content"
                if kind == "content" and stops and not cancelled_by_stop:
                    # stop strings on the visible text: hold back nothing, cut at the first match
                    state["text"] += val
                    hit = min((state["text"].find(s) for s in stops if s and s in state["text"]), default=-1)
                    if hit >= 0:
                        already = len(state["text"]) - len(val)
                        val = state["text"][already:hit] if hit > already else ""
                        cancelled_by_stop = True
                        eng.cancel(jid)
                (state["reasoning"] if kind == "reasoning" else state["content"]).append(val)
                if stream and not client_gone and val:
                    if not state["sent_role"]:
                        chunk({"role": "assistant", "content": ""}); state["sent_role"] = True
                    chunk({key: val})
                if cancelled_by_stop:
                    return

        gcur = [None]      # the index of the token whose text emit() is giving

        def out(i, g=None):      # a token to the client, through the reply's parser; g: its index in the reply's context
            nonlocal n_out, client_gone, trace
            n_out += 1
            gcur[0] = g
            if trace is not None:
                try:
                    trace.write(Ctx.tk.decode([i])); trace.flush()
                except (OSError, ValueError):
                    trace = None
            if not cancelled_by_stop:
                try:
                    emit(reply.feed(i))
                except OSError:
                    client_gone = True; eng.cancel(jid)
            gcur[0] = None

        def enc(text):
            return [int(x) for x in Ctx.tk.encode(text, add_special_tokens=False)]

        def put(text_ids):      # an inserted text: the client's and the context's
            for i in text_ids:
                live.append(i); out(i)
            th.count(len(text_ids))

        def after_break():
            return bool(live) and Ctx.tk.decode(live[-1:]).endswith("\n")

        def canon():      # the context's thinking as the tokenizer writes its text (the next turn's prompt holds the same ids)
            live[:] = enc(Ctx.tk.decode(live))

        close_think = [reply.CLOSE] + enc("think") + [reply.SEP]
        # the pool saves a state where the first job's `pre` says (else only at a job's end): a fold or a step
        # rebuilds the thinking after the prompt, and the next part resumes from the prompt's end only if it was saved
        # there (live, 4K prompt: 6.8 s of prefill again after a fold). So the prompt's end, when organizing midway or at
        # the close is on, or when there is no common preamble to keep (a preamble's state serves other conversations)
        pre0 = req.get("_k31_pre", 0)
        if th is not None and len(P) - 2 >= 1024 and (th.p.fold != "off" or th.p.at_close or not pre0):
            pre0 = len(P) - 2      # (host/pool.cpp takes a preamble < the prompt - 1)
        def fits(k):      # k more tokens for the client (max_tokens) and the context
            return n_out + k <= mt and len(P) + len(live) + k + 1 <= Ctx.context

        def close_ids(words):      # the thinking's close, after the words that fit (B15: the close alone, else nothing)
            for w in (words + close_think, close_think):
                if fits(len(w)):
                    return w
            return []

        def cost(act):      # the tokens an action inserts for the client (B15: a wait for a line break leaves them room)
            if act in ("cut", "close", "ck_end"):
                return th.ins.get(act, 0)
            if act == "fold" and th.p.fold in ("checkpoint", "branch"):
                return th.ins.get(th.p.fold, 0) + th.fold_cap()
            return 0

        def act_now(act, seg):      # an action, at a line break (or GRACE tokens past the trigger): the next part
            if th.closed:      # the model closed its thinking meanwhile: an action for the thinking is moot
                return {"kind": "main"}
            ab = after_break()
            if act == "cut":
                put(close_ids(enc(k31_think.inserted(k31_think.WRAP, ab)))); th.closed = True
                th.events.append(f"cut at {th.think_n}")
                seg = {"kind": "main"}
            elif act == "close":
                put(close_ids(enc("\n"))); th.closed = True
                th.events.append(f"closed at {len(live)}")
                seg = {"kind": "main"}
            elif act == "step":
                seg = {"kind": "step", "what": "budget", "ask": think_ask(th.p.fold_prompt), "cap": th.step_cap(len(live), n_out)}
            elif act == "fold" and th.p.fold == "recent":
                keep = th.p.window // 2
                live[:] = live[:max(th.fold_from, k31_think.HEAD)] + live[-keep:]
                canon()
                th.fold_n, th.edited = 0, True
                th.folds += 1
                th.events.append("recent")
                seg = {"kind": "main"}
            elif act == "fold" and th.p.fold == "checkpoint":
                put(enc(k31_think.inserted(k31_think.CK_OPEN, ab)))
                seg = {"kind": "ck", "start": len(live), "cap": th.fold_cap()}
            elif act == "fold":      # branch: its label to the client now, the summary beside the reply
                bl = enc(k31_think.inserted(k31_think.BRANCH_LABEL, ab))
                for i in bl:
                    out(i)
                th.count(len(bl), ctx=False)
                seg = {"kind": "step", "what": "branch", "ask": think_ask(k31_think.BRANCH_ASK, branch=True), "cap": th.fold_cap()}
            elif act in ("ck_end", "ck_fold"):
                if act == "ck_end":
                    put(enc(k31_think.inserted(k31_think.CK_END + "\n", ab)))
                C = live[seg["start"]:]
                r = enc(k31_think.inserted(k31_think.CK_RESUME, after_break()))
                for i in r:
                    out(i)
                live[:] = live[:k31_think.HEAD] + enc(k31_think.CK_LABEL) + C + r
                canon()
                th.fold_from, th.fold_n, th.edited = k31_think.HEAD, 0, True
                th.folds += 1
                th.events.append(f"checkpoint {len(C)}")
                seg = {"kind": "main"}
            return seg

        def no_grammar(why):
            # (structured output, design 3.10) the engine does not take the job's grammar: a reply of rows 4 to 7 goes
            # on as before the feature (True), one of rows 1 to 3 ends as an error. No token of the job was made
            nonlocal con, stops, reason, refused
            log(f"{rid}: structured: row {con.row}: the engine does not take the grammar ({why}): " +
                ("the reply goes on without one, as before the feature" if con.row > 3 else "the request fails"))
            if con.row > 3:
                Ctx.sg.counted("as_before")
                con, stops, reply.written = None, stops0, False
                return True
            reason, refused = R_ERROR, why
            return False

        try:
            seg = {"kind": "main"}
            while True:
                kind = seg["kind"]
                if th is not None and kind == "main" and not th.closed:
                    act = th.due(len(live), n_out)
                    if act:      # due now (after a step or a fold): at once after a line break, else after the next one
                        seg = act_now(act, seg) if after_break() else {"kind": "grace", "act": act}
                        continue
                # (structured output) the answer's job: the thinking is closed (or there is none) and the context ends
                # behind the front's close tag. Where not even the tag fitted, there is no answer. A guard
                # only: while k31_think.RESERVE keeps 547 tokens back, the tag and the cut's words always fit (a held
                # token comes at max_tokens - 291 at the latest, and chat keeps max_tokens inside the context), so no
                # request reaches this branch or put's `else []` below
                answer = con is not None and (th is None or th.closed)
                if answer and th is not None and live[-len(close_think):] != close_think:
                    reason = R_LENGTH
                    break
                prompt = P + live + seg.get("ask", [])
                room = min(mt - n_out, Ctx.context - len(prompt) - 1)
                stop_ids, hold, blob = list(Ctx.stop_eos), (), b""
                if answer:
                    stop_ids, blob = [reply.END, reply.EOS], con.blob      # the engine refuses a grammar whose stop ids lack <|end_of_msg|>
                elif con is not None:
                    # a constrained reply's thinking: the model's close, an open tag and an end id are all the
                    # close's sign (handed on, <|open|>response<|sep|> made a reply no grammar had seen, and an end
                    # id ended the reply without its answer). The wait takes 12 line-break ids: a job has 16 stop ids
                    stop_ids = [reply.END, reply.EOS, reply.CLOSE, reply.OPEN]
                    hold = tuple(stop_ids)
                    if kind == "main":
                        d = th.dist(len(live), n_out)
                        if d is not None:
                            room = min(room, d)
                    else:
                        stop_ids += list(k31_think.LB_IDS[:12]); room = min(room, k31_think.GRACE, room - cost(seg["act"]))
                elif th is not None:
                    if kind == "step":
                        stop_ids += [reply.CLOSE, reply.OPEN]      # the summary ends with its answer (or a tool call)
                        room = min(room, seg["cap"])
                    elif not th.closed:
                        if kind != "main" or th.close_armed():      # the model's own close is looked at before it is fed
                            stop_ids.append(reply.CLOSE); hold = (reply.CLOSE,)
                        if kind == "main":
                            d = th.dist(len(live), n_out)
                            if d is not None:
                                room = min(room, d)
                        elif kind == "grace":      # (B15) the wait leaves room for what the action inserts
                            stop_ids += list(k31_think.LB_IDS); room = min(room, k31_think.GRACE, room - cost(seg["act"]))
                        elif kind == "ck":
                            room = min(room, seg["cap"])
                if room < 1 and kind == "grace":      # (B15) no room to wait for a line break: the action now
                    seg = act_now(seg["act"], seg)
                    continue
                if room < 1:
                    reason = R_LENGTH if n_out >= mt else R_CONTEXT
                    break
                if client_gone:      # the client went away while the front wrote between two parts: the next part was still sent, and ran to its end
                    reason = R_CANCEL
                    break
                if blob and again is None:      # (14.2 d) where the reply goes back to if this job ends with reason 5
                    again = (len(live), n_out, reply.save(), {k: list(state[k]) for k in ("content", "reasoning", "calls")},
                             state["text"], state["sent_role"], cancelled_by_stop, state["chunks"])
                try:
                    if blob:      # the engine may have been started again since the request was checked (a new connection asks it anew)
                        ok, why = eng.gram_ready()
                        if not ok:
                            raise GrammarNotReady(why)
                    hp_req = req.get("k31_high_precision")
                    if not isinstance(hp_req, bool):
                        hp_req = req.get("k31_two_pass") if isinstance(req.get("k31_two_pass"), bool) else None
                    no_tools_mask = bool(Ctx.xtml_mask and allowed_tools is not None and not allowed_tools and not blob and kind != "step")
                    jid = eng.submit(prompt, room, temp, top_p, top_k, min_p, seed, stop_ids, cold=bool(req.get("k31_cold")) and not parts,
                                     pre=pre0 if not parts else 0, exact=bool(req.get("k31_spec_exact")),
                                     of=first, base=n_out, head=bool(parts), parts=th is not None, blob=blob,
                                     vis_blob=req.get("_k31_vis_blob", b""), high_prec=hp_req, no_tools=no_tools_mask)
                except GrammarNotReady as e:
                    if no_grammar(str(e)):
                        continue
                    break
                except OSError as e:
                    eng._drop()
                    if not parts:
                        if stream:
                            chunk_error(f"engine unavailable: {e}")
                            return
                        return self._json(503, err_body(f"engine unavailable: {e}", "server_error"))
                    reason = R_ERROR
                    break
                open_job = True
                if first is None:
                    first = jid
                parts += 1
                toks, held, last, drop, prefilled, seg_reason, err = [], None, None, False, False, R_LENGTH, None
                while True:
                    try:
                        ev = eng.next_event(jid, 5.0)
                    except (OSError, ConnectionError) as e:
                        log("engine connection lost:", e)
                        seg_reason = R_ERROR
                        break
                    if ev is None:
                        keepalive()
                        continue
                    ty, a, b, t = ev
                    if ty == EV_PREFILLED:
                        prefilled = True
                        if parts == 1:
                            cached, t_pre = a, t
                    elif ty == EV_TOKEN:
                        last = a
                        if drop:
                            continue
                        if kind == "step":
                            if a in stop_ids:
                                held = a
                            else:      # its index too: a step's tokens are the engine's, and the panel finds a token's accepted draft by its place (prompt = P + live + ask)
                                toks.append(a); out(a, len(prompt) - len(P) + b); th.count(1, ctx=False)
                        elif a in hold:
                            held = a
                        else:
                            live.append(a); toks.append(a)
                            was = th is not None and not th.closed and reply._channel() == "think"
                            out(a, len(prompt) - len(P) + b)
                            if was:
                                th.count()
                                if reply._channel() != "think" and con is None:      # a constrained reply's thinking is closed by the front's tag alone
                                    th.closed = True
                            if kind == "ck" and k31_think.CK_END in Ctx.tk.decode(toks[-24:]):
                                seg["marker"], drop = True, True
                                eng.cancel(jid)
                        keepalive()
                    elif ty == EV_DONE:
                        seg_reason = a
                        break
                    elif ty == EV_ERROR:
                        seg_reason, err = R_ERROR, (a, b)
                        break
                eng.done(jid, prefilled); open_job = False
                if err is not None and err[0] == 7:
                    reason = R_ERROR
                    refused = f"vision error (code {err[1]})"
                    break
                if blob and err is not None and err[0] == 6:      # (structured output) rank 0 did not take the grammar (IMPL.md 5.1), before the job ran
                    eng.gram_refused(err[1])
                    parts -= 1      # the part goes out again as the reply's first job or its next part, as if this job had not been
                    if first == jid:
                        first = None
                    if no_grammar(f"ERROR 6, code {err[1]}"):
                        continue
                    break
                if blob and err is None and seg_reason in (R_GRAM_RETRY, R_STOP, R_LENGTH, R_CONTEXT):
                    Ctx.sg.ended(seg_reason == R_GRAM_RETRY)      # (14.2 d) reason-5 endings in a row; a job that ended well starts the count again
                if blob and seg_reason == R_GRAM_RETRY and not sent_again and not client_gone and state["chunks"] == again[-1]:
                    # (IMPL.md 14.2 d) the ranks' masks differed and nothing of the answer has reached the client (a
                    # stream wrote no chunk since the job went out; a reply that is not streamed writes none before its
                    # end): the answer's job once more, from the reply as it stood before it (the thinking is not run
                    # again). A second reason 5, or one after answer bytes were sent, is the error below
                    sent_again = True
                    n_live, n_out, rs, lists, state["text"], state["sent_role"], cancelled_by_stop, _n = again
                    del live[n_live:]
                    reply.restore(rs)
                    for k, v in lists.items():
                        state[k][:] = v
                    parts -= 1      # (as after ERROR 6: the job goes out again as if the failed one had not been)
                    if first == jid:
                        first = None
                    Ctx.sg.counted("sent_again")
                    log(f"{rid}: structured: DONE reason 5 (the ranks' masks differed) before any of the answer was sent: the answer's job goes out once more")
                    continue
                # every end that is not one of the four the front knows as an end is a failure:
                # the engine's error, a grammar failure (R_GRAM_RETRY, R_GRAM_FAIL) and any reason the front does not
                # know. Before, an unknown reason was sent again without end by a reply in parts, and answered as a
                # normal "stop" by a reply of one job
                if seg_reason not in R_KNOWN:
                    reason = seg_reason
                    break
                if client_gone or cancelled_by_stop or th is None or answer or (seg_reason == R_CANCEL and not seg.get("marker")):
                    reason = seg_reason      # (answer: a constrained reply's answer is one job, never split or sent again)
                    break
                if seg_reason == R_CONTEXT:
                    reason = R_CONTEXT
                    break
                p = th.p
                if kind == "step":      # a summary written: it takes the thinking's place in the context
                    S, what = toks, seg["what"]
                    if what == "budget":
                        if len(S) < k31_think.SUMMARY_MIN:
                            put(close_ids(enc(k31_think.inserted(k31_think.WRAP, after_break())))); th.closed = True
                            th.events.append("step too short: cut")
                        else:
                            nl = [] if Ctx.tk.decode(S[-1:]).endswith("\n") else enc("\n")
                            for i in nl:
                                out(i)
                            live[:] = live[:th.fold_from] + S + nl
                            canon()
                            th.stepped, th.rewrite_n, th.edited = True, 0, True
                            th.events.append(f"step {len(S)}")
                    elif what == "branch":
                        if len(S) < k31_think.SUMMARY_MIN:
                            keep = p.window // 2
                            live[:] = live[:max(th.fold_from, k31_think.HEAD)] + live[-keep:]
                            th.events.append("branch too short: recent")
                        else:
                            br = enc(k31_think.BRANCH_RESUME)
                            for i in br:
                                out(i)
                            live[:] = live[:max(th.fold_from, k31_think.HEAD)] + enc(k31_think.BRANCH_LABEL) + S + br
                            th.events.append(f"branch {len(S)}")
                        canon()
                        th.fold_from, th.fold_n, th.edited = len(live), 0, True
                        th.folds += 1
                    else:      # the close
                        th.close_done = True
                        if len(S) < k31_think.SUMMARY_MIN:
                            live.append(reply.CLOSE); out(reply.CLOSE)
                            th.events.append("close summary too short")
                        else:
                            nl = [] if Ctx.tk.decode(S[-1:]).endswith("\n") else enc("\n")
                            for i in nl + close_think:
                                out(i)
                            live[:] = live[:th.fold_from] + S + nl
                            canon()
                            live += close_think
                            th.closed = th.edited = True
                            th.events.append(f"close summary {len(S)}")
                    seg = {"kind": "main"}
                    continue
                if held is not None and con is not None:
                    # (structured output, design 3.4) the thinking's end, whichever of the four tokens the model
                    # wrote: the token is dropped and the front writes the tag (not even the tag fits: no answer,
                    # the loop's top ends the reply with "length")
                    put(close_think if fits(len(close_think)) else [])
                    th.closed = True
                    th.events.append(f"closed by the front at {th.think_n} (the model wrote {Ctx.tk.decode([held])})")
                    seg = {"kind": "main"}
                    continue
                if held is not None:      # the model closed its thinking (the close is not fed yet)
                    if th.close_armed():
                        cap = min(len(live) - th.fold_from, (mt - n_out) // 2)
                        if cap >= k31_think.STEP_MIN:
                            seg = {"kind": "step", "what": "close", "ask": think_ask(p.close_prompt), "cap": cap}
                            continue
                    live.append(held); out(held)
                    th.close_done = th.close_done or th.close_armed()
                    th.closed = True      # the model's own close (the rest of its tag follows): no action in the thinking
                    seg = {"kind": "main"}
                    continue
                if seg_reason == R_STOP and last in Ctx.stop_eos:
                    reason = R_STOP
                    break
                if n_out >= mt:
                    reason = R_LENGTH
                    break
                if th.closed and kind in ("grace", "ck"):      # (B16) the model closed its thinking during the wait or the checkpoint
                    seg = {"kind": "main"}
                    continue
                if kind == "ck":      # the checkpoint written (its end marker, or its cap and a line break): the fold
                    if not seg.get("marker"):
                        seg = dict(seg, kind="grace", act="ck_end")
                        continue
                    act = "ck_fold"
                elif kind == "grace":
                    act = seg["act"]
                else:      # a trigger reached (or the answer's part ended early): the loop's top looks at what is due
                    seg = {"kind": "main"}
                    continue
                seg = act_now(act, seg)

            if not cancelled_by_stop:
                try:
                    # a tool call cut short by max_tokens, context limit, cancel or failure is not returned:
                    # only calls completely closed before the cut are the reply's
                    emit(reply.end(cut=reason != R_STOP or con is not None))
                except OSError:
                    client_gone = True
        except BaseException:
            # an exception part-way (the reply's parser, the tokenizer, a bug): the job ends on the
            # engine too; the trace and the panel's request are closed below
            reason = R_ERROR
            if open_job:
                eng.cancel(jid); eng.done(jid, prefilled)
            raise
        finally:
            if trace is not None:
                try:
                    trace.write(f"\n# end reason {reason} gen {n_out} parts {parts}\n"); trace.close()
                except OSError:
                    pass
            if Ctx.panel is not None and first is not None and th is not None:      # the panel knows R_ERROR as the one failure
                Ctx.panel.on_final(first, reason if reason in R_KNOWN else R_ERROR, n_out)
        failed = reason not in R_KNOWN      # the engine's error, a grammar failure, or an end the front does not know
        Ctx.n_req += 1; Ctx.prompt_tokens += len(ids); Ctx.gen_tokens += n_out
        if Ctx.br is not None and not failed and not req.get("k31_raw_ids"):
            Ctx.br.add(P + live)
        usage = {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out,
                 "prompt_tokens_details": {"cached_tokens": cached},
                 "completion_tokens_details": {"reasoning_tokens": reply.reasoning_tokens}}
        details = None
        if th is not None and th.edited:      # the thinking as the context holds it: sent back, the next turn resumes the cache
            n = len(live)
            for k in range(len(live) - len(close_think) + 1):
                if live[k:k + len(close_think)] == close_think:
                    n = k
                    break
            details = [{"type": "reasoning.text", "format": k31_think.FORMATS[0], "text": Ctx.tk.decode(live[:n])}]
        if failed:
            finish = "error"
        elif state["calls"]:
            finish = "tool_calls"
        elif reason in (R_LENGTH, R_CONTEXT):
            finish = "length"
        else:
            finish = "stop"
        dt = time.time() - t_wait
        log(f"{rid}: prompt {len(ids)} (reused {cached}), {n_out} tokens, {len(state['calls'])} tool calls, finish {finish}, "
            f"prefill {t_pre:.1f} s, total {dt:.1f} s{', client gone' if client_gone else ''}"
            + (f", {parts} parts, thinking {th.think_n} ({'; '.join(th.events) or 'nothing done'})" if th is not None else ""))
        if reply.dropped_calls or reply.dropped_chars:
            log(f"{rid}: xtml: dropped undeclared/malformed call content (calls={reply.dropped_calls}, chars={reply.dropped_chars})")
        if not failed and not cancelled_by_stop and n_out > 0 and not "".join(state["content"]) and not "".join(state["reasoning"]) and not state["calls"]:
            log(f"{rid}: warning: {n_out} generated tokens produced empty visible reply; raw={ascii(Ctx.tk.decode(live[:64]))}")
        # an engine failure is an error, also after tokens and in a reply of one
        # job: the reply stops anywhere (the engine is gone), not to be taken as complete. A stream keeps the text sent.
        if failed:
            # what the client is told, and so whether it sends the request
            # again (a 5xx and a stream's "server_error" are sent again 2 to 10 times, the whole thinking each time):
            # a failure that repeats is the request's (400 / "invalid_request_error" and a code), one that may pass
            # is the server's. The texts hold none of the words clients sort a 400 by
            code, msg, typ, ecode = 500, "engine error", "server_error", None
            if reason in (R_GRAM_FAIL, R_GRAM_RETRY) and Ctx.sg is not None:
                Ctx.sg.counted("failed" if reason == R_GRAM_FAIL else "failed_retry")
            if reason == R_GRAM_FAIL:
                code, typ, ecode = 400, "invalid_request_error", "structured_output_failed"
                msg = "the structured reply stopped: the grammar could not continue from what was written, and the same request stops the same way"
            elif reason == R_GRAM_RETRY:
                msg = "engine error: a step of the structured reply failed (the request may pass when it is sent again)"
            elif refused is not None:      # (the reason is in the log: no_grammar / vision)
                if con is None:
                    code, typ, ecode = 400, "invalid_request_error", "vision_unavailable"
                    msg = f"the engine refused the vision input ({refused})"
                else:
                    code, typ, ecode = 400, "invalid_request_error", "structured_output_unavailable"
                    msg = unavailable_text(con.field)
            elif reason != R_ERROR:
                log(f"{rid}: the engine ended a job with a reason the front does not know ({reason}): answered as an engine error")
            if stream:
                if not client_gone:
                    chunk_error(msg, usage, typ, ecode)
                return
            return self._json(code, err_body(msg, typ, ecode))
        if stream:
            if client_gone:
                return
            if not state["sent_role"]:
                chunk({"role": "assistant", "content": ""})
            if details:
                chunk({"reasoning_details": details})
            chunk({}, finish, None if incl_usage else usage)
            if incl_usage:
                chunk(None, None, usage, choices=False)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        msg = {"role": "assistant", "content": "".join(state["content"]) or (None if state["calls"] else "")}
        if state["reasoning"]:
            msg["reasoning_content"] = "".join(state["reasoning"])
        if details:
            msg["reasoning_details"] = details
        if state["calls"]:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in state["calls"]]
        resp = {"id": rid, "object": "chat.completion", "created": created, "model": Ctx.model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage}
        if req.get("k31_raw_ids"):
            resp["k31_job_id"] = first
        self._json(200, resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/w/ep8/mine")
    ap.add_argument("--engine", default="127.0.0.1:8132")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8131)
    ap.add_argument("--context", type=int, default=1048576, help="the engine's --cmax")
    ap.add_argument("--model-id", default="kimi-k3.1-pro")
    ap.add_argument("--max-tokens-default", type=int, default=196608)
    ap.add_argument("--api-key", action="append", default=[])
    ap.add_argument("--api-key-file")
    ap.add_argument("--byte-resume", default=os.environ.get("K31_BYTE_RESUME", "on"), choices=["on", "log", "off"],
                    help="take the saved ids where a prompt's bytes agree with a conversation that was cut differently")
    ap.add_argument("--pex-map", default=os.environ.get("K31_PEX", ""), help="the engine's K31_PEX map (the panel's placement)")
    ap.add_argument("--panel-dir", default=os.environ.get("K31_PANEL_DIR", ""), help="saved allocations and the panel's settings")
    # every expert's bits for the panel: the experts part's form, a
    # mixed set's u8 (the engine's K31_XMIX) over it
    ap.add_argument("--expert-format", default=os.environ.get("K31_EXPERT_FORMAT", ""), help="the experts part's form (exl3-3 / mxfp4)")
    ap.add_argument("--bits-mix", default="", help="a mixed set's u8 (K31_XMIX: 1 = MXFP4)")
    ap.add_argument("--mix-name", default="", help="that set's name")
    # a placement in use: the experts part's own map (the placement moves against it)
    ap.add_argument("--base-map", default="", help="the experts part's map (with a placement: --pex-map is the placement's)")
    ap.add_argument("--placement", default="", help="the placement's name")
    # the learning data the start chose (the launcher's LEARN)
    ap.add_argument("--learn", default="", help="the learning data to begin with: <panel dir>/usage/<name>.json (none: empty)")
    ap.add_argument("--no-panel", action="store_true")
    ap.add_argument("--thinking-control", default=os.environ.get("K31_THINKING_CONTROL", "on"), choices=["on", "off"],
                    help="[ REASONING CONTROL ] (k31_think): the thinking's limit and its summaries, settings in <panel dir>/thinking.json")
    ap.add_argument("--swap", action="store_true", help="the engine can exchange experts between PEX and TP while running "
                    "(this tree's engine and PEX daemons, MXFP4 experts, PEX links): the panel's re-sort may run it")
    ap.add_argument("--bits-swap", action="store_true", help="(2026-12-03, stage 4) the engine can exchange the 3 / 4 bits of "
                    "loaded experts while running (a mixed set, K31_MOE_FMT_MIX tables): the panel's [ BITS ] may run it")
    ap.add_argument("--idle-clock", default="", help="(2026-12-06) the nodes' addresses (comma separated) whose k31_clockd.py puts "
                    "the GPU clock down while no inference runs (Clock); empty: the clocks are not touched")
    ap.add_argument("--idle-clock-s", type=int, default=30, help="the seconds with nothing on the engine before the clocks go down")
    ap.add_argument("--idle-clock-port", type=int, default=8139, help="k31_clockd.py's port on the nodes")
    ap.add_argument("--vision", default=os.environ.get("K31_VISION", "auto"), choices=["auto", "on", "off"],
                    help="enable multimodal image input (MoonViT + PatchMergerV2)")
    a = ap.parse_args()
    # every thread's Python stack to stderr (the log) on SIGUSR1: the launcher's dump sends it
    # (only to a front that catches it: /proc SigCgt), the front goes on
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    if not a.no_panel:
        Ctx.panel = k31_panel.Panel(a.pex_map, a.panel_dir, swap=engine_swap if a.swap else None, sched=engine_sched, context=a.context,
                                    expert_format=a.expert_format, bits_mix=a.bits_mix, mix_name=a.mix_name,
                                    bitswap=engine_bits if a.bits_swap else None, base_map=a.base_map, placement=a.placement, learn=a.learn)
        log(f"panel: GET /panel; placement {a.pex_map or '(none)'} {Ctx.panel.map_error or 'ok'}; directory {a.panel_dir or '(none: nothing can be saved)'}; "
            f"learning data {a.learn or '(none)'} {Ctx.panel.learn_error or (str(Ctx.panel.rows0) if a.learn else '')}")
    from transformers import AutoTokenizer
    Ctx.tk = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    # the tokenizer's own "Calling super.encode with {...}" warning, once a
    # request (encode with arguments), is not logged: its module's logger at ERROR
    import logging
    logging.getLogger(type(Ctx.tk).__module__).setLevel(logging.ERROR)
    # K31_STRUCTURED (default 1); 0: every request as before the feature, nothing is
    # asked of the engine, and k31_schema / k31_llg / k31_gram are not imported (14.3 j). The front's side is set up
    # before the engine is asked (the connection below asks it)
    Ctx.xtml_mask = switch("K31_XTML_MASK", 1) == 1
    if switch("K31_STRUCTURED", 1) != 0:
        Ctx.sg = Structured(Ctx.tk)
    else:
        log("structured output: off (K31_STRUCTURED=0)")
    Ctx.engine = Engine(a.engine)
    Ctx.engine.sg = Ctx.sg
    for _i in range(60):      # connect at start (serve_up starts the front after "[serve] ready"), so /health is truthful
        try:
            with Ctx.engine.wlock:
                Ctx.engine._connect()
            break
        except OSError as e:
            if _i == 59: log("engine not reachable at start:", e)
            time.sleep(1)
    Ctx.br = ByteResume(Ctx.tk, a.byte_resume) if a.byte_resume != "off" else None
    Ctx.model_id, Ctx.context, Ctx.max_tokens_default = a.model_id, a.context, a.max_tokens_default
    Ctx.vision = (a.vision != "off")
    Ctx.media_cfg = k31_vision.load_media_config(a.model)
    try:
        mp_id = Ctx.tk.convert_tokens_to_ids("<|media_pad|>")
        if isinstance(mp_id, int) and mp_id >= 0:
            Ctx.media_pad_id = mp_id
    except Exception:
        pass
    log(f"vision: {'ready' if (Ctx.vision and k31_vision.PIL_AVAILABLE) else 'off'} (flag={a.vision}, pil={k31_vision.PIL_AVAILABLE}, media_pad={Ctx.media_pad_id})")
    if a.thinking_control == "on":
        Ctx.think = k31_think.Settings(a.panel_dir, a.max_tokens_default)
        log(f"thinking control: {json.dumps(Ctx.think.health())}")
    # stop at the generation eos <|end_of_msg|> (163586) AND the tokenizer eos [EOS]
    # (163585), as SGLang (schedule_batch.py: generation_config eos + tokenizer eos)
    Ctx.stop_eos = [Ctx.tk.convert_tokens_to_ids("<|end_of_msg|>")]
    if getattr(Ctx.tk, "eos_token_id", None) is not None and Ctx.tk.eos_token_id not in Ctx.stop_eos:
        Ctx.stop_eos.append(Ctx.tk.eos_token_id)
    print(f"k31_openai: stop ids {Ctx.stop_eos}", flush=True)
    keys = list(a.api_key) + [k for k in os.environ.get("K31_API_KEY", "").split(",") if k]
    if a.api_key_file:
        for line in open(a.api_key_file):
            line = line.strip()
            if line and not line.startswith("#"):
                keys.append(line.split(":", 1)[-1].strip())
    Ctx.keys = {hashlib.sha256(k.encode()).hexdigest() for k in keys}
    if not Ctx.keys and a.host not in ("127.0.0.1", "localhost"):
        log(f"warning: no API key and listening on {a.host}")
    if a.idle_clock:      # the GPU clocks while no inference runs; a stop (SIGTERM) puts them up first
        Ctx.clock = Clock([x for x in a.idle_clock.split(",") if x], a.idle_clock_port, max(5, a.idle_clock_s))
        log(f"idle clock: {len(Ctx.clock.addrs)} nodes, down after {Ctx.clock.idle_s} s with nothing on the engine, port {a.idle_clock_port}")
        def _stop(*_):
            try:
                Ctx.clock.wake("stop")
            finally:
                os._exit(0)
        signal.signal(signal.SIGTERM, _stop)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    log(f"k31 OpenAI front on {a.host}:{a.port}, engine {a.engine}, model id {a.model_id}, context {a.context}, "
        f"stop {Ctx.stop_eos}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
