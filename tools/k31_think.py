"""k31_think.py: [ REASONING CONTROL ] of the K3.1
front, as Expert Atlas GLM-5.3's R-029 (zig/src/server/chat.zig thinkingSplit / prepare, server.zig's texts,
native/glm53_host.zig thinkCut / goOn / foldBranch). The thinking's limit as a share of each reply's max_tokens (at it,
the model's thinking is cut after a line break with Expert Atlas's words and </think>; by default, just before it, one
step where the model organizes its thinking so far, which then takes the thinking's place in the context), organizing
midway (checkpoint in the block, recent, branch beside the reply), organizing at the close (the thinking replaced by its
summary before the answer, for the answer and the later turns: reasoning_details). The settings change while the
front runs (GET / POST /v1/thinking) and are kept in <panel dir>/thinking.json for the next start.

K3.1 does it in the front, not in the engine: the engine ends a job exactly at a stop id (16 a job) or its max_tokens,
the stop token not fed, and the pool keeps the state there; the front starts the next part of the reply as a new job
whose prompt is the prompt + the reply so far + the inserted text, which the pool continues from that state (a few rows
of prefill). Every text the engine of Expert Atlas inserts is inserted here with the same words (English, as there)."""
import json, os, threading

WRAP = '\n\nI have used up my thinking budget, so I will stop thinking here and write my final answer now, based on what I have worked out so far.'
CK_OPEN = "\n\n(Checkpoint. My reasoning above has grown long and will be dropped from my context; only this checkpoint stays in view. I write it in this form, then think only about what is still open:\nCONCLUSIONS: what I have settled, with exact numbers, names and paths, including any earlier checkpoint's conclusions.\nRULED OUT: approaches that failed or turned out wrong, one line each.\nOPEN: what is still undecided.\nNEXT: the one thing to examine next.\nEND CHECKPOINT)\n\nCONCLUSIONS:\n"
CK_LABEL = '\n\n(A checkpoint of my earlier reasoning, which is no longer in view:)\n\nCONCLUSIONS:\n'
CK_RESUME = '\n\n(Continuing from the checkpoint: I think only about what is OPEN, starting with NEXT, and I do not redo what is CONCLUDED or RULED OUT.)\n\n'
CK_END = 'END CHECKPOINT'
STEP_PROMPT = 'Organize your thoughts so far. Keep code, references and numbers exactly as they are.'
BRANCH_ASK = 'Your thinking above has grown long and will be dropped from your context; only a summary of it stays in view. Write that summary for yourself, of the part after your last summary (an earlier summary stays in view as it is), so that you can go on thinking from it alone. It is only for your thinking: do not write the answer, its code or anything else the user asked for here; that comes later, in your reply. Write each decision as a decision, not as finished code or text. Keep every piece of knowledge the reasoning earned, not its history: under CONCLUSIONS the facts and results you settled, with exact numbers, names and paths, the conditional results with their conditions and the mistakes you corrected; under RULED OUT every idea you rejected, with the reason; under OPEN what is still undecided (none if nothing); under NEXT the one thing to examine next. Leave out the back-and-forth and the restatements. Use this form and write nothing else:\nCONCLUSIONS: ...\nRULED OUT: ...\nOPEN: ...\nNEXT: ...'
BRANCH_LABEL = '\n\n(My reasoning grew long, so I summarized it once; what I reasoned before this summary is no longer in view:)\n\nCONCLUSIONS:\n'
BRANCH_RESUME = '\n\n(Continuing from the summary: if nothing is OPEN, I close my thinking now and write the answer; otherwise I think only about what is OPEN, starting with NEXT, and I do not redo what is CONCLUDED or RULED OUT.)\n\n'
BRANCH_HEADING = 'CONCLUSIONS:\n'

# ---------------------------------------------------------------------------------------------------- K3.1's own
# The line-break ids K3.1 writes most (13 of them, 68 % of the line breaks in 400 replies of 11-24's traces): a cut or an
# insertion waits for one of them (or GRACE tokens), as Expert Atlas waits for a token whose text holds a line break; the
# engine takes 16 stop ids a job, and the other 3 are the two ends of a reply and <|close|>
LB_IDS = (341, 198, 1481, 777, 438, 422, 1641, 382, 1814, 7087, 3898, 10155, 11512)
GRACE = 256            # think_grace: at most this many more tokens waiting for a line break
HEAD = 100             # think_fold_head: the thinking's first tokens, kept by every fold
MIN_REWRITE = 1024     # the step at the budget: at least this much thinking since the last rewrite
STEP_MIN = 256         # ... and room for a summary of at least this many tokens
SUMMARY_MIN = 16       # a summary shorter than this is not taken
# What a constrained reply (response_format, a forced tool call) keeps back
# from its thinking: 256 tokens for the answer, GRACE for the wait for a line break, 35 for the cut's words and the close
# tag (the front's think_ins["cut"]; tests/gram/test_front.py holds the 35 against the tokenizer). Before, nothing
# was kept: a model that went on thinking left 0 answer tokens at max_tokens 100 and 66 at 300 (measured)
ANSWER_MIN = 256
RESERVE = ANSWER_MIN + GRACE + 35
FOLDS = ("off", "recent", "checkpoint", "branch")
FORMATS = ("expertatlas-fold-1", "k31-fold-1")      # reasoning_details the front gives and takes back
DEFAULTS = {"share": 60, "budget": 0, "fold": "off", "fold_share": 100, "fold_max": 0, "at_close_share": 0, "at_budget": 1,
            "fold_margin": 10, "fold_prompt": "", "close_prompt": ""}      # Expert Atlas's launcher defaults (tf_launcher.py SETTINGS), but
                                                                              # share 60
FIXED = {"fold_window": 0, "fold_cap": 4096, "fold_cap_share": 70, "notice": 0}
SHOWN = ("share", "budget", "fold", "fold_share", "fold_max", "at_close_share", "at_budget", "fold_margin")


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def check(body, cur):
    """the values of a POST /v1/thinking body, every field checked before any is set (Expert Atlas thinkingCheck):
    (dict of the new values, None) or (None, the reason)"""
    if not isinstance(body, dict):
        return None, "a JSON object"
    new, seen = dict(cur), False
    rng = {"share": (0, 100), "at_close_share": (0, 100), "fold_share": (0, 100), "fold_max": (0, 1000), "at_budget": (0, 1),
           "fold_margin": (0, 50)}
    for k, (lo, hi) in rng.items():
        if body.get(k) is not None:
            v = body[k]
            if not _int(v) or not lo <= v <= hi:
                return None, f"{k}: an integer {lo} .. {hi}"
            new[k], seen = v, True
    if body.get("fold") is not None:
        if body["fold"] not in FOLDS:
            return None, "fold: " + " | ".join(FOLDS)
        new["fold"], seen = body["fold"], True
    for k in ("fold_prompt", "close_prompt"):
        if body.get(k) is not None:
            if not isinstance(body[k], str) or len(body[k].encode("utf-8")) > 4096:
                return None, f"{k}: a text of 4096 bytes at most (empty: the default)"
            new[k], seen = body[k], True
    if not seen:
        return None, "none of share, fold, fold_share, fold_max, at_close_share, at_budget, fold_margin, fold_prompt, close_prompt"
    if body.get("share") is not None:
        new["budget"] = 0          # a share set: the token budget gives way (it would win over the share)
    # the launcher's rule (tf_launcher.py): organizing midway comes before the thinking's limit, or at 100 %
    if new["fold"] != "off" and 0 < new["share"] < 100 and new["fold_share"] < 100 and new["fold_share"] >= new["share"]:
        return None, f"fold_share ({new['fold_share']} %) has to be below share ({new['share']} %), or 100"
    return new, None


def validate(body, saved=None):
    """ the launcher's check of thinking settings it saves while the front is stopped: the
    same rules as POST /v1/thinking. body: the keys to set; saved: <panel dir>/thinking.json as it is (None: none).
    -> (dict of all the values after the change, None) or (None, the reason). Plain python3, no tokenizer"""
    cur = dict(DEFAULTS)
    for k, v in (saved or {}).items():
        if k in DEFAULTS:
            cur[k] = v
    return check(body, cur)


class Settings:
    """the thinking settings in use for the requests that start now (GET / POST /v1/thinking, /health thinking), kept in
    <panel dir>/thinking.json so that the next start takes them (as the launcher writes glm53.conf)"""

    def __init__(self, d, max_tokens):
        self.path = os.path.join(d, "thinking.json") if d else None
        self.lock = threading.Lock()
        self.cur = dict(DEFAULTS)
        if self.path and os.path.exists(self.path):
            try:
                saved = json.load(open(self.path))
                keys = {k: v for k, v in saved.items() if k in DEFAULTS and k != "budget"}
                new, why = check(keys, self.cur) if keys else (None, "")
                if new is not None:
                    self.cur = new
                else:      # one value or their combination refused: keep the others, one by one
                    for k, v in keys.items():
                        n1, _w = check({k: v}, self.cur)
                        if n1 is not None:
                            self.cur = n1
                if _int(saved.get("budget")) and saved["budget"] >= 0 and not saved.get("share"):
                    self.cur["budget"] = saved["budget"]
            except (OSError, ValueError):
                pass
        self.start = dict(self.cur)
        self.max_tokens = max_tokens

    def now(self):
        with self.lock:
            return dict(self.cur)

    def health(self):
        c = self.now()
        return {k: c[k] for k in ("share", "budget", "fold", "fold_share", "fold_max", "at_close_share")}

    def view(self):
        c = self.now()
        out = {k: c[k] for k in SHOWN}
        out.update(fold_prompt=c["fold_prompt"] or STEP_PROMPT, fold_prompt_default=STEP_PROMPT,
                   close_prompt=c["close_prompt"] or STEP_PROMPT, close_prompt_default=STEP_PROMPT, max_tokens=self.max_tokens,
                   start={k: self.start[k] for k in SHOWN}, **FIXED)
        return out

    def post(self, body):
        with self.lock:
            new, why = check(body, self.cur)
            if new is None:
                return 400, {"error": {"message": "/v1/thinking: " + why, "type": "invalid_request_error"}}
            # written before it is taken, under a name of this thread's own; a failure is said in the
            # reply (saved false, save_error): the values apply to this run, the next start does not have them
            saved, err = self.path is None, ""
            if self.path:
                tmp = f"{self.path}.tmp.{os.getpid()}.{threading.get_ident()}"
                try:
                    os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                    with open(tmp, "w") as f:
                        json.dump(new, f, ensure_ascii=False, indent=1)
                    os.replace(tmp, self.path)
                    saved = True
                except OSError as e:
                    err = f"{self.path}: {e}"[:300]
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
            self.cur = new
        out = self.view()
        out["saved"] = saved
        if err:
            out["save_error"] = err
        return 200, out

    def plan(self, n_prompt, mt, context, req):
        """a request's thinking plan from the settings and its own fields (thinking_budget, thinking_fold,
        thinking_fold_at_close as Expert Atlas; k31_thinking {...} the settings' keys for this request only, tests)"""
        c = self.now()
        o = req.get("k31_thinking")
        if isinstance(o, dict):
            new, _why = check({k: v for k, v in o.items() if k in DEFAULTS and k != "budget"} or {"share": c["share"]}, c)
            if new is not None:
                c = new
        return Plan(c, n_prompt, mt, context, req)


class Plan:
    """Expert Atlas thinkingSplit / prepare (chat.zig): the thinking's limit, the answer kept back, the fold's window"""

    def __init__(self, c, n_prompt, mt, context, req):
        room = context - n_prompt
        share = c["share"]
        self.fold = req.get("thinking_fold") if req.get("thinking_fold") in FOLDS else c["fold"]
        base = min(mt, room)
        self.answer = base - base * share // 100 if 0 < share < 100 else 0
        b = req.get("thinking_budget")
        if _int(b) and b > 0:
            self.budget = b
        elif c["budget"] > 0:
            self.budget = c["budget"]
        elif 0 < share < 100:
            self.budget = (mt - self.answer) if self.fold != "off" else (base - self.answer)
        else:
            self.budget = 0
        self.at_budget = bool(c["at_budget"]) and self.budget > 0
        self.reserve = self.budget * c["fold_margin"] // 100 if self.at_budget else 0
        region = room * share // 100 if 0 < share < 100 else room
        fs = c["fold_share"]
        by_share = max(1024, mt * fs // 100) if 0 < fs < 100 else 0
        self.window = min(by_share, region) if by_share else region
        self.region = region
        self.cap, self.cap_share = FIXED["fold_cap"], FIXED["fold_cap_share"]
        fits = room - self.answer - self.cap - 2048
        if self.window > fits:
            self.window = fits
        if self.fold != "off" and self.window < 1024:
            self.fold = "off"
        self.fold_max = c["fold_max"]
        a = req.get("thinking_fold_at_close")
        limit = self.budget or mt
        self.at_close = a if _int(a) and a >= 0 else (max(1, limit * c["at_close_share"] // 100) if c["at_close_share"] > 0 else 0)
        self.fold_prompt = c["fold_prompt"] or STEP_PROMPT
        self.close_prompt = c["close_prompt"] or STEP_PROMPT
        self.mt, self.context, self.n_prompt = mt, context, n_prompt
        self.active = bool(self.budget or self.fold != "off" or self.at_close)

    def structured(self):
        """ the plan of a constrained reply: the thinking's
        limit is what the request and the settings give, but at most max_tokens - RESERVE, and it is always there
        (a share of 0 or 100 gives none, and the answer's job then got what the thinking left: nothing). No step at
        the budget, no fold and no summary at the close in this version: the thinking is cut at its limit and the
        answer runs as one job under its grammar. mt is at least RESERVE + 1 (the front's rule), so the limit is
        at least 1 (0 would mean none)"""
        cap = max(1, self.mt - RESERVE)
        self.budget = min(self.budget, cap) if self.budget > 0 else cap
        self.at_budget, self.reserve, self.fold, self.at_close, self.active = False, 0, "off", 0, True
        return self


class Think:
    """one reply's thinking (Expert Atlas glm53_host.zig Job): the counts the triggers read and what is due"""

    def __init__(self, plan, ins=None):
        self.p = plan
        # the token counts of the texts a fold inserts besides its summary (the front's tokenizer):
        # {"checkpoint": CK_OPEN + CK_END + CK_RESUME, "branch": BRANCH_LABEL + BRANCH_RESUME}
        self.ins = ins or {}
        self.think_n = 0       # the thinking written, all of it (the model's, the inserted texts, the summaries): virtual
        self.fold_n = 0        # the thinking in the context since the last fold
        self.rewrite_n = 0     # ... since the last rewrite (the step at the budget)
        self.folds = 0
        self.stepped = False   # the step at the budget was taken: the limit is the thinking in the context from now
        self.closed = False    # the thinking closed
        self.close_done = False
        self.edited = False    # the context's thinking is not the client's (a fold, a step): reasoning_details
        self.fold_from = 0     # where in the context's thinking the next fold starts (after the summaries kept)
        self.events = []       # (what, thinking tokens) for the log

    def count(self, n=1, ctx=True):
        self.think_n += n
        if ctx:
            self.fold_n += n; self.rewrite_n += n

    def close_armed(self):
        return bool(self.p.at_close) and not self.close_done and not self.closed and self.fold_n >= self.p.at_close

    def _spent(self):
        return self.p.fold_max > 0 and self.folds >= self.p.fold_max

    def due(self, live_n, n_out):
        """the action due now while thinking: cut | close | step | fold, or None"""
        p = self.p
        if self.stepped:
            if (p.budget and live_n >= p.budget) or p.n_prompt + live_n + p.answer >= p.context or n_out + p.answer >= p.mt:
                return "close"
        elif p.budget:
            if self.think_n >= p.budget:
                return "cut"
            if p.at_budget and self.think_n >= p.budget - p.reserve and self.rewrite_n >= MIN_REWRITE and self.step_cap(live_n, n_out) >= STEP_MIN:
                return "step"
        if p.fold != "off" and (self.fold_n >= p.window or live_n >= p.region):
            if self._spent():
                return "close" if self.stepped else "cut"
            if p.budget and not self.stepped and self.think_n + self.fold_cap() + (self.fold_cap() if p.at_close else 0) > p.budget:
                return None            # summaryWontFit: the block closes at the budget instead
            # a fold whose texts and summary would not fit the reply's max_tokens (with the answer's
            # share kept) or the context: not taken (the thinking goes on to its limit or to max_tokens)
            cost = 0 if p.fold == "recent" else self.ins.get(p.fold, 0) + self.fold_cap()
            if cost and (n_out + cost > p.mt - p.answer or p.n_prompt + live_n + cost + p.answer >= p.context):
                return None
            return "fold"
        return None

    def dist(self, live_n, n_out):
        """tokens until the next trigger while thinking (≥ 1), or None"""
        p, d = self.p, []
        if self.stepped:
            if p.budget:
                d.append(p.budget - live_n)
            d += [p.context - p.n_prompt - p.answer - live_n, p.mt - p.answer - n_out]
        elif p.budget:
            d.append(p.budget - self.think_n)
            if p.at_budget:
                d.append(max(p.budget - p.reserve - self.think_n, MIN_REWRITE - self.rewrite_n))
        if p.fold != "off":
            d += [p.window - self.fold_n, p.region - live_n]
        if p.at_close and not self.close_done:
            d.append(p.at_close - self.fold_n)
        d = [x for x in d if x > 0]
        return min(d) if d else None

    def step_cap(self, live_n, n_out):
        """a summary's room at the budget: the thinking it rewrites, at most half of what the reply has left"""
        return min(live_n - self.fold_from, (self.p.mt - n_out) // 2)

    def fold_cap(self):
        """Expert Atlas foldCapOf: min(cap, max(128, the thinking folded × cap_share %))"""
        return min(self.p.cap, max(128, self.fold_n * self.p.cap_share // 100))


def inserted(text, after_break=True):
    """an inserted text right after a line break: without line breaks of its own in front (Expert Atlas inserted();
    the tokenizer would join them with that break into other ids)"""
    t = text.lstrip("\n")
    return t if after_break else "\n" + t
