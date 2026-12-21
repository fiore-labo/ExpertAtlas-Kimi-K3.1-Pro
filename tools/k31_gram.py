#!/usr/bin/env python3
"""k31_gram.py: the grammar text of a constrained reply.

A request that asks for JSON (`response_format`) or forces a tool call gets one grammar for its whole answer job: a
Lark text for llguidance 1.9.1 that the front writes here, checks once in its checker process (tools/k31_llg.py) and
sends with the job (job_blob); every rank of the engine compiles the same text and masks its candidates with it
(host/gram.h). The engine knows nothing of XTML: the frame of a reply, the tool names and the argument keys are all in
the text.; the contract:

  Frame            the tags of a reply as token-id literals (`<[163588]> <[12092]> <[163589]>`), each tag segment
                   tokenized on its own, exactly as the model's encoder segments it (encoding_k3._open_tag / _attr).
                   Why ids and not bytes: `call tool="search_documents" index="1"` as bytes can be cut into tokens in
                   about 200 million ways; as ids only the encoder's cut passes, the form the model was trained on
  answer_grammar   rows 1 and 3 of the design's table: the answer is JSON of the checked schema, then the frame's end
  prepare_tools    a request's tools, cleaned, every value compiled alone, tiered. Never a 400 for a tool's
                   schema: what cannot be written is loosened and logged (.notes)
  tools_grammar    rows 2 and 4-7: the calls section with a declared name, an index that counts, arguments in any order
  job_blob         the bytes that follow a job's ids on the wire (magic "KGR1"); a heavy text goes without drafts
  heavy            whether a text of this module is heavy (contract 14.2 c): it holds a counted string of more than
                   HEAVY_COUNT characters or a `pattern`, and its first line is the comment HEAVY_MARK
  Cache            the bounded memory of both (an agent sends the same tools with every turn)

How the front uses it (tok = k31_llg.Tok.from_encoding(...), checker = k31_llg.Checker(lib, table), cache = Cache):
  frame = Frame(tok)                                                    once
  text = answer_grammar(frame, k31_schema.check(schema), think, checker, cache)       GrammarError, SchemaError -> 400
  tools = prepare_tools(request_tools, frame, checker, cache)           None -> as today; ValueError -> 400
  text = tools_grammar(frame, tools, "required", think=think)           None -> as today
                                                                        (row 2: GrammarError, SchemaError -> 400)
  blob = job_blob(text, drafts)                                         after the job's ids; flags bit 3, rsv = len(blob)

What a call is held to depends on its tool's tier:
  all     frame, name, keys, type attributes, values as the schema says
  part    the same, but some value is free inside its type (a keyword that cannot be written: `pattern` / `format` on a
          raw-text string, a schema the library refuses, a `multipleOf` it cannot count, a bound that did not fit the
          budget of counted strings)
  frame   frame and name; zero or more `argument` tags with any key, one of the six type names, raw text or JSON of
          that type (the keys are not determined: an open object, more than 64 keys, a limit passed, a schema that
          could not be read)

A string argument is raw text (no quotes, no escapes), every other type is a JSON literal, as the encoder writes them.
Nested objects get their keys in the order the model reads them (the encoder's deep_sort_dict: Python's code-point
order), since llguidance fixes the order of a `%json` object to the schema's.

Row 2 (`response_format` together with tools): the design wants "text before the calls, but only when calls follow".
Written with a free text rule beside the JSON body the library cannot do it
. What it can do: the text may not begin
with a character the JSON can begin with (`{` for an object), so the first byte decides. With that form a reply that
starts with anything but the answer's first character can only end with a tool call, so the default is the design's
fallback without any text (contract 11.2 g); tools_grammar(..., row2_text=True) gives the restricted form, kept so
that the fleet test can compare the two with the model (the front's switch K31_STRUCTURED_ROW2_TEXT).

Every grammar this module returns has been through the checker it was given once: compiled, and its first mask taken
. None is larger than 512 KiB. A number with a `multipleOf` is also walked alone through
its multiples, or a few of them (contract 11.2 c, 12.3 d: the library compiles some and then fails inside the
number, or cannot end one). A text that ends the checker's process, or outlasts it, counts as refused (the value is
loosened); after three of them for one request nothing more is asked. One request has BUDGET_S seconds of the checker
for its single values, probes and single tools: what is not asked after that counts as refused, and the whole text is
still compiled. An answer that met a timeout, a crash or the budget's end says nothing lasting about the schema: such
a verdict on an answer's schema, and such a tool list, is kept for RETRY_S seconds only

Heavy texts (contract 14.2 c): a grammar that holds a counted string of more than HEAVY_COUNT characters or any
`pattern` makes the library's mask slow (a pattern such as ^.*a.{20}$ took 1.6 ms a mask, measured). Its text begins
with the comment line HEAVY_MARK (the library's Lark reader skips // comments), heavy(text) says so, and
job_blob(text, drafts) clears the blob's drafts flag for it: one row a step, so a slow mask is paid once a step and
not once for every draft row, and the other lanes of a batched step wait less. The thinking keeps its drafts.

Standard library only (the library is reached through k31_llg's Checker, never loaded here). Thread-safe: Cache and
Tools take a lock; the checker serializes its compiles.
"""
import contextlib, hashlib, heapq, json, math, os, struct, sys, threading, time
from collections import OrderedDict
from decimal import Decimal
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_llg, k31_schema

TEXT_MAX = k31_llg.TEXT_MAX                 # 512 KiB: a grammar text's bytes at most
STRING_BUDGET = k31_schema.STRING_BUDGET    # what the counted strings and long constants of one grammar may add up to
MAX_CALLS = 16                              # calls in one reply (the recorded sessions have 12 at most)
MAX_KEYS = 64                               # keys of one tool: the any-order rule keeps one bit a key
GRAM_MAGIC, GRAM_VERSION = 0x3152474B, 1    # "KGR1", host/serve.h k31_sv_gram
TYPES = ("string", "number", "boolean", "null", "object", "array")      # the type attribute (encoding_k3._xtml_type)
_ATTR = {"string": "string", "integer": "number", "number": "number", "boolean": "boolean", "null": "null",
         "object": "object", "array": "array"}                          # JSON Schema type -> type attribute
OWN, LOOSE, FRAME = 0, 1, 2                 # how far a tool is lowered: as planned, every value free, frame only
BUDGET_S = 2.0                              # seconds of the checker one request may use for single values, probes and single tools
RETRY_S = 60.0                              # seconds a tool list's result, or an answer schema's verdict, is kept when it met a timeout, a crash or the budget's end
HEAVY_COUNT = 256                           # a counted string of more characters than this makes a grammar heavy (contract 14.2 c) ...
HEAVY_MARK = "// heavy: no drafts (a counted string of more than 256 characters, or a pattern)\n"     # ... and this its first line
CACHE_BYTES = 32 * 1024 * 1024              # what a Cache holds at most, by the weight of its entries (Tools.weight)
_REFUSALS = 4                               # whole-grammar refusals answered by lowering one tool, before all go to frame
_DEATHS = 3                                 # texts that end or outlast the checker's process, before one request stops asking
_FORMS = 16                                 # grammar texts a prepared tool list remembers ...
_FORM_BYTES = 2 * 1024 * 1024               # ... and their characters at most (16 texts of 512 KiB would be 8 MB a list)
_LONG = 1000000007                          # a probe's long multiple: this many steps (ten digits more than the step)
_ALL, _NEAR = 64, 16                        # a probe of a decimal multipleOf with a bound: every multiple up to _ALL, else _NEAR at each end
_LITERAL = 256                              # bytes from which a const / enum value inside %json counts in the budget (_literals)
_NOT_ASKED = "not asked: "                  # how the answer for a text begins that was not sent to the checker

# k31_schema.check() refusals that send the whole tool to frame only: its limits, and what cannot be written at all
_LIMIT_RULES = frozenset(("root", "size", "depth", "string", "key", "number", "value", "chain", "walk"))
_ROOT_KNOWN = frozenset(("type", "properties", "required", "additionalProperties", "$defs", "definitions", "$id",
                         "$anchor", "$comment", "$schema", "deprecated", "readOnly", "writeOnly", "strict"))
_ROOT_OPEN = ("anyOf", "oneOf", "allOf", "not", "if", "then", "else")      # the keys are then not determined
# keywords of a string value: the ones written as raw text, and the ones that say nothing about a string
_STRING_WRITTEN = frozenset(("type", "nullable", "enum", "const", "minLength", "maxLength", "anyOf", "oneOf"))
_STRING_SILENT = frozenset((
    "$defs", "definitions", "$id", "$anchor", "$comment", "$schema", "deprecated", "readOnly", "writeOnly",
    "contentEncoding", "contentMediaType", "contentSchema",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "items", "prefixItems", "minItems", "maxItems", "uniqueItems", "contains", "minContains", "maxContains",
    "unevaluatedItems", "properties", "required", "additionalProperties", "patternProperties", "minProperties",
    "maxProperties", "propertyNames", "dependentRequired", "dependentSchemas", "unevaluatedProperties"))
# the first characters of a JSON value by its type (row 2: a text before the calls may not begin with one of them)
_STARTS = {"object": "{", "array": "[", "string": "\"", "number": "-0123456789", "integer": "-0123456789",
           "boolean": "tf", "null": "n"}


# ----------------------------------------------------------------------------------------------------- small pieces
def _lit(ids):
    """token ids as the grammar writes them"""
    return " ".join("<[%d]>" % i for i in ids)


def _escape_attr(value):
    """an attribute's value as the encoder writes it (encoding_k3._escape_attr_value)"""
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


def _rx(s):
    """a text as a regular expression that matches exactly it, safe inside a Lark /.../ literal: everything but ASCII
    letters and digits as a hexadecimal escape (no raw slash, backslash or line break; a lone surrogate gives an
    expression the library refuses, and the value is then loosened)"""
    return "".join(c if (c < "\x80" and c.isalnum()) else ("\\x%02X" % ord(c) if c < "\x80" else "\\x{%X}" % ord(c))
                   for c in s)


def _show(s, limit=60):
    """a piece of the request inside a log line: ASCII, cut"""
    a = ascii(s)
    return a if len(a) <= limit else a[:limit - 4] + "...'"


def _plain(text, limit=160):
    """a message of the library or of the schema check inside a log line: its first line, ASCII, cut"""
    return k31_llg.brief(text, limit).encode("ascii", "backslashreplace").decode("ascii")


def _deep_sort(v):
    """the order the model reads a schema in (the encoder's deep_sort_dict: keys by code point at every level, lists
    as they are). Called on schemas inside the depth limit only."""
    if isinstance(v, dict):
        return {k: _deep_sort(v[k]) for k in sorted(v)}
    if isinstance(v, list):
        return [_deep_sort(x) for x in v]
    return v


def _is_num(v):
    """a JSON number (true and false are not), finite"""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _attr_of(v):
    """the type attribute of a JSON value"""
    if isinstance(v, bool):
        return "boolean"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    return "object" if isinstance(v, dict) else "array"


def _pointer(path):
    """an RFC 6901 JSON Pointer of a path of keys and indexes (the steps of k31_schema.positions)"""
    return "".join("/" + (str(s) if isinstance(s, int) else s.replace("~", "~0").replace("/", "~1")) for s in path)


class _Unknown(Exception):
    """a schema this module cannot read (the value is then loosened, or the tool goes to frame only)"""


class Cache:
    """A bounded memory of results: an agent sends the same tools with every turn. One for the whole
    front; prepare_tools and answer_grammar take it as `cache`. It keeps two kinds of entries apart, each with the
    least recently used going first, so that a request with many small ones cannot push the tool lists out:
      tool lists (keys ("B", ...): a Tools, or the log lines of a list without a grammar): `limit` of them, and
        `max_bytes` by their weight
      verdicts (on an answer's schema, on one number with a multipleOf): `verdicts` of them, a few hundred bytes each"""

    def __init__(self, limit=64, max_bytes=CACHE_BYTES, verdicts=4096):
        self.limit, self.max_bytes, self.verdicts = max(1, int(limit)), int(max_bytes), max(1, int(verdicts))
        self._d, self._v, self._lock, self._turns, self._now = OrderedDict(), OrderedDict(), threading.Lock(), {}, time.monotonic
        self.hits = self.misses = 0

    def get(self, key):
        with self._lock:
            d = self._d if key[0] == "B" else self._v
            e = d.get(key)
            if e is not None and e[1] is not None and self._now() >= e[1]:      # it was kept for a while only (put)
                del d[key]
                e = None
            if e is None:
                self.misses += 1
                return None
            d.move_to_end(key)
            self.hits += 1
            return e[0]

    def put(self, key, value, keep=None):
        """keep: the seconds after which the entry is gone (None: until it is the least recently used)"""
        with self._lock:
            d = self._d if key[0] == "B" else self._v
            d[key] = (value, None if keep is None else self._now() + keep)
            d.move_to_end(key)
            self._trim()

    def trim(self):
        """drops what is over the bounds (a prepared tool list grows by the texts tools_grammar remembers in it)"""
        with self._lock:
            self._trim()

    def _trim(self):
        while len(self._v) > self.verdicts:
            self._v.popitem(last=False)
        held = sum(_weight(e[0]) for e in self._d.values())
        while len(self._d) > self.limit or (held > self.max_bytes and len(self._d) > 1):
            held -= _weight(self._d.popitem(last=False)[1][0])

    @contextlib.contextmanager
    def turn(self, key):
        """one thread at a time for one key
"""
        with self._lock:
            t = self._turns.setdefault(key, [threading.Lock(), 0])
            t[1] += 1
        try:
            with t[0]:
                yield
        finally:
            with self._lock:
                t[1] -= 1
                if not t[1]:
                    del self._turns[key]

    def __len__(self):
        """the entries held, of both kinds"""
        return len(self._d) + len(self._v)


def _weight(value):
    """what a tool list's entry counts against max_bytes: a prepared list by what it holds, the log lines of a list
    without a grammar as a few hundred bytes"""
    return value.weight() if isinstance(value, Tools) else 256


def _digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode("utf-8", "surrogatepass"))
        h.update(b"\0")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------- the frame
class Frame:
    """The frame of a reply as token-id literals. A tag is written segment by segment as the encoder does
    (encoding_k3._open_tag, _attr): the tag's name, then for an attribute ` key`, `="`, the escaped value, `"`, each
    tokenized alone with Tok.text(); the three markers are their control ids.
      .open_ids(tag, attrs) / .close_ids(tag)    the ids of a whole tag (the front writes <|close|>think<|sep|> itself)
      .open(tag, attrs) / .close(tag)            the same as grammar text
      .value(v)                                  an attribute value's ids (a tool name, a key, an index)
      .shared                                    the named rules a grammar text takes its frame from"""

    def __init__(self, tok):
        self.tok = tok
        self.OPEN, self.CLOSE, self.SEP, self.END, self.EOS = tok.OPEN, tok.CLOSE, tok.SEP, tok.END, tok.EOS
        t = tok.text
        q, eq = t('"'), t('="')
        self.shared = OrderedDict()
        self.shared["r_open"] = self.open("response")                           # <|open|>response<|sep|>
        self.shared["r_close"] = self.close("response")
        self.shared["m_close"] = self.close("message")
        self.shared["t_open"] = self.open("tools")
        self.shared["t_close"] = self.close("tools")
        self.shared["c_open"] = _lit([tok.OPEN] + t("call") + t(" tool") + eq)  # <|open|>call tool="
        self.shared["c_close"] = self.close("call")
        self.shared["i_open"] = _lit(q + t(" index") + eq)                      # " index="   (the quote ends the name)
        self.shared["h_close"] = _lit(q + [tok.SEP])                            # "<|sep|>
        self.shared["a_open"] = _lit([tok.OPEN] + t("argument") + t(" key") + eq)      # <|open|>argument key="
        self.shared["a_close"] = self.close("argument")
        for x in TYPES:                                                         # " type="string"<|sep|>
            self.shared["y_" + x] = _lit(q + t(" type") + eq + t(x) + q + [tok.SEP])
        for name, text in self.shared.items():
            if not text:
                raise ValueError("the tokenizer gives no token for the frame piece %s" % name)

    def value(self, v):
        s = _escape_attr(v)
        return self.tok.text(s) if s else []

    def open_ids(self, tag, attrs=()):
        t = self.tok.text
        out = [self.OPEN] + t(tag)
        for k, v in attrs:
            out += t(" " + k) + t('="') + self.value(v) + t('"')
        return out + [self.SEP]

    def close_ids(self, tag):
        return [self.CLOSE] + self.tok.text(tag) + [self.SEP]

    def open(self, tag, attrs=()):
        return _lit(self.open_ids(tag, attrs))

    def close(self, tag):
        return _lit(self.close_ids(tag))


# --------------------------------------------------------------------------------------- one request and the checker
_GATE = threading.Lock()                    # one text of this module in the checker at a time (see _Ctx)


def _sick(msg):
    """whether a refusal says nothing lasting about its text: the checker's process ended or ran out of time on it,
    or the text was not asked at all"""
    return msg in ("crashed", "timeout") or msg.startswith(_NOT_ASKED)


class _Ctx:
    """One request's use of the checker: the frame, the checker, the request's Cache (or None) and what was asked.
      .n, .s    the texts asked and their seconds. They are counted inside _GATE, so they are this request's own
                and not the seconds it waited behind another request's text
      .deaths   texts that ended or outlasted the checker's process (about 0.3 s, or the checker's whole timeout,
                each). After _DEATHS of them nothing more is asked: every further text counts as refused (the tools
                then end at frame only, or without a grammar)
      .sick     an answer was "crashed", "timeout" or "not asked": the result can be worse than the schema deserves
      .skipped  texts not asked
 Only the compiles that died were counted, so 5.6 KB of tools whose values compile slowly
    took 98 s, and other requests waited 11 to 20 s behind them for one compile. Now a request has BUDGET_S seconds
    for its single values, probes and single tools. Past them such a text is not asked and counts as refused (a
    value is then loosened); the whole text of the request is asked all the same (`must`)."""

    def __init__(self, frame, checker, cache=None):
        self.frame, self.checker, self.cache = frame, checker, cache
        self.seen, self.probes, self.n, self.s, self.deaths, self.sick, self.skipped = {}, {}, 0, 0.0, 0, False, 0

    def closed(self):
        """whether a single value, probe or tool would not be asked any more"""
        return self.deaths >= _DEATHS or self.s >= BUDGET_S

    def why(self):
        """why a text is not asked"""
        if self.deaths >= _DEATHS:
            return "the checker's process failed %d times on this request" % self.deaths
        return "the request has used its %g s of the checker" % BUDGET_S

    def _refuse(self):
        self.sick = True
        self.skipped += 1
        return False, _NOT_ASKED + self.why()

    def _ask(self, call):
        with _GATE:
            t0 = time.perf_counter()
            try:
                ok, msg = call()
            finally:
                self.s += time.perf_counter() - t0
        self.n += 1
        if not ok and msg in ("crashed", "timeout"):
            self.deaths += 1
            self.sick = True
        return bool(ok), "" if ok else (_plain(msg) or "refused")

    def ok(self, text, must=False):
        """-> (the text compiles and has a first mask, the library's first line)"""
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError:
            return False, "the text is not valid Unicode"
        if len(data) > TEXT_MAX:
            return False, "larger than 512 KiB"
        key = hashlib.blake2b(data, digest_size=16).digest()
        hit = self.seen.get(key)
        if hit is None:
            if self.deaths >= _DEATHS or (self.s >= BUDGET_S and not must):
                return self._refuse()
            hit = self.seen[key] = self._ask(lambda: self.checker.check(data))
        return hit

    def probe(self, p):
        """Contract 11.2 c: one number with a `multipleOf` (_probe_of) as a grammar of its own, walked through a few
        numbers it must take -> (ok, why). GLM's bound of 65,536 stays the schema check's rule, but with K3.1's
        vocabulary the lexer breaks on some values below it ("too many expressions constructed"; 13 of 382
        sampled), and not always at the first mask: {"type": "integer", "multipleOf": 9728, "maximum": 0} has a
        first mask and fails after the minus sign. The verdict is kept by the probe's compact
        JSON, in the Cache when there is one; an answer that met a timeout or a crash only for this request."""
        name = k31_schema.compact(p)
        hit = self.probes.get(name)
        if hit is None and self.cache is not None:
            hit = self.cache.get(("M", name))
        if hit is None:
            if self.closed():
                return self._refuse()
            hit = self.probes[name] = self._numbers(p)
            if self.cache is not None and not _sick(hit[1]):
                self.cache.put(("M", name), hit)
        return hit

    def _numbers(self, p):
        """A probe's walk -> (ok, why). Every number of _probe_numbers must be written to its end in one of its
        spellings (contract 12.3 d): the grammar is the number and then the answer's closing tag, so a spelling the
        library takes only as the beginning of a longer one (0.5 under a multipleOf of 0.25, which must end as
        0.50) does not count, and the closing tag is what follows a number in a reply.
        Asked as few times as it takes: all numbers at once, each in its padded spelling when it has one; the
        checker names the first sequence that fails (k31_llg.Lib.walk: "sequence K, ..."), that number is asked
        again in its other spelling together with those behind it, while the request has seconds of the checker
        left. An answer of another form (the text does not compile, no first mask, a timeout, a crash) is the
        probe's answer as it stands."""
        text = "start: body %s\nbody: %%json %s\n" % (
            self.frame.shared["r_close"], k31_schema.compact(dict({"x-guidance": dict(k31_schema.XGUIDANCE)}, **p)))
        data, tail, tok = text.encode("utf-8"), self.frame.close_ids("response"), self.frame.tok
        left = [(padded or short, short if padded else None) for short, padded in _probe_numbers(p)]
        while True:
            seqs = [tok.text(now) + tail for now, _ in left]
            ok, why = self._ask(lambda: self.checker.walk(data, seqs))
            if ok:
                return True, ""
            head, _, rest = why.partition(", ")
            k = int(head[9:]) if head.startswith("sequence ") and head[9:].isdigit() else len(left)
            if k >= len(left):
                return False, why
            now, other = left[k]
            if other is None:
                return False, "the number %s cannot be written (%s)" % (now, rest)
            if self.closed():
                return self._refuse()
            left[:k + 1] = [(other, None)]


def _probe_of(node):
    """the numeric part of a schema node with a `multipleOf` as a schema of its own: its type and its own numeric
    keywords (contract 11.2 c). None for a node without one, or one that cannot be a number"""
    m = node.get("multipleOf")
    if not _is_num(m) or m <= 0:
        return None
    t = node.get("type")
    ts = [t] if isinstance(t, str) else t if isinstance(t, list) else ["number"]
    if "number" not in ts and "integer" not in ts:
        return None
    out = {"type": "number" if "number" in ts else "integer", "multipleOf": m}
    for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if _is_num(node.get(k)) or node.get(k) is True:      # true: draft-04's way to exclude the bound beside it
            out[k] = node[k]
    return out


def _multiples(schema):
    """(path, probe) of every schema node under `schema` that has a `multipleOf` on a number, in document order"""
    todo, seen = [((), schema)], set()
    while todo:
        path, node = todo.pop()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        p = _probe_of(node)
        if p is not None:
            yield path, p
        todo.extend(reversed([(path + step, sub) for step, sub in k31_schema.positions(node)]))


def _fraction(v):
    """a JSON number exactly as it is written (a float by its shortest text)"""
    return Fraction(repr(v)) if isinstance(v, float) else Fraction(v)


def _probe_numbers(p):
    """The numbers a probe's schema takes and a probe walks (contract 11.2 c, 12.3 d) -> [(the number as a reply
    writes it at its shortest, the same padded with zeros to the multipleOf's decimal places; None where that is
    no other text)]: 0 when allowed, the smallest and the largest in range, a small and a long multiple, a
    negative one. For a multipleOf with a fraction and a bound also every multiple in range when they are 64 at
    most, else the 16 nearest to each bound and 0 with the 8 on each side of it: the library loses single multiples
    of such a range
 and which ones is not seen from the ends.
    The multipleOf is read as coefficient x 10^-places (0.25: 25 and 2) from the float's shortest text, which is how
    the library reads every value the schema check takes.
    Two spellings, because the library ends a number in one of them and not always the same (measured, 26 values
    of multipleOf x 7 ranges: under 0.25 the number 0.5 must end as 0.50, at a maximum of 1.5 under 0.01 only 1.5
    is taken). An integer type has one."""
    m = p["multipleOf"]
    _, digits, exp = (Decimal(repr(m)) if isinstance(m, float) else Decimal(m)).normalize().as_tuple()
    coef, places = int("".join(map(str, digits))) * 10 ** max(exp, 0), max(-exp, 0)
    unit = 10 ** places                             # everything below is counted in 10^-places
    step = coef if p["type"] == "number" else coef * unit // math.gcd(coef, unit)      # an integer: a whole unit too
    lo = hi = None                                  # in steps: the first and the last multiple in range
    for k, strict in (("minimum", p.get("exclusiveMinimum") is True), ("exclusiveMinimum", True)):
        if _is_num(p.get(k)):
            at = _fraction(p[k]) * unit / step
            n = math.floor(at) + 1 if strict else math.ceil(at)
            lo = n if lo is None else max(lo, n)
    for k, strict in (("maximum", p.get("exclusiveMaximum") is True), ("exclusiveMaximum", True)):
        if _is_num(p.get(k)):
            at = _fraction(p[k]) * unit / step
            n = math.ceil(at) - 1 if strict else math.floor(at)
            hi = n if hi is None else min(hi, n)
    steps = [0, 1, _LONG, -1] + [n for n in (lo, hi) if n is not None]
    if places and (lo is not None or hi is not None):
        if lo is not None and hi is not None and hi - lo < _ALL:
            steps += range(lo, hi + 1)
        else:
            steps += range(lo, lo + _NEAR) if lo is not None else ()
            steps += range(hi - _NEAR + 1, hi + 1) if hi is not None else ()
            steps += range(-(_NEAR // 2), _NEAR // 2 + 1)
    out = []
    for n in dict.fromkeys(steps):
        if (lo is None or n >= lo) and (hi is None or n <= hi):
            text = str(abs(n * step)).rjust(places + 1, "0")
            whole, part = (text[:-places], text[-places:]) if places else (text, "")
            short = ("-" if n < 0 else "") + whole + ("." + part.rstrip("0") if part.rstrip("0") else "")
            padded = ("-" if n < 0 else "") + whole + "." + part if part and p["type"] == "number" else short
            out.append((short, padded if padded != short else None))
    return out


# ------------------------------------------------------------------------------------------- path A: the JSON answer
def answer_grammar(frame, schema, think, checker=None, cache=None, param="response_format"):
    """Rows 1 and 3: the answer is JSON of `schema`, then <|close|>response<|sep|><|close|>message<|sep|>
    (after it the library allows <|end_of_msg|> alone). `schema` is k31_schema.check's result (json_object:
    check({"type": "object"})). think: the reply starts after the <|close|>think<|sep|> the front wrote, so the
    grammar begins with <|open|>response<|sep|>.
    With a `checker` every number of the schema that has a `multipleOf` is probed, then the text is compiled and its
    first mask taken (_judged). A failed probe raises k31_schema.SchemaError (rule `multiple`, keyword `multipleOf`,
    the pointer of the node's multipleOf; `param` is the request's field its text begins with); a refused text raises
    k31_llg.GrammarError
 . Without a checker the text is returned unchecked. `cache` (a Cache) remembers the verdict by the
    text. A heavy schema (a counted string of more than HEAVY_COUNT characters, a pattern) gives a text that begins
    with HEAVY_MARK."""
    body = k31_schema.compact(schema)
    f = frame.shared
    text = "%sstart: %sbody %s %s\nbody: %%json %s\n" % (HEAVY_MARK if _heavy(schema) else "", f["r_open"] + " " if think else "",
                                                       f["r_close"], f["m_close"], body)
    if checker is None:
        _sized(text)
        return text
    _judged(_Ctx(frame, checker, cache), ("A", _digest(text)), schema, text, param)
    return text


def _judged(ctx, key, schema, text, param):
    """What an answer's schema must stand before a grammar with it goes out (rows 1 to 3): the probes of its
    `multipleOf` (contract 11.2 c), then `text` through the checker. Raises k31_schema.SchemaError (rule
    `multiple`) or k31_llg.GrammarError. The verdict is kept under `key` in the request's Cache; one that met a
    timeout, a crash or the budget's end for RETRY_S seconds only, as a tool list's
"""
    hit = ctx.cache.get(key) if ctx.cache is not None else None
    if hit is None:
        hit = _judge(ctx, schema, text)
        if ctx.cache is not None:
            ctx.cache.put(key, hit, RETRY_S if ctx.sick else None)
    if hit[0] == "multiple":
        # the client's text: the pointer and the value, nothing of the library's
        why = ("the grammar cannot write the multiples of %s that the schema allows there: use another multipleOf or"
               " other bounds, or leave it out" % hit[2])
        at = hit[1] if len(hit[1]) <= 256 else hit[1][:120] + "..." + hit[1][-120:]
        raise k31_schema.SchemaError(param, "multiple", "multipleOf", hit[1], why, "multipleOf at %s: %s" % (at, why))
    if hit[0] == "grammar":
        raise k31_llg.GrammarError(hit[1])


def _judge(ctx, schema, text):
    """-> ("ok",) | ("multiple", the pointer, the value) | ("grammar", the message)"""
    for path, probe in _multiples(schema):
        ok, why = ctx.probe(probe)
        if not ok:
            if _sick(why):                          # not shown to be the value's fault
                return "grammar", why
            return "multiple", _pointer(path + ("multipleOf",)), k31_schema.compact(probe["multipleOf"])
    if len(text.encode("utf-8", "surrogatepass")) > TEXT_MAX:
        return "grammar", "the grammar text is larger than 512 KiB"
    ok, msg = ctx.ok(text, must=True)
    return ("ok",) if ok else ("grammar", msg or "the grammar library refuses the schema")


def _sized(text):
    if len(text.encode("utf-8")) > TEXT_MAX:
        raise k31_llg.GrammarError("the grammar text is larger than 512 KiB")


def job_blob(text, drafts=True):
    """The bytes that follow a job's ids (contract 5.1): k31_sv_gram { u32 magic "KGR1", version 1, text_bytes,
    flags } + the text. flags bit 0: drafts (DSpark, copy) may be used in this job: `drafts`, and never for a heavy
    text (contract 14.2 c). The job's flags get bit 3 and its rsv = len(result)."""
    data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    if not data or len(data) > TEXT_MAX or b"\0" in data:
        raise ValueError("a grammar text is 1 byte to 512 KiB and holds no NUL byte")
    return struct.pack("<4I", GRAM_MAGIC, GRAM_VERSION, len(data), 1 if drafts and not heavy(data) else 0) + data


def heavy(text):
    """Contract 14.2 c: whether a grammar text this module wrote holds a counted string of more than HEAVY_COUNT
    characters or a `pattern`: its first line is HEAVY_MARK (str, bytes or bytearray). Such a text is sent without
    drafts (job_blob)."""
    if isinstance(text, str):
        return text.startswith(HEAVY_MARK)
    return bytes(text[:len(HEAVY_MARK)]) == HEAVY_MARK.encode("ascii")


def _heavy(schema):
    """whether a %json schema (k31_schema.check()'s result) makes a grammar heavy: a string value with a pattern, or a
    counted string of more than HEAVY_COUNT characters (k31_schema's own rule of what a counted string is and costs)"""
    return k31_schema.patterned(schema) or any(k31_schema.string_cost(k) > HEAVY_COUNT
                                               for k in k31_schema.bounded_strings(schema))


# ------------------------------------------------------------------------------------- path B: reading a tool's schema
def _target(ref, root):
    """the schema a `$ref` names under the tool's parameters"""
    if not isinstance(ref, str):
        raise _Unknown("a $ref that is not a string")
    if ref == "#":
        raise _Unknown("a $ref to the whole parameters schema")
    for holder in k31_schema._DEFS:
        head = "#/" + holder + "/"
        if ref.startswith(head) and len(ref) > len(head):
            name = ref[len(head):]
            if "/" in name or "%" in name:
                break
            name = name.replace("~1", "/").replace("~0", "~")
            defs = root.get(holder)
            if isinstance(defs, dict) and name in defs and isinstance(defs[name], (dict, bool)):
                return defs[name]
            raise _Unknown("a $ref to a definition the schema does not have")
    raise _Unknown("a $ref that is not #/$defs/<name> or #/definitions/<name>")


def _deref(node, root):
    """a schema node with the `$ref` at its top followed. Keywords beside a `$ref` are kept
    beside the target's; when both say the same keyword, or the chain does not end, the node is not read."""
    hops = 0
    while isinstance(node, dict) and "$ref" in node:
        hops += 1
        if hops > k31_schema.LIMIT_REF_CHAIN:
            raise _Unknown("a $ref chain that does not end")
        target = _target(node["$ref"], root)
        rest = {k: v for k, v in node.items() if k != "$ref"}
        if target is False:
            return False
        if target is True:
            node = rest
        elif not rest:
            node = target
        elif any(k in target for k in rest if k not in k31_schema._DEFS):
            raise _Unknown("a $ref beside keywords its target has too")
        else:
            node = dict(target, **rest)
    return node


class _Read:
    """A tool's parameters while its values are read: the schema its `$ref` resolve in, and what was already found
    for a node, kept with the node (which also keeps the node's id from being used again).
 Nothing was remembered, and a chain of definitions, each an anyOf of two `$ref` to the
    next, was read 2^levels times: 31 levels, 2 KB of schema, are about an hour of the front's Python."""
    __slots__ = ("root", "types", "strings")

    def __init__(self, root):
        self.root, self.types, self.strings = root, {}, {}


def _possible(sub, rd, depth=0):
    """the type attributes a value of this schema can have (a frozenset)"""
    if sub is True:
        return frozenset(TYPES)
    if sub is False:
        return frozenset()
    if not isinstance(sub, dict):
        raise _Unknown("a schema that is not an object")
    hit = rd.types.get(id(sub))
    if hit is not None:
        return hit[1]
    if depth > k31_schema.LIMIT_DEPTH:
        raise _Unknown("combinators nested too deep")
    node = _deref(sub, rd.root)
    if not isinstance(node, dict):
        return frozenset(TYPES) if node else frozenset()
    out = set(TYPES)
    t = node.get("type")
    if t is not None:
        ts = [t] if isinstance(t, str) else t
        if not isinstance(ts, list) or not all(isinstance(j, str) and j in _ATTR for j in ts):
            raise _Unknown("a type that is not a JSON Schema type")
        out &= {_ATTR[j] for j in ts}
        if node.get("nullable") is True:        # OpenAPI's way to add null; the library would skip it
            out.add("null")
    if "const" in node:
        out &= {_attr_of(node["const"])}
    if isinstance(node.get("enum"), list):
        out &= {_attr_of(v) for v in node["enum"]}
    for kw in ("anyOf", "oneOf"):
        if isinstance(node.get(kw), list):
            u = set()
            for b in node[kw]:
                u |= _possible(b, rd, depth + 1)
            out &= u
    if isinstance(node.get("allOf"), list):
        for b in node["allOf"]:
            out &= _possible(b, rd, depth + 1)
    rd.types[id(sub)] = (sub, frozenset(out))
    return rd.types[id(sub)][1]


# -- a string argument is raw text: its keywords are rewritten here, the library's %json would write a quoted string
_FREE = ("free",)


def _meet(a, b):
    """the strings both descriptions allow: None (none), _FREE, ("enum", [values]) or ("bound", lo, hi)"""
    if a is None or b is None:
        return None
    if a == _FREE:
        return b
    if b == _FREE:
        return a
    if a[0] == "enum" and b[0] == "enum":
        vals = [v for v in a[1] if v in b[1]]
    elif a[0] == "enum" or b[0] == "enum":
        e, r = (a, b) if a[0] == "enum" else (b, a)
        vals = [v for v in e[1] if len(v) >= r[1] and (r[2] is None or len(v) <= r[2])]
    else:
        lo = max(a[1], b[1])
        hi = a[2] if b[2] is None else b[2] if a[2] is None else min(a[2], b[2])
        if hi is not None and hi < lo:
            return None
        return _FREE if lo == 0 and hi is None else ("bound", lo, hi)
    return ("enum", vals) if vals else None


def _strings(sub, rd, depth=0):
    """What a schema says about a string value -> (description, why): the description as _meet's; `why` is "" when
    the description is exact, else the reason the value has to be left free
 . Nobody changes what comes back: it is kept in `rd`."""
    if sub is True:
        return _FREE, ""
    if sub is False:
        return None, ""
    if not isinstance(sub, dict):
        return _FREE, "a schema that could not be read"
    hit = rd.strings.get(id(sub))
    if hit is not None:
        return hit[1]
    if depth > 16:
        return _FREE, "a schema that could not be read"
    out = rd.strings[id(sub)] = (sub, _strings_of(sub, rd, depth))
    return out[1]


def _strings_of(sub, rd, depth):
    try:
        node = _deref(sub, rd.root)
    except _Unknown as e:
        return _FREE, str(e)
    if not isinstance(node, dict):
        return (_FREE if node else None), ""
    t = node.get("type")
    if t is not None and "string" not in ([t] if isinstance(t, str) else t if isinstance(t, list) else ()):
        return None, ""
    odd = sorted(k for k in node if k not in _STRING_WRITTEN and k not in _STRING_SILENT and not k.startswith("x-"))
    why = "string keywords that cannot be written as raw text: " + ", ".join(odd[:6]) if odd else ""
    vals = None
    if "const" in node:
        vals = [node["const"]] if isinstance(node["const"], str) else []
    if "enum" in node:
        if isinstance(node["enum"], list):
            e = [v for v in node["enum"] if isinstance(v, str)]
            vals = e if vals is None else [v for v in vals if v in e]
        else:
            why = why or "an enum that is not a list"
    lo, hi = 0, None
    for kw in ("minLength", "maxLength"):
        if kw in node:
            c = k31_schema._count(node[kw])
            if c is None:
                why = why or "%s is not a count" % kw
            elif kw == "minLength":
                lo = c
            else:
                hi = c
    if vals is not None:
        vals = [v for v in dict.fromkeys(vals) if len(v) >= lo and (hi is None or len(v) <= hi)]
        d = ("enum", vals) if vals else None
    elif hi is not None and hi < lo:
        d = None
    else:
        d = _FREE if lo == 0 and hi is None else ("bound", lo, hi)
    for kw in ("anyOf", "oneOf"):
        if kw not in node:
            continue
        if not isinstance(node[kw], list):
            why = why or "%s is not a list" % kw
            continue
        parts = []
        for b in node[kw]:
            bd, bw = _strings(b, rd, depth + 1)
            why = why or bw
            if bd is not None:
                parts.append(bd)
        if kw == "oneOf" and len(parts) > 1:
            why = why or "oneOf with more than one branch for a string"
        if not parts:
            return None, why
        if _FREE in parts:
            u = _FREE
        elif all(p[0] == "enum" for p in parts):
            u = ("enum", list(dict.fromkeys(v for p in parts for v in p[1])))
        elif all(p == parts[0] for p in parts):
            u = parts[0]
        else:
            u, why = _FREE, why or "%s of differently bounded strings" % kw
        d = _meet(d, u)
    return d, why


class _Alt:
    """One way to write an argument's value: under one type attribute.
      kind  "text" free raw text | "none" the empty text only | "enum" one terminal `rx` (`opt`: the empty text too;
            `cost`: the bytes of its longest value) | "bound" a counted raw text, `key` = (lo, hi, (), ()) as
            k31_schema.bounded_strings lists a counted string | "json" %json of `schema` (`text`), `keys` its
            counted strings, `cost` the bytes of its long const / enum values (_literals), `heavy` _heavy(schema)
      free  what the value becomes when it is loosened: None for raw text, the %json text of the bare type else"""
    __slots__ = ("x", "kind", "rx", "opt", "cost", "key", "schema", "text", "keys", "free", "heavy")

    def __init__(self, x, kind, free=None, **kw):
        self.x, self.kind, self.free = x, kind, free
        self.rx, self.opt, self.cost, self.key, self.schema, self.text, self.keys = None, False, 0, None, None, None, ()
        self.heavy = False
        for k, v in kw.items():
            setattr(self, k, v)


def _free_json(x, integer=False):
    """`%json` of the bare type: any value of that type (GLM's settings)"""
    d = {"x-guidance": dict(k31_schema.XGUIDANCE), "type": "integer" if (x == "number" and integer) else x}
    return k31_schema.compact(d)


def _narrow(node, rd, x):
    """the schema of a value under the type attribute x (not string): the node's own keywords, its type cut to x"""
    r = {k: v for k, v in node.items() if k not in k31_schema._DEFS and k != "nullable"}
    t = node.get("type")
    if t is None:
        r["type"] = x
    else:
        keep = [j for j in dict.fromkeys([t] if isinstance(t, str) else t) if _ATTR.get(j) == x]
        if not keep:                                # null through `nullable`: nothing else of the node applies
            return {"type": x}
        r["type"] = keep[0] if len(keep) == 1 else keep
    if "const" in r and _attr_of(r["const"]) != x:
        raise _Unknown("a const of another type")
    if isinstance(r.get("enum"), list):
        r["enum"] = [v for v in r["enum"] if _attr_of(v) == x]
        if not r["enum"]:
            raise _Unknown("an enum without a value of this type")
    for kw in ("anyOf", "oneOf"):
        if isinstance(r.get(kw), list):
            r[kw] = [b for b in r[kw] if x in _possible(b, rd)]
            if not r[kw]:
                raise _Unknown("%s without a branch of this type" % kw)
    return r


def _with_defs(r, root):
    """`r` with the definitions its `$ref` reach, taken from the tool's parameters (a `%json` rule stands alone)"""
    need, todo = {}, [r]
    while todo:
        for node in k31_schema.nodes(todo.pop()):
            ref = node.get("$ref")
            if ref == "#":
                raise _Unknown("a $ref to the whole parameters schema")
            if not isinstance(ref, str):
                continue
            for holder in k31_schema._DEFS:
                head = "#/" + holder + "/"
                if ref.startswith(head):
                    name = ref[len(head):].replace("~1", "/").replace("~0", "~")
                    defs = root.get(holder)
                    if isinstance(defs, dict) and name in defs and (holder, name) not in need:
                        need[(holder, name)] = defs[name]
                        todo.append(defs[name])
    for holder in k31_schema._DEFS:
        got = {n: v for (h, n), v in need.items() if h == holder}
        if got:
            r[holder] = got
    return r


def _string_alt(node, rd, ctx):
    """-> (the _Alt for type="string" or None when no string fits, a note when the value was loosened)"""
    d, why = _strings(node, rd)
    if d is None:
        return None, ""
    if why or d == _FREE:
        return _Alt("string", "text"), why
    if d[0] == "enum":
        vals = [v for v in d[1] if v != ""]
        if not vals:
            return _Alt("string", "none"), ""
        # The terminal is as long as its values, and the lexer keeps a state for every byte
        # of it a reply walks: five tools with a const of 60,000 characters each were tier all, and the reply that
        # called each once ended at the lexer's 250,000th state. So the longest value counts in the budget of
        # counted strings (_Budget), and a value longer than the whole budget is not written
        cost = max(len(v.encode("utf-8", "surrogatepass")) for v in vals)
        if cost > STRING_BUDGET:
            return _Alt("string", "text"), "an enum / const value of more than %d bytes is not written" % STRING_BUDGET
        alt = _Alt("string", "enum", rx="|".join(_rx(v) for v in vals), opt="" in d[1], cost=cost)
        rx = alt.rx
    else:
        if d[2] == 0:
            return _Alt("string", "none"), ""
        key = (d[1], d[2], (), ())
        # a minLength alone is counted too, with its own size (contract 11.2 e: it needs the same lexer states)
        if k31_schema.string_cost(key) > STRING_BUDGET:
            return _Alt("string", "text"), "a bound of more than %d characters is not counted" % STRING_BUDGET
        alt = _Alt("string", "bound", key=key)
        rx = _bound_rx(d[1], d[2])
    ok, msg = ctx.ok("start: T\nT: /%s/\n" % rx)
    if not ok:
        return _Alt("string", "text"), "the library refuses its raw-text rule (%s)" % msg
    return alt, ""


def _bound_rx(lo, hi):
    return "(?s:.){%d,%s}" % (max(lo, 1), "" if hi is None else hi)


def _literals(schema):
    """The bytes of the long const / enum values a %json value can make a reply write: for every node the longest of
    its `const` and `enum` members as compact JSON, counted from _LITERAL bytes (shorter ones are structure, like the
    keys: 90 enum properties of 20 bytes are 1.8 KB a call).
 The lexer keeps a state for every byte of a literal a reply walks, inside
    %json as in raw text: five tools with a const of 60,000 characters in a nested object were tier all, and the
    reply that called each once ended at the lexer's 250,000th state (measured)."""
    total = 0
    for node in k31_schema.nodes(schema):
        values = ([node["const"]] if "const" in node else []) + (node["enum"] if isinstance(node.get("enum"), list) else [])
        sizes = [len(k31_schema.compact(v).encode("utf-8", "surrogatepass")) for v in values if isinstance(v, (str, dict, list))]
        if sizes and max(sizes) >= _LITERAL:
            total += max(sizes)
    return total


def _json_alt(node, rd, x, ctx):
    """-> (the _Alt for a non-string type attribute, a note when the value was loosened)"""
    t = node.get("type")
    ts = [t] if isinstance(t, str) else t if isinstance(t, list) else []
    free = _free_json(x, integer="integer" in ts and "number" not in ts)
    note = ""
    try:
        if isinstance(node.get("$id"), str):
            raise _Unknown("a value with its own $id")
        r = _deep_sort(_with_defs(_narrow(node, rd, x), rd.root))
        used, drop = 0, []
        for key in k31_schema.bounded_strings(r):           # what one value cannot hold by itself
            if used + k31_schema.string_cost(key) <= STRING_BUDGET:
                used += k31_schema.string_cost(key)
            else:
                drop.append(key)
        if drop:
            r = k31_schema.drop_bounds(r, drop)
            note = "counted strings past the budget of %d characters are not counted" % STRING_BUDGET
        r = k31_schema.check(r, "tools")
        keys, cost = tuple(k31_schema.bounded_strings(r)), _literals(r)
    except _Unknown as e:
        return _Alt(x, "json", free, text=free), str(e)
    except k31_schema.SchemaError as e:
        return _Alt(x, "json", free, text=free), "the schema check refuses it (%s)" % _plain(e.message, 120)
    if cost > STRING_BUDGET:
        return _Alt(x, "json", free, text=free), "const / enum values of more than %d bytes are not written" % STRING_BUDGET
    text = k31_schema.compact(r)
    ok, msg = ctx.ok("start: %json " + text + "\n")
    if not ok:
        return _Alt(x, "json", free, text=free), "the library refuses it (%s)" % msg
    for _, probe in _multiples(r):                  # contract 11.2 c: a multipleOf that compiles can still fail
        ok, msg = ctx.probe(probe)
        if not ok:
            return _Alt(x, "json", free, text=free), "the library cannot hold the multipleOf %s (%s)" % (
                k31_schema.compact(probe["multipleOf"]), msg)
    return _Alt(x, "json", free, schema=r, text=text, keys=keys, cost=cost, heavy=_heavy(r)), note


class _Plan:
    """One tool as the grammar writes it. keys: [(key, required, [_Alt])] in the keys' code-point order; frame: why
    the tool is frame only by itself ("" when it is not); part: a value was loosened; notes: what and why;
    parts: at OWN, LOOSE, FRAME the bytes of its own rule lines and its %json texts and terminals with their bytes
    (_sizes); size: their sum at each level, what "the largest tool" is measured by"""
    __slots__ = ("name", "keys", "frame", "part", "notes", "parts", "size")

    def __init__(self, name):
        self.name, self.keys, self.frame, self.part, self.notes = name, [], "", False, []
        self.parts, self.size = ((0, {}),) * 3, (0, 0, 0)

    def floor(self):
        """the level the tool starts at"""
        return FRAME if self.frame else OWN


def _plan(fn, ctx):
    """design 5.4 steps 1-3 for one tool. Never raises for a schema: whatever goes wrong makes the tool frame only."""
    p = _Plan(fn["name"])
    try:
        _fill(p, fn, ctx)
    except k31_llg.LibError:
        raise                                       # no checker: the feature is off, the tool is not at fault
    except _Unknown as e:
        p.keys, p.frame = [], str(e)
    except Exception as e:                          # a shape nobody foresaw
        p.keys, p.frame = [], "the schema could not be read (%s)" % type(e).__name__
    return p


def _fill(p, fn, ctx):
    if fn.get("parameters") is None:
        return                                      # no `parameters`: a tool without arguments (tier all)
    params = fn["parameters"]
    if not isinstance(params, dict):
        raise _Unknown("parameters is not an object")
    params = k31_schema.strip_markers(params, annotations=True)      # schema positions only: a key named `title` stays
    try:
        k31_schema.check(params, "tools")           # for its limits: 64 KiB, 32 levels, a $ref chain of 64
    except k31_schema.SchemaError as e:
        if e.rule in _LIMIT_RULES:
            raise _Unknown("past a limit of one tool's schema (%s)" % e.rule) from None
    rd = _Read(params)
    root = _deref(params, params)
    if not isinstance(root, dict):
        raise _Unknown("parameters is not an object schema")
    for k in _ROOT_OPEN:
        if k in root:
            raise _Unknown("%s at the root of parameters: the keys are not determined" % k)
    if root.get("type", "object") not in ("object", ["object"]):
        raise _Unknown("parameters is not of type object")
    if "patternProperties" in root or root.get("additionalProperties", False) is not False:
        raise _Unknown("an open object (additionalProperties / patternProperties)")
    if "properties" not in root:
        if root.get("additionalProperties") is not False:
            raise _Unknown("an open object (no properties)")
        props = {}
    else:
        props = root["properties"]
        if not isinstance(props, dict):
            raise _Unknown("properties is not an object")
    if len(props) > MAX_KEYS:
        raise _Unknown("%d keys, more than the %d the any-order rule holds" % (len(props), MAX_KEYS))
    req = root.get("required", [])
    if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
        raise _Unknown("required is not a list of keys")
    for k in req:
        if k not in props:
            raise _Unknown("a required key that is not in properties")
    odd = sorted(k for k in root if k not in _ROOT_KNOWN and not k.startswith("x-"))
    if odd:
        p.part = True
        p.notes.append("keywords at the root that are not enforced: " + ", ".join(_show(k, 30) for k in odd[:6]))
    for key in sorted(props):
        sub = props[key]
        alts, loose = [], []
        try:
            xs = _possible(sub, rd)
            node = _deref(sub, params) if isinstance(sub, dict) else sub
        except _Unknown as e:
            xs, node = frozenset(TYPES), {}
            loose.append("%s: any type" % e)
        if not isinstance(node, dict):
            node = {}
        if len(xs) == len(TYPES) and not loose:
            loose.append("no type: any of the six")
        for x in TYPES:
            if x not in xs:
                continue
            alt, note = _string_alt(node, rd, ctx) if x == "string" else _json_alt(node, rd, x, ctx)
            if alt is not None:
                alts.append(alt)
            if note:
                loose.append("as %s: %s" % (x, note))
        if not alts:                                # a key no value fits
            if key in req:
                raise _Unknown("the required key %s can take no value" % _show(key, 40))
            p.notes.append("key %s can take no value: left out" % _show(key, 40))
            continue
        if loose:
            p.part = True
            p.notes.append("key %s: %s" % (_show(key, 40), "; ".join(loose[:3])))
        p.keys.append((key, key in req, alts))


# ---------------------------------------------------------------------------------------------- writing the grammar
def _counted(alt):
    """what one way to write a value takes of the budget: [(kind, key, characters)]. A raw-text bound ("t") and a
    counted string inside %json ("j") are different expressions for the library even when their bounds are equal,
    so each kind is counted by itself; a raw-text enum or const ("e") is one terminal, counted with its longest
    value; the long const / enum values of one %json text ("c") with their bytes"""
    if alt.kind == "bound":
        return [("t", alt.key, k31_schema.string_cost(alt.key))]
    if alt.kind == "enum":
        return [("e", alt.rx, alt.cost)]
    return [("j", q, k31_schema.string_cost(q)) for q in alt.keys] + ([("c", alt.text, alt.cost)] if alt.cost else [])


def _answer_counted(schema):
    """the same for the answer's schema of row 2: counted first, whatever it comes to"""
    cost = _literals(schema)
    return [("j", q, k31_schema.string_cost(q)) for q in k31_schema.bounded_strings(schema)] + ([("c", "", cost)] if cost else [])


class _Budget:
    """design 5.3, contract 11.2 e: the counted strings of one grammar share STRING_BUDGET characters, every
    different one (_counted) once, by k31_schema's rule of what a counted string is and costs (string_cost: a
    maxLength; without one the minLength and what the patterns count)."""

    def __init__(self, first=()):
        self.seen, self.used = set(), 0
        for kind, key, cost in first:               # row 2: the answer's own, before any tool's
            if (kind, key) not in self.seen:
                self.seen.add((kind, key))
                self.used += cost

    def take(self, kind, key, cost):
        """True: the string is (now) counted"""
        if (kind, key) in self.seen:
            return True
        if self.used + cost > STRING_BUDGET:
            return False
        self.seen.add((kind, key))
        self.used += cost
        return True


def _blocked(plans, levels, first=()):
    """the counted strings that do not fit the budget, tools in their order (row 2: the answer's schema `first`)"""
    b, out = _Budget(first), set()
    for p, level in zip(plans, levels):
        if level != OWN:
            continue
        for _, _, alts in p.keys:
            for alt in alts:
                for kind, key, cost in _counted(alt):
                    if not b.take(kind, key, cost):
                        out.add((kind, key))
    return frozenset(out)


def _lost(plan, blocked):
    """whether the budget took a bound of this tool"""
    return any((kind, key) in blocked for _, _, alts in plan.keys for alt in alts for kind, key, _ in _counted(alt))


class _Writer:
    """one grammar text: the tools' rules, the %json rules (one for equal schemas), the terminals. .heavy: something
    written makes the text heavy (contract 14.2 c): it then begins with HEAVY_MARK"""

    def __init__(self, frame):
        self.f, self.lines, self.json, self.terms, self.used = frame, [], OrderedDict(), OrderedDict(), OrderedDict()
        self.heavy = False

    def u(self, name):
        """a frame rule, noted as used"""
        self.used[name] = True
        return name

    def jrule(self, text):
        if text not in self.json:
            self.json[text] = "j%d" % len(self.json)
        return self.json[text]

    def term(self, rx):
        if rx not in self.terms:
            self.terms[rx] = "R%d" % len(self.terms)
        return self.terms[rx]

    def text_rule(self):
        self.used["TEXT"] = True
        return "TEXT?"

    def value(self, alt, loose, blocked):
        """the expression of one value ("" = nothing may be written)"""
        if alt.x == "string":
            if alt.kind == "none":
                return ""
            if alt.kind == "enum" and not loose and ("e", alt.rx) not in blocked:
                return self.term(alt.rx) + ("?" if alt.opt else "")
            if alt.kind == "bound" and not loose and ("t", alt.key) not in blocked:
                self.heavy = self.heavy or k31_schema.string_cost(alt.key) > HEAVY_COUNT
                return self.term(_bound_rx(alt.key[0], alt.key[1])) + ("" if alt.key[0] else "?")
            return self.text_rule()
        if loose or alt.schema is None or ("c", alt.text) in blocked:
            return self.jrule(alt.free)
        gone = [q for q in alt.keys if ("j", q) in blocked]
        if not gone:
            self.heavy = self.heavy or alt.heavy
            return self.jrule(alt.text)
        written = k31_schema.drop_bounds(alt.schema, gone)
        self.heavy = self.heavy or (alt.heavy and _heavy(written))
        return self.jrule(k31_schema.compact(written))

    def body(self, i, plan, level, blocked):
        """the arguments of tool i -> the expression after the call's header ("" = no argument)"""
        if level == FRAME:
            self.used["fo"] = True
            return "fo"
        if not plan.keys:
            return ""
        keys = [k for k in plan.keys if k[1]] + [k for k in plan.keys if not k[1]]     # required keys get the low bits
        n_req = sum(1 for k in keys if k[1])
        opts = ['""' + (" %%if is_ones([0:%d])" % n_req if n_req else "")]
        for n, (key, _, alts) in enumerate(keys):
            ways = []
            for alt in alts:
                v = self.value(alt, level == LOOSE, blocked)
                ways.append(self.u("y_" + alt.x) + (" " + v if v else ""))
            kid = _lit(self.f.value(key))
            self.lines.append("a%d_%d: %s %s%s %s" % (i, n, self.u("a_open"), kid + " " if kid else "",
                                                     ways[0] if len(ways) == 1 else "( %s )" % " | ".join(ways),
                                                     self.u("a_close")))
            opts.append("a%d_%d o%d::set_bit(%d) %%if bit_clear(%d)" % (i, n, i, n, n))
        self.lines.append("o%d::_ : %s" % (i, " | ".join(opts)))
        return "o%d::0" % i

    def section(self, plans, levels, max_calls, blocked):
        """the calls section -> the rule's name"""
        ways = []
        for i, (p, level) in enumerate(zip(plans, levels)):
            self.lines.append("t%d: %s" % (i, _lit(self.f.value(p.name))))
            b = self.body(i, p, level, blocked)
            ways.append("t%d %s%s" % (i, "idx" if max_calls == 1 else "idx::_", " " + b if b else ""))
        one = ways[0] if len(ways) == 1 else "( %s )" % " | ".join(ways)
        head = []
        if max_calls == 1:
            head.append("section: %s call %s" % (self.u("t_open"), self.u("t_close")))
            head.append("call: %s %s %s" % (self.u("c_open"), one, self.u("c_close")))
            head.append("idx: %s %s %s" % (self.u("i_open"), _lit(self.f.value(1)), self.u("h_close")))
        else:
            head.append("section: %s calls::1 %s" % (self.u("t_open"), self.u("t_close")))
            head.append("calls::_ : call::_ | call::_ calls::incr(_) %%if lt(_, %d)" % max_calls)
            head.append("call::_ : %s %s %s" % (self.u("c_open"), one, self.u("c_close")))
            head.append("idx::_ : " + " | ".join("%s %s %s %%if eq(_, %d)" % (self.u("i_open"), _lit(self.f.value(n)),
                                                                              self.u("h_close"), n)
                                                 for n in range(1, max_calls + 1)))
        self.lines[0:0] = head
        return "section"

    def text(self, start):
        out = list(start) + self.lines
        if "fo" in self.used:                       # frame only: any key, one of the six types
            ways = ["%s %s" % (self.u("y_string"), self.text_rule())]
            ways += ["%s %s" % (self.u("y_" + x), self.jrule(_free_json(x))) for x in TYPES[1:]]
            out.append("fo: foa*")
            out.append("foa: %s FKEY ( %s ) %s" % (self.u("a_open"), " | ".join(ways), self.u("a_close")))
            out.append('FKEY: /[^"]+/')
        out += ["%s: %s" % (n, self.f.shared[n]) for n in self.f.shared if n in self.used]
        out += ["%s: %%json %s" % (name, text) for text, name in self.json.items()]
        out += ["%s: /%s/" % (name, rx) for rx, name in self.terms.items()]
        if "TEXT" in self.used:
            out.append("TEXT: /(?s:.)+/")
        return (HEAVY_MARK if self.heavy else "") + "\n".join(out) + "\n"


def _starts(schema):
    """the characters an answer of this (checked) schema can begin with, as a regular-expression class"""
    t = schema.get("type") if isinstance(schema, dict) else None
    ts = [t] if isinstance(t, str) else t if isinstance(t, list) else None
    if not ts or not all(isinstance(j, str) and j in _STARTS for j in ts):
        ts = list(_STARTS)
    return "".join("\\x%02X" % ord(c) for c in dict.fromkeys("".join(_STARTS[j] for j in ts)))


def _write(frame, plans, levels, kind, max_calls, think, blocked, answer=None, row2_text=False, answer_heavy=False):
    """one grammar text. kind: "section" (a tool's rules alone), "required", "empty", "auto", "row2" (answer_heavy:
    _heavy(answer))"""
    w = _Writer(frame)
    w.heavy = answer_heavy
    sec = w.section(plans, levels, max_calls, blocked)
    pre = w.u("r_open") + " " if think else ""
    if kind == "section":
        start = ["start: " + sec]
    elif kind == "required":                        # rows 4, 5: text or none, then calls
        start = ["start: %s%s %s %s %s" % (pre, w.text_rule(), w.u("r_close"), sec, w.u("m_close"))]
    elif kind == "empty":                           # row 6: the answer is empty, then calls
        start = ["start: %s%s %s %s" % (pre, w.u("r_close"), sec, w.u("m_close"))]
    elif kind == "auto":                            # row 7: text or none, then calls or none
        start = ["start: %s%s %s %s? %s" % (pre, w.text_rule(), w.u("r_close"), sec, w.u("m_close"))]
    else:                                           # row 2: the JSON answer, or calls (text before them: see the top)
        start = ["start: %sreply" % pre, "reply: answer | called",
                 "answer: body %s %s" % (w.u("r_close"), w.u("m_close")),
                 "called: %s%s %s %s" % ("PRE? " if row2_text else "", w.u("r_close"), sec, w.u("m_close")),
                 "body: %json " + k31_schema.compact(answer)]
        if row2_text:
            start.append("PRE: /[^%s](?s:.)*/" % _starts(answer))
    return w.text(start)


def _sizes(frame, plan):
    """what one tool adds to a text at each level: (the bytes of its own rule lines, {a %json text or terminal: its
    bytes}). The texts are kept apart because a grammar writes equal ones once, for all the tools that use them."""
    out = []
    for level in (OWN, LOOSE, FRAME):
        w = _Writer(frame)
        b = w.body(0, plan, max(level, plan.floor()), frozenset())
        texts = {("j", t): len(t.encode("utf-8")) + 12 for t in w.json}
        texts.update({("r", r): len(r) + 8 for r in w.terms})
        out.append((sum(len(x) + 1 for x in w.lines) + len(b), texts))
    return tuple(out)


def _settle(ctx, plans, levels, make, notes):
    """design 5.4 step 5: the text that fits 512 KiB and compiles. While it does not fit, tools are lowered one step
    at a time (as planned -> every value free -> frame only), each time the step of the tool that saves the most
    bytes; of two steps that save the same, the later declared tool's goes first.
 Before, the largest tool went all the way to frame only before the next was touched:
    right for tools whose bytes are their key rules, but a tool whose bytes are its value schemas gave up its keys,
    its required keys and its types for 3.5 KB while the next tool's values would have saved 52 KB.
    When the library refuses a text that fits, the largest tool goes to frame only, at most _REFUSALS times; then,
    or at once after a text that ended or outlasted the checker, or when the request's seconds are used, all do.
    -> (text, levels) or (None, levels)"""
    levels, lowered = list(levels), OrderedDict()

    def below(i):
        """the level under tool i's, None at frame only"""
        if levels[i] == FRAME:
            return None
        return LOOSE if levels[i] == OWN and plans[i].size[LOOSE] < plans[i].size[OWN] else FRAME

    def shrink(over):
        """lowers tools until the text is `over` bytes smaller by the count of their rules (a %json text or terminal
        that another tool still uses does not go away) -> whether anything could be lowered"""
        refs, steps = {}, []
        for i, p in enumerate(plans):
            for t in p.parts[levels[i]][1]:
                refs[t] = refs.get(t, 0) + 1

        def offer(i):
            new = below(i)
            if new is not None and plans[i].size[levels[i]] > plans[i].size[new]:      # a step that saves nothing is none
                heapq.heappush(steps, (plans[i].size[new] - plans[i].size[levels[i]], -i, new))

        for i in range(len(plans)):
            offer(i)
        moved = False
        while over > 0 and steps:
            _, i, new = heapq.heappop(steps)
            i = -i
            old, now = plans[i].parts[levels[i]], plans[i].parts[new]
            levels[i] = lowered[i] = new
            over -= old[0] - now[0]
            for t, cost in old[1].items():
                if t not in now[1]:
                    refs[t] -= 1
                    if not refs[t]:
                        over -= cost
            for t, cost in now[1].items():
                if t not in old[1]:
                    if not refs.get(t):
                        over += cost
                    refs[t] = refs.get(t, 0) + 1
            offer(i)
            moved = True
        return moved

    def end(text, why=""):
        if lowered:                                 # one line, however many tools
            n_frame = sum(1 for lv in lowered.values() if lv == FRAME)
            notes.append("%d tool(s) lowered: %d to free values, %d to frame only: %s%s" % (
                len(lowered), len(lowered) - n_frame, n_frame, ", ".join(_show(plans[i].name, 30) for i in list(lowered)[:8]),
                " ..." if len(lowered) > 8 else ""))
        if why:
            notes.append(why)
        return text, levels

    refusals = 0
    while True:
        text = make(levels)
        over = len(text.encode("utf-8")) - TEXT_MAX
        if over > 0:
            if not shrink(over):
                return end(None, "the text is larger than 512 KiB with every tool as small as it can be written")
            continue
        ok, msg = ctx.ok(text, must=True)
        if ok:
            return end(text)
        rest = [i for i in range(len(plans)) if levels[i] != FRAME]
        if not rest:
            return end(None, "the library refuses the grammar with every tool at frame only (%s)" % msg)
        if msg in ("crashed", "timeout") or refusals >= _REFUSALS or ctx.closed():
            notes.append("the library refuses the grammar (%s): every tool to frame only" % msg)
        else:
            refusals += 1
            notes.append("the library refuses the grammar (%s): the largest tool to frame only" % msg)
            rest = [max(rest, key=lambda i: (plans[i].size[levels[i]], i))]
        for i in rest:
            levels[i] = lowered[i] = FRAME


class Tools:
    """A request's tools, prepared. The front keeps it in a Cache and asks tools_grammar for the text
    of each request.
      .names   the declared names, a repeated name once (the first declaration is the one used)
      .tiers   name -> "all" | "part" | "frame"
      .notes   log lines for the front: a count of the tiers, then every tool that is not "all" with what was
               loosened or lowered and why (the client does not see them)
      .key     the hash of the tool list;  .checks / .seconds: the texts prepare_tools asked the checker for;
      .size    the bytes of the text prepare_tools settled on (tool_choice auto, 16 calls, thinking on)
      .tiers_of(text)   the tiers inside one text tools_grammar gave, None for a text it no longer remembers (a form
               can differ from .tiers: a named tool starts from its own tier and has the budget of counted strings
               for itself, row 2 shares it with the answer's schema, a large answer schema can lower tools)
      .weight   what it holds, in bytes, for the Cache's bound"""

    def __init__(self, frame, ctx, plans, levels, notes, key, size=0):
        self.frame, self.key, self.size, self._plans, self._levels = frame, key, size, plans, levels
        self._checker, self._cache = ctx.checker, ctx.cache
        self.names = [p.name for p in plans]
        self._index = {p.name: i for i, p in enumerate(plans)}
        blocked = _blocked(plans, levels)
        self.tiers = {p.name: _tier(p, level, blocked) for p, level in zip(plans, levels)}
        self.checks, self.seconds = ctx.n, ctx.s
        n = {t: sum(1 for v in self.tiers.values() if v == t) for t in ("all", "part", "frame")}
        self.notes = ["%d tool(s): %d all, %d part, %d frame; %d bytes, %d compiles in %.0f ms" % (
            len(plans), n["all"], n["part"], n["frame"], size, ctx.n, ctx.s * 1e3)] + list(notes)
        for p, level in zip(plans, levels):
            if self.tiers[p.name] == "all":
                continue
            why = [p.frame] if p.frame else list(p.notes[:6])
            if level != p.floor():
                why.append("lowered to %s" % ("frame only" if level == FRAME else "free values"))
            elif _lost(p, blocked):
                why.append("a counted string did not fit the budget of %d characters" % STRING_BUDGET)
            self.notes.append("tool %s: tier %s: %s" % (_show(p.name), self.tiers[p.name], "; ".join(why)))
        self._memo, self._texts, self._lock, self._own = OrderedDict(), 0, threading.Lock(), len(self.notes)

    def tier(self, name):
        return self.tiers.get(name)

    def tiers_of(self, text):
        with self._lock:
            for got, tiers, _ in self._memo.values():
                if got is not None and (got is text or got == text):
                    return dict(tiers)
        return None

    def weight(self):
        """the bytes it holds, about: the plans (schemas, %json texts, rules) came to four times the settled text
        (measured with a 64 KiB list: 1.8 MB for a text of 464 KB), the remembered texts are their
        characters"""
        return 4 * self.size + self._texts

    def _keep(self, key, text, tiers, until):
        """remembers one form's text (inside the lock). The least recently used form goes when there are more than
        _FORMS or more than _FORM_BYTES characters of them
"""
        old = self._memo.pop(key, None)
        if old is not None:
            self._texts -= len(old[0] or "")
        self._memo[key] = (text, tiers, until)
        self._texts += len(text or "")
        while len(self._memo) > _FORMS or (self._texts > _FORM_BYTES and len(self._memo) > 1):
            self._texts -= len(self._memo.popitem(last=False)[1][0] or "")


_RANK = {"all": 0, "part": 1, "frame": 2}


def _tier(plan, level, blocked):
    if level == FRAME:
        return "frame"
    if plan.part or (level == LOOSE and plan.size[LOOSE] < plan.size[OWN]) or _lost(plan, blocked):
        return "part"
    return "all"


def _tools_key(tools):
    try:
        return _digest(json.dumps(tools, sort_keys=True, ensure_ascii=True, separators=(",", ":")))
    except (TypeError, ValueError, RecursionError):
        return None


def prepare_tools(tools, frame, checker, cache=None, notes=None):
    """Design 5.4, the six steps, for a request's `tools` (OpenAI's {"type": "function", "function": {...}} or the
    flat {"name", "parameters"}): clean each schema, compile every value alone and loosen what the library refuses,
    tier each tool, compile each tool's rules alone, then all together, lowering tiers until the text fits 512 KiB
    and compiles. -> Tools, or None when no grammar can be made for this list (the request then runs as today; the
    same for an empty list).
    Never raises for a tool's schema. ValueError: a tool without a name (the front answers 400, design 5.2).
    k31_llg.LibError: the checker cannot use the library (the feature is off).
    `checker`: a k31_llg.Checker (anything with check(text) and walk(text, seqs), each -> (ok, message));
    `cache`: a Cache, by the list's hash. A result that met a timeout, a crash or the end of the checker's budget is
    kept there for RETRY_S seconds only
    `notes`: a list that gets the log lines when the answer is None (a Tools carries its own)."""
    if not isinstance(tools, list) or not tools:
        return None
    fns, dup = [], []
    names = set()
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError("tools: every tool needs a name (function.name, a string that is not empty)")
        if name in names:
            dup.append(name)
            continue
        names.add(name)
        fns.append(fn)
    key = _tools_key(tools)
    if cache is None or key is None:
        out, lines = _prepare(fns, dup, _Ctx(frame, checker, cache), key)[:2]
    else:
        with cache.turn(("B", key)):
            hit = cache.get(("B", key))
            if hit is None:
                out, lines, sick = _prepare(fns, dup, _Ctx(frame, checker, cache), key)
                cache.put(("B", key), out if out is not None else tuple(lines), RETRY_S if sick else None)
            else:
                out, lines = (hit, ()) if isinstance(hit, Tools) else (None, hit)
    if out is None and notes is not None:
        notes.extend(lines)
    return out


def _prepare(fns, dup, ctx, key):
    """design 5.4 steps 1 to 5 -> (Tools or None, the log lines when None, whether the result met a timeout, a
    crash or the budget's end)"""
    frame = ctx.frame
    notes = ["tool %s is declared more than once: the first declaration is used" % _show(n) for n in dict.fromkeys(dup)]
    plans = [_plan(fn, ctx) for fn in fns]
    for p in plans:                                 # step 4: one tool's rules alone
        if not p.frame and p.keys:
            text = _write(frame, [p], [OWN], "section", 1, False, frozenset())
            # A tool whose own rules pass 512 KiB is not refused here: it was marked frame
            # only for good, and step 5's order (free values first) never saw it; a 39 KB tool over three shared
            # definitions fits with 2.8 KB once its values are free. A text that is not asked (the budget) marks
            # nothing either: the whole text decides
            if len(text.encode("utf-8", "surrogatepass")) <= TEXT_MAX:
                ok, msg = ctx.ok(text)
                if not ok and not msg.startswith(_NOT_ASKED):
                    p.frame = "the library refuses the tool's rules (%s)" % msg
        p.parts = _sizes(frame, p)
        p.size = tuple(n + sum(texts.values()) for n, texts in p.parts)
    levels = [p.floor() for p in plans]
    # step 5, on the largest of the plain forms (the others differ from it by a few bytes of the start rule)
    text, levels = _settle(ctx, plans, levels,
                           lambda lv: _write(frame, plans, lv, "auto", MAX_CALLS, True, _blocked(plans, lv)), notes)
    if ctx.skipped:
        notes.append("%d text(s) were not asked of the checker (%s): their values are free, and the list is prepared"
                     " again after %g s" % (ctx.skipped, ctx.why(), RETRY_S))
    if text is None:
        return None, ["%d tool(s): no grammar can be made, the request runs without one" % len(plans)] + notes, ctx.sick
    return Tools(frame, ctx, plans, levels, notes, key, len(text.encode("utf-8"))), (), ctx.sick


def tools_grammar(frame, prepared, mode, name=None, parallel=True, think=False, answer_schema=None,
                  response_empty=False, row2_text=False, param="response_format"):
    """The grammar of a reply with tool calls, compiled once through the prepared tools'
    checker -> the text, or None when none can be made for this form (the notes say why; the front then runs the
    request as it does today).
      mode            "required": one call or more | "named": one call of the tool `name` | "auto": calls or none
      parallel        False: one call at most (parallel_tool_calls); else up to 16
      think           the reply starts after the front's <|close|>think<|sep|>: the text begins with <|open|>response<|sep|>
      answer_schema   row 2 (mode "auto" with a response_format): k31_schema.check's result. The reply is the JSON
                      answer and no call, or calls (one or more). The schema is judged as answer_grammar judges it,
                      before any tool is lowered for it: k31_schema.SchemaError (rule `multiple`, `param` its field)
                      or k31_llg.GrammarError, a 400 as in rows 1 and 3
      row2_text       row 2 only: text may stand before the calls when it does not begin like the answer (see the
                      top; default off, contract 11.2 g)
      response_empty  row 6: no text before the calls
    A text that writes a heavy value (a counted string of more than HEAVY_COUNT characters, a pattern inside JSON) or
    a heavy answer schema begins with HEAVY_MARK.
    ValueError: a mode or a name the request's shape check should have refused."""
    if frame is None:
        frame = prepared.frame
    if mode not in ("required", "named", "auto"):
        raise ValueError("tool_choice: no such mode %r" % (mode,))
    if answer_schema is not None and mode != "auto":
        raise ValueError("an answer schema goes with tool_choice auto (row 2); row 6 is response_empty")
    if mode == "named" and name not in prepared._index:
        raise ValueError("tool_choice: the named tool is not among the request's tools")
    a_text = k31_schema.compact(answer_schema) if answer_schema is not None else ""
    key = (mode, name if mode == "named" else None, bool(parallel), bool(think), _digest(a_text) if a_text else "",
           bool(response_empty), bool(row2_text))
    with prepared._lock:
        e = prepared._memo.get(key)
        if e is not None and (e[2] is None or time.monotonic() < e[2]):
            prepared._memo.move_to_end(key)
            return e[0]
    ctx = _Ctx(frame, prepared._checker, prepared._cache)       # this call's own count of seconds and deaths
    if answer_schema is not None:
        # A schema the library refuses made every text of row 2 fail: the tools were lowered
        # for it, and the None at the end ran the request without any grammar, where rows 1 and 3 answer 400
        _judged(ctx, ("S", _digest(a_text)), answer_schema, "start: body\nbody: %json " + a_text + "\n", param)
    sel = [prepared._index[name]] if mode == "named" else list(range(len(prepared._plans)))
    plans = [prepared._plans[i] for i in sel]
    n = MAX_CALLS if (parallel and mode != "named") else 1
    kind = "row2" if answer_schema is not None else "empty" if response_empty else "auto" if mode == "auto" else "required"
    first = _answer_counted(answer_schema) if answer_schema is not None else ()
    a_heavy = answer_schema is not None and _heavy(answer_schema)
    notes = []
    # A named tool starts from its own tier, not from the level the whole list left it at: a
    # tool sent to frame only because the list passed 512 KiB was frame only in its own text of 2.4 KB
    start = [p.floor() for p in plans] if mode == "named" else [prepared._levels[i] for i in sel]
    text, levels = _settle(ctx, plans, start,
                           lambda lv: _write(frame, plans, lv, kind, n, think, _blocked(plans, lv, first), answer_schema,
                                             row2_text, a_heavy), notes)
    blocked = _blocked(plans, levels, first)
    tiers = {p.name: _tier(p, lv, blocked) for p, lv in zip(plans, levels)}
    if text is None:
        notes.append("no grammar: the request runs without one")
    else:
        less = [p.name for p in plans if _RANK[tiers[p.name]] > _RANK[prepared.tiers[p.name]]]
        if less and not notes:                      # the budget went to the answer's schema
            notes.append("%d tool(s) hold less here than their tier says (counted strings beside the answer's): %s" % (
                len(less), ", ".join(_show(x, 30) for x in less[:8])))
    with prepared._lock:
        prepared._keep(key, text, tiers, time.monotonic() + RETRY_S if ctx.sick else None)
        if notes:
            what = "grammar %s%s: " % (kind, " named" if mode == "named" else "")
            del prepared.notes[prepared._own:max(prepared._own, len(prepared.notes) - 48)]      # the tools' own lines stay
            prepared.notes.extend(what + x for x in notes)
    if prepared._cache is not None:
        prepared._cache.trim()
    return text
