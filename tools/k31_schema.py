#!/usr/bin/env python3
"""k31_schema.py: the front's check of a client's JSON schema, before a grammar is made
from it.

Why: llguidance 1.9.1 writes some schemas more loosely than they read, without an error: it skips OpenAPI's `nullable`,
rounds an integer bound past 2^53 to a double, counts a repeated key of an open object twice, reads arrays the old way
under an old `$schema` ... The front refuses such a schema with a 400 instead of answering with JSON the schema does
not allow ("refuse rather than weaken"), and rewrites what it takes: the fixed settings first (`x-guidance`: no \\u
escapes, bounded whitespace), and every object that declares `properties` and says nothing of other keys closed.

The rules are those of the in-house GLM-5.3 server's check, in its order, and the first hit is the one reported:
  1. the document: the root's kind, 64 KiB of compact JSON, 32 levels, lone surrogates, NaN / Infinity, a client's own
     `x-guidance`
  2. every schema node: `$schema`, `nullable`, `additionalItems`, `items` as an array, `$ref`, bounds past 2^53,
     `multipleOf`, integers past 2^53 in `const` / `enum`, (the closing of objects), `minProperties` / `maxProperties`
     on an open object; then the node's positions in its key order
  3. the nodes `$ref` lead to (every one is a position stage 2 has walked already)
  4. two `multipleOf` that can land on one value of the output
K3.1 departs in these points:
  a. the `$schema` marks of the drafts the library knows as older ones (draft-04, -06, -07, 2019-09) are removed at
     every schema position before the check (the root's kind aside: the size is that of the schema without them),
     and the schema is then read as 2020-12 (the AI SDK always writes the draft-07 mark). Any other `$schema` that
     is not 2020-12 is refused as before
  b. counted strings share one budget of 4,096 characters. The library counts a string's characters in lexer
     states when it has a `maxLength`, a `minLength`, or a `pattern` with a counted repetition ({m,n}): one set of
     states for every different combination of minLength, maxLength, pattern and format, and a reply dies in its
     middle once about 44,000 to 52,000 characters are counted (measured: a `minLength` of 60000 alone dies at
     52,608). The budget is far below that for the ranks' memory (contract 13, 14.2 a): a running job's matcher grows
     by about 80 MB while it writes a string of 16,384 counted characters, about 20 MB at 4,096 (x86; ARM is measured
     in the fleet test). The combination is that of the VALUE, not of the node: the library intersects a node with its `allOf`
     branches, with the target of its `$ref` and with each `anyOf` / `oneOf` branch in turn, so the check brings
     the same nodes together before it counts (_values)
  c. a chain of more than 64 definitions, each reached from the one before by `$ref`, is refused (the library's
     compile follows a chain in depth; one of 1,200 ended the process on an 8 MiB stack). A recursive schema is not
     a chain: a definition counts once. Where the circles of a schema are too many to search for its longest chain,
     the schema is taken while its `$ref` lead into at most 512 definitions
  d. an object with more than 64 optional properties is refused: the parser keeps every key that may come next, and
     with 236 optional integer properties the mask after the first value fails (measured; 64 is the largest power
     of two not above half of that)
  e. a control character JSON has no short escape for (U+0000-0007, 000B, 000E-001F, 007F) in a string of `const` /
     `enum` data, or as a character of its own in a `pattern`, is refused: the settings allow no \\u escape and the
     library then leaves the character out, so a reply that is not the enum's value would complete
  f. a number whose excluded bound is an integer N >= 0 with its upper bound below N + 1 (or an integer M <= 0 with
     its lower bound above M - 1) is refused: the library's expression for such a range lets the bare integer through
  g. the objects that one place of the output chooses between (the branches of an anyOf / oneOf, through `$ref` and
     through unions inside unions) may have 128 optional properties in all: the parser keeps the keys of every
     object that is still possible, and with 320 optional integer properties over five objects of 64 the mask after
     the first value fails (measured; 256 over four completed). Not added up (contract 14.2 b): objects told apart
     at their first key, where every object with optional properties writes the same key first (the first of its
     `properties`, in the order the grammar writes them), requires it and gives it a `const` (or a one-value
     `enum`) of a scalar that no other of them has: after that key's value one object is left (measured: 32
     objects of 64 optional properties complete with it first). Each object still obeys d
  h. the values that one place of the output chooses between may hold 256 arrays or objects from `enum` and `const`
     (one enum, or the const / enum branches of an anyOf / oneOf): with 928 arrays the mask after the opening bracket
     fails (measured; 913 completed). Strings and numbers are not counted: an enum of 10,000 strings is one lexeme
  i. a `pattern` that does not begin with `^` may count 16 characters with its {n} repetitions: the lexer has to try
     the pattern from every character of the string on, and a reply against `a.{18}$` died in its middle (measured;
     `a.{17}$` completed). A pattern that begins with `^` counts in the budget of b
  j. a `propertyNames` that every key meets (`true`, `{}` or exactly `{"type": "string"}`: every JSON key is a
     string) is removed at every schema position before the check, as the marks of a: llguidance refuses the
     keyword whatever it holds ("Unimplemented keys"), and zod 4 writes `{"type": "string"}` for every
     z.record(z.string, ...). Any other `propertyNames` (an enum, a pattern of keys) goes to the library, which
     refuses it: a 400, or a tool's value loosened
b to i are K3.1's own and run after the four stages, so a schema GLM refuses for another reason gets GLM's refusal.

For the tool-call side (tools/k31_gram.py; contract 11.2 k): positions and nodes (the one table of where a schema
stands inside a schema), strip_markers, and the rule of counted strings: bounded_strings, string_cost,
string_budget, drop_bounds; patterned (contract 14.2 c: a grammar with a pattern runs without drafts).

A schema position is the root and what these keywords hold: `properties`, `patternProperties`, `$defs`, `definitions`
(a schema a member), `items`, `additionalProperties` (one schema), `prefixItems`, `allOf`, `anyOf`, `oneOf` (a schema
an element). Nothing else is read as a schema: not `const` / `enum` / `default` / `examples` (data), not a property
that happens to be named `$schema` or `title`.

The text of a refusal: FIELD: KEYWORD at POINTER: WHY, the pointer an RFC 6901 JSON Pointer into the
client's schema. A client sorts a 400 by its words (a "rate limit", a "500" in the text is retried), so no fixed text
here holds such a word or number, limits are written "64 KiB", the schema's size is not echoed, and what the text takes
from the request (key names, a `$ref`, a number) is masked with `*` where it spells one. A lone surrogate is written as
its escape, so the text can always be encoded.

All walks keep their own stack: a schema nested 100,000 levels ends in a SchemaError, not in a RecursionError.
Standard library only.  python3 -B tools/k31_schema.py [FILE] checks one schema (FILE or stdin) by hand."""
import functools, json, math, re, sys

LIMIT_BYTES = 65536              # of the schema as compact JSON (UTF-8)
LIMIT_DEPTH = 32                 # levels of objects and arrays, the root is level 1
LIMIT_REF_CHAIN = 64             # definitions entered one inside the other by $ref
LIMIT_REF_REACH = 512            # definitions a $ref may lead into when their circles are too many to search for a chain
STRING_BUDGET = 4096             # characters, the count of every different counted string (string_cost) added up (contract 14.2 a)
LIMIT_OPTIONAL = 64              # optional properties of one object (contract 11.2 d: 236 failed)
LIMIT_OPTIONAL_SUM = 128         # and of the objects one place chooses between, in all (contract 12.3 a: 320 failed)
LIMIT_ENUM_DEEP = 256            # arrays and objects among the enum / const values one place chooses between (12.3 b: 928 failed)
LIMIT_PATTERN_COUNT = 16         # characters a pattern that does not begin with ^ may count (12.3 c: a.{18}$ failed)
LIMIT_MULTIPLE = 65536           # a multipleOf's coefficient
LIMIT_PLACES = 8                 # and its decimal places
LIMIT_VISITS = 100000            # stage 4: schema nodes entered
LIMIT_LANDINGS = 1000            # stage 4: multipleOf compared pair by pair
LIMIT_HOPS = 2000000             # stage 4: steps of two places compared, over the whole walk (about 0.1 s of Python)
LIMIT_VALUES = 100000            # K3.1's own rules: schema nodes brought together into values

# The settings llguidance takes from the schema's root, every field written (a field left out takes the library's
# default): no "u" among the escapes (a declared key has one spelling), whitespace once between two tokens and bounded.
XGUIDANCE = {
    "lenient": False,
    "coerce_one_of": False,
    "json_allowed_escapes": "nrbtf\\\"",
    "json_allow_general_unicode_escapes": False,
    "whitespace_pattern": "[\\x20\\x09]{1,64}|\\x0D?\\x0A[\\x20\\x09]{0,64}",
    "item_separator": ",",
    "key_separator": ":",
}

DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
# The marks llguidance 1.9.1 reads as an older draft (its `referencing` crate, trailing "#" aside); nothing else is known
OLD_DRAFTS = ("http://json-schema.org/draft-04/schema", "http://json-schema.org/draft-06/schema",
              "http://json-schema.org/draft-07/schema", "https://json-schema.org/draft/2019-09/schema")
ANNOTATIONS = ("description", "title", "default", "examples", "$comment")

_ONE, _MAP, _LIST = 1, 2, 3
_SHAPE = {"properties": _MAP, "patternProperties": _MAP, "$defs": _MAP, "definitions": _MAP,
          "items": _ONE, "additionalProperties": _ONE,
          "prefixItems": _LIST, "allOf": _LIST, "anyOf": _LIST, "oneOf": _LIST}
_DEFS = ("$defs", "definitions")      # where a `$ref` can point (tools/k31_gram.py reads this one too: contract 12.3 f)
_TWO53 = 2 ** 53
_SURROGATE = re.compile("[\ud800-\udfff]")

# ------------------------------------------------------------------------------------------------- the refusal's text
# Design 8.3: the words and numbers by which clients sort an error text. A word is found whatever stands between its
# parts ("rate limit", "rate_limit", "rate-limit", "ratelimit"); a number wherever its digits stand ("75003").
_WORDS = ("exceeds the limit of", "too many tokens", "request too large", "rate limit", "server error",
          "internal error", "overloaded", "try again", "content policy", "context length exceeded", "tool choice")
_NUMBERS = ("429", "500", "502", "503", "504", "524")
_HIT = re.compile("(?=(%s))" % "|".join(["[^0-9A-Za-z]{0,2}".join(w.split()) for w in _WORDS] + list(_NUMBERS)), re.I)


def _clean(text):
    """A text as a client may get it: a lone surrogate as its escape, every hit of a word or number of 8.3 as stars"""
    text = _SURROGATE.sub(lambda m: "\\u%04x" % ord(m.group()), text)
    out = None
    for m in _HIT.finditer(text):
        out = out or list(text)
        out[m.start(1):m.end(1)] = "*" * (m.end(1) - m.start(1))
    return "".join(out) if out else text


def _show(piece):
    """A piece of the request inside a message, its middle cut out when it is long"""
    return piece if len(piece) <= 256 else piece[:120] + "..." + piece[-120:]


def _pointer(path):
    """An RFC 6901 JSON Pointer of a path of keys and indexes (~ as ~0, / as ~1), empty at the root"""
    return "".join("/" + (str(s) if isinstance(s, int) else s.replace("~", "~0").replace("/", "~1")) for s in path)


class SchemaError(Exception):
    """A schema the front refuses. str() is the client's message, `FIELD: KEYWORD at POINTER: WHY` (the document
    rules have a sentence of their own), safe under design 8.3 and always encodable.
      .param    the request's field ("response_format" ...)
      .rule     which rule: root size depth string key number value x-guidance $schema nullable additionalItems items
                $ref bound multipleOf integer open twice walk chain control pattern optional enum exclusive budget
      .keyword  the schema keyword refused, None for a rule on the whole document
      .pointer  the exact JSON Pointer into the client's schema ("" = the root). Not masked: it may hold a lone
                surrogate or a word of 8.3, so it is for tests and logs (write it with ascii()), not for a client
      .reason   the text after the pointer (the whole sentence for a document rule), as safe as str()
      .message  the text without the field"""

    def __init__(self, param, rule, keyword, pointer, reason, message):
        self.param, self.rule, self.keyword, self.pointer = param, rule, keyword, pointer
        self.reason, self.message = _clean(reason), _clean(message)
        Exception.__init__(self, _clean("%s: %s" % (param, message)))


class _Stop(Exception):
    """The first hit, raised inside the check: check() adds the field and makes the SchemaError"""

    def __init__(self, rule, keyword, path, reason, sentence=None):
        self.rule, self.keyword, self.pointer, self.reason = rule, keyword, _pointer(path), reason
        self.message = sentence or "%s at %s: %s" % (keyword, _show(self.pointer), reason)
        if sentence:
            self.reason = sentence


def _document_stop(rule, path, text):
    """A document rule: its own sentence, `{at}` the place"""
    return _Stop(rule, None, path, None, text.replace("{at}", _show(_pointer(path))))


def compact(value):
    """The compact JSON text the size is counted on and the grammar is made from: ',' and ':' alone, non-ASCII as it is"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)      # True is an int in Python; a JSON boolean is not a number


# ------------------------------------------------------------------------------------------------- the positions
def positions(node):
    """The schema nodes a schema node holds, in its key order: (the steps to it, the node). The steps are
    (keyword,) for `items` and `additionalProperties`, (keyword, name) for a member of `properties`,
    `patternProperties`, `$defs`, `definitions`, (keyword, index) for an element of `prefixItems`, `allOf`, `anyOf`,
    `oneOf`. This table is the one place that says where a schema stands inside a schema (tools/k31_gram.py reads
    tool schemas with it too)."""
    for k, v in node.items():
        shape = _SHAPE.get(k)
        if shape == _ONE:
            if isinstance(v, dict):
                yield (k,), v
        elif shape == _MAP:
            if isinstance(v, dict):
                for name, sub in v.items():
                    if isinstance(sub, dict):
                        yield (k, name), sub
        elif shape == _LIST:
            if isinstance(v, list):
                for i, sub in enumerate(v):
                    if isinstance(sub, dict):
                        yield (k, i), sub


def _walk(root, path, base, seen, paths=True):
    """Every schema node under `root` once, depth first, a node before what it holds: (node, path, base). The base
    is what a `$ref` of the node resolves against, (node, path) of the nearest node with a string `$id` on the way
    down, the node itself included; `base` is the one above `root`."""
    todo = [(root, path, base)]
    while todo:
        node, path, base = todo.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node.get("$id"), str):
            base = (node, path)
        yield node, path, base                    # the caller may add a key to the node here (the closing)
        todo.extend(reversed([(sub, path + step if paths else path, base) for step, sub in positions(node)]))


def nodes(schema):
    """Every schema node under `schema`, itself first, each once, a node before what it holds (document order).
    What is not an object gives nothing. Any depth; a value that holds itself ends."""
    if isinstance(schema, dict):
        for node, _, _ in _walk(schema, (), None, set(), paths=False):
            yield node


def _old_mark(v):
    return isinstance(v, str) and v.rstrip("#") in OLD_DRAFTS


def _copy(schema, leave):
    """A deep copy of `schema` without the keys `leave(node, key, value)` takes, asked for the keys of schema nodes
    only (never inside data, never for a member's name). For a value parsed from JSON (a tree): any depth, any
    keys; a value that holds itself never ends."""
    node_mode, map_mode, list_mode, data_mode = 0, 1, 2, 3
    box = [None]
    todo = [(schema, box, 0, node_mode)]
    while todo:
        src, into, at, mode = todo.pop()
        if isinstance(src, dict):
            out = into[at] = {}
            for k, v in src.items():
                below = data_mode
                if mode == node_mode:
                    if leave(src, k, v):
                        continue
                    shape = _SHAPE.get(k)
                    if shape == _ONE and isinstance(v, dict):
                        below = node_mode
                    elif shape == _MAP and isinstance(v, dict):
                        below = map_mode
                    elif shape == _LIST and isinstance(v, list):
                        below = list_mode
                elif mode == map_mode and isinstance(v, dict):
                    below = node_mode
                out[k] = v                        # keeps the key's place; a container is replaced by its copy below
                if isinstance(v, (dict, list)):
                    todo.append((v, out, k, below))
        elif isinstance(src, list):
            out = into[at] = list(src)
            for i, v in enumerate(src):
                if isinstance(v, (dict, list)):
                    todo.append((v, out, i, node_mode if mode == list_mode and isinstance(v, dict) else data_mode))
        else:
            into[at] = src
    return box[0]


def _says_nothing(k, v):
    """departure j: a `propertyNames` that every key meets (every JSON key is a string)"""
    return k == "propertyNames" and (v is True or (isinstance(v, dict) and (not v or v == {"type": "string"})))


def strip_markers(schema, annotations=False):
    """A deep copy of `schema` without the `$schema` marks of the older drafts (OLD_DRAFTS, trailing "#" aside) at
    schema positions, and without a `propertyNames` that
    every key meets (departure j: `true`, `{}`, exactly `{"type": "string"}`). A
    property named `$schema` or `propertyNames`, and either inside `const` / `enum` / `default` / `examples`, stay.
    A `$schema` with any other value stays as well: check refuses it unless it is 2020-12; so does any other
    `propertyNames` (the library refuses it).
    annotations=True also drops `description`, `title`, `default`, `examples` and `$comment` at schema positions
    For a value parsed from JSON (a tree): any depth, any keys; a value that holds itself never ends."""
    return _copy(schema, lambda node, k, v: (k == "$schema" and _old_mark(v)) or _says_nothing(k, v)
                 or (annotations and k in ANNOTATIONS))


def _count(v):
    """A JSON number that is a count (0, 1, 2 ...; 5.0 too), else None (tools/k31_gram.py reads a raw-text
    minLength / maxLength with it too: contract 12.3 f)"""
    if _is_int(v):
        return v if v >= 0 else None
    if isinstance(v, float) and math.isfinite(v) and v >= 0 and v == int(v):
        return int(v)
    return None


# ------------------------------------------------------------------------------------------------- stage 1
def _str_bytes(s):
    return len(json.dumps(s, ensure_ascii=False).encode("utf-8", "surrogatepass"))      # a lone surrogate: 3 bytes


def _size(value, stop=LIMIT_BYTES):
    """UTF-8 bytes of `value` as compact JSON, counted without writing it. The count stops once it is past `stop`,
    so it ends on anything, a value that holds itself included."""
    n = 0
    todo = [value]
    while todo and n <= stop:
        v = todo.pop()
        if isinstance(v, str):
            n += _str_bytes(v)
        elif v is False:
            n += 5
        elif isinstance(v, int) and not isinstance(v, bool):
            try:
                n += len(str(v))
            except ValueError:                    # past the interpreter's limit of digits; _document refuses it
                n += v.bit_length() // 4
        elif isinstance(v, float):
            n += len(json.dumps(v))               # repr; NaN, Infinity, -Infinity as those words
        elif isinstance(v, dict):
            n += 2 + max(len(v) - 1, 0)
            for k, sub in v.items():
                n += (_str_bytes(k) if isinstance(k, str) else 4) + 1      # not a string: _document refuses it
                todo.append(sub)
        elif isinstance(v, list):
            n += 2 + max(len(v) - 1, 0)
            todo.extend(v)
        else:
            n += 4                                # true, null (and what is not JSON: _document refuses it)
    return n


def _document(root):
    """One walk of the whole value, data included, in document order: a container at level 33, a key or a string
    with a lone surrogate, a number that is NaN or an Infinity. Stops at the first; never goes below level 33.
    Beside GLM's rules, for a caller that did not parse its value from JSON: a value or key JSON does not have."""
    surrogate = "holds a lone surrogate (a \\ud800-\\udfff escape without its pair), which is not Unicode text"
    path = []
    frames = [iter(root.items())]
    while frames:
        entry = next(frames[-1], None)
        if entry is None:
            frames.pop()
            if path:
                path.pop()
            continue
        k, v = entry
        if isinstance(k, str):
            if _SURROGATE.search(k):
                raise _document_stop("key", path + [k], "the key at {at} " + surrogate)
        elif not isinstance(k, _Index):
            raise _document_stop("value", path, "the object at {at} has a key that is not a string")
        path.append(k)
        if isinstance(v, (dict, list)):
            if len(frames) + 1 > LIMIT_DEPTH:
                raise _document_stop("depth", path, "the schema nests objects and arrays deeper than %d levels at {at}"
                                     % LIMIT_DEPTH)
            frames.append(iter(v.items()) if isinstance(v, dict) else _indexed(v))
            continue
        if isinstance(v, str):
            if _SURROGATE.search(v):
                raise _document_stop("string", path, "the string at {at} " + surrogate)
        elif isinstance(v, float):
            if v != v or v in (math.inf, -math.inf):
                raise _document_stop("number", path, "the number at {at} is %s, which JSON does not have" % json.dumps(v))
        elif _is_int(v):
            try:
                str(v)
            except ValueError:
                raise _document_stop("number", path, "the number at {at} has more digits than the server reads") from None
        elif v is not None and not isinstance(v, bool):
            raise _document_stop("value", path, "the value at {at} is not a JSON value")
        path.pop()


class _Index(int):
    """An array index on the document walk's path (told from an object's key by its type)"""


def _indexed(items):
    for i, v in enumerate(items):
        yield _Index(i), v


def _kind(v):
    if v is None:
        return "null"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return "a number"
    if isinstance(v, str):
        return "a string"
    if isinstance(v, list):
        return "an array"
    return "a value JSON does not have"


# ------------------------------------------------------------------------------------------------- stage 2
_OK, _FORM, _MISSING = 0, 1, 2


def _token(t):
    """One JSON Pointer token decoded (~0 is ~, ~1 is /), None when it is not a single token read one way: it holds
    a /, a % (percent-encoding), or a ~ that is not ~0 or ~1"""
    if "/" in t or "%" in t or re.search("~(?![01])", t):
        return None
    return t.replace("~1", "/").replace("~0", "~")


def _lookup(ref, base):
    """What a `$ref` string names under the node `base`: (_OK, the target, the steps from the base to it), or _FORM
    (not "#", "#/$defs/<name>", "#/definitions/<name>"), or _MISSING"""
    if ref == "#":
        return _OK, base, ()
    for holder in _DEFS:
        head = "#/" + holder + "/"
        if ref.startswith(head) and len(ref) > len(head):
            name = _token(ref[len(head):])
            if name is None:
                break
            defs = base.get(holder)
            if isinstance(defs, dict) and name in defs:
                return _OK, defs[name], (holder, name)
            return _MISSING, None, ()
    return _FORM, None, ()


_MULTIPLE = ("must be an integer from 1 to %d, or a decimal llguidance reads as such an integer times 10^-k with k at"
             " most %d" % (LIMIT_MULTIPLE, LIMIT_PLACES))


def _reading(f):
    """How llguidance reads a positive, finite multipleOf, double for double: times ten until no fraction is left,
    then the trailing zeros taken off the integer. (coefficient, decimal places); a coefficient past 32 bits stays
    the double it is (the library refuses it). It ends: a double of 2^52 or more has no fraction."""
    v, places = f, 0
    while v != math.floor(v):
        v *= 10.0
        places += 1
    if v > 4294967295:
        return v, places
    coef = int(v)
    while places > 0 and coef % 10 == 0:
        coef //= 10
        places -= 1
    return coef, places


def _multiple(m):
    """Why one multipleOf is refused, None when it is taken: an integer from 1 to 65536, or a decimal the library
    reads as such a coefficient with at most 8 decimal places (it keeps a remainder in 32 bits; the compile time
    grows with the coefficient)"""
    if _is_int(m):
        return None if 1 <= m <= LIMIT_MULTIPLE else "%s, not %s" % (_MULTIPLE, _show(str(m)))
    if not isinstance(m, float):
        return "%s, not %s" % (_MULTIPLE, _show(compact(m)))
    text = json.dumps(m)
    if not (m > 0 and math.isfinite(m)):
        return "%s, not %s" % (_MULTIPLE, text)
    coef, places = _reading(m)
    if 1 <= coef <= LIMIT_MULTIPLE and places <= LIMIT_PLACES:
        return None
    shown = str(int(coef)) if coef < 1e18 else repr(coef)
    return "%s; llguidance reads %s as %s" % (_MULTIPLE, text, shown) + (" x 10^-%d" % places if places else "")


def _find(value, hit):
    """The first piece of a value of data, in document order, that `hit` takes: (the steps to it, the piece)"""
    todo = [((), value)]
    while todo:
        steps, v = todo.pop()
        if isinstance(v, dict):
            todo.extend(reversed([(steps + (k,), sub) for k, sub in v.items()]))
        elif isinstance(v, list):
            todo.extend(reversed([(steps + (i,), sub) for i, sub in enumerate(v)]))
        elif hit(v):
            return steps, v
    return None


def _past_double(v):
    """An integer past 2^53 in absolute value"""
    return _is_int(v) and abs(v) > _TWO53


def _is_open(node):
    """An object node that takes keys besides its properties: `patternProperties`, or an `additionalProperties`
    that is not exactly false (0 and null are not false), or none"""
    return "patternProperties" in node or node.get("additionalProperties", True) is not False


class _State:
    def __init__(self):
        self.seen = set()            # id of the nodes stage 2 has checked
        self.open = set()            # id of the nodes kept open (allOf)
        self.nodes = []              # (node, path) in the order checked
        self.path = {}               # id of a node -> its path
        self.ref = {}                # id of a node -> the node its $ref names
        self.targets = []            # (target, its path, the base of the node that held the $ref)
        self.multiples = False       # some node has a multipleOf


def _keep_open(root, st):
    """The exception to the closing, found before stage 2 (which must know whether a node is closed): every element
    of every `allOf`, and from each the nodes along its `$ref`, stay open. Closing each branch would leave
    {"allOf": [{"properties": {"a": ..}}, {"properties": {"b": ..}}]} nothing but {} to write. What lies below a
    branch closes as usual."""
    for node, _, base in _walk(root, (), (root, ()), set(), paths=False):
        branches = node.get("allOf")
        if not isinstance(branches, list):
            continue
        for at in branches:
            under = base[0]
            while isinstance(at, dict) and id(at) not in st.open:
                st.open.add(id(at))
                if isinstance(at.get("$id"), str):
                    under = at
                ref = at.get("$ref")
                if not isinstance(ref, str):
                    break
                how, at, _ = _lookup(ref, under)
                if how != _OK:
                    break


def _node(node, path, base, st):
    """The rules of one schema node, in this fixed order (not the node's key order). Presence is the key's
    presence: `"nullable": false` and `"properties": null` count."""
    st.nodes.append((node, path))
    st.path[id(node)] = path

    def no(keyword, why, rule=None):
        return _Stop(rule or keyword, keyword, path + (keyword,), why)

    if "$schema" in node:                                   # the older drafts' marks are gone already (strip_markers)
        mark = node["$schema"]
        if not (isinstance(mark, str) and mark.rstrip("#") == DRAFT_2020_12):
            raise no("$schema", "only %s is taken (or no $schema; the marks of draft-04, draft-06, draft-07 and 2019-09"
                                " are dropped and the schema is read as 2020-12)" % DRAFT_2020_12)
    if "nullable" in node:
        raise no("nullable", "is OpenAPI's, not JSON Schema's (llguidance would ignore it and write no null): write"
                             " \"type\": [..., \"null\"]")
    if "additionalItems" in node:
        raise no("additionalItems", "is not taken: write prefixItems and items (2020-12)")
    if isinstance(node.get("items"), list):
        raise no("items", "is an array: write prefixItems (2020-12)")
    if "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str):
            raise no("$ref", "must be a string")
        how, target, steps = _lookup(ref, base[0])
        if how == _FORM:
            raise no("$ref", "must be \"#\", \"#/$defs/<name>\" or \"#/definitions/<name>\", not \"%s\"" % _show(ref))
        if how == _MISSING:
            raise no("$ref", "names %s, which the schema does not have" % _show(ref))
        st.targets.append((target, base[1] + steps, base))
        if isinstance(target, dict):
            st.ref[id(node)] = target
    for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if k in node and _is_int(node[k]) and abs(node[k]) > _TWO53:
            raise no(k, "%s is past 2^53 in absolute value, where llguidance rounds it to a double"
                     % _show(str(node[k])), "bound")
    if "multipleOf" in node:
        why = _multiple(node["multipleOf"])
        if why:
            raise no("multipleOf", why)
        st.multiples = True
    for k in ("const", "enum"):
        hit = _find(node[k], _past_double) if k in node else None
        if hit:
            raise _Stop("integer", k, path + (k,) + hit[0], "the integer %s is past 2^53 in absolute value, where"
                        " llguidance rounds it to a double" % _show(str(hit[1])))
    if ("properties" in node and "additionalProperties" not in node and "patternProperties" not in node
            and id(node) not in st.open):
        node["additionalProperties"] = False                # the closing: appended as the node's last key
    for k in ("minProperties", "maxProperties"):
        if k in node and _is_open(node):
            raise no(k, "needs additionalProperties false and no patternProperties (an open object can write one key"
                        " twice, and llguidance counts it twice)", "open")


# ------------------------------------------------------------------------------------------------- stage 4
_ANY_KEY, _ANY_INDEX = ("any key",), ("any index",)


def _apart(a, b):
    """Whether two steps cannot be the same key or the same index (any key meets every key, any index every index;
    a key never meets an index)"""
    if (a[0] == "key" or a is _ANY_KEY) != (b[0] == "key" or b is _ANY_KEY):
        return True
    return a is not _ANY_KEY and a is not _ANY_INDEX and b is not _ANY_KEY and b is not _ANY_INDEX and a != b


def _meet(p, q):
    """Whether two places of the output can be one value, as the number of steps looked at: positive when they
    can, negative when they cannot. A place is None (the root's own value) or (the place above, its last step, the
    number of its steps, its first step): the walk adds a step without copying the place, and two places that are
    one object are one place. They meet when they have as many steps and no pair of steps is apart.
    Looked at in the order that tells most places apart at once: the last step (the 1,000 properties of one
    object, however deep the object stands), the first step (values under different keys of the root), then from
    the last step up until the two are one object. (Compared from the root down, 560 steps a pair, 1,000 properties
    behind a row of definitions took 11 s.)"""
    if p is q:
        return 1
    if p is None or q is None or p[2] != q[2]:
        return -1
    a, b = p[1], q[1]
    if a is not b and _apart(a, b):
        return -1
    a, b = p[3], q[3]
    if a is not b and _apart(a, b):
        return -2
    n, p, q = 2, p[0], q[0]
    while p is not q:
        n += 1
        a, b = p[1], q[1]
        if a is not b and _apart(a, b):
            return -n
        p, q = p[0], q[0]
    return n


def _twice(new, old):
    return _Stop("twice", "multipleOf", new, "can land on the same value as %s; write one multipleOf for a value"
                 " (llguidance's least common multiple of two wraps)" % _show(_pointer(old)))


def _follow(node, st):
    """What stage 4 follows from one node, in its key order: (the node below, the step it adds to the place or
    None for the same place, whether it is the target of the node's `$ref`)"""
    out = []
    for k, v in node.items():
        shape = _SHAPE.get(k)
        if k == "$ref":
            if id(node) in st.ref:
                out.append((st.ref[id(node)], None, True))
        elif k in _DEFS or shape is None:
            continue
        elif shape == _ONE:
            if isinstance(v, dict):
                out.append((v, _ANY_INDEX if k == "items" else _ANY_KEY, False))
        elif shape == _MAP:
            if isinstance(v, dict):
                for name, sub in v.items():
                    if isinstance(sub, dict):
                        out.append((sub, ("key", name) if k == "properties" else _ANY_KEY, False))
        elif isinstance(v, list):
            for i, sub in enumerate(v):
                if isinstance(sub, dict):
                    out.append((sub, ("index", i) if k == "prefixItems" else None, False))
    return out


def _multiples(root, st):
    """Two multipleOf on one value of the output are refused (the library's least common multiple of two is kept in
    32 bits and wraps: 65537 twice let 1 through). The walk goes from the root along the positions that hold a value
    of the output (not `$defs` / `definitions`) and through every `$ref`, a node's keys in their order, and notes
    where each multipleOf lands. The branches of an anyOf / oneOf count as one value, a declared key and
    additionalProperties too. A `$ref` back to the root or to a `$ref` target the walk is inside is not followed:
    when the walk leaves that target, what it found inside lands anywhere (the circle repeats it), and a second
    multipleOf anywhere in the schema is then one too many.
    The limits are GLM's (100,000 nodes entered, 1,000 landings), made for native code. Two things keep the same
    walk short in Python: what the walk follows from a node is read once and kept, since it
    enters a node once for every way to it (a definition of 9,000 keys entered 50,000 times took 15 s); and the
    comparing of places has a bound of its own, LIMIT_HOPS steps over the whole walk."""
    landings = []                                 # [place, path of the multipleOf, lands anywhere]
    frames = {id(root): [0, False]}               # the root and the $ref targets being followed: [landings before, met again]
    follow = {}                                   # id of a node -> what _follow read there
    todo = [("leave", root), ("enter", root, None)]
    visits = hops = 0
    while todo:
        task = todo.pop()
        if task[0] == "leave":
            start, again = frames.pop(id(task[1]))
            if again:
                for landing in landings[start:]:
                    landing[2] = True
                if start < len(landings) and len(landings) >= 2:
                    raise _twice(landings[start][1], landings[0 if start else 1][1])
            continue
        if task[0] == "ref":
            frame = frames.get(id(task[1]))
            if frame:
                frame[1] = True
            else:
                frames[id(task[1])] = [len(landings), False]
                todo.append(("leave", task[1]))
                todo.append(("enter", task[1], task[2]))
            continue
        node, place = task[1], task[2]
        visits += 1
        if visits > LIMIT_VISITS:
            raise _Stop("walk", "multipleOf", st.path[id(node)], "the schema's $ref lead to more than %d schema nodes,"
                        " past what the server checks multipleOf over" % LIMIT_VISITS)
        if "multipleOf" in node:
            at = st.path[id(node)] + ("multipleOf",)
            for old in landings:
                n = 1 if old[2] else _meet(old[0], place)
                if n > 0:
                    raise _twice(at, old[1])
                hops -= n
            if len(landings) == LIMIT_LANDINGS:
                raise _Stop("walk", "multipleOf", at, "lands on a value after %d others, past what the server compares"
                            % LIMIT_LANDINGS)
            if hops > LIMIT_HOPS:
                raise _Stop("walk", "multipleOf", at, "takes more comparing with the schema's other multipleOf than the"
                            " server does (they are many and stand deep): use fewer, or nest them less deep")
            landings.append([place, at, False])
        below = follow.get(id(node))
        if below is None:
            below = follow[id(node)] = _follow(node, st)
        depth = place[2] + 1 if place else 1
        for sub, step, ref in reversed(below):
            todo.append(("ref", sub, place) if ref else
                        ("enter", sub, (place, step, depth, place[3] if place else step) if step else place))


# ------------------------------------------------------------------------------------------------- K3.1's own rules
def _output_refs(unit, st):
    """The `$ref` in the part of the output a node writes itself (its positions, not `$defs` / `definitions`, no
    `$ref` followed), in document order: (the node that holds the $ref, its target)"""
    out = []
    todo = [unit]
    while todo:
        node = todo.pop()
        if id(node) in st.ref:
            out.append((node, st.ref[id(node)]))
        todo.extend(reversed([sub for step, sub in positions(node) if step[0] not in _DEFS]))
    return out


def _long_way(starts, out, budget):
    """A way through more than LIMIT_REF_CHAIN definitions, each named by a `$ref` of the one before and none twice,
    searched for depth first from each of `starts`: the index of the start it was found from, -1 when there is
    none, None when `budget` steps did not settle it"""
    steps, tried = 0, set()
    for n, start in enumerate(starts):
        if id(start) in tried:
            continue
        tried.add(id(start))
        way, on, more = [start], {id(start)}, [iter(out(start))]
        while more:
            if len(way) > LIMIT_REF_CHAIN:
                return n
            for nxt in more[-1]:
                steps += 1
                if steps > budget:
                    return None
                if id(nxt) not in on:
                    way.append(nxt)
                    on.add(id(nxt))
                    more.append(iter(out(nxt)))
                    break
            else:
                more.pop()
                on.discard(id(way.pop()))
    return -1


def _chain(root, st):
    """Departure c: no more than LIMIT_REF_CHAIN definitions may be entered one inside the other by `$ref`, starting
    from the root (what no `$ref` reaches is not compiled). The library compiles a definition where it is first
    named, depth first, each once; which of two ways it takes first is its business, so the longest way there is
    counts, whatever the order. The root is a unit like a definition: a `$ref` to "#" inside a definition makes the
    library compile the root's part once more, there, and enter what the root names inside it
    First an upper bound that is cheap: definitions that name each other in a circle are counted together, all of
    them (Tarjan's components on an own stack: a component closes after everything it leads to, so its bound is
    known when it closes). Nearly every schema ends here. Only above the limit is a real way searched for
    (_long_way): a union of 70 node types that all name the union back is a circle of 71, and the longest way
    into it has 2 definitions. The search may not settle: the ways through a few unions of node types multiply (4
    unions of 17 types, longest chain 8, are not searched out in 100,000 steps). The cheap bound then decides: no
    chain is longer than the definitions the `$ref` lead into, and up to LIMIT_REF_REACH of them the schema is
    taken (on the compile's 64 MiB stack every row that fits 64 KiB compiled, the dearest shape, an object a
    definition, at 16 KiB a definition or less: x86)."""
    first = _output_refs(root, st)
    edges = {}

    def out(unit):
        if id(unit) not in edges:
            edges[id(unit)] = list({id(t): t for _, t in _output_refs(unit, st)}.values())
        return edges[id(unit)]

    index, low, group, bound = {}, {}, {}, []     # group: id -> its component; bound: the longest chain from one
    held, inside = [], set()
    for _, start in first:
        if id(start) in index:
            continue
        index[id(start)] = low[id(start)] = len(index)
        held.append(start)
        inside.add(id(start))
        work = [(start, iter(out(start)))]
        while work:
            unit, more = work[-1]
            for nxt in more:
                if id(nxt) not in index:
                    index[id(nxt)] = low[id(nxt)] = len(index)
                    held.append(nxt)
                    inside.add(id(nxt))
                    work.append((nxt, iter(out(nxt))))
                    break
                if id(nxt) in inside:
                    low[id(unit)] = min(low[id(unit)], index[id(nxt)])
            else:
                work.pop()
                if work:
                    low[id(work[-1][0])] = min(low[id(work[-1][0])], low[id(unit)])
                if low[id(unit)] == index[id(unit)]:
                    members = []
                    while not members or members[-1] is not unit:
                        members.append(held.pop())
                        inside.discard(id(members[-1]))
                    for m in members:
                        group[id(m)] = len(bound)
                    beyond = [bound[group[id(t)]] for m in members for t in out(m) if group[id(t)] != len(bound)]
                    bound.append(len(members) + max(beyond, default=0))
    long = [(holder, target) for holder, target in first if bound[group[id(target)]] > LIMIT_REF_CHAIN]
    if not long:
        return
    found = _long_way([target for _, target in long], out, LIMIT_VISITS)
    if found == -1:
        return
    tail = "; the grammar compiler follows a chain in depth: "
    if found is None:
        if max(bound[group[id(target)]] for _, target in long) <= LIMIT_REF_REACH:
            return
        raise _Stop("chain", "$ref", st.path[id(long[0][0])] + ("$ref",), "leads into more than %d definitions that"
                    " name each other in circles, too many ways to rule out a chain of more than %d%suse fewer"
                    % (LIMIT_REF_REACH, LIMIT_REF_CHAIN, tail))
    raise _Stop("chain", "$ref", st.path[id(long[found][0])] + ("$ref",), "leads into a chain of more than %d"
                " definitions, each reached from the one before by $ref%sshorten it" % (LIMIT_REF_CHAIN, tail))


# -- departures b, d to i (contract 11.2 d, e, 12.3 a to c): what the values of the output say
_UNWRITABLE = re.compile("[\\x00-\\x07\\x0b\\x0e-\\x1f\\x7f]")
_REPEAT = re.compile("\\{(\\d{1,9})(?:,(\\d{0,9}))?\\}")
_HEX = "0123456789abcdefABCDEF"
_VALUES = ("properties", "patternProperties", "items", "additionalProperties", "prefixItems")


def _cannot(code):
    """Whether a code point is one no reply can write inside a JSON string: a control character without a short
    escape (the settings allow \\n \\r \\b \\t \\f and no \\u), or DEL, which the library's strings leave out too"""
    return code is not None and (code < 8 or code == 11 or 14 <= code < 32 or code == 127)


def _unwritable(v):
    """A string of data that holds such a character"""
    return isinstance(v, str) and _UNWRITABLE.search(v) is not None


def _code(p, i):
    """The escape that opens at p[i] in a pattern -> (the index after it, the code point it names; None when it
    names a class, or a character with a spelling of its own that a reply can write)"""
    c = p[i + 1:i + 2]
    if c in ("x", "u", "U"):
        if p[i + 2:i + 3] == "{":
            end = p.find("}", i + 3)
            digits, after = (p[i + 3:end], end + 1) if end > 0 else ("", i + 2)
        else:
            width = 2 if c == "x" else 4 if c == "u" else 8
            digits, after = p[i + 2:i + 2 + width], i + 2 + width
        if digits and len(digits) <= 8 and all(d in _HEX for d in digits):
            return after, int(digits, 16)
        return i + 2, None
    if c in ("p", "P"):                               # \pL, \p{Greek}
        if p[i + 2:i + 3] == "{":
            end = p.find("}", i + 3)
            return (end + 1 if end > 0 else i + 2), None
        return i + 3, None
    return i + 2, (7 if c == "a" else 11 if c == "v" else None)


def _set(p, i):
    """The character class that opens at p[i] in a pattern -> (the index after it, whether it holds nothing but
    characters no reply can write). Anything but plain members and ranges (a negation, a class inside the class,
    \\d) counts as something a reply can write."""
    n, j = len(p), i + 1
    only, members, depth = True, 0, 1
    if p[j:j + 1] == "^":
        only, j = False, j + 1
    if p[j:j + 1] == "]":                             # a first ] is a member
        only, j = False, j + 1
    while j < n:
        c = p[j]
        if c == "]":
            depth, j = depth - 1, j + 1
            if depth == 0:
                break
            continue
        if c == "[":
            only, depth, j = False, depth + 1, j + 1
            continue
        j, lo = _code(p, j) if c == "\\" else (j + 1, ord(c))
        hi = lo
        if p[j:j + 1] == "-" and p[j + 1:j + 2] not in ("", "]"):
            j, hi = _code(p, j + 1) if p[j + 1] == "\\" else (j + 2, ord(p[j + 1]))
        members += 1
        if only and not (lo is not None and hi is not None and lo <= hi < 128 and all(_cannot(x) for x in range(lo, hi + 1))):
            only = False
    return j, only and members > 0


@functools.lru_cache(maxsize=256)
def _pattern(p):
    """What the check needs to know of a `pattern`, read without a regular-expression engine (the library parses
    it; a text the library refuses is the caller's 400) -> (count, alone, anchored):
      count  the characters the lexer has to count for it: every {m}, {m,} or {m,n} with its largest number, times
             the atoms it repeats and the repetitions around it. `^.{1,90000}$` counts 90000, `(a{10}b){20}` 220,
             `^[a-z]+@[a-z]+$` 0. A reply against `^.{1,90000}$` died at its 52,568th character (measured), as one
             against a maxLength does
      alone  a character no reply can write stands in it as an atom of its own: raw, as \\xHH, \\x{H}, \\uHHHH, \\u{H},
             \\UHHHHHHHH, \\a or \\v, or as a class of nothing else. The library leaves such an atom out: `^a\\x1bb$`
             is answered by "ab" (measured). Inside a class beside other members it is only never chosen
      anchored  the pattern begins with `^`: every alternative of it that stands outside a group does (`^a|b` does
             not: the library reads the anchor as ECMA-262 does, and `^c|a.{20}$` died like `a.{20}$`, measured).
             A `^` inside a group is not looked for
    Kept by the pattern's text: the walk of values asks once for every value a pattern takes part in."""
    frames, size, counted, alone = [[0, 0]], 0, 0, False      # per open group: [its atoms so far, what of them is counted]
    begins, fresh = True, True                        # outside a group: every alternative so far began with ^; one has just begun
    i, n = 0, len(p)
    while i < n:
        c = p[i]
        m = _REPEAT.match(p, i) if c == "{" else None
        if m:                                         # repeats the atom just read
            most = max(int(m.group(1)), int(m.group(2) or 0))
            if most > 1:
                size *= most
                counted = size
            i = m.end()
            continue
        if c in "*+?":                                # no count (and the lazy mark behind a repetition)
            i += 1
            continue
        frames[-1][0] += size                         # another atom begins: the one before is done
        frames[-1][1] += counted
        size = counted = 0
        if len(frames) == 1:
            if c == "|":
                begins, fresh = begins and not fresh, True      # (an empty alternative takes any string)
            else:
                begins, fresh = begins and (c == "^" or not fresh), False
        if c == "(":
            frames.append([0, 0])
            i += 1
            if p[i:i + 1] == "?":                     # (?: (?= (?! (?<= (?<! (?<name> (?P<name> (?flags) (?flags:
                i += 1
                if p[i:i + 2] == "P<" or (p[i:i + 1] == "<" and p[i + 1:i + 2] not in ("=", "!")):
                    end = p.find(">", i)
                    i = end + 1 if end > 0 else n
                else:
                    while i < n and p[i] in "<=!imsxuUR-":
                        i += 1
                    if p[i:i + 1] == ":":
                        i += 1
        elif c == ")":
            if len(frames) > 1:
                size, counted = frames.pop()          # the group is the atom now
            i += 1
        elif c in "|^$":
            i += 1
        elif c == "[":
            i, only = _set(p, i)
            size, alone = 1, alone or only
        elif c == "\\":
            i, code = _code(p, i)
            size, alone = 1, alone or _cannot(code)
        else:
            size, alone = 1, alone or _cannot(ord(c))
            i += 1
    return sum(f[1] for f in frames) + counted, alone, begins and not fresh


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class _Says:
    """What one schema node says of the value it describes, read once and kept (the walk of values meets a node in
    every value it takes part in; reading its keys each time is what made stage 4 slow).
      join    the nodes the library intersects it with: the elements of its `allOf`, the target of its `$ref`
      alts    its `anyOf` / `oneOf`: (the list's identity, the branches; None for a branch that is `true`, the
              keyword)
      kids    the nodes of the values below it, by their step (positions: a member of properties or
              patternProperties, items, additionalProperties, an element of prefixItems)
      string, number, object, array   whether its `type` lets the value be one (a number: one that need not be an
              integer)
      lo, hi, pattern, format, count   minLength (0), maxLength (None), the two texts (None), the pattern's count
      least, most, above, under   minimum, maximum, the excluded lower and upper bound (draft-04's `true` read with
              the node's own minimum / maximum, as the library reads it), None each
      names, need, free   its `properties` (None when it has none), the names in its `required`, and how many of
              its properties are not among them
      deep    (the arrays, the objects) among the values of its `const` or `enum`; None when there is none
      weight  what bringing it into a value costs the walk: 1, and its properties when the optional ones are counted
      plain   whether it says anything of a value by itself: a type, a string or number keyword, properties,
              required, an array or object the value has to be (deep), or a value below it (kids)
      core    plain, or it has an anyOf / oneOf (a node that only names another is no part of a value's identity)"""
    __slots__ = ("join", "alts", "kids", "string", "number", "object", "array", "lo", "hi", "pattern", "format", "count",
                 "least", "most", "above", "under", "names", "need", "free", "deep", "weight", "plain", "core")

    def __init__(self, node, target):
        kind = node.get("type")
        kinds = (kind,) if isinstance(kind, str) else kind if isinstance(kind, list) else None
        self.string = kinds is None or "string" in kinds
        self.number = kinds is None or "number" in kinds
        self.object = kinds is None or "object" in kinds
        self.array = kinds is None or "array" in kinds
        self.lo, self.hi = _count(node.get("minLength")) or 0, _count(node.get("maxLength"))
        p, f = node.get("pattern"), node.get("format")
        self.pattern, self.format = (p if isinstance(p, str) else None), (f if isinstance(f, str) else None)
        self.count = _pattern(p)[0] if isinstance(p, str) else 0
        least, most, above, under = (node.get(k) for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"))
        self.least, self.most = (least if _is_num(least) else None), (most if _is_num(most) else None)
        self.above = self.least if above is True else above if _is_num(above) else None
        self.under = self.most if under is True else under if _is_num(under) else None
        branches = node.get("allOf")
        self.join = [b for b in branches if isinstance(b, dict)] if isinstance(branches, list) else []
        if target is not None:
            self.join.append(target)
        self.alts = [(id(node[k]), [b if isinstance(b, dict) else None for b in node[k] if isinstance(b, dict) or b is True], k)
                     for k in ("anyOf", "oneOf") if isinstance(node.get(k), list)]
        self.kids = {step: sub for step, sub in positions(node) if step[0] in _VALUES}
        names, need = node.get("properties"), node.get("required")
        self.names = names if isinstance(names, dict) and names else None
        self.need = [k for k in need if isinstance(k, str)] if isinstance(need, list) else ()
        self.free = len(self.names) - len(set(self.need).intersection(self.names)) if self.names is not None else 0
        data = [node["const"]] if "const" in node else node["enum"] if isinstance(node.get("enum"), list) else ()
        deep = (sum(1 for v in data if isinstance(v, list)), sum(1 for v in data if isinstance(v, dict)))
        self.deep = deep if deep != (0, 0) else None
        self.weight = 1 + (len(self.names) if self.names is not None and len(self.names) > LIMIT_OPTIONAL else 0)
        self.plain = bool(kinds is not None or self.lo or self.hi is not None or self.pattern is not None
                          or self.format is not None or self.least is not None or self.most is not None
                          or self.above is not None or self.under is not None or self.need or self.kids
                          or self.deep is not None)
        self.core = self.plain or bool(self.alts)


def _reader(ref):
    """-> says(node), a node's _Says kept by the node's identity. `ref`: id of a node -> the node its `$ref` names"""
    kept = {}

    def says(node):
        s = kept.get(id(node))
        if s is None:
            s = kept[id(node)] = _Says(node, ref.get(id(node)))
        return s
    return says


def _refs(schema):
    """id of a node -> the node its `$ref` names, for every `$ref` of a schema that can be followed (as stage 2
    resolves it: against the nearest node with a string `$id`, else the root)"""
    out = {}
    for node, _, base in _walk(schema, (), (schema, ()), set(), paths=False):
        ref = node.get("$ref")
        if isinstance(ref, str):
            how, target, _ = _lookup(ref, base[0])
            if how == _OK and isinstance(target, dict):
                out[id(node)] = target
    return out


class _Place:
    """One place of the output where a value stands (the root, a property, an item), while _values walks it: the
    values the library keeps alive together there, which are the branches of its anyOf / oneOf (contract 12.3 a, b).
      met     the marks walked for this place: a value two of its unions lead to counts once, and a union that
              names itself ends
      union   (the node, the keyword) of the anyOf / oneOf chosen first at this place; None while it has one value
      optional, deep   _judge's sums over the values met here: their optional properties, and the arrays and
              objects their enum / const let them be
      key, tags, apart   contract 14.2 b: the key every value with optional properties met here writes first, the
              scalars its const gives them, and whether that tells them all apart so far (_tag)"""
    __slots__ = ("met", "union", "optional", "deep", "key", "tags", "apart")

    def __init__(self):
        self.met, self.union, self.optional, self.deep = set(), None, 0, 0
        self.key, self.tags, self.apart = None, set(), True


def _values(root, says, path=None):
    """Every value of the output as the library builds it: the schema nodes that describe it TOGETHER, those
    that say something of it (_Says.core), in the order met. The library intersects a node with the elements of its
    `allOf` and with the target of its `$ref`, and with each branch of an `anyOf` / `oneOf` in turn (as seen
    in its schema compiler, and measured: a `minLength` in another allOf branch, beside a `$ref`, or
    in an anyOf branch under a `maxLength` each make a counted string of their own). So a value is: a node, what
    it joins, and one branch of every anyOf / oneOf among them. Where the nodes say nothing but one anyOf / oneOf,
    each branch is a value of its own (the library intersects nothing there: a union of `$ref` stays a union of
    definitions, and a row of 40 such unions is 80 values, not 2^40). Values start at the root and at every node
    that stands below a node met (a property, an item); what no value reaches is not compiled and not read.
    Below two joined nodes the library intersects what both say of one property or item, so those are values of
    several nodes as well: the same step of both, and a declared property with the other's additionalProperties,
    an element of prefixItems with the other's items (measured: [{a: maxLength}, {a: minLength}] in an allOf is one
    counted string of both). Each node's own is read too, which only counts more. Not brought together:
    patternProperties with the properties their patterns match.
    Bounded by LIMIT_VALUES nodes brought together: the branches of several anyOf in one value multiply.
    Checked against the lexer the library logs, for 6,100 random schemas of such shapes: no counted
    string it built was missing from the values here.
    -> (the nodes, the value's mark, its _Place). The mark tells one value from another. A value comes once for
    every place whose anyOf / oneOf lead to it, unions inside unions followed (contract 12.3 a, b: what one place
    chooses between is alive in the parser together, so the caller adds up over a place); what stands below a
    value is walked the first time only, and a place whose whole value was walked before gives nothing.
    A union's values are walked once: the marks they came to are kept with the union's mark (`flat`), and a later
    place that leads to the union is handed them (500 fields that each choose between null and one union of 150
    object types would else walk 75,000 values; 16 handed over count as one node brought together). They are kept
    only when every branch was walked to its end: not for a union that names a union it stands inside.
    `path`: id of a node -> its path, for the refusal."""
    seen, opened, steps = set(), set(), 0
    flat, cores = {}, {}                              # a mark -> the marks of the values it leads to; a value's mark -> its nodes
    todo = [((root,), frozenset(), _Place(), None)]   # (the nodes, the unions chosen, the place, the list of the union above)
    while todo:
        start, used, place, up = todo.pop()
        if start is None:                             # the end of a union: (None, its mark, what its branches led to, the list above)
            if None not in place:
                flat[used] = tuple(dict.fromkeys(place))
            if up is not None:
                up.extend(place)
            continue
        parts, ids, more = [], set(), list(reversed(start))
        while more:
            node = more.pop()
            if id(node) not in ids:
                ids.add(id(node))
                parts.append(node)
                steps += says(node).weight
                more.extend(reversed(says(node).join))
        if steps > LIMIT_VALUES:
            raise _document_stop("walk", path[id(start[0])] if path else (), "the allOf, anyOf, oneOf and $ref of the"
                                 " schema combine into more values than the server reads: use fewer")
        core = [node for node in parts if says(node).core]
        mark = (frozenset(id(node) for node in core), used)
        first = mark not in seen
        if mark in place.met or not (first or place.met):
            if up is not None:                        # what it leads to is the union above's too; None: not known (it is being walked)
                up.extend(flat.get(mark, (None,)))
            continue
        place.met.add(mark)
        seen.add(mark)
        if mark in flat and not first:
            steps += len(flat[mark]) >> 4
            for value in flat[mark]:
                if value == mark or value not in place.met:
                    place.met.add(value)
                    yield cores[value], value, place
            up.extend(flat[mark])
            continue
        below = []                                    # the values below this one: each node's own, then the joined
        for node in core if first else ():
            if id(node) not in opened:
                opened.add(id(node))
                below.extend(((kid,), frozenset(), _Place(), None) for kid in says(node).kids.values())
        owners = [says(node).kids for node in core if says(node).kids] if first else ()
        if len(owners) > 1:                           # what two of them say of one step is one value
            steps += sum(len(kids) for kids in owners)
            for step in dict.fromkeys(step for kids in owners for step in kids):
                rest = (("additionalProperties",) if step[0] == "properties" else
                        ("items",) if step[0] == "prefixItems" else None)     # what the other says of a step it lacks
                subs = tuple(kids[step] if step in kids else kids[rest] for kids in owners if step in kids or rest in kids)
                if len(subs) > 1:
                    below.append((subs, frozenset(), _Place(), None))
        todo.extend(reversed(below))
        choice = next(((node, alt) for node in core for alt in says(node).alts if alt[0] not in used), None)
        if choice is None:
            flat[mark], cores[mark] = (mark,), core
            if up is not None:
                up.append(mark)
            yield core, mark, place
            continue
        if place.union is None:
            place.union = (choice[0], choice[1][2])
        used = used | {choice[1][0]}
        if not any(says(node).plain or any(alt[0] not in used for alt in says(node).alts) for node in core):
            core, used = [], frozenset()              # nothing is said but this union: each branch is a value of its own
        led = []
        todo.append((None, mark, led, up))
        todo.extend((tuple(core) + ((branch,) if branch is not None else ()), used, place, led) for branch in reversed(choice[1][1]))


def _string(core, says):
    """The counted string of a value -> (its key, the characters it counts, the node and the keyword to name in a
    refusal); the key is None when the value is no string or nothing of it is counted. The key is what tells two
    of the library's string expressions apart: (minLength, maxLength or None, the patterns, the formats), the
    largest minLength and the smallest maxLength of the nodes, as the library intersects them."""
    lo, hi, patterns, formats, at = 0, None, {}, set(), {}
    for node in core:
        s = says(node)
        if not s.string:
            return None, 0, None
        if s.lo > lo:
            lo = s.lo
            at["minLength"] = node
        if s.hi is not None and (hi is None or s.hi < hi):
            hi = s.hi
            at["maxLength"] = node
        if s.pattern is not None:
            patterns[s.pattern] = s.count
            if s.count:
                at.setdefault("pattern", node)
        if s.format is not None:
            formats.add(s.format)
    cost = hi if hi is not None else lo + sum(patterns.values())
    if not cost:
        return None, 0, None
    keyword = "maxLength" if hi is not None else "minLength" if lo else "pattern"
    return (lo, hi, tuple(sorted(patterns)), tuple(sorted(formats))), cost, (at[keyword], keyword)


def _exclusive(core, says):
    """Departure f -> (the node, the keyword) of an excluded bound the library does not hold, or None. Measured:
    {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5} lets the reply 0
    complete. The shape, from a sweep of 1,087 ranges: the excluded lower bound is an integer N >= 0 and the upper
    bound (either kind) is below N + 1; mirrored, the excluded upper bound is an integer M <= 0 and the lower bound
    is above M - 1 (-0 is written for 0). (0, 1], (3, 4) and every integer type are right. The bounds are those of
    the value: in two allOf branches, beside a `$ref`, or one in an anyOf branch they fail the same way."""
    lo = hi = above = under = at_above = at_under = None
    for node in core:
        s = says(node)
        if not s.number:
            return None
        if s.least is not None and (lo is None or s.least > lo):
            lo = s.least
        if s.most is not None and (hi is None or s.most < hi):
            hi = s.most
        if s.above is not None and (above is None or s.above > above):
            above, at_above = s.above, node
        if s.under is not None and (under is None or s.under < under):
            under, at_under = s.under, node
    if above is not None and (lo is None or above >= lo) and above >= 0 and above == math.floor(above):
        top = under if hi is None else hi if under is None else min(hi, under)
        if top is not None and top < above + 1:
            return at_above, "exclusiveMinimum"
    if under is not None and (hi is None or under <= hi) and under <= 0 and under == math.floor(under):
        bottom = above if lo is None else lo if above is None else max(lo, above)
        if bottom is not None and bottom > under - 1:
            return at_under, "exclusiveMaximum"
    return None


def _optionals(core, says):
    """Departures d and g (contract 11.2 d, 12.3 a) -> (how many optional properties the value's object has: declared
    in `properties`, not in `required`; the first node with `properties`, to name in a refusal). 0 for a value that
    cannot be an object. The properties and the required names of the nodes are added up, as the library adds them.
    Measured with one object of n properties: 236 optional integers (240 booleans, 501 strings) and the
    mask after the first value fails, whatever the reply writes; 1,000 required properties are fine."""
    told = []
    for node in core:
        s = says(node)
        if not s.object:
            return 0, None
        if s.names is not None or s.need:
            told.append(node)
    first = next((node for node in told if says(node).names is not None), None)
    if first is None:
        return 0, None
    if len(told) == 1:
        return says(first).free, first
    names, need = set(), set()
    for node in told:
        names.update(says(node).names or ())
        need.update(says(node).need)
    return len(names - need), first


def _scalar(v):
    """a JSON scalar as a key that tells two values apart as JSON does (true is not 1, 1 and 1.0 are one number);
    None for an array or an object"""
    if v is None:
        return ("null",)
    if isinstance(v, bool):
        return ("boolean", v)
    if isinstance(v, (int, float)):
        return ("number", v)
    return ("string", v) if isinstance(v, str) else None


def _tag(core, says):
    """Departure g's exception (contract 14.2 b) -> (the key the value's object writes first, the scalar its const
    gives that key, as _scalar) when the object can be told apart by it, else None. It can when one node declares the
    object's `properties` and closes them (additionalProperties false, no patternProperties: an open object may
    write another key first), the first of those properties is required (by any of the nodes), and that property's
    schema or a node it joins (allOf, $ref) has a `const`, or an `enum` of one value, that is a scalar (two that
    differ: None). The library writes an object's properties in their order (the client's for an answer; the tool
    side sorts a value's keys first, so there the first is the first by code point), so once that key's value is
    written only the objects with that scalar are left to the parser."""
    owner, need = None, set()
    for node in core:
        s = says(node)
        need.update(s.need)
        if s.names is not None:
            if owner is not None:
                return None                       # two nodes' properties: the order they are written in is not read here
            owner = node
    if owner is None or owner.get("additionalProperties") is not False or "patternProperties" in owner:
        return None
    first = next(iter(says(owner).names))
    sub = says(owner).names[first]
    if first not in need or not isinstance(sub, dict):
        return None
    found, todo, seen = None, [sub], set()
    while todo:
        node = todo.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        data = [node["const"]] if "const" in node else []
        if isinstance(node.get("enum"), list) and len(node["enum"]) == 1:
            data.append(node["enum"][0])
        for v in data:
            v = _scalar(v)
            if v is None or (found is not None and v != found):
                return None
            found = v
        todo.extend(says(node).join)
    return None if found is None else (first, found)


def _deep(core, says):
    """Departure h (contract 12.3 b) -> (how many arrays and objects the value's `enum` / `const` let it be, the node
    and the keyword to name in a refusal). The library intersects the nodes' data: no more than the smallest of
    them holds, and nothing of a kind that a `type` among the nodes shuts out (a type of string beside an enum of
    1,000 arrays and three strings completed)."""
    array, obj, best = True, True, None
    for node in core:
        s = says(node)
        array, obj = array and s.array, obj and s.object
        if s.deep is not None and (best is None or sum(s.deep) < sum(says(best).deep)):
            best = node
    if best is None:
        return 0, None
    arrays, objects = says(best).deep
    return (arrays if array else 0) + (objects if obj else 0), (best, "const" if "const" in best else "enum")


def _stringy(node):
    """Whether a node's `type` lets its value be a string"""
    kind = node.get("type")
    return not ((isinstance(kind, str) and kind != "string") or (isinstance(kind, list) and "string" not in kind))


def _control(st):
    """Departure e, every node in the order checked: a string inside `const` / `enum` data, or the `pattern` of a
    node that can be a string, that needs a character no reply can write (_cannot, _pattern). Keys of data are not
    looked at: the library writes a key with its \\u escape (measured)."""
    told = ("a control character JSON has no short escape for (U+0000 to U+0007, U+000B, U+000E to U+001F, U+007F),"
            " which llguidance would leave out of the reply: take it out")
    for node, path in st.nodes:
        for k in ("const", "enum"):
            hit = _find(node[k], _unwritable) if k in node else None
            if hit:
                raise _Stop("control", k, path + (k,) + hit[0], "the string holds " + told)
        p = node.get("pattern")
        if isinstance(p, str) and _pattern(p)[1] and _stringy(node):
            raise _Stop("control", "pattern", path + ("pattern",), "names, as a character of its own, " + told)


def _unanchored(st):
    """Departure i (contract 12.3 c), every node in the order checked: the `pattern` of a node that can be a string
    does not begin with `^` and counts more than LIMIT_PATTERN_COUNT characters (_pattern: all its {n} repetitions
    together, as the budget counts them). The library looks for such a pattern from every character of the string
    on, and its lexer keeps a state for every way the count can stand. Measured over 6,000 random
    characters: `a.{17}$` completed, `a.{18}$` died at byte 5,196 and `a.{20}$` at byte 2,135 ("too many states"),
    and `a.{10}.{10}$`, `a(.{5}){4}$` and `^c|a.{20}$` died exactly where `a.{20}$` did; `x{3000}` died at byte 2,940
    ("too many expressions constructed"). With `^` the same counts are the budget's (departure b)."""
    for node, path in st.nodes:
        p = node.get("pattern")
        if isinstance(p, str) and _stringy(node):
            count, _, anchored = _pattern(p)
            if count > LIMIT_PATTERN_COUNT and not anchored:
                raise _Stop("pattern", "pattern", path + ("pattern",), "does not begin with ^ and counts more than %d"
                            " characters with its {n} repetitions, more than the grammar can look for from every"
                            " character of a string on: begin the pattern with ^ (its count then goes with those of"
                            " minLength and maxLength), or count less" % LIMIT_PATTERN_COUNT)


def _judge(root, st):
    """K3.1's rules on the values of the output (departures d, g, h, f, b), the values in the order met and the
    first hit reported. Departures g and h add up over a place: what the values that one anyOf / oneOf chooses
    between hold together (a value met again at another place counts there too; the rules of one value are asked
    the first time). A place whose values with optional properties are all told apart at their first key (_tag:
    one key, a different scalar each) is not held to g's sum; the value that ends that, once the sum is past
    LIMIT_OPTIONAL_SUM, is where g is refused. The budget of departure b: every different counted string (_string's
    key) uses its count once, and the value that takes the sum past STRING_BUDGET is refused."""
    says = _reader(st.ref)
    known, used, met = set(), 0, {}
    for core, mark, place in _values(root, says, st.path):
        first = mark not in met
        if first:
            optional, node = _optionals(core, says)
            if optional > LIMIT_OPTIONAL:
                raise _Stop("optional", "properties", st.path[id(node)] + ("properties",), "more than %d of the object's"
                            " properties are optional (not in required), more than the grammar can keep apart in one"
                            " object: make some required, or split the object" % LIMIT_OPTIONAL)
            deep, at = _deep(core, says)
            if deep > LIMIT_ENUM_DEEP:
                raise _Stop("enum", at[1], st.path[id(at[0])] + (at[1],), "more than %d of its values are arrays or"
                            " objects, more than the grammar can keep apart at one place: use fewer, or name them by"
                            " strings or numbers" % LIMIT_ENUM_DEEP)
            met[mark] = (optional, deep, _tag(core, says) if optional else None)
        if place.union is not None:
            node, keyword = place.union
            optional, deep, tag = met[mark]
            place.optional += optional
            place.deep += deep
            if optional and place.apart:              # contract 14.2 b: still told apart at the first key?
                if tag is None or tag[1] in place.tags or (place.key is not None and tag[0] != place.key):
                    place.apart = False
                else:
                    place.key = tag[0]
                    place.tags.add(tag[1])
            if place.optional > LIMIT_OPTIONAL_SUM and not place.apart:
                raise _Stop("optional", keyword, st.path[id(node)] + (keyword,), "the objects it chooses between have"
                            " more than %d optional properties in all (not in required), more than the grammar can"
                            " keep apart at one place: make some required, choose between fewer objects, or begin each"
                            " object with the same required key and a const that differs in each"
                            % LIMIT_OPTIONAL_SUM)
            if place.deep > LIMIT_ENUM_DEEP:
                raise _Stop("enum", keyword, st.path[id(node)] + (keyword,), "the const and enum values it chooses"
                            " between hold more than %d arrays or objects in all, more than the grammar can keep apart"
                            " at one place: use fewer, or name them by strings or numbers" % LIMIT_ENUM_DEEP)
        if not first:
            continue
        hit = _exclusive(core, says)
        if hit:
            raise _Stop("exclusive", hit[1], st.path[id(hit[0])] + (hit[1],), "excludes an integer while the other"
                        " bound is less than 1 away, and llguidance would still write that integer: move a bound, or"
                        " bound the value with minimum / maximum")
        key, cost, at = _string(core, says)
        if key is None or key in known:
            continue
        known.add(key)
        used += cost
        if used > STRING_BUDGET:
            raise _Stop("budget", at[1], st.path[id(at[0])] + (at[1],), "the strings with a minLength, a maxLength or"
                        " a counted pattern add up to more than %d characters (every different combination of"
                        " minLength, maxLength, pattern and format counted once), more than the grammar can count in"
                        " one answer: lower it or leave it out" % STRING_BUDGET)


# ------------------------------------------------------------------------------------------------- for the tool side
def _counted(schema):
    """(key, the nodes that describe it together) of every counted string value of a schema, in the order met"""
    if isinstance(schema, dict):
        says = _reader(_refs(schema))
        try:
            for core, _, _ in _values(schema, says):
                key = _string(core, says)[0]
                if key is not None:
                    yield key, core
        except _Stop as s:
            raise SchemaError("schema", s.rule, s.keyword, s.pointer, s.reason, s.message) from None


def bounded_strings(schema):
    """The counted strings of a schema, each once, in the order met: the keys by which the library tells its counted
    string expressions apart, (minLength, maxLength or None, patterns, formats) of every string VALUE the schema's
    root leads to (a node together with its allOf branches, its `$ref` target and an anyOf / oneOf branch: _values).
    A string is counted when it has a maxLength, a minLength, or a pattern with a counted repetition. The budget of
    one whole grammar is the sum of string_cost over its different keys: STRING_BUDGET characters at most.
    A raw-text bound of the tool side has the key (lo, hi, (), ()).
    Any depth, any value: what is not an object gives []. SchemaError (rule `walk`, field "schema") when the
    schema's combinations pass LIMIT_VALUES."""
    out, known = [], set()
    for key, _ in _counted(schema):
        if key not in known:
            known.add(key)
            out.append(key)
    return out


def patterned(schema):
    """Whether some string VALUE of a schema has a `pattern`, counted or not (the values bounded_strings walks: a
    pattern on a node that cannot be a string, or in a definition no $ref names, is not compiled and does not count).
    tools/k31_gram.py sends a grammar with one without drafts (contract 14.2 c). SchemaError as bounded_strings."""
    if not isinstance(schema, dict):
        return False
    says = _reader(_refs(schema))
    try:
        for core, _, _ in _values(schema, says):
            if any(says(node).pattern is not None for node in core) and all(says(node).string for node in core):
                return True
    except _Stop as s:
        raise SchemaError("schema", s.rule, s.keyword, s.pointer, s.reason, s.message) from None
    return False


def string_cost(key):
    """Characters of the budget one counted string uses (a key of bounded_strings): its maxLength; without one its
    minLength and what its patterns count"""
    lo, hi, patterns, _ = key
    return hi if hi is not None else lo + sum(_pattern(p)[0] for p in patterns)


def string_budget(keys):
    """Characters of the budget a set of counted strings uses: string_cost of every different key, added up"""
    return sum(string_cost(key) for key in set(keys))


def drop_bounds(schema, keys):
    """A deep copy of `schema` in which the strings counted under one of `keys` (as bounded_strings lists them) are
    not counted any more: `minLength`, `maxLength` and a `pattern` that counts are left out of every node that
    takes part in such a string, at schema positions only (a property named maxLength stays). The copy takes
    whatever the schema took and more (the tool side loosens a value with it, tier part)."""
    keys, gone = set(keys), set()
    if keys:
        for key, core in _counted(schema):
            if key in keys:
                gone.update(id(node) for node in core)
    return _copy(schema, lambda node, k, v: id(node) in gone and (
        k in ("minLength", "maxLength") or (k == "pattern" and isinstance(v, str) and _pattern(v)[0] > 0)))


# ------------------------------------------------------------------------------------------------- the check
def _check(schema):
    if schema is True:
        schema = {}
    if not isinstance(schema, dict):
        raise _document_stop("root", (), "the schema must be an object or true, not " + _kind(schema))
    large = _document_stop("size", (), "the schema is larger than 64 KiB as compact JSON")
    if _size(schema, 4 * LIMIT_BYTES) > 4 * LIMIT_BYTES:      # far too large, or a value that holds itself: no copy of it
        raise large
    # the copy the rewrite works on, without the old drafts' marks (a) and a propertyNames that says nothing (j); the
    # client's value is not touched
    work = strip_markers(schema)
    if _size(work) > LIMIT_BYTES:
        raise large
    _document(work)
    if "x-guidance" in work:
        raise _Stop("x-guidance", "x-guidance", ("x-guidance",), "the server sets it (lenient, the escapes and the"
                    " whitespace are fixed)")
    st = _State()
    _keep_open(work, st)
    for node, path, base in _walk(work, (), (work, ()), st.seen):
        _node(node, path, base, st)
    done = 0
    while done < len(st.targets):                 # stage 3; a target's own $ref may add to the list
        target, path, base = st.targets[done]
        done += 1
        if isinstance(target, dict):
            for node, at, under in _walk(target, path, base, st.seen):
                _node(node, at, under, st)
    if st.multiples:
        _multiples(work, st)
    _chain(work, st)
    _control(st)
    _unanchored(st)
    _judge(work, st)
    out = {"x-guidance": dict(XGUIDANCE)}
    out.update(work)
    return out


def check(schema, param="response_format"):
    """The rewritten schema the grammar is made from (a new dict: `x-guidance` first, then the client's keys in the
    client's order, objects closed), or SchemaError. `param` is the request's field the message starts with.
    `schema` is the parsed value (True = any JSON value); json_object is check({"type": "object"}).
    The grammar's text is compact() of the result."""
    try:
        return _check(schema)
    except _Stop as s:
        raise SchemaError(param, s.rule, s.keyword, s.pointer, s.reason, s.message) from None
    except RecursionError:                        # not reachable through the walks above; a 400 rather than a 500
        text = "the schema nests objects and arrays deeper than %d levels" % LIMIT_DEPTH
        raise SchemaError(param, "depth", None, "", text, text) from None


def main(argv):
    with (open(argv[1], "rb") if len(argv) > 1 else sys.stdin.buffer) as f:
        schema = json.loads(f.read())
    try:
        print(compact(check(schema)))
    except SchemaError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
