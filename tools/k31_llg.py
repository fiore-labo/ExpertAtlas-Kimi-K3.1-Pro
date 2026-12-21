#!/usr/bin/env python3
"""k31_llg.py: the grammar library on the front's side.

A reply that must follow a JSON schema or a tool's declaration is held to it by a grammar: a Lark text the front writes
(tools/k31_gram.py) and the engine enforces token by token with llguidance 1.9.1 (host/gram.h, the same
libllguidance.so as the GLM-5.3 engine). This module is what the front needs of that library:

  Tok          the model's tokenizer as the grammar code sees it: the control ids, a token's bytes, and text =
               the ids the model's encoder gives for one ordinary text segment (the frame tags are written as these
               ids, so that only the encoder's own spelling of a tag passes)
  vocab_table  the vocabulary table (magic "KVT1"): the engine knows token ids only, so the front sends it every
               token's bytes once; both sides hand exactly these bytes to the library, so both get the same masks
  fnv64        FNV-1a 64, the table's hash (the engine answers with the hash of the table it uses)
  Lib, Matcher the library through ctypes (the C API of llguidance.h); anything but version 1.9.1 is refused
  Checker      compiles a grammar text in a child process before the front submits a job. The library can end the
               whole process on some schemas (a stack overflow in its compile: a chain of 1,200 definitions is
               enough on an 8 MiB stack); in a child that costs one restart, in the front it would cut every open
               stream. The child compiles on a thread with a 64 MiB stack, the same size as the engine's compile
               thread, so a text that passes here does not overflow there. (64 MiB does not end the matter: chains
               of 8,000 and more definitions, texts of 390 KB and more, overflow it too)
               check = the compile and the first mask; walk = that and id sequences fed mask by mask (probes
               of values the library compiles and then fails on). Both within CHECK_S seconds: the engine has no
               limit of its own for a compile, so what the checker takes in that time is the limit

The library is given GLM's approximate tokenizer: the raw bytes of every token, a control token as byte 0xFF + its
name, no tokenize function. It then never forces a token and never needs the BPE rules.

Standard library + ctypes only (the front's rule). tiktoken is imported inside Tok.from_dir alone (tests and tools;
the front already holds an Encoding: Tok.from_encoding). The llguidance Python package is never imported.
Not thread-safe per object: one thread at a time on a Matcher; Checker.check takes a lock (one request at a time).

The contract (table format, constants):

  python3 tools/k31_llg.py table --tok DIR [--out FILE] [--lib PATH]    the table of a tokenizer directory: its size and
                                                                        hash, the file for host tests, the library's version
"""
import ctypes, fcntl, os, re, select, signal, struct, subprocess, sys, threading, time

LLG_VERSION = (1 << 16) | (9 << 8) | 1      # the one library version accepted: llguidance 1.9.1 (host/gram.h K31_GRAM_VERSION)
TEXT_MAX = 512 * 1024                       # a grammar text's bytes at most (UTF-8, no NUL)
TABLE_MAX = 8 * 1024 * 1024                 # a vocabulary table's bytes at most
TABLE_DUPS = 1024                           # a table's ids that repeat an earlier id's bytes, at most (host/gram.h K31_GRAM_TABLE_DUPS)
N_VOCAB = 163840                            # the engine's vocabulary (include/k31.h K31_VOCAB): a table has exactly this many tokens
TOK_END = 163586                            # <|end_of_msg|>, a table's end token (host/gram.h K31_TOK_END)
STACK_BYTES = 64 * 1024 * 1024              # the compile thread's stack, as the engine's (host/gram.h K31_GRAM_STACK)
VT_MAGIC, VT_VERSION = 0x3154564B, 1        # "KVT1"
VT_HEAD = struct.Struct("<8I")              # k31_vt_head: magic, version, n_vocab, tok_eos, n_bytes, rsv[3]
N_SPECIAL = 256                             # the special ids after the BPE tokens (tokenization_kimi.py num_reserved_special_tokens)

# the model's split pattern (tokenization_kimi.py TikTokenTokenizer.pat_str), for Tok.from_dir; tests/gram/test_llg.py
# compares it with the model's file
PAT_STR = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
CHUNK_CHARS = 400000      # the model's encoder takes a text in pieces of this many characters ...
RUN_CHARS = 25000         # ... and cuts a piece where a run of whitespace, or of anything else, grows past this
RETRY_S = 10.0            # a checker child that could not start is not tried again for this long
# One text's seconds in the checker, send to answer. The engine compiles a text the
# checker took on every rank, with no limit and no cancel (the library has none), and no lane makes a step meanwhile:
# so this budget is what one new text may stall all lanes. Measured: 100 tools (110 KB) 0.02 s, 9,000 tools
# (390 KB) 0.17 s; a %json object of 450 patternProperties (17 KB) 9.5 s, of 500 more than 15 s
CHECK_S = 1.0


class LibError(Exception):
    """the library cannot be used: no file, a missing symbol, another version, a table it does not take, a checker
    process that does not start. The feature is then off; it says nothing about a grammar"""


class GrammarError(Exception):
    """the library (or a limit of the contract) refuses this grammar text; str() is the library's message"""


def brief(message, limit=300):
    """the first line of a library message. After it the library repeats the grammar line it stopped in, and with a
    %json schema that line is the whole schema (hundreds of KB): cut it before a log line or an answer to a client"""
    line = message.split("\n", 1)[0].strip()
    return line if len(line) <= limit else line[:limit - 3] + "..."


# -------------------------------------------------------------------------------------------------------- tokenizer
def _pieces(s):
    """a text of more than RUN_CHARS characters as the model's encoder cuts it before the BPE (tokenization_kimi.py
    _split_whitespaces_or_nonwhitespaces): a new piece starts at the character that would make a run of whitespace, or
    a run of non-whitespace, longer than RUN_CHARS. The cut can change the tokens around it, so it is made here too"""
    out, start, run, space = [], 0, 0, s[:1].isspace()
    for i, ch in enumerate(s):
        sp = ch.isspace()
        if sp != space:
            space, run = sp, 1
        else:
            run += 1
            if run > RUN_CHARS:
                out.append(s[start:i])
                start, run = i, 1
    out.append(s[start:])
    return out


class Tok:
    """What the grammar code needs from the model's tokenizer. enc: a tiktoken Encoding (only n_vocab, encode and
    decode_single_token_bytes are used); special: name -> id of the special tokens (the tokenizer's special_tokens: the
    256 ids after the BPE tokens, the unnamed ones as <|reserved_token_N|>).
    Ids below n_base (the lowest special id) are ordinary tokens, ids from n_base up are special."""

    def __init__(self, enc, special):
        self.enc = enc
        self.n_vocab = int(enc.n_vocab)
        self.special = {str(n): int(i) for n, i in special.items()}
        self._name = {i: n for n, i in self.special.items()}
        if len(self._name) != len(self.special):
            raise ValueError("two special tokens share an id")
        for n in ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>", "[EOS]"):
            if n not in self.special:
                raise ValueError("the tokenizer has no special token %s" % n)
        self.OPEN, self.CLOSE, self.SEP = self.special["<|open|>"], self.special["<|close|>"], self.special["<|sep|>"]
        self.END, self.EOS = self.special["<|end_of_msg|>"], self.special["[EOS]"]
        self.n_base = min(self.special.values())
        if not 0 < self.n_base <= max(self.special.values()) < self.n_vocab:
            raise ValueError("special ids outside the vocabulary")

    def token_bytes(self, i):
        """an ordinary token's raw bytes; a special token's name in UTF-8; b"" for a special id without a name"""
        if not 0 <= i < self.n_vocab:
            raise ValueError("no token %r" % (i,))
        if i >= self.n_base:
            return self._name[i].encode("utf-8") if i in self._name else b""
        return self.enc.decode_single_token_bytes(i)

    def text(self, s):
        """the ids of ordinary text, exactly as the model's encoder gives them for ONE text segment
        (tokenization_kimi.py _encode_text_piece, allow_special_tokens False): a control token's name inside the text
        stays ordinary BPE tokens, it never becomes the control id"""
        if len(s) <= RUN_CHARS:      # no cut can fall inside
            return self.enc.encode(s, disallowed_special=())
        out = []
        for a in range(0, len(s), CHUNK_CHARS):
            for piece in _pieces(s[a:a + CHUNK_CHARS]):
                out.extend(self.enc.encode(piece, disallowed_special=()))
        return out

    @classmethod
    def from_encoding(cls, enc, special):
        """from the Encoding the front already holds: Tok.from_encoding(tk.model, tk.special_tokens)"""
        return cls(enc, special)

    @classmethod
    def from_dir(cls, tokdir):
        """from the model's files (tiktoken.model, tokenizer_config.json), built as tokenization_kimi.py builds it.
        Tests and tools; needs the tiktoken package"""
        import base64, json
        import tiktoken
        ranks = {}
        with open(os.path.join(tokdir, "tiktoken.model"), "rb") as f:
            for line in f:
                p = line.split()
                if p:
                    ranks[base64.b64decode(p[0])] = int(p[1])
        with open(os.path.join(tokdir, "tokenizer_config.json"), encoding="utf-8") as f:
            named = {int(i): d["content"] for i, d in json.load(f).get("added_tokens_decoder", {}).items()}
        nb = len(ranks)
        special = {named.get(i, "<|reserved_token_%d|>" % i): i for i in range(nb, nb + N_SPECIAL)}
        enc = tiktoken.Encoding(name="tiktoken.model", pat_str=PAT_STR, mergeable_ranks=ranks, special_tokens=special)
        return cls(enc, special)


# ------------------------------------------------------------------------------------------------- vocabulary table
def vocab_table(tok):
    """the vocabulary table (contract section 4), little-endian, no padding:
        k31_vt_head { u32 magic "KVT1", version 1, n_vocab, tok_eos, n_bytes, rsv[3] = 0 }      32 bytes
        u32 lens[n_vocab]; u8 bytes[n_bytes]                                                    in id order
    A token's bytes are what the library gets: an ordinary token = its raw bytes, a special token with a name = byte
    0xFF then the name, a special id without a name = nothing. tok_eos is <|end_of_msg|>, never [EOS]."""
    parts = []
    for i in range(tok.n_vocab):
        b = tok.token_bytes(i)
        parts.append(b"\xff" + b if b and i >= tok.n_base else b)
    data = b"".join(parts)
    out = VT_HEAD.pack(VT_MAGIC, VT_VERSION, tok.n_vocab, tok.END, len(data), 0, 0, 0) + \
        struct.pack("<%dI" % tok.n_vocab, *map(len, parts)) + data
    if len(out) > TABLE_MAX:
        raise ValueError("the vocabulary table is larger than 8 MiB")
    return out


def table_parts(table):
    """a table's (n_vocab, tok_eos, lens, bytes); LibError if it is not one. The checks are the engine's, every one
    of host/gram.cpp gram_table and in its order: a table the engine would refuse is
    refused here, before the front sends it to the ranks"""
    n = len(table)
    if n < VT_HEAD.size:
        raise LibError("vocabulary table: %d bytes, less than its head" % n)
    if n > TABLE_MAX:
        raise LibError("vocabulary table: %d bytes, over %d" % (n, TABLE_MAX))
    magic, version, n_vocab, tok_eos, n_bytes, r0, r1, r2 = VT_HEAD.unpack_from(table)
    if magic != VT_MAGIC:
        raise LibError("vocabulary table: magic 0x%08x, not KVT1" % magic)
    if version != VT_VERSION:
        raise LibError("vocabulary table: version %d, not %d" % (version, VT_VERSION))
    if n_vocab != N_VOCAB:
        raise LibError("vocabulary table: %d tokens, the engine has %d" % (n_vocab, N_VOCAB))
    if tok_eos != TOK_END:
        raise LibError("vocabulary table: end token %d, not %d" % (tok_eos, TOK_END))
    if r0 | r1 | r2:
        raise LibError("vocabulary table: reserved words are not 0")
    off = VT_HEAD.size + 4 * n_vocab
    if off + n_bytes != n:
        raise LibError("vocabulary table: %d bytes, its head says %d" % (n, off + n_bytes))
    lens = struct.unpack_from("<%dI" % n_vocab, table, VT_HEAD.size)
    if sum(lens) != n_bytes:
        raise LibError("vocabulary table: the lens sum to %d, n_bytes is %d" % (sum(lens), n_bytes))
    data = bytes(table[off:])
    # ids that repeat an earlier id's bytes: the library's tokenizer build is quadratic in them (gram_table has the
    # times). Ids of zero bytes are not counted, as there
    first, dups, pair, at = {}, 0, None, 0
    for i, k in enumerate(lens):
        if k:
            j = first.setdefault(data[at:at + k], i)
            if j != i:
                dups += 1
                pair = pair or (j, i)
            at += k
    if dups > TABLE_DUPS:
        raise LibError("vocabulary table: %d ids repeat the bytes of an earlier id (ids %d and %d are the first such pair), %d at most" % (
            dups, pair[0], pair[1], TABLE_DUPS))
    return n_vocab, tok_eos, lens, data


def fnv64(b):
    """FNV-1a 64 (contract section 3), as host/gram.h gram_fnv"""
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def lib_path():
    """the library file: env K31_LLG_LIB, else libllguidance.so in ../bin of this file (the package: the engine's
    binary is there, and the engine looks beside its binary), else beside this file when it is there. When neither
    file is there the answer is the first place
"""
    p = os.environ.get("K31_LLG_LIB")
    if p:
        return p
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(os.path.dirname(here), "bin", "libllguidance.so")
    beside = os.path.join(here, "libllguidance.so")
    return beside if not os.path.isfile(p) and os.path.isfile(beside) else p


# ------------------------------------------------------------------------------------------------- the C API (ctypes)
class _Limits(ctypes.Structure):        # LlgParserLimits
    _fields_ = [("max_items_in_row", ctypes.c_size_t), ("initial_lexer_fuel", ctypes.c_uint64),
                ("step_lexer_fuel", ctypes.c_uint64), ("step_max_items", ctypes.c_size_t),
                ("max_lexer_states", ctypes.c_size_t), ("max_grammar_size", ctypes.c_size_t),
                ("precompute_large_lexemes", ctypes.c_bool), ("verbose_errors", ctypes.c_bool)]


class _Init(ctypes.Structure):          # LlgConstraintInit
    _fields_ = [("tokenizer", ctypes.c_void_p), ("log_buffer_level", ctypes.c_uint32),
                ("log_stderr_level", ctypes.c_uint32), ("ff_tokens_ok", ctypes.c_bool),
                ("backtrack_ok", ctypes.c_bool), ("limits", _Limits)]


class _TokInit(ctypes.Structure):       # LlgTokenizerInitV2
    _fields_ = [("struct_size", ctypes.c_size_t), ("vocab_size", ctypes.c_uint32), ("tok_eos", ctypes.c_uint32),
                ("token_lens", ctypes.POINTER(ctypes.c_uint32)), ("token_bytes", ctypes.c_char_p),
                ("tokenizer_json", ctypes.c_char_p), ("tokenize_assumes_string", ctypes.c_bool),
                ("tokenize_fn", ctypes.c_void_p), ("use_approximate_greedy_tokenize_fn", ctypes.c_bool),
                ("tokenize_user_data", ctypes.c_void_p), ("slices", ctypes.c_void_p),
                ("tok_eos_extra", ctypes.POINTER(ctypes.c_uint32)), ("tok_eos_extra_count", ctypes.c_uint32)]


_VP, _U32, _SZ, _I32, _STR = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_int32, ctypes.c_char_p
_SIG = {"llg_get_version": (_STR, []),
        "llg_new_tokenizer_v2": (_VP, [ctypes.POINTER(_TokInit), ctypes.c_char_p, _SZ]),
        "llg_free_tokenizer": (None, [_VP]),
        "llg_constraint_init_set_defaults": (None, [ctypes.POINTER(_Init), _VP]),
        "llg_new_matcher": (_VP, [ctypes.POINTER(_Init), _STR, _STR]),
        "llg_free_matcher": (None, [_VP]),
        "llg_clone_matcher": (_VP, [_VP]),
        "llg_matcher_get_error": (_STR, [_VP]),
        "llg_matcher_is_error": (ctypes.c_bool, [_VP]),
        "llg_matcher_get_mask_byte_size": (_SZ, [_VP]),
        "llg_matcher_compute_mask_into": (_I32, [_VP, _VP, _SZ]),
        "llg_matcher_consume_token": (_I32, [_VP, _U32]),
        "llg_matcher_validate_tokens": (_I32, [_VP, ctypes.POINTER(_U32), _SZ]),
        "llg_matcher_rollback": (_I32, [_VP, _SZ]),
        "llg_matcher_is_accepting": (ctypes.c_bool, [_VP]),
        "llg_matcher_is_stopped": (ctypes.c_bool, [_VP])}


def parse_version(text):
    """major << 16 | minor << 8 | patch from llg_get_version()'s text ("llguidance@1.9.1 derivre@0.3.13"); 0 unknown"""
    m = re.search(r"llguidance@(\d+)\.(\d+)\.(\d+)(?=\s|$)", text or "")
    if not m:
        return 0
    a, b, c = (int(x) for x in m.groups())
    return (a << 16) | (b << 8) | c if a < 32768 and b < 256 and c < 256 else 0


def _text_bytes(text):
    """a grammar text as the bytes the library gets; GrammarError for what the contract does not carry"""
    if isinstance(text, str):
        try:
            text = text.encode("utf-8")
        except UnicodeEncodeError:
            raise GrammarError("the grammar text is not valid Unicode (a lone surrogate)") from None
    else:
        text = bytes(text)
        try:
            text.decode("utf-8")
        except UnicodeDecodeError:
            raise GrammarError("the grammar text is not valid UTF-8") from None
    if len(text) > TEXT_MAX:
        raise GrammarError("the grammar text is larger than 512 KiB")
    if b"\0" in text:
        raise GrammarError("the grammar text holds a NUL byte")
    return text


class Lib:
    """The library through its C API. Opens the file, refuses any version but 1.9.1 and builds the approximate
    tokenizer from the vocabulary table (not from a Tok): the engine has nothing but the table, and both must hand the
    library the same bytes. Raises LibError.
    matcher() compiles on the calling thread: a text that has not been through a Checker can end this process."""

    def __init__(self, path, table, _version_text=None):      # _version_text: tests only, judged in place of the library's own
        self.path, self._tok, self._L = path, None, None
        self._n_open, self._closing, self._count = 0, False, threading.Lock()
        if not os.path.isfile(path):
            raise LibError("no library file %s" % path)
        try:
            L = ctypes.CDLL(os.path.abspath(path))
        except OSError as e:
            raise LibError("cannot open %s: %s" % (path, e)) from None
        for name, (res, args) in _SIG.items():
            try:
                f = getattr(L, name)
            except AttributeError:
                raise LibError("%s has no %s" % (path, name)) from None
            f.restype, f.argtypes = res, args
        v = L.llg_get_version()
        self.version_text = _version_text if _version_text is not None else (v or b"").decode("utf-8", "replace")
        self.version = parse_version(self.version_text)
        if self.version != LLG_VERSION:
            raise LibError("the library is not llguidance 1.9.1 (it says %r)" % self.version_text)
        self.n_vocab, self.tok_eos, lens, data = table_parts(table)
        ti = _TokInit()                       # zeroed: tokenizer_json, tokenize_fn, slices, extra end tokens stay 0
        ti.struct_size, ti.vocab_size, ti.tok_eos = ctypes.sizeof(_TokInit), self.n_vocab, self.tok_eos
        ti.token_lens, ti.token_bytes = (ctypes.c_uint32 * self.n_vocab)(*lens), data      # the library copies them
        ti.tokenize_assumes_string, ti.use_approximate_greedy_tokenize_fn = False, True
        err = ctypes.create_string_buffer(1024)
        t0 = time.perf_counter()
        tk = L.llg_new_tokenizer_v2(ctypes.byref(ti), err, len(err))
        self.build_s = time.perf_counter() - t0      # the tokenizer's build time, for the logs
        if not tk:
            raise LibError("the library does not take the vocabulary table: " + err.value.decode("utf-8", "replace"))
        self._L, self._tok = L, tk
        self._init = _Init()
        L.llg_constraint_init_set_defaults(ctypes.byref(self._init), tk)
        self._init.log_buffer_level = self._init.log_stderr_level = 0      # the contract's compile settings: nothing else changes

    def _compile(self, data):
        """-> (handle, "") or (None, the library's message)"""
        h = self._L.llg_new_matcher(ctypes.byref(self._init), b"lark", data)
        if not h:
            return None, "the library gave no matcher"
        if self._L.llg_matcher_is_error(h):
            e = self._L.llg_matcher_get_error(h)
            self._L.llg_free_matcher(h)
            return None, (e or b"").decode("utf-8", "replace") or "the library refused the grammar"
        return h, ""

    def matcher(self, lark_text):
        """a fresh matcher for the Lark text; GrammarError(the library's message) when it is refused"""
        if self._tok is None or self._closing:
            raise LibError("the library is closed")
        h, msg = self._compile(_text_bytes(lark_text))
        if h is None:
            raise GrammarError(msg)
        return Matcher(self, h)

    def walk(self, lark_text, seqs=()):
        """what a text must stand before it may go to the engine: (True, "") or
        (False, the reason). The text is compiled once. Then the first mask is taken, and each id sequence of seqs is
        fed: every id must be in the mask before it is consumed, and the mask after the last id is taken too. Each
        of these starts on a matcher of its own, as the engine gives a job one (a copy of the compiled matcher,
        which itself is never advanced: host/gram.cpp gram_start).
        Why more than the compile: the library compiles texts whose first mask is an error (a multipleOf the lexer
        has no fuel for, a $ref to itself), and texts that fail some tokens into a reply; in the engine the first
        kind ends the job at its first step, after the thinking was paid for.
        The ids are consumed as given: the end token is not the caller's to send (the engine never feeds a stop id)"""
        try:
            base = self.matcher(lark_text)
        except GrammarError as e:
            return False, str(e)
        try:
            m = base.clone()
            try:
                if m.mask() is None:
                    return False, "the first mask: " + (m.error() or "the library gave none")
            finally:
                m.close()
            for k, ids in enumerate(seqs):
                m = base.clone()
                try:
                    why = _walk(m, ids)
                finally:
                    m.close()
                if why:
                    return False, "sequence %d, %s" % (k, why)
        finally:
            base.close()
        return True, ""

    def check(self, lark_text):
        """the compile and the first mask (walk() without a sequence): (True, "") or (False, the message)"""
        return self.walk(lark_text)

    def _opened(self, d):
        with self._count:
            self._n_open += d
            free = self._closing and self._n_open == 0 and self._tok is not None
            tk, self._tok = (self._tok, None) if free else (None, self._tok)
        if free:
            self._L.llg_free_tokenizer(tk)

    def close(self):
        """frees the tokenizer, once the last matcher is closed (the library forbids it earlier)"""
        self._closing = True
        self._opened(0)

    def __del__(self):      # a Lib dropped without close kept its tokenizer: 58 MB each, measured
        try:
            self.close()
        except Exception:      # the interpreter is going down, or __init__ did not get far
            pass


class Matcher:
    """One grammar's state over the tokens consumed so far. A mask is the engine's K31_GRAM_WORDS words of 32 bits
    (host/gram.h gram_mask): bit (id & 7) of byte (id >> 3), (n_vocab + 1 + 31) / 32 words = 20,484 bytes for K3.1.
    The library writes the first (n_vocab + 31) / 32 of them (llg_matcher_get_mask_byte_size: 20,480 bytes, measured);
    the last word is 0, here as in the engine.
    The rules of use are the engine's (host/gramstep.h): never consume a stop id, nothing once stopped(). At the end
    of a grammar the mask allows <|end_of_msg|> alone, yet consuming it there kills the matcher (measured)."""

    def __init__(self, lib, h):
        self.lib, self._L, self._h = lib, lib._L, h
        self._n_lib = self._L.llg_matcher_get_mask_byte_size(h)      # what the library writes, and the length it insists on
        self.n = max(self._n_lib, 4 * ((lib.n_vocab + 1 + 31) // 32))      # a mask's bytes
        self._buf = ctypes.create_string_buffer(self.n)             # zeroed; the bytes past the library's stay 0
        lib._opened(1)

    def _live(self):
        if self._h is None:
            raise ValueError("the matcher is closed")
        return self._h

    def mask(self):
        """the allowed tokens now, or None on an error (a dead matcher)"""
        return self._buf.raw if self._L.llg_matcher_compute_mask_into(self._live(), self._buf, self._n_lib) == 0 else None

    def consume(self, i):
        """feeds one token; False = refused or an error, and the matcher is dead from then on"""
        if not 0 <= i < self.lib.n_vocab:
            raise ValueError("no token %r" % (i,))
        return self._L.llg_matcher_consume_token(self._live(), i) == 0

    def validate(self, ids):
        """how many of ids could be consumed from here (0 .. len), -1 on an error; the state does not change"""
        if not all(0 <= i < self.lib.n_vocab for i in ids):
            raise ValueError("ids outside the vocabulary")
        a = (ctypes.c_uint32 * len(ids))(*ids)
        return self._L.llg_matcher_validate_tokens(self._live(), a, len(ids))

    def rollback(self, n):
        """undoes the last n consumed tokens. A rollback of more tokens than were consumed ends the matcher: False,
        and it is dead from then on (the library's rule for any failed rollback). ValueError for a negative n: the
        library would read -1 as 2^64 - 1"""
        if n < 0:
            raise ValueError("rollback of %r tokens" % (n,))
        return self._L.llg_matcher_rollback(self._live(), n) == 0

    def stopped(self):
        """the grammar is complete (nothing but <|end_of_msg|> may follow), or the matcher is dead: see error()"""
        return bool(self._L.llg_matcher_is_stopped(self._live()))

    def accepting(self):
        return bool(self._L.llg_matcher_is_accepting(self._live()))

    def error(self):
        """the library's message of a dead matcher, "" while it is alive"""
        if not self._L.llg_matcher_is_error(self._live()):
            return ""
        return (self._L.llg_matcher_get_error(self._h) or b"").decode("utf-8", "replace") or "error"

    def clone(self):
        """a copy at the same state (its cost grows with the tokens consumed; a step uses rollback instead)"""
        h = self._L.llg_clone_matcher(self._live())
        if not h:
            raise LibError("the library gave no copy of the matcher")
        return Matcher(self.lib, h)

    def close(self):
        h, self._h = self._h, None
        if h is not None:
            self._L.llg_free_matcher(h)
            self.lib._opened(-1)

    def __del__(self):
        try:
            self.close()
        except Exception:      # the interpreter is going down
            pass


def _walk(m, ids):
    """ids from a matcher's state on, each one in the mask before it is consumed, then the mask after the last one:
    "" or what failed first"""
    for j, i in enumerate(ids):
        bm = m.mask()
        if bm is None:
            return "the mask before token %d: %s" % (j, m.error() or "the library gave none")
        if not 0 <= i < m.lib.n_vocab:
            return "token %d: no token %d" % (j, i)
        if not (bm[i >> 3] >> (i & 7)) & 1:
            return "token %d (id %d) is not in the mask" % (j, i)
        if not m.consume(i):
            return "token %d (id %d) is in the mask and refused: %s" % (j, i, m.error() or "no message")
    if m.mask() is None:
        return "the mask after its %d tokens: %s" % (len(ids), m.error() or "the library gave none")
    return ""


# ------------------------------------------------------------------------------------------- the checker's process
# Parent and child talk over the child's stdin / stdout. The child reads the table from an inherited descriptor (an
# anonymous file the parent wrote once), builds its Lib and says hello: { i32 status (0 ok, -1 no library),
# u32 bytes } + the version text or the reason. Then, one at a time: request { u32 text bytes, u32 id sequences } + the
# grammar text + for each sequence { u32 ids } and its ids as u32; answer { i32 status (0 accepted, 1 refused),
# u32 bytes } + the reason (Lib.walk's).
_ANSWER = struct.Struct("<iI")
_REQUEST = struct.Struct("<II")


class _Late(Exception):
    pass


class _Dead(Exception):
    pass


def _wait(fd, event, left):
    p = select.poll()      # not select(): the front may hold more than 1,024 descriptors
    p.register(fd, event)
    return bool(p.poll(max(left, 0.0) * 1000.0))


def _memfd():
    """an anonymous file in memory, as a descriptor above 2"""
    if not hasattr(os, "memfd_create"):
        raise OSError("this Python has no os.memfd_create")
    fd = os.memfd_create("k31_vocab_table")
    if fd > 2:
        return fd
    try:      # a front started with descriptor 0 closed gets 0 here
        return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
    finally:
        os.close(fd)


def _tmpfd():
    """an unlinked temporary file, as a descriptor above 2"""
    import tempfile
    with tempfile.TemporaryFile() as f:
        return fcntl.fcntl(f.fileno(), fcntl.F_DUPFD_CLOEXEC, 3)


class Checker:
    """Compiles grammar texts in a child process, so that a crash of the library cannot take the front down.
    The child starts at the first check() (a front that never checks pays nothing), is started with close_fds (it
    holds none of the front's sockets), builds its own Lib from the table and compiles every text on a thread with a
    64 MiB stack. One request at a time. Results are not cached here.
    A child that does not answer within `timeout` seconds is killed and replaced, and the answer is
    (False, "timeout"). A child that dies with a text in flight (SIGSEGV, abort) is replaced and the text is asked
    once more: if the second child dies of it too the answer is (False, "crashed"). A child that cannot make its Lib
    raises LibError: the feature is off, the text is not at fault (and for RETRY_S seconds no new child is tried: the
    same LibError at once)."""

    def __init__(self, path, table, timeout=CHECK_S, start_timeout=60.0, stack=STACK_BYTES, _version_text=None):
        self.path, self.table, self.timeout, self.start_timeout, self.stack = path, table, timeout, start_timeout, stack
        self._version_text = _version_text      # tests only (Lib)
        self._lock = threading.Lock()
        self._p, self._ready, self._closed, self._tfd = None, False, False, None
        self._broken, self.retry_s = None, RETRY_S      # (message, when) of a start that failed
        self.pid = None                         # the child now (None: none yet)
        self.version, self.version_text = 0, ""      # the child's library, known after the first start
        self.starts = self.crashes = self.timeouts = 0      # children started; answers "crashed"; answers "timeout"
        self.last_exit = None                   # the exit code of the last child that died (-11 = SIGSEGV, -6 = SIGABRT)

    # -- the child's life
    def _table_fd(self):
        """the table where every child can read it by itself (a restart does not wait for the front): in a memfd,
        else in an unlinked temporary file
 . The child gets the descriptor under its own number and its 0 - 2 are the
        pipes, so the number is above 2. LibError when neither file can be made and written; nothing stays open"""
        why = []
        for make in (_memfd, _tmpfd):
            fd = None
            try:
                fd = make()
                view = memoryview(self.table)
                while view:
                    view = view[os.write(fd, view):]
                return fd
            except OSError as e:
                why.append("%s: %s" % (make.__name__.lstrip("_"), e))
                if fd is not None:
                    os.close(fd)
        raise LibError("cannot keep the vocabulary table for the checker process (%s)" % "; ".join(why))

    def _spawn(self):
        if self._tfd is None:
            self._tfd = self._table_fd()
        args = [sys.executable or "python3", "-B", os.path.abspath(__file__), "--checker-child", os.path.abspath(self.path),
                str(self._tfd), str(len(self.table)), str(self.stack)]
        if self._version_text is not None:
            args.append(self._version_text)
        try:
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, close_fds=True,
                                 pass_fds=(self._tfd,))
        except OSError as e:
            raise LibError("cannot start the checker process: %s" % e) from None
        os.set_blocking(p.stdin.fileno(), False)
        os.set_blocking(p.stdout.fileno(), False)
        self._p, self._ready, self.pid = p, False, p.pid
        self.starts += 1

    def _end(self, kill):
        """the child is gone after this; its exit code"""
        p, self._p, self._ready, self.pid = self._p, None, False, None
        if p is None:
            return None
        if kill:
            p.kill()
        try:
            p.wait(timeout=5.0)
        except subprocess.TimeoutExpired:      # it closed its pipe and lives on
            p.kill()
            p.wait()
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except OSError:
                pass
        self.last_exit = p.returncode
        return p.returncode

    def _send(self, data, deadline):
        fd, view = self._p.stdin.fileno(), memoryview(data)
        while view:
            left = deadline - time.monotonic()
            if left <= 0 or not _wait(fd, select.POLLOUT, left):
                raise _Late()
            try:
                view = view[os.write(fd, view[:65536]):]
            except BlockingIOError:
                pass
            except OSError:
                raise _Dead() from None

    def _recv(self, n, deadline):
        fd, buf = self._p.stdout.fileno(), bytearray()
        while len(buf) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not _wait(fd, select.POLLIN, left):
                raise _Late()
            try:
                b = os.read(fd, min(n - len(buf), 65536))
            except BlockingIOError:
                continue
            if not b:
                raise _Dead()
            buf += b
        return bytes(buf)

    def _answer(self, deadline):
        status, n = _ANSWER.unpack(self._recv(_ANSWER.size, deadline))
        return status, self._recv(n, deadline).decode("utf-8", "replace")

    def _start(self):
        """a child that has said hello; LibError when it cannot use the library"""
        if self._broken is not None and time.monotonic() - self._broken[1] < self.retry_s:
            raise LibError(self._broken[0])
        try:
            self._hello()
        except LibError as e:
            self._broken = (str(e), time.monotonic())
            raise
        self._broken = None

    def _hello(self):
        if self._p is not None and self._p.poll() is not None:      # it died while idle: no text is at fault
            self._end(False)
        if self._p is None:
            self._spawn()
        if self._ready:
            return
        try:
            status, text = self._answer(time.monotonic() + self.start_timeout)
        except _Late:
            self._end(True)
            raise LibError("the checker process did not start within %g s" % self.start_timeout) from None
        except _Dead:
            raise LibError("the checker process ended while starting (exit code %s)" % self._end(False)) from None
        except BaseException:      # as in _ask: a hello read in part cannot be read on
            self._end(True)
            raise
        if status != 0:
            self._end(False)
            raise LibError(text)
        self._ready, self.version_text, self.version = True, text, parse_version(text)

    def _again(self):
        try:
            self._spawn()      # it builds its tokenizer while the front goes on; the next check reads its hello
        except LibError:
            pass               # the next check says so

    # -- the front's side
    def start(self):
        """starts the child now and waits until it is ready (optional: check() does it); -> the library's version"""
        with self._lock:
            if self._closed:
                raise LibError("the checker is closed")
            self._start()
            return self.version

    def _ask(self, request, timeout):
        """one request and its answer -> (ok, message)"""
        with self._lock:
            if self._closed:
                raise LibError("the checker is closed")
            for second in (False, True):
                self._start()
                deadline = time.monotonic() + timeout
                try:
                    self._send(request, deadline)
                    status, msg = self._answer(deadline)
                except _Late:
                    self._end(True)
                    self.timeouts += 1
                    self._again()
                    return False, "timeout"
                except _Dead:
                    # A child can end for a reason of its own with a text in flight: killed
                    # from outside (an operator, the kernel's memory killer) in its compile, or while idle and not
                    # yet seen dead by _hello's look (the kernel takes 5 - 20 ms to end it). The callers keep a
                    # "crashed" (the schema is a 400, a tool is loosened), so the text is asked of a fresh child,
                    # and the death is the text's only when that one dies too
                    self._end(False)
                    if second:
                        self.crashes += 1
                        self._again()
                        return False, "crashed"
                except BaseException:
                    # anything else that leaves here (a KeyboardInterrupt on the main thread,
                    # a MemoryError) leaves an answer unread: the next request would get it as its own, and a
                    # refused text would pass as accepted. This child cannot be used again
                    self._end(True)
                    raise
                else:
                    return status == 0, msg

    def walk(self, lark_text, seqs, timeout=None):
        """-> (ok, reason): Lib.walk in the child: the compile, the first
        mask, then each id sequence of seqs on a matcher of its own, every id in the mask before it is consumed and
        the mask after the last one taken too. (True, "") all of it holds; (False, the reason) the library's message
        for the compile, "the first mask: ..." or "sequence K, ...". (False, "timeout"): no answer within `timeout`
        seconds (default: the Checker's), the child is killed and replaced; (False, "crashed"): two children in a
        row died of the request. ValueError for a sequence that holds something no u32 carries"""
        try:
            data = _text_bytes(lark_text)
        except GrammarError as e:
            return False, str(e)
        seqs = [tuple(ids) for ids in seqs]
        try:
            tail = b"".join(struct.pack("<%dI" % (len(ids) + 1), len(ids), *ids) for ids in seqs)
        except struct.error:
            raise ValueError("an id sequence holds something that is not a token id") from None
        return self._ask(_REQUEST.pack(len(data), len(seqs)) + data + tail, self.timeout if timeout is None else timeout)

    def check(self, lark_text):
        """-> (ok, message): (True, "") the library compiles the text and gives its first mask (no token consumed);
        (False, the library's message) it refuses the text, or (False, "the first mask: ...") compiles it and has no
        first mask; (False, "crashed") / (False, "timeout") as walk(), of which this is the case without a sequence"""
        return self.walk(lark_text, ())

    def close(self):
        """ends the child (it leaves at the end of its input; killed if it does not within 2 s). No check() after it"""
        with self._lock:
            self._closed = True
            p = self._p
            if p is not None:
                try:
                    p.stdin.close()
                except OSError:
                    pass
                try:
                    p.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
                self._end(p.returncode is None)
            if self._tfd is not None:
                os.close(self._tfd)
                self._tfd = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            if not self._closed:
                self.close()
        except Exception:
            pass


def _read_all(fd, n):
    """n bytes from a blocking descriptor; EOFError at its end"""
    buf = bytearray()
    while len(buf) < n:
        b = os.read(fd, min(n - len(buf), 1 << 20))
        if not b:
            raise EOFError()
        buf += b
    return bytes(buf)


def _child_loop(path, tfd, tn, version_text, out):
    def say(status, text):
        b = text.encode("utf-8", "replace")
        view = memoryview(_ANSWER.pack(status, len(b)) + b)
        while view:
            view = view[os.write(out, view):]

    try:
        table = bytearray()
        while len(table) < tn:      # pread: the descriptor's position is shared with the children before and after
            b = os.pread(tfd, tn - len(table), len(table))
            if not b:
                raise LibError("the vocabulary table ends at %d of %d bytes" % (len(table), tn))
            table += b
        os.close(tfd)
        lib = Lib(path, bytes(table), _version_text=version_text)
    except Exception as e:
        say(-1, str(e) if isinstance(e, LibError) else "%s: %s" % (type(e).__name__, e))
        return 3
    del table
    say(0, lib.version_text)
    while True:
        try:
            n_text, n_seqs = _REQUEST.unpack(_read_all(0, _REQUEST.size))
            data, seqs = _read_all(0, n_text), []
            for _ in range(n_seqs):
                n = struct.unpack("<I", _read_all(0, 4))[0]
                seqs.append(struct.unpack("<%dI" % n, _read_all(0, 4 * n)))
        except EOFError:
            return 0                # the front closed the pipe, or is gone
        ok, msg = lib.walk(data, seqs)
        try:
            say(0 if ok else 1, msg)
        except OSError:
            return 0                # the front is gone


def _child(argv):
    """the checker's child: k31_llg.py --checker-child LIB TABLE_FD TABLE_BYTES STACK_BYTES [VERSION_TEXT]"""
    path, tfd, tn, stack = argv[0], int(argv[1]), int(argv[2]), int(argv[3])
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # a ^C at the front's terminal is the front's to handle
    # A crash here is expected and handled. Not dumpable: the kernel then ends the
    # process at once. Dumpable, it first hands the dead process to the crash handler of core_pattern (a pipe to
    # apport on Ubuntu) whatever the core limit says, and the pipe to the front closes only after that: 1.1 s for
    # every "crashed", with the checker's lock held. The price: no py-spy on the child, its /proc entries are root's
    try:
        ctypes.CDLL(None).prctl(4, ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0))      # PR_SET_DUMPABLE
    except (OSError, AttributeError):
        pass
    try:                                              # where that call is missing: at least no core file
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, ValueError, OSError):
        pass
    out = os.dup(1)
    os.dup2(2, 1)                                     # the pipe carries the answers and nothing else
    rc = [1]

    def run():
        rc[0] = _child_loop(path, tfd, tn, argv[4] if len(argv) > 4 else None, out)

    threading.stack_size(stack)                       # everything the library does here runs on this thread's stack
    t = threading.Thread(target=run, name="k31-llg-check", daemon=True)
    parent = os.getppid()
    t.start()
    while t.is_alive():
        t.join(1.0)
        if os.getppid() != parent:                    # the front died in the middle of a compile: do not outlive it
            os._exit(0)
    return rc[0]


def main(argv):
    if argv[:1] == ["--checker-child"]:
        return _child(argv[1:])
    import argparse
    ap = argparse.ArgumentParser(description="the K3.1 vocabulary table for the grammar library")
    ap.add_argument("cmd", choices=["table"])
    ap.add_argument("--tok", required=True, help="the tokenizer directory (tiktoken.model, tokenizer_config.json)")
    ap.add_argument("--out", help="write the table to this file")
    ap.add_argument("--lib", help="also open this library with the table (default: K31_LLG_LIB, if set)")
    a = ap.parse_args(argv)
    tok = Tok.from_dir(a.tok)
    table = vocab_table(tok)
    print("vocabulary %d (%d ordinary + %d special), end token %d; table %d bytes, FNV-1a 64 0x%016x" % (
        tok.n_vocab, tok.n_base, tok.n_vocab - tok.n_base, tok.END, len(table), fnv64(table)))
    if a.out:
        with open(a.out, "wb") as f:
            f.write(table)
    lib = a.lib or os.environ.get("K31_LLG_LIB")
    if lib:
        L = Lib(lib, table)
        print("%s: %s, version 0x%06x, tokenizer built in %.2f s" % (lib, L.version_text, L.version, L.build_s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
