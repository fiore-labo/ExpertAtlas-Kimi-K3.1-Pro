#!/usr/bin/env python3
"""x3_pack.py: cut whole EXL3 experts
(exllamav3 1.6.6, K = 2..4, codebook mcg) into the TP8 slices for the TP ranks and the Pendant (PEX) nodes of one map.
Bytes are only cut and placed: no GPU, no quantization, nothing is lost. Pure Python (no numpy).

The source (a quantizer's output, e.g. Kimi-K3.1-Pro-EXL3-3bit-v3cal-20261124/experts/): DIR/experts-L??.rank<R>.safetensors,
R = 0..7, the experts E % 8 == R of layer L as whole matrices:
    ...experts.E.w1|w3.trellis I16 [224, 192, 16K]  suh F16 [3584]  svh F16 [3072]  mcg I32 []
    ...experts.E.w2.trellis    I16 [192, 224, 16K]  suh F16 [3072]  svh F16 [3584]  mcg I32 []
The TP8 slice t
    w1 / w3 (output split): trellis[:, 24t:24t+24]   suh whole         svh[384t:384t+384]   mcg
    w2      (input split):  trellis[24t:24t+24]      suh[384t:+384]    svh whole            mcg

  pack --src DIR --map MAP --out OUT --layer L [--K K] [--sums F] [--experts A-B]
      reads DIR's 8 files of layer L one at a time, each whole (its sha256 against F, {file name: sha256}: another one
      stops the layer, nothing of it is kept), and writes
        owner -1 (TP):  OUT/tp<t>/experts<K>/L??/src<R>.safetensors, t = 0..7: rank t's slices of the TP experts with
                        E % 8 == R (no file when R has none in L); the engine reads them through index.tp<t>.x3.json
                        (host/model.cpp, K31_X3=1)
        owner p (PEX):  OUT/pex/p<p>/L??.s<t>.safetensors, t = 0..7: slice t of every expert of L the map gives to slot p
                        (host/pex.cu pex_tables_load reads all 8 of a layer that has one)
      Tensors keep their names (no @tp suffix). In every file the large tensors (trellis, suh, svh) come first, each at a
      64-byte offset of a data section that starts at a multiple of 4096 in the file; the 4-byte mcg scalars follow, packed
      (no holes). OUT/.sha256.json: {file under OUT: sha256 of the whole file as written} (the weights tool sends the files
      without reading them again).
  index --rank T --root ROOT --map MAP [--layers A-B] [--experts A-B] [--K K] [--name x3]
      ROOT/experts<K>/L??/src*.safetensors (headers only: the weights tool's header stubs) -> ROOT/index.tp<T>.<name>.json,
      the overlay host/model.cpp loads with K31_X3=1: every TP expert of the map (within --experts) exactly once with its 12
      tensors of the slice shapes, no Pendant expert, one K
  check --src DIR --map MAP --out OUT --layer L [--experts A-B]
      the 8 slices of every expert of L (from the TP files or its slot's files) joined back and compared with DIR's tensors
      byte for byte; every output file against OUT/.sha256.json; a TP file holds TP experts only, a slot's file its own only
  mkfake --out DIR --K K [--layers 1-2] [--experts 0-15] [--npex 2]
      a small fake source (random bytes with the real shapes, each file with a rows record .json), DIR/fake.map (PEXMAP1:
      slots homed at TP ranks 7, 6, 5, 2, 0, 1, 3, 4; experts E % 4 == 3 to slot (E // 4) % npex, the others TP) and
      DIR/fake.sums.json (the files' sha256)

Exit 1 with a line X3_..._FAILED on any check that does not pass."""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import struct
import sys

D, I, IR, E, TP, LAYERS = 3584, 3072, 384, 896, 8, 93
WN = ("w1", "w2", "w3")
BIG = ("trellis", "suh", "svh")
PARTS = BIG + ("mcg",)
PFX = "language_model.model.layers.{L}.block_sparse_moe.experts.{e}."
SRC = "experts-L{L:02d}.rank{r}.safetensors"
DT = {"trellis": "I16", "suh": "F16", "svh": "F16", "mcg": "I32"}
ES = {"I16": 2, "F16": 2, "I32": 4}
RULE = {"w1": {"trellis": (1, 24), "suh": None, "svh": (0, IR), "mcg": None},
        "w3": {"trellis": (1, 24), "suh": None, "svh": (0, IR), "mcg": None},
        "w2": {"trellis": (0, 24), "suh": (0, IR), "svh": None, "mcg": None}}
FULL = {f"{w}.{p}" for w in WN for p in PARTS}


def die(msg, tag="X3"):
    print(f"{tag}_FAILED {msg}", flush=True)
    sys.exit(1)


def whole_shape(w, part, K):
    if part == "mcg":
        return []
    if w == "w2":
        return {"trellis": [I // 16, D // 16, 16 * K], "suh": [I], "svh": [D]}[part]
    return {"trellis": [D // 16, I // 16, 16 * K], "suh": [D], "svh": [I]}[part]


def slice_shape(w, part, K):
    s = list(whole_shape(w, part, K))
    r = RULE[w][part]
    if r:
        s[r[0]] = r[1]
    return s


def prod(xs):
    n = 1
    for x in xs:
        n *= x
    return n


def nbytes(dt, shape):
    return ES[dt] * prod(shape)


def cut(mv, shape, es, rule, t):
    """slice t of a C-contiguous tensor (bytes-like) along the rule's dim (None: the whole)"""
    if rule is None:
        return mv
    dim, n = rule
    outer, inner = prod(shape[:dim]), es * prod(shape[dim + 1:])
    row, a, b = shape[dim] * inner, n * t * inner, n * (t + 1) * inner
    if outer == 1:
        return mv[a:b]
    return b"".join(mv[o * row + a:o * row + b] for o in range(outer))


def join(slices, shape, es, rule):
    """the inverse of cut over t = 0..7 (None: every slice is the whole)"""
    if rule is None:
        return slices[0] if all(bytes(s) == bytes(slices[0]) for s in slices) else None
    dim, n = rule
    outer, inner = prod(shape[:dim]), es * prod(shape[dim + 1:])
    piece = n * inner
    return b"".join(slices[t][o * piece:(o + 1) * piece] for o in range(outer) for t in range(TP))


def rng(s, lo, hi):
    if not s:
        return lo, hi
    a, _, b = s.partition("-")
    return int(a), int(b or a)


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_map(path):
    with open(path, "rb") as f:
        b = f.read()
    if b[:8] != b"PEXMAP1\0":
        die(f"{path}: not a PEXMAP1 file", "X3_MAP")
    n = struct.unpack("<i", b[8:12])[0]
    if not 1 <= n <= 8 or len(b) != 12 + 4 * n + LAYERS * E:
        die(f"{path}: {n} slots, {len(b)} bytes", "X3_MAP")
    home = list(struct.unpack(f"<{n}i", b[12:12 + 4 * n]))
    ob = b[12 + 4 * n:]
    owner = [[x - 256 if x > 127 else x for x in ob[L * E:(L + 1) * E]] for L in range(LAYERS)]
    return n, home, owner


def drop_cache(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except (OSError, AttributeError):
        pass


# ------------------------------------------------------------------------------------------------ the writer
FILE_SHA = {}      # path -> the whole file's sha256, as written


class Writer:
    """a safetensors file written as its tensors come: ents [(key, dtype, shape)] in the order they are added; the large
    tensors at 64-byte offsets in that order, then the mcg scalars packed at 4 bytes (kept until close: they come
    between the large ones). The header first (all offsets known), the data section at a multiple of 4096"""

    def __init__(self, path, ents, metadata):
        self.path, self.big, self.small = path, [], []
        for k, dt, shp in ents:
            (self.small if k.endswith(".mcg") else self.big).append((k, dt, shp))
        meta, off = {}, 0
        self.begin = {}
        for k, dt, shp in self.big:
            off = (off + 63) & ~63
            n = nbytes(dt, shp)
            meta[k] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + n]}
            self.begin[k] = (off, n)
            off += n
        for k, dt, shp in self.small:
            off = (off + 3) & ~3
            n = nbytes(dt, shp)
            meta[k] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + n]}
            self.begin[k] = (off, n)
            off += n
        meta["__metadata__"] = {k: str(v) for k, v in metadata.items()}
        hb = json.dumps(meta, separators=(",", ":")).encode()
        hb += b" " * ((-(len(hb) + 8)) % 4096)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path + ".tmp", "wb")
        head = struct.pack("<Q", len(hb)) + hb
        self.f.write(head)
        self.sha = hashlib.sha256(head)
        self.pos, self.next, self.held, self.total = 0, 0, {}, off

    def _put(self, b):
        self.f.write(b)
        self.sha.update(b)
        self.pos += len(b)

    def add(self, key, data):
        if key.endswith(".mcg"):
            if key not in self.begin or key in self.held:
                raise ValueError(f"{self.path}: {key} unexpected")
            self.held[key] = bytes(data)
            return
        k, dt, shp = self.big[self.next]
        if k != key:
            raise ValueError(f"{self.path}: tensor order ({key}, want {k})")
        off, n = self.begin[k]
        if len(data) != n:
            raise ValueError(f"{self.path}: {key} {len(data)} bytes (want {n})")
        if off > self.pos:
            self._put(b"\0" * (off - self.pos))
        self._put(data)
        self.next += 1

    def close(self):
        if self.next != len(self.big) or len(self.held) != len(self.small):
            raise ValueError(f"{self.path}: {self.next} of {len(self.big)} tensors, {len(self.held)} of {len(self.small)} scalars")
        for k, _, _ in self.small:
            off, n = self.begin[k]
            if off > self.pos:
                self._put(b"\0" * (off - self.pos))
            if len(self.held[k]) != n:
                raise ValueError(f"{self.path}: {k} {len(self.held[k])} bytes (want {n})")
            self._put(self.held[k])
        self.f.close()
        os.replace(self.path + ".tmp", self.path)
        FILE_SHA[self.path] = self.sha.hexdigest()
        return self.total

    def abort(self):
        try:
            self.f.close()
            os.remove(self.path + ".tmp")
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------ pack
def source_layer(src, L, ea, eb):
    """the 8 files' headers of layer L, checked: [(path, header, data base, experts)], K"""
    out, K = [], None
    for r in range(TP):
        p = os.path.join(src, SRC.format(L=L, r=r))
        if not os.path.exists(p):
            die(f"{p}: missing", "X3_PACK")
        h, base = st_header(p)
        es = sorted({int(k.split(".")[6]) for k in h if k != "__metadata__"})
        want = [e for e in range(r, E, TP) if ea <= e <= eb]
        if es != want:
            die(f"{p}: experts {es[:4]}.. ({len(es)}), want E % 8 == {r} in {ea}-{eb} ({len(want)})", "X3_PACK")
        keys = [k for k in h if k != "__metadata__"]
        if len(keys) != 12 * len(es):
            die(f"{p}: {len(keys)} tensors (want {12 * len(es)})", "X3_PACK")
        for e in es:
            for w in WN:
                for part in PARTS:
                    k = PFX.format(L=L, e=e) + f"{w}.{part}"
                    v = h.get(k)
                    if v is None:
                        die(f"{p}: {k} missing", "X3_PACK")
                    if part == "trellis":
                        kk = v["shape"][2] // 16 if len(v["shape"]) == 3 else 0
                        K = K or kk
                        if kk != K:
                            die(f"{p}: {k} K {kk} (the layer's K {K})", "X3_PACK")
                    if v["dtype"] != DT[part] or v["shape"] != whole_shape(w, part, K):
                        die(f"{p}: {k} {v['dtype']} {v['shape']} (want {DT[part]} {whole_shape(w, part, K)})", "X3_PACK")
                    b0, b1 = v["data_offsets"]
                    if b1 - b0 != nbytes(DT[part], v["shape"]):
                        die(f"{p}: {k} {b1 - b0} bytes", "X3_PACK")
        out.append((p, h, base, es))
    return out, K


def cmd_pack(a):
    n_pex, home, owner = read_map(a.map)
    L = a.layer
    if not 1 <= L < LAYERS:
        die(f"layer {L}", "X3_PACK")
    ea, eb = rng(a.experts, 0, E - 1)
    sums = json.load(open(a.sums)) if a.sums else None
    files, K = source_layer(a.src, L, ea, eb)
    if a.K and a.K != K:
        die(f"layer {L} is K {K}, asked K {a.K}", "X3_PACK")
    md = {"format": "exl3", "K": K, "layer": L}
    ents = lambda es: [(PFX.format(L=L, e=e) + f"{w}.{part}", DT[part], slice_shape(w, part, K)) for e in es for w in WN for part in PARTS]
    pen = {}
    for p in range(n_pex):
        own = [e for _, _, _, es in files for e in es if owner[L][e] == p]
        if own:
            for t in range(TP):
                pen[(p, t)] = Writer(os.path.join(a.out, "pex", f"p{p}", f"L{L:02d}.s{t}.safetensors"), ents(own),
                                     dict(md, pex=p, slice=t, experts=len(own)))
    tot_tp = tot_pex = 0
    live = list(pen.values())
    try:
        for r, (path, h, base, es) in enumerate(files):
            tp_es = [e for e in es if owner[L][e] < 0]
            tpw = {t: Writer(os.path.join(a.out, f"tp{t}", f"experts{K}", f"L{L:02d}", f"src{r}.safetensors"), ents(tp_es),
                             dict(md, source=r, tp_rank=t, experts=len(tp_es))) for t in range(TP)} if tp_es else {}
            live += list(tpw.values())
            with open(path, "rb") as f:
                blob = f.read()
            if sums is not None:
                name = os.path.basename(path)
                got = hashlib.sha256(blob).hexdigest()
                if sums.get(name) != got:
                    raise ValueError(f"{name}: sha256 {got[:16]}.. differs from the list ({(sums.get(name) or 'none')[:16]}..)")
            mv = memoryview(blob)
            for e in es:
                o = owner[L][e]
                for w in WN:
                    for part in PARTS:
                        k = PFX.format(L=L, e=e) + f"{w}.{part}"
                        b0, b1 = h[k]["data_offsets"]
                        data, shp, rule = mv[base + b0:base + b1], whole_shape(w, part, K), RULE[w][part]
                        for t in range(TP):
                            (tpw[t] if o < 0 else pen[(o, t)]).add(k, cut(data, shp, ES[DT[part]], rule, t))
            for x in tpw.values():
                tot_tp += x.close()
                live.remove(x)
            del mv, blob
            drop_cache(path)
        for x in pen.values():
            tot_pex += x.close()
            live.remove(x)
    except BaseException as ex:
        for x in live:
            x.abort()
        for p in FILE_SHA:                                 # nothing of the layer is kept (the files closed before)
            try:
                os.remove(p)
            except OSError:
                pass
        if isinstance(ex, ValueError):
            die(f"L{L}: {ex}", "X3_PACK")
        raise
    sp = os.path.join(a.out, ".sha256.json")
    old = json.load(open(sp)) if os.path.exists(sp) else {}
    old.update({os.path.relpath(p, a.out): h_ for p, h_ in FILE_SHA.items()})
    with open(sp + ".tmp", "w") as f:
        json.dump(old, f)
    os.replace(sp + ".tmp", sp)
    ntp = sum(1 for _, _, _, es in files for e in es if owner[L][e] < 0)
    print(f"X3_PACK_OK L{L} K{K}: {sum(len(x[3]) for x in files)} experts ({ntp} TP, {sum(len(x[3]) for x in files) - ntp} PEX), "
          f"TP {tot_tp / 1e9:.2f} GB, PEX {tot_pex / 1e9:.2f} GB -> {a.out}", flush=True)


# ------------------------------------------------------------------------------------------------ index
def cmd_index(a):
    n_pex, home, owner = read_map(a.map)
    la, lb = rng(a.layers, 1, LAYERS - 1)
    ea, eb = rng(a.experts, 0, E - 1)
    root = os.path.expanduser(a.root)
    wm, bad, Ks = {}, [], set()
    for L in range(la, lb + 1):
        files = sorted(glob.glob(f"{root}/experts[0-9]/L{L:02d}/src*.safetensors"))
        seen = {}
        for p in files:
            rel = os.path.relpath(p, root)
            h, base = st_header(p)
            if base % 4096:
                bad.append(f"{rel}: data section at {base} (want a multiple of 4096)")
            for k, v in h.items():
                if k == "__metadata__":
                    continue
                s = k.split(".")
                if len(s) != 9 or s[7] not in WN or s[8] not in PARTS or int(s[3]) != L:
                    bad.append(f"{rel}: unexpected tensor {k}")
                    continue
                if k in wm:
                    bad.append(f"{k} in {wm[k]} and {rel}")
                    continue
                e, w, part = int(s[6]), s[7], s[8]
                if part == "trellis":
                    Ks.add(v["shape"][2] // 16 if len(v.get("shape", [])) == 3 else -1)
                K = v["shape"][2] // 16 if part == "trellis" and len(v["shape"]) == 3 else 3      # suh / svh / mcg: K-free
                al = 4 if part == "mcg" else 64
                if v["dtype"] != DT[part] or v["shape"] != slice_shape(w, part, K) or v["data_offsets"][0] % al:
                    bad.append(f"{k}: {v}")
                    continue
                wm[k] = rel
                seen.setdefault(e, set()).add(f"{w}.{part}")
        want = [e for e in range(ea, eb + 1) if owner[L][e] < 0]
        miss = [e for e in want if seen.get(e) != FULL]
        extra = [e for e in seen if owner[L][e] >= 0 or not ea <= e <= eb]
        if miss:
            bad.append(f"L{L}: {len(miss)} TP experts missing or incomplete (first {miss[:5]})")
        if extra:
            bad.append(f"L{L}: {len(extra)} experts here that the map gives to PEX nodes or are out of range (first {extra[:5]})")
        print(f"L{L}: {len(files)} files, {len(seen)} experts (map: {len(want)} on the TP ranks)", flush=True)
    if len(Ks) != 1 or (a.K and Ks != {a.K}):
        bad.append(f"K {sorted(Ks)} (want one{f', {a.K}' if a.K else ''})")
    if bad:
        print("X3_INDEX_FAILED", *bad[:20], sep="\n  ")
        sys.exit(1)
    K = Ks.pop()
    out = f"{root}/index.tp{a.rank}.{a.name}.json"
    json.dump({"metadata": {"format": "exl3", "K": K, "layers": f"{la}-{lb}", "rank": a.rank, "keys": len(wm),
                            "map": os.path.basename(a.map)}, "weight_map": wm}, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    print(f"X3_INDEX_OK rank {a.rank} K{K}: {len(wm)} tensors of layers {la}-{lb} -> {out}")


# ------------------------------------------------------------------------------------------------ check
def cmd_check(a):
    n_pex, home, owner = read_map(a.map)
    L = a.layer
    ea, eb = rng(a.experts, 0, E - 1)
    files, K = source_layer(a.src, L, ea, eb)
    bad, n = [], 0
    sums = json.load(open(os.path.join(a.out, ".sha256.json")))
    outs = sorted(glob.glob(f"{a.out}/tp[0-9]/experts{K}/L{L:02d}/src*.safetensors") + glob.glob(f"{a.out}/pex/p*/L{L:02d}.s*.safetensors"))
    tens = {}                                            # (place, t, key) -> bytes; place -1 = TP
    for p in outs:
        rel = os.path.relpath(p, a.out)
        with open(p, "rb") as f:
            b = f.read()
        if sums.get(rel) != hashlib.sha256(b).hexdigest():
            bad.append(f"{rel}: sha256 differs from .sha256.json")
        nh = struct.unpack("<Q", b[:8])[0]
        h, base = json.loads(b[8:8 + nh]), 8 + nh
        if base % 4096:
            bad.append(f"{rel}: data at {base}")
        ends = []
        m = re.fullmatch(r"tp(\d)/experts\d/L\d+/src(\d)\.safetensors", rel) or re.fullmatch(r"pex/p(\d+)/L\d+\.s(\d)\.safetensors", rel)
        if rel.startswith("tp"):
            place, t, r = -1, int(m.group(1)), int(m.group(2))
        else:
            place, t, r = int(m.group(1)), int(m.group(2)), None
        for k, v in h.items():
            if k == "__metadata__":
                continue
            e = int(k.split(".")[6])
            if (place < 0 and (owner[L][e] >= 0 or e % TP != r)) or (place >= 0 and owner[L][e] != place):
                bad.append(f"{rel}: {k} does not belong here")
            if (place, t, k) in tens:
                bad.append(f"{rel}: {k} twice")
            b0, b1 = v["data_offsets"]
            ends.append((b0, b1))
            tens[(place, t, k)] = b[base + b0:base + b1]
        ends.sort()
        if ends and (ends[0][0] != 0 or ends[-1][1] != len(b) - base):
            bad.append(f"{rel}: the data section is not covered")
    for path, h, base, es in files:
        with open(path, "rb") as f:
            blob = f.read()
        for e in es:
            o = owner[L][e]
            for w in WN:
                for part in PARTS:
                    k = PFX.format(L=L, e=e) + f"{w}.{part}"
                    b0, b1 = h[k]["data_offsets"]
                    sl = [tens.get((o if o >= 0 else -1, t, k)) for t in range(TP)]
                    if any(x is None for x in sl):
                        bad.append(f"{k}: slices missing")
                        continue
                    if any(len(x) != nbytes(DT[part], slice_shape(w, part, K)) for x in sl):
                        bad.append(f"{k}: slice sizes")
                        continue
                    got = join(sl, whole_shape(w, part, K), ES[DT[part]], RULE[w][part])
                    n += 1
                    if got is None or bytes(got) != blob[base + b0:base + b1]:
                        bad.append(f"{k}: joined slices differ from the source")
    want = sum(12 * TP for _, _, _, es in files for _ in es)
    if len(tens) != want:
        bad.append(f"{len(tens)} slices in the files (want {want})")
    print(("X3_CHECK_OK" if not bad else "X3_CHECK_FAILED") + f" L{L} K{K}: {n} tensors joined from {len(outs)} files, {len(bad)} bad")
    for x in bad[:10]:
        print("  " + x)
    sys.exit(1 if bad else 0)


# ------------------------------------------------------------------------------------------------ mkfake
def cmd_mkfake(a):
    K = a.K
    rnd = random.Random(31 + K)
    la, lb = rng(a.layers, 1, 2)
    ea, eb = rng(a.experts, 0, 15)
    os.makedirs(a.out, exist_ok=True)
    sums = {}
    for L in range(la, lb + 1):
        for r in range(TP):
            es = [e for e in range(ea, eb + 1) if e % TP == r]
            ts = []
            for e in es:
                for w in WN:
                    for part in sorted(PARTS):          # the quantizer's files list their tensors sorted
                        shp = whole_shape(w, part, K)
                        n = nbytes(DT[part], shp)
                        ts.append((PFX.format(L=L, e=e) + f"{w}.{part}", DT[part], shp,
                                   struct.pack("<i", 1) if part == "mcg" else rnd.randbytes(n)))
            meta, off = {}, 0
            for k, dt, shp, b in ts:
                meta[k] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(b)]}
                off += len(b)
            meta["__metadata__"] = {"layer": str(L), "rank": str(r), "world": "8", "exllamav3": "1.6.6", "format": "pt",
                                    "quant": f"exl3 K={K} mcg", "fake": "x3_pack mkfake"}
            hb = json.dumps(meta, separators=(",", ":")).encode()
            hb += b" " * ((8 - len(hb) % 8) % 8)
            name = SRC.format(L=L, r=r)
            with open(os.path.join(a.out, name), "wb") as f:
                f.write(struct.pack("<Q", len(hb)))
                f.write(hb)
                for _, _, _, b in ts:
                    f.write(b)
            rec = {str(e): {"rows": rnd.randint(1000, 30000), "calibrated": True} for e in es}
            json.dump(rec, open(os.path.join(a.out, name.replace(".safetensors", ".json")), "w"), indent=1)
            for nm in (name, name.replace(".safetensors", ".json")):
                with open(os.path.join(a.out, nm), "rb") as f:
                    sums[nm] = hashlib.sha256(f.read()).hexdigest()
    homes = [7, 6, 5, 2, 0, 1, 3, 4][:a.npex]
    owner = bytearray(b"\xff" * (LAYERS * E))
    for L in range(la, lb + 1):
        for e in range(ea, eb + 1):
            if e % 4 == 3:
                owner[L * E + e] = (e // 4) % a.npex
    with open(os.path.join(a.out, "fake.map"), "wb") as f:
        f.write(b"PEXMAP1\0" + struct.pack("<i", a.npex) + struct.pack(f"<{a.npex}i", *homes) + bytes(owner))
    json.dump(sums, open(os.path.join(a.out, "fake.sums.json"), "w"), indent=1)
    print(f"X3_MKFAKE_OK K{K} layers {la}-{lb}, experts {ea}-{eb} -> {a.out} (map: fake.map, {a.npex} slots, homes {homes})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("pack")
    x.add_argument("--src", required=True)
    x.add_argument("--map", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--layer", type=int, required=True)
    x.add_argument("--K", type=int)
    x.add_argument("--sums")
    x.add_argument("--experts")
    x.set_defaults(fn=cmd_pack)
    x = sp.add_parser("index")
    x.add_argument("--rank", type=int, required=True)
    x.add_argument("--root", required=True)
    x.add_argument("--map", required=True)
    x.add_argument("--layers")
    x.add_argument("--experts")
    x.add_argument("--K", type=int)
    x.add_argument("--name", default="x3")
    x.set_defaults(fn=cmd_index)
    x = sp.add_parser("check")
    x.add_argument("--src", required=True)
    x.add_argument("--map", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--layer", type=int, required=True)
    x.add_argument("--experts")
    x.set_defaults(fn=cmd_check)
    x = sp.add_parser("mkfake")
    x.add_argument("--out", required=True)
    x.add_argument("--K", type=int, required=True)
    x.add_argument("--layers")
    x.add_argument("--experts")
    x.add_argument("--npex", type=int, default=2)
    x.set_defaults(fn=cmd_mkfake)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
