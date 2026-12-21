#!/usr/bin/env python3
"""arq_pack.py: cut whole un-sliced ARQ experts
(PAIR_TCQ 1.25b or K=1 trellis/sign 1.00b over EXL3) into TP8 slices for the TP ranks and the Pendant (PEX) nodes
of any PEXMAP1 map (0..8 Pendants). Pure Python stdlib (no numpy, no GPU, lossless byte slicing).

The un-sliced source: DIR/experts-d1-L??.rank<R>.safetensors, R = 0..7 (experts E % 8 == R of layer L as whole matrices):
    ...experts.E.w1|w3.d1  I16 [24, 224, 8, TW]   d1s F16 [24, 28, GN_C]
    ...experts.E.w2.d1     I16 [28, 192, 8, TW]   d1s F16 [28, 24, GN_C]
where TW = 20 (PAIR_TCQ 1.25b, 40 B/tile) or 16 (trellis/sign 1.00b, 32 B/tile), and GN_C = 128 // gn (1 for gn=128).

The TP8 slice t (t = 0..7):
    w1 / w3 (output split): d1[3t:3t+3, 224, 8, TW]   d1s[3t:3t+3, 28, GN_C]
    w2      (input split):  d1[28, 24t:24t+24, 8, TW] d1s[28, 3t:3t+3, GN_C]

Subcommands:
  pack    --src DIR --map MAP --out OUT --layer L [--sums F] [--experts A-B]
          writes OUT/tp<t>/expertsarq/L??/src<R>.safetensors and
          OUT/pex/p<p>/L??.d1.s<t>.safetensors, plus OUT/.sha256.json
  index   --rank T --root ROOT --map MAP [--layers A-B] [--experts A-B]
          reads headers under ROOT/expertsarq/L??/src*.safetensors and writes
          ROOT/index.tp<T>.d1.json and ROOT/index.tp<T>.d1s.json
  check   --src DIR --map MAP --out OUT --layer L [--experts A-B]
          joins all 8 slices back and verifies byte-for-byte identity against DIR and OUT/.sha256.json
  softpin --scores ARQ_SCORES_BIN [--map MAP] --out-softpin FILE [--out-kl FILE] [--tp-cap N] [--pex-cap N]
          generates map-specific ARQSP001 softpin table (for 0..8 Pendants) and optional ARQKL001 KL/w2 table
  mkfake  --out DIR [--codec pair_tcq|trellis] [--layers 1-2] [--experts 0-15] [--npex 2]
          creates a small synthetic source, fake.map, and fake.sums.json for tests
"""
import argparse
from array import array
import base64
import glob
import hashlib
import json
import math
import os
import random
import re
import struct
import sys

D, I, IR, E, TP, LAYERS = 3584, 3072, 384, 896, 8, 93
WN = ("w1", "w2", "w3")
PARTS = ("d1", "d1s")
PFX = "language_model.model.layers.{L}.block_sparse_moe.experts.{e}."
SRC = "experts-d1-L{L:02d}.rank{r}.safetensors"
DT = {"d1": "I16", "d1s": "F16"}
ES = {"I16": 2, "F16": 2}
RULE = {
    "w1": {"d1": (0, 3), "d1s": (0, 3)},
    "w3": {"d1": (0, 3), "d1s": (0, 3)},
    "w2": {"d1": (1, 24), "d1s": (1, 3)},
}
FULL = {f"{w}.{p}" for w in WN for p in PARTS}
CODEC_TW = {"pair_tcq": 20, "trellis": 16}
TW_CODEC = {20: "pair_tcq", 16: "trellis"}


def die(msg, tag="ARQ"):
    print(f"{tag}_FAILED {msg}", flush=True)
    sys.exit(1)


def whole_shape(w, part, tw, gnc=1):
    if w == "w2":
        return [28, 192, 8, tw] if part == "d1" else [28, 24, gnc]
    return [24, 224, 8, tw] if part == "d1" else [24, 28, gnc]


def slice_shape(w, part, tw, gnc=1):
    s = list(whole_shape(w, part, tw, gnc))
    dim, n = RULE[w][part]
    s[dim] = n
    return s


def prod(xs):
    n = 1
    for x in xs:
        n *= x
    return n


def nbytes(dt, shape):
    return ES[dt] * prod(shape)


def cut(mv, shape, es, rule, t):
    dim, n = rule
    outer, inner = prod(shape[:dim]), es * prod(shape[dim + 1:])
    row, a, b = shape[dim] * inner, n * t * inner, n * (t + 1) * inner
    if outer == 1:
        return mv[a:b]
    return b"".join(mv[o * row + a:o * row + b] for o in range(outer))


def join(slices, shape, es, rule):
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
    if not path:
        return 0, [], [[-1] * E for _ in range(LAYERS)]
    with open(path, "rb") as f:
        b = f.read()
    if b[:8] != b"PEXMAP1\0":
        die(f"{path}: not a PEXMAP1 file", "ARQ_MAP")
    n = struct.unpack("<i", b[8:12])[0]
    if not 1 <= n <= 8 or len(b) != 12 + 4 * n + LAYERS * E:
        die(f"{path}: {n} slots, {len(b)} bytes", "ARQ_MAP")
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


FILE_SHA = {}


class Writer:
    """Safetensors writer with 4096-byte aligned data section and 64-byte aligned tensor offsets."""

    def __init__(self, path, ents, metadata):
        self.path, self.ents = path, list(ents)
        meta, off = {}, 0
        self.begin = {}
        for k, dt, shp in self.ents:
            off = (off + 63) & ~63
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
        self.pos, self.next, self.total = 0, 0, off

    def _put(self, b):
        self.f.write(b)
        self.sha.update(b)
        self.pos += len(b)

    def add(self, key, data):
        k, _dt, _shp = self.ents[self.next]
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
        if self.next != len(self.ents):
            raise ValueError(f"{self.path}: {self.next} of {len(self.ents)} tensors written")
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


def source_layer(src, L, ea, eb):
    """Read and validate the 8 source files' headers for layer L -> [(path, header, base, experts)], tw, gnc."""
    out, tw, gnc = [], None, None
    for r in range(TP):
        p = os.path.join(src, SRC.format(L=L, r=r))
        if not os.path.exists(p):
            die(f"{p}: missing", "ARQ_PACK")
        h, base = st_header(p)
        es = sorted({int(k.split(".")[6]) for k in h if k != "__metadata__"})
        want = [e for e in range(r, E, TP) if ea <= e <= eb]
        if es != want:
            die(f"{p}: experts {es[:4]}.. ({len(es)}), want E % 8 == {r} in {ea}-{eb} ({len(want)})", "ARQ_PACK")
        keys = [k for k in h if k != "__metadata__"]
        if len(keys) != 6 * len(es):
            die(f"{p}: {len(keys)} tensors (want {6 * len(es)})", "ARQ_PACK")
        for e in es:
            for w in WN:
                for part in PARTS:
                    k = PFX.format(L=L, e=e) + f"{w}.{part}"
                    v = h.get(k)
                    if v is None:
                        die(f"{p}: {k} missing", "ARQ_PACK")
                    shp = v.get("shape") or []
                    if part == "d1":
                        if len(shp) != 4 or shp[3] not in TW_CODEC:
                            die(f"{p}: {k} bad d1 shape {shp}", "ARQ_PACK")
                        tw = tw or shp[3]
                        if shp[3] != tw:
                            die(f"{p}: {k} tw {shp[3]} != {tw}", "ARQ_PACK")
                    else:
                        if len(shp) != 3 or shp[2] not in (1, 8, 128):
                            die(f"{p}: {k} bad d1s shape {shp}", "ARQ_PACK")
                        gnc = gnc or shp[2]
                        if shp[2] != gnc:
                            die(f"{p}: {k} gnc {shp[2]} != {gnc}", "ARQ_PACK")
                    wshp = whole_shape(w, part, tw or 20, gnc or 1)
                    if v["dtype"] != DT[part] or shp != wshp:
                        die(f"{p}: {k} {v['dtype']} {shp} (want {DT[part]} {wshp})", "ARQ_PACK")
                    b0, b1 = v["data_offsets"]
                    if b1 - b0 != nbytes(DT[part], shp):
                        die(f"{p}: {k} {b1 - b0} bytes", "ARQ_PACK")
        out.append((p, h, base, es))
    return out, tw, gnc


def cmd_pack(a):
    n_pex, _home, owner = read_map(a.map)
    L = a.layer
    if not 1 <= L < LAYERS:
        die(f"layer {L}", "ARQ_PACK")
    ea, eb = rng(a.experts, 0, E - 1)
    sums = json.load(open(a.sums)) if a.sums else None
    files, tw, gnc = source_layer(a.src, L, ea, eb)
    codec = TW_CODEC[tw]
    if a.codec and a.codec != codec:
        die(f"layer {L} is codec {codec}, asked {a.codec}", "ARQ_PACK")
    gn = 128 // gnc
    md = {"format": "k31-arq-slice", "codec": codec, "base_k": "3", "res_k": "1", "gn": str(gn), "layer": str(L)}
    ents = lambda es: [(PFX.format(L=L, e=e) + f"{w}.{part}", DT[part], slice_shape(w, part, tw, gnc))
                       for e in es for w in WN for part in PARTS]
    pen = {}
    for p in range(n_pex):
        own = [e for _, _, _, es in files for e in es if owner[L][e] == p]
        if own:
            for t in range(TP):
                pen[(p, t)] = Writer(os.path.join(a.out, "pex", f"p{p}", f"L{L:02d}.d1.s{t}.safetensors"), ents(own),
                                     dict(md, pex=p, slice=t, experts=len(own)))
    tot_tp = tot_pex = 0
    live = list(pen.values())
    try:
        for r, (path, h, base, es) in enumerate(files):
            tp_es = [e for e in es if owner[L][e] < 0]
            tpw = {t: Writer(os.path.join(a.out, f"tp{t}", "expertsarq", f"L{L:02d}", f"src{r}.safetensors"), ents(tp_es),
                             dict(md, source=r, tp_rank=t, slice=t, experts=len(tp_es))) for t in range(TP)} if tp_es else {}
            live += list(tpw.values())
            with open(path, "rb") as f:
                blob = f.read()
            if sums is not None:
                name = os.path.basename(path)
                got = hashlib.sha256(blob).hexdigest()
                if sums.get(name) != got:
                    raise ValueError(f"{name}: sha256 {got[:16]}.. differs from list ({(sums.get(name) or 'none')[:16]}..)")
            mv = memoryview(blob)
            for e in es:
                o = owner[L][e]
                for w in WN:
                    for part in PARTS:
                        k = PFX.format(L=L, e=e) + f"{w}.{part}"
                        b0, b1 = h[k]["data_offsets"]
                        data = mv[base + b0:base + b1]
                        shp, rule = whole_shape(w, part, tw, gnc), RULE[w][part]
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
        for p in FILE_SHA:
            try:
                os.remove(p)
            except OSError:
                pass
        if isinstance(ex, ValueError):
            die(f"L{L}: {ex}", "ARQ_PACK")
        raise
    sp = os.path.join(a.out, ".sha256.json")
    old = json.load(open(sp)) if os.path.exists(sp) else {}
    old.update({os.path.relpath(p, a.out): h_ for p, h_ in FILE_SHA.items()})
    with open(sp + ".tmp", "w") as f:
        json.dump(old, f)
    os.replace(sp + ".tmp", sp)
    ntp = sum(1 for _, _, _, es in files for e in es if owner[L][e] < 0)
    print(f"ARQ_PACK_OK L{L} {codec}: {sum(len(x[3]) for x in files)} experts ({ntp} TP, {sum(len(x[3]) for x in files) - ntp} PEX), "
          f"TP {tot_tp / 1e9:.2f} GB, PEX {tot_pex / 1e9:.2f} GB -> {a.out}", flush=True)


def cmd_index(a):
    _n_pex, _home, owner = read_map(a.map)
    la, lb = rng(a.layers, 1, LAYERS - 1)
    ea, eb = rng(a.experts, 0, E - 1)
    root = os.path.expanduser(a.root)
    wm_d1, wm_d1s, bad, tws, gncs = {}, {}, [], set(), set()
    for L in range(la, lb + 1):
        files = sorted(glob.glob(f"{root}/expertsarq/L{L:02d}/src*.safetensors"))
        seen = {}
        for p in files:
            rel = os.path.relpath(p, root)
            h, base = st_header(p)
            if base % 4096:
                bad.append(f"{rel}: data section at {base} (want multiple of 4096)")
            for k, v in h.items():
                if k == "__metadata__":
                    continue
                s = k.split(".")
                if len(s) != 9 or s[7] not in WN or s[8] not in PARTS or int(s[3]) != L:
                    bad.append(f"{rel}: unexpected tensor {k}")
                    continue
                e, w, part = int(s[6]), s[7], s[8]
                wm = wm_d1 if part == "d1" else wm_d1s
                if k in wm:
                    bad.append(f"{k} in {wm[k]} and {rel}")
                    continue
                shp = v.get("shape") or []
                if part == "d1":
                    tw = shp[3] if len(shp) == 4 else -1
                    tws.add(tw)
                    ok_shp = shp == slice_shape(w, "d1", tw if tw in TW_CODEC else 20, 1)
                else:
                    gnc = shp[2] if len(shp) == 3 else -1
                    gncs.add(gnc)
                    ok_shp = shp == slice_shape(w, "d1s", 20, gnc if gnc in (1, 8, 128) else 1)
                if v["dtype"] != DT[part] or not ok_shp or v["data_offsets"][0] % 64:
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
            bad.append(f"L{L}: {len(extra)} experts present that belong to PEX or out of range (first {extra[:5]})")
        print(f"L{L}: {len(files)} files, {len(seen)} experts (map: {len(want)} on TP)", flush=True)
    if len(tws) != 1 or next(iter(tws)) not in TW_CODEC or len(gncs) != 1:
        bad.append(f"tws={sorted(tws)} gncs={sorted(gncs)}")
    if bad:
        print("ARQ_INDEX_FAILED", *bad[:20], sep="\n  ")
        sys.exit(1)
    codec = TW_CODEC[next(iter(tws))]
    gn = 128 // next(iter(gncs))
    for suffix, wm in (("d1", wm_d1), ("d1s", wm_d1s)):
        out = f"{root}/index.tp{a.rank}.{suffix}.json"
        with open(out + ".tmp", "w") as f:
            json.dump({"metadata": {"format": "arq", "codec": codec, "gn": gn, "layers": f"{la}-{lb}",
                                    "rank": a.rank, "keys": len(wm), "map": os.path.basename(a.map or "")},
                       "weight_map": wm}, f)
        os.replace(out + ".tmp", out)
    print(f"ARQ_INDEX_OK rank {a.rank} {codec}: {len(wm_d1)} d1 + {len(wm_d1s)} d1s tensors of layers {la}-{lb}")


def cmd_check(a):
    _n_pex, _home, owner = read_map(a.map)
    L = a.layer
    ea, eb = rng(a.experts, 0, E - 1)
    files, tw, gnc = source_layer(a.src, L, ea, eb)
    bad, n = [], 0
    sums = json.load(open(os.path.join(a.out, ".sha256.json")))
    outs = sorted(glob.glob(f"{a.out}/tp[0-9]/expertsarq/L{L:02d}/src*.safetensors")
                  + glob.glob(f"{a.out}/pex/p*/L{L:02d}.d1.s*.safetensors"))
    tens = {}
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
        m = (re.fullmatch(r"tp(\d)/expertsarq/L\d+/src(\d)\.safetensors", rel)
             or re.fullmatch(r"pex/p(\d+)/L\d+\.d1\.s(\d)\.safetensors", rel))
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
            bad.append(f"{rel}: data section not covered")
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
                    if any(len(x) != nbytes(DT[part], slice_shape(w, part, tw, gnc)) for x in sl):
                        bad.append(f"{k}: slice sizes")
                        continue
                    got = join(sl, whole_shape(w, part, tw, gnc), ES[DT[part]], RULE[w][part])
                    n += 1
                    if got != blob[base + b0:base + b1]:
                        bad.append(f"{k}: joined slices differ from source")
    want = sum(6 * TP for _, _, _, es in files for _ in es)
    if len(tens) != want:
        bad.append(f"{len(tens)} slices in files (want {want})")
    print(("ARQ_CHECK_OK" if not bad else "ARQ_CHECK_FAILED") + f" L{L}: {n} tensors joined from {len(outs)} files, {len(bad)} bad")
    for x in bad[:10]:
        print("  " + x)
    sys.exit(1 if bad else 0)


def _median(vals):
    if not vals:
        return 1.0
    s = sorted(vals)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 else 0.5 * (float(s[m - 1]) + float(s[m]))


def cmd_softpin(a):
    """Build ARQSP001 softpin.bin (and optional ARQKL001 kl_w2_pp.bin) from ARQSC001 arq_scores.bin for any PEXMAP1 map."""
    raw = open(a.scores, "rb").read()
    nm = LAYERS * E
    if len(raw) != 16 + 5 * nm * 4 or struct.unpack_from("<8sII", raw, 0) != (b"ARQSC001", LAYERS, E):
        die(f"{a.scores}: not a valid ARQSC001 file", "ARQ_SOFTPIN")
    arr = array("f")
    arr.frombytes(raw[16:])
    if sys.byteorder != "little":
        arr.byteswap()
    g2 = arr[0:nm]
    err = arr[nm:2 * nm]
    rcal = arr[2 * nm:3 * nm]
    w2_pp = arr[3 * nm:4 * nm]
    kl_pp_in = arr[4 * nm:5 * nm]

    n_pex, _home, owner = read_map(a.map)
    n0 = E
    n92 = (LAYERS - 1) * E

    kl_pp = [0.0] * n92
    rs92 = [0.0] * n92
    for l in range(LAYERS - 1):
        off_all = (l + 1) * E
        off_92 = l * E
        pos_vals = []
        for e in range(E):
            rc = rcal[off_all + e]
            skl = float(g2[off_all + e]) * float(err[off_all + e])
            rs92[off_92 + e] = math.sqrt(max(float(rc), 0.5)) * skl
            if rc > 0.0:
                pos_vals.append(skl / max(float(rc), 1.0))
        med_l = _median(pos_vals)
        for e in range(E):
            rc = rcal[off_all + e]
            skl = float(g2[off_all + e]) * float(err[off_all + e])
            kl_pp[off_92 + e] = (skl / max(float(rc), 1.0)) if rc > 0.0 else med_l

    rs_pos = [v for v in rs92 if v > 0.0]
    rs_med = _median(rs_pos)
    rank_sc = array("f", [0.0] * nm)
    for i in range(n92):
        v = rs92[i] / rs_med if rs_med > 0.0 else 0.0
        rank_sc[n0 + i] = min(max(v, 0.0), 1e30)

    w_hit = array("f", [1.0] * nm)
    for is_pex in (False, True):
        vals = []
        for l in range(LAYERS - 1):
            for e in range(E):
                o = owner[l + 1][e]
                if ((o >= 0) == is_pex) and rcal[(l + 1) * E + e] > 0.0:
                    vals.append(kl_pp[l * E + e])
        if not vals:
            continue
        med = _median(vals)
        for l in range(LAYERS - 1):
            for e in range(E):
                o = owner[l + 1][e]
                if (o >= 0) == is_pex:
                    ratio = max(kl_pp[l * E + e] / max(med, 1e-30), 1e-6)
                    w_hit[(l + 1) * E + e] = min(max(ratio ** 0.35, 0.55), 2.30)

    mix_mask = None
    if getattr(a, "mix_u8", ""):
        mb = open(a.mix_u8, "rb").read()
        if len(mb) != nm:
            die(f"{a.mix_u8}: expected {nm} bytes, got {len(mb)}")
        mix_mask = mb

    smax = float(getattr(a, "seed_max", 6.0))
    smin = float(getattr(a, "seed_min", 1.0))
    seed_sc = array("f", [0.0] * nm if mix_mask is not None else ([0.0] * E + [smin] * n92))
    pools = [(-1, a.tp_cap)] + [(p, a.pex_cap) for p in range(n_pex)]
    for oval, cap in pools:
        idxs = []
        for l in range(LAYERS - 1):
            for e in range(E):
                o = owner[l + 1][e]
                if (oval < 0 and o < 0) or (oval >= 0 and o == oval):
                    if mix_mask is None or mix_mask[(l + 1) * E + e]:
                        idxs.append(l * E + e)
        if not idxs:
            continue
        idxs.sort(key=lambda idx: rs92[idx], reverse=True)
        ntop = len(idxs) if mix_mask is not None else min(cap, len(idxs))
        denom = max(ntop - 1, 1)
        for rank_i, idx in enumerate(idxs):
            frac = min(1.0, rank_i / denom)
            seed_sc[n0 + idx] = smax * ((smin / max(smax, 1e-6)) ** frac)

    if sys.byteorder != "little":
        w_hit.byteswap(); rank_sc.byteswap(); seed_sc.byteswap()
    os.makedirs(os.path.dirname(os.path.abspath(a.out_softpin)), exist_ok=True)
    with open(a.out_softpin + ".tmp", "wb") as f:
        f.write(struct.pack("<8sII", b"ARQSP001", LAYERS, E))
        f.write(w_hit.tobytes())
        f.write(rank_sc.tobytes())
        f.write(seed_sc.tobytes())
    os.replace(a.out_softpin + ".tmp", a.out_softpin)

    if a.out_kl:
        w2_out = array("f", w2_pp)
        kl_out = array("f", kl_pp_in)
        if sys.byteorder != "little":
            w2_out.byteswap(); kl_out.byteswap()
        os.makedirs(os.path.dirname(os.path.abspath(a.out_kl)), exist_ok=True)
        with open(a.out_kl + ".tmp", "wb") as f:
            f.write(struct.pack("<8sII", b"ARQKL001", LAYERS, E))
            f.write(w2_out.tobytes())
            f.write(kl_out.tobytes())
        os.replace(a.out_kl + ".tmp", a.out_kl)
    print(f"ARQ_SOFTPIN_OK npex={n_pex} tp_cap={a.tp_cap} pex_cap={a.pex_cap} -> {a.out_softpin}")


def _load_usage_scores(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        j = json.load(open(path))
        j = j.get("usage", j)
        tot = j.get("total", j)
        n92 = (LAYERS - 1) * E
        sc = [0.0] * n92
        got = False
        for key, w in (("decode", 0.7), ("prompt", 0.3)):
            b64 = tot.get(key)
            if not b64:
                continue
            raw = base64.b64decode(b64)
            if len(raw) != n92 * 8:
                continue
            vals = struct.unpack(f"<{n92}Q", raw)
            got = True
            for i, v in enumerate(vals):
                if v:
                    sc[i] += w * float(v)
        return sc if got and any(v > 0.0 for v in sc) else None
    except Exception:
        return None


def cmd_build_mix(a):
    """Synthesize or resize a 93x896 K31_XMIX u8 mask (+ mix.json) to exact TP and per-Pendant MXFP4 slot counts."""
    raw = open(a.scores, "rb").read()
    nm = LAYERS * E
    if len(raw) != 16 + 5 * nm * 4 or struct.unpack_from("<8sII", raw, 0) != (b"ARQSC001", LAYERS, E):
        die(f"{a.scores}: not a valid ARQSC001 file", "ARQ_MIX")
    arr = array("f")
    arr.frombytes(raw[16:])
    if sys.byteorder != "little":
        arr.byteswap()
    g2 = arr[0:nm]
    err = arr[nm:2 * nm]
    rcal = arr[2 * nm:3 * nm]

    n_pex, _home, owner = read_map(a.map)
    n92 = (LAYERS - 1) * E
    rs92 = [0.0] * n92
    for l in range(LAYERS - 1):
        off_all = (l + 1) * E
        off_92 = l * E
        for e in range(E):
            skl = float(g2[off_all + e]) * float(err[off_all + e])
            rs92[off_92 + e] = math.sqrt(max(float(rcal[off_all + e]), 0.5)) * skl
    rs_med = max(_median([v for v in rs92 if v > 0.0]), 1e-30)

    usc = _load_usage_scores(a.usage)
    imp = [0.0] * n92
    if usc is not None:
        u_med = max(_median([v for v in usc if v > 0.0]), 1e-30)
        for i in range(n92):
            rn = max(rs92[i] / rs_med, 1e-6)
            un = usc[i] / u_med
            imp[i] = (un + 0.15) * (rn ** 0.35)
    else:
        for i in range(n92):
            imp[i] = rs92[i] / rs_med

    base_u8 = None
    if a.base_mix and os.path.isfile(a.base_mix):
        b = open(a.base_mix, "rb").read()
        if len(b) == nm:
            base_u8 = b

    base_meta = {}
    if a.base_json and os.path.isfile(a.base_json):
        try:
            base_meta = json.load(open(a.base_json))
        except Exception:
            base_meta = {}

    pools = [(-1, max(0, int(a.tp_slots)))] + [(p, max(0, int(a.pen_slots))) for p in range(n_pex)]
    pool_idxs = {oval: [] for oval, _ in pools}
    for l in range(LAYERS - 1):
        for e in range(E):
            o = owner[l + 1][e]
            key = -1 if o < 0 else o
            if key in pool_idxs:
                pool_idxs[key].append(l * E + e)

    same_counts = base_u8 is not None
    if same_counts:
        for oval, want_cap in pools:
            idxs = pool_idxs[oval]
            eff_cap = min(want_cap, len(idxs))
            cur_c = sum(1 for idx in idxs if base_u8[E + idx])
            if cur_c != eff_cap:
                same_counts = False
                break

    if same_counts:
        mix = bytearray(base_u8)
    else:
        mix = bytearray(nm)
        for oval, want_cap in pools:
            idxs = pool_idxs[oval]
            eff_cap = min(want_cap, len(idxs))
            if eff_cap <= 0:
                continue
            if base_u8 is not None:
                in_b = [idx for idx in idxs if base_u8[E + idx]]
                out_b = [idx for idx in idxs if not base_u8[E + idx]]
                if len(in_b) == eff_cap:
                    chosen = in_b
                elif len(in_b) < eff_cap:
                    out_b.sort(key=lambda idx: (-imp[idx], idx))
                    chosen = in_b + out_b[:eff_cap - len(in_b)]
                else:
                    in_b.sort(key=lambda idx: (-imp[idx], idx))
                    chosen = in_b[:eff_cap]
            else:
                s_idxs = sorted(idxs, key=lambda idx: (-imp[idx], idx))
                chosen = s_idxs[:eff_cap]
            for idx in chosen:
                mix[E + idx] = 1

    b_out = bytes(mix)
    sha = hashlib.sha256(b_out).hexdigest()
    n_mx = sum(b_out)
    dmb = int(base_meta.get("extra_bytes_an_expert") or 4970496)
    tp_mx = sum(1 for idx in pool_idxs[-1] if b_out[E + idx])
    nodes_rec = {"tp": {"mx": tp_mx, "extra_bytes": tp_mx * dmb, "extra_bytes_a_rank": (tp_mx * dmb) // 8}}
    pen_mx_sum = 0
    for p in range(n_pex):
        pm = sum(1 for idx in pool_idxs[p] if b_out[E + idx])
        pen_mx_sum += pm
        nodes_rec[f"p{p}"] = {"mx": pm, "extra_bytes": pm * dmb}

    aid = base_meta.get("aid") or ""
    if not aid and a.map and os.path.isfile(a.map):
        mb = open(a.map, "rb").read()
        if len(mb) >= 12 + 4 * n_pex + nm and mb[:8] == b"PEXMAP1\0":
            aid = hashlib.sha256(mb[8:12] + mb[12 + 4 * n_pex:]).hexdigest()[:8]

    rec = {
        "schema": 1,
        "name": base_meta.get("name") or f"mix-{n_mx}-{sha[:8]}",
        "kind": "mix",
        "base": a.base_part or base_meta.get("base") or "",
        "mx": a.mx_part or base_meta.get("mx") or "",
        "aid": aid,
        "n_mx": n_mx,
        "sha256": sha,
        "extra_bytes_an_expert": dmb,
        "nodes": nodes_rec,
        "layers_mixed": sum(1 for L in range(1, LAYERS) if 0 < sum(b_out[L * E:(L + 1) * E]) < E),
        "source": {"kind": "startup_promo", "tp_slots": tp_mx, "pen_slots": int(a.pen_slots)},
    }
    if a.placement:
        rec["placement"] = a.placement

    os.makedirs(os.path.dirname(os.path.abspath(a.out_u8)), exist_ok=True)
    with open(a.out_u8 + ".tmp", "wb") as f:
        f.write(b_out)
    os.replace(a.out_u8 + ".tmp", a.out_u8)
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json + ".tmp", "wb") as f:
            f.write((json.dumps(rec, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        os.replace(a.out_json + ".tmp", a.out_json)
    print(f"{sha} {n_mx} {tp_mx} {pen_mx_sum}")


def cmd_mkfake(a):
    tw = CODEC_TW[a.codec]
    rnd = random.Random(41 + tw)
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
                    for part in PARTS:
                        shp = whole_shape(w, part, tw, 1)
                        n = nbytes(DT[part], shp)
                        ts.append((PFX.format(L=L, e=e) + f"{w}.{part}", DT[part], shp, rnd.randbytes(n)))
            meta, off = {}, 0
            for k, dt, shp, b in ts:
                meta[k] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(b)]}
                off += len(b)
            meta["__metadata__"] = {"layer": str(L), "rank": str(r), "world": "8", "format": "arq",
                                    "codec": a.codec, "base_k": "3", "gn": "128", "fake": "arq_pack mkfake"}
            hb = json.dumps(meta, separators=(",", ":")).encode()
            hb += b" " * ((8 - len(hb) % 8) % 8)
            name = SRC.format(L=L, r=r)
            with open(os.path.join(a.out, name), "wb") as f:
                f.write(struct.pack("<Q", len(hb)))
                f.write(hb)
                for _, _, _, b in ts:
                    f.write(b)
            with open(os.path.join(a.out, name), "rb") as f:
                sums[name] = hashlib.sha256(f.read()).hexdigest()
    homes = [7, 6, 5, 2, 0, 1, 3, 4][:a.npex]
    owner = bytearray(b"\xff" * (LAYERS * E))
    for L in range(la, lb + 1):
        for e in range(ea, eb + 1):
            if a.npex > 0 and e % 4 == 3:
                owner[L * E + e] = (e // 4) % a.npex
    if a.npex > 0:
        with open(os.path.join(a.out, "fake.map"), "wb") as f:
            f.write(b"PEXMAP1\0" + struct.pack("<i", a.npex) + struct.pack(f"<{a.npex}i", *homes) + bytes(owner))
    json.dump(sums, open(os.path.join(a.out, "fake.sums.json"), "w"), indent=1)
    print(f"ARQ_MKFAKE_OK {a.codec} layers {la}-{lb}, experts {ea}-{eb} -> {a.out} (npex={a.npex})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("pack")
    x.add_argument("--src", required=True)
    x.add_argument("--map", default="")
    x.add_argument("--out", required=True)
    x.add_argument("--layer", type=int, required=True)
    x.add_argument("--codec", choices=sorted(CODEC_TW))
    x.add_argument("--sums")
    x.add_argument("--experts")
    x.set_defaults(fn=cmd_pack)
    x = sp.add_parser("index")
    x.add_argument("--rank", type=int, required=True)
    x.add_argument("--root", required=True)
    x.add_argument("--map", default="")
    x.add_argument("--layers")
    x.add_argument("--experts")
    x.set_defaults(fn=cmd_index)
    x = sp.add_parser("check")
    x.add_argument("--src", required=True)
    x.add_argument("--map", default="")
    x.add_argument("--out", required=True)
    x.add_argument("--layer", type=int, required=True)
    x.add_argument("--experts")
    x.set_defaults(fn=cmd_check)
    x = sp.add_parser("softpin")
    x.add_argument("--scores", required=True)
    x.add_argument("--map", default="")
    x.add_argument("--mix-u8", default="")
    x.add_argument("--seed-max", type=float, default=6.0)
    x.add_argument("--seed-min", type=float, default=1.0)
    x.add_argument("--out-softpin", required=True)
    x.add_argument("--out-kl", default="")
    x.add_argument("--tp-cap", type=int, default=14277)
    x.add_argument("--pex-cap", type=int, default=647)
    x.set_defaults(fn=cmd_softpin)
    x = sp.add_parser("build-mix")
    x.add_argument("--scores", required=True)
    x.add_argument("--map", default="")
    x.add_argument("--base-mix", default="")
    x.add_argument("--base-json", default="")
    x.add_argument("--usage", default="")
    x.add_argument("--tp-slots", type=int, required=True)
    x.add_argument("--pen-slots", type=int, default=0)
    x.add_argument("--base-part", default="")
    x.add_argument("--mx-part", default="")
    x.add_argument("--placement", default="")
    x.add_argument("--out-u8", required=True)
    x.add_argument("--out-json", default="")
    x.set_defaults(fn=cmd_build_mix)
    x = sp.add_parser("mkfake")
    x.add_argument("--out", required=True)
    x.add_argument("--codec", choices=sorted(CODEC_TW), default="pair_tcq")
    x.add_argument("--layers")
    x.add_argument("--experts")
    x.add_argument("--npex", type=int, default=2)
    x.set_defaults(fn=cmd_mkfake)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
