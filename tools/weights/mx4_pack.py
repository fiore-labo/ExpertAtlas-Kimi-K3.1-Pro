#!/usr/bin/env python3
"""mx4_pack.py: cut the checkpoint's MXFP4 routed experts into TP8 slices in the engine's
MX4T block order (kernels/exl3/mx4_fmt.h) for the TP ranks and the PEX nodes. Bytes are only reordered: no GPU, no
quantization, nothing is lost (`check` puts every tensor back and compares sha256 with the source).

  pack  --src DIR --map MAP --out OUT [--layers A-B] [--tp 0,3] [--pex 2] [--tag Q]
      DIR = un-sliced source pieces (model.safetensors.index.json + model-*.safetensors with
      ...experts.E.w1|w2|w3.weight_packed / weight_scale), e.g. a TP node's ~/expertatlas/kimi31/ep8/rank<r> (its 112 experts a
      layer). MAP = the PEX placement (PEXMAP1: owner[93][896], -1 = TP). For every layer and source expert:
        owner -1 (TP):  OUT/tp<t>/expertsmx/L??/src<Q>.safetensors, t = 0..7: rank t's slice, tensors
                        ...experts.E.w1|w2|w3.mx4 (U8 [731136]); goes to ~/expertatlas/kimi31/tp8/expertsmx/ on rank t's node
        owner p (PEX):  OUT/pex/p<p>/L??.q<Q>.safetensors: all 8 slices, tensors ...experts.E.w1|w2|w3.mx4@tp<t>;
                        goes to <pack dir>/p<p>/ on PEX node p
      Q (--tag, default: from --src's last path component, else 0) only names the files of this source.
      Every file gets a sidecar FILE.sha256 ("<sha256 of the source-order slice>  <tensor>" a line).
      Files are written tensor by tensor: the process holds one matrix at a time (about 50 MB), whatever the layer.
      --tp / --pex: only these destinations (small disks: one destination at a time).
  check FILE.safetensors [...]      un-permute every tensor and compare with the sidecar (after a copy to its node)
  index --rank T --root ROOT --map MAP [--layers A-B] [--name mx4] [--experts A-B]
      on rank T's node: ROOT/expertsmx/L??/src?.safetensors -> ROOT/index.tp<T>.<name>.json (the overlay host/model.cpp
      loads with K31_XMX=1); every TP expert of the map must be there once (--experts: only this range is required,
      for tests with a partial source).
  selftest                           synthetic round trip and decode cross-check (numpy only, no files)
  mkfake --out DIR [--layers 1-2] [--experts 0-15] [--scales 126-128]
      a tiny fake source (random bytes, real shapes) + map for end-to-end tests; --scales near 127 makes every fp32
      sum of small integer inputs exact (tests/exl3/mx4_cpu.cpp then checks the emulated kernel walks bit for bit)

Scales: the engine's decode is exact for scale bytes 2..252. A group with scale 0 dequantizes to zeros in the
checkpoint's own arithmetic; it is stored as zeros (signs kept) with scale 127. Any other scale outside 2..252 stops the
run (counts are printed per layer and noted in the sidecars' first line)."""
import sys, os, json, struct, hashlib, argparse
import numpy as np

D, I, IR, E, TP, LAYERS = 3584, 3072, 384, 896, 8, 93
BLK = 272
SLICE = (D // 32) * (IR // 16) * BLK            # 731,136 bytes: every slice of every matrix
PFX = "language_model.model.layers.{L}.block_sparse_moe.experts.{e}."
WN = ("w1", "w2", "w3")
SHAPES = {"w1": (I, D), "w3": (I, D), "w2": (D, I)}     # [outputs N][inputs K] of the whole matrix


# ------------------------------------------------------------------------------------------------ the block order
def tile_pack(wp, sc):
    """wp uint8 [N][K/2] (weight_packed rows), sc uint8 [N][K/32] -> MX4T bytes [(K/32) (N/16) 272]"""
    N, K2 = wp.shape
    nt, nk = N // 16, K2 // 16
    assert N % 16 == 0 and K2 % 16 == 0 and sc.shape == (N, nk)
    # wp[c][h][g] [j][tile][w][t] -> [j][c][tile][g][t][w][h]; sc[c][h][g][j] -> [j][c][g][h]
    a = wp.reshape(nt, 2, 8, nk, 2, 2, 4).transpose(3, 0, 4, 2, 6, 5, 1).reshape(nk, nt, 256)
    s = sc.reshape(nt, 2, 8, nk).transpose(3, 0, 2, 1).reshape(nk, nt, 16)
    return np.concatenate([a, s], axis=2).reshape(-1)


def tile_unpack(blob, N, K):
    """the inverse: MX4T bytes -> (wp [N][K/2], sc [N][K/32])"""
    nt, nk = N // 16, K // 32
    b = np.asarray(blob, dtype=np.uint8).reshape(nk, nt, BLK)
    wp = b[:, :, :256].reshape(nk, nt, 2, 8, 4, 2, 2).transpose(1, 6, 3, 0, 2, 5, 4).reshape(N, K // 2)
    sc = b[:, :, 256:].reshape(nk, nt, 8, 2).transpose(1, 3, 2, 0).reshape(N, nk)
    return np.ascontiguousarray(wp), np.ascontiguousarray(sc)


def canon(wp, sc):
    """groups with scale 0 -> zeros with their signs, scale 127 (returns copies when it changes something);
    counts: (scale-0 groups, groups with another scale outside 2..252)"""
    z = sc == 0
    bad = int(((sc == 1) | (sc > 252)).sum())
    nz = int(z.sum())
    if nz:
        wp = wp.copy(); sc = sc.copy()
        m = np.repeat(z, 16, axis=1)            # a scale group = 16 packed bytes of the row
        wp[m] &= 0x88
        sc[z] = 127
    return wp, sc, nz, bad


def slices(w, wp, sc):
    """the 8 TP slices of a whole matrix (source order): [(wp_t, sc_t, N_t, K_t)]"""
    out = []
    for t in range(TP):
        if w == "w2":       # input columns [384 t, 384 t + 384)
            a, s = wp[:, 192 * t:192 * (t + 1)], sc[:, 12 * t:12 * (t + 1)]
        else:               # output rows [384 t, 384 t + 384)
            a, s = wp[IR * t:IR * (t + 1)], sc[IR * t:IR * (t + 1)]
        out.append((np.ascontiguousarray(a), np.ascontiguousarray(s)))
    return out


def slice_shape(w):
    return (D, IR) if w == "w2" else (IR, D)    # [N][K] of a slice


def src_sha(a, s):
    h = hashlib.sha256(); h.update(a.tobytes()); h.update(s.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ safetensors
def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def st_read(path, hdr, base, key):
    b0, b1 = hdr[key]["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + b0)
        a = np.frombuffer(f.read(b1 - b0), dtype=np.uint8)
    assert a.size == b1 - b0, f"{path}: short read of {key}"
    return a


FILE_SHA = {}      # path -> the whole file's sha256, as written


class StWriter:
    """a safetensors file written tensor by tensor (every tensor U8 [SLICE], in the order of `keys`): the header first,
    then the data as it comes, so a layer never sits in memory. Every tensor is at a 64-byte offset of a data section
    that starts at a multiple of 4096 in the file (the engine keeps offsets mod 256: the blocks stay 64-byte aligned)."""
    def __init__(self, path, keys, metadata):
        assert SLICE % 64 == 0
        meta = {k: {"dtype": "U8", "shape": [SLICE], "data_offsets": [i * SLICE, (i + 1) * SLICE]} for i, k in enumerate(keys)}
        meta["__metadata__"] = {k: str(v) for k, v in metadata.items()}
        hb = json.dumps(meta, separators=(",", ":")).encode()
        hb += b" " * ((-(len(hb) + 8)) % 4096)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.keys, self.n, self.sha = path, keys, 0, []
        self.f = open(path + ".tmp", "wb")
        self.f.write(struct.pack("<Q", len(hb))); self.f.write(hb)
        # the whole file's sha256 as it is written (the bytes are not changed): the tool
        # sends the file without reading it again (FILE_SHA: {path: sha256}, written to OUT/.sha256.json by cmd_pack)
        self.whole = hashlib.sha256(struct.pack("<Q", len(hb))); self.whole.update(hb)

    def add(self, key, blob, sha):
        assert self.keys[self.n] == key and blob.size == SLICE, f"{self.path}: tensor order"
        b = blob.tobytes()
        self.f.write(b); self.whole.update(b); self.n += 1; self.sha.append((sha, key))

    def close(self, note):
        assert self.n == len(self.keys), f"{self.path}: {self.n} of {len(self.keys)} tensors written"
        self.f.close()
        with open(self.path + ".sha256", "w") as f:
            f.write(f"# {note}\n"); f.writelines(f"{h}  {k}\n" for h, k in self.sha)
        os.replace(self.path + ".tmp", self.path)
        FILE_SHA[self.path] = self.whole.hexdigest()
        return self.n * SLICE

    def abort(self):
        self.f.close(); os.remove(self.path + ".tmp")


def read_map(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"PEXMAP1\0", f"{path}: not a PEXMAP1 file"
        n_pex = struct.unpack("<i", f.read(4))[0]
        home = list(struct.unpack(f"<{n_pex}i", f.read(4 * n_pex)))
        owner = np.frombuffer(f.read(LAYERS * E), dtype=np.int8).reshape(LAYERS, E)
    return n_pex, home, owner


def layer_range(s, lo=1, hi=LAYERS - 1):
    if not s: return lo, hi
    a, _, b = s.partition("-")
    return int(a), int(b or a)


# ------------------------------------------------------------------------------------------------ pack
def cmd_pack(a):
    n_pex, home, owner = read_map(a.map)
    la, lb = layer_range(a.layers)
    tag = a.tag
    if tag is None:
        tail = os.path.basename(os.path.normpath(a.src))
        tag = tail[4:] if tail.startswith("rank") and tail[4:].isdigit() else "0"
    only_tp = None if a.tp is None else {int(x) for x in a.tp.split(",") if x != ""}
    only_pex = None if a.pex is None else {int(x) for x in a.pex.split(",") if x != ""}
    if only_tp is not None and only_pex is None: only_pex = set()
    if only_pex is not None and only_tp is None: only_tp = set()
    wm = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    hdrs = {}

    def hdr_of(rel):
        if rel not in hdrs: hdrs[rel] = st_header(os.path.join(a.src, rel))
        return hdrs[rel]

    tot_tp, tot_pex, tot_z = 0, 0, 0
    for L in range(la, lb + 1):
        es = [e for e in range(E) if PFX.format(L=L, e=e) + "w1.weight_packed" in wm]
        if not es: continue
        # the layer's files and their tensors in write order (expert, matrix [, slice]); nothing is held in memory
        tp_keys, px_keys = {t: [] for t in range(TP)}, {}
        for e in es:
            p = int(owner[L][e])
            kb = PFX.format(L=L, e=e)
            if p < 0:
                for t in range(TP):
                    if only_tp is None or t in only_tp: tp_keys[t] += [kb + w + ".mx4" for w in WN]
            elif only_pex is None or p in only_pex:
                px_keys.setdefault(p, []).extend(kb + w + f".mx4@tp{t}" for w in WN for t in range(TP))
        md = {"format": "mx4t", "layer": L, "source": tag}
        wt = {t: StWriter(os.path.join(a.out, f"tp{t}", "expertsmx", f"L{L:02d}", f"src{tag}.safetensors"), tp_keys[t],
                          dict(md, tp_rank=t, experts=len(tp_keys[t]) // 3)) for t in range(TP) if tp_keys[t]}
        wx = {p: StWriter(os.path.join(a.out, "pex", f"p{p}", f"L{L:02d}.q{tag}.safetensors"), px_keys[p],
                          dict(md, pex=p, experts=len(px_keys[p]) // 24)) for p in sorted(px_keys)}
        nz_l = bad_l = 0
        try:
            for e in es:
                p = int(owner[L][e])
                if (p < 0 and not wt) or (p >= 0 and p not in wx): continue
                for w in WN:
                    N, K = SHAPES[w]
                    kb = PFX.format(L=L, e=e) + w
                    rel = wm[kb + ".weight_packed"]; hdr, base = hdr_of(rel)
                    rel2 = wm[kb + ".weight_scale"]; hdr2, base2 = hdr_of(rel2)
                    assert hdr[kb + ".weight_packed"]["shape"] == [N, K // 2] and hdr[kb + ".weight_packed"]["dtype"] == "U8", f"{kb}.weight_packed: unexpected shape / dtype"
                    assert hdr2[kb + ".weight_scale"]["shape"] == [N, K // 32] and hdr2[kb + ".weight_scale"]["dtype"] == "U8", f"{kb}.weight_scale: unexpected shape / dtype"
                    wp = st_read(os.path.join(a.src, rel), hdr, base, kb + ".weight_packed").reshape(N, K // 2)
                    sc = st_read(os.path.join(a.src, rel2), hdr2, base2, kb + ".weight_scale").reshape(N, K // 32)
                    wp, sc, nz, bad = canon(wp, sc)
                    nz_l += nz; bad_l += bad
                    if bad_l: raise ValueError(f"L{L}: {kb} has scale groups outside 2..252 (not 0): the engine's decode does not cover them")
                    for t, (sa, ss) in enumerate(slices(w, wp, sc)):
                        if p < 0 and t not in wt: continue
                        blob = tile_pack(sa, ss)
                        if p < 0: wt[t].add(kb + ".mx4", blob, src_sha(sa, ss))
                        else: wx[p].add(kb + f".mx4@tp{t}", blob, src_sha(sa, ss))
        except BaseException as ex:
            for x in list(wt.values()) + list(wx.values()): x.abort()
            if isinstance(ex, ValueError): sys.exit(f"MX4_PACK_FAILED {ex}")
            raise
        note = f"mx4t layer {L} source {tag}: scale-0 groups rewritten in this layer {nz_l}"
        tot_tp += sum(x.close(note) for x in wt.values())
        tot_pex += sum(x.close(note) for x in wx.values())
        tot_z += nz_l
        print(f"L{L}: {len(es)} source experts ({sum(1 for e in es if owner[L][e] < 0)} TP, {sum(1 for e in es if owner[L][e] >= 0)} PEX), scale-0 groups {nz_l}", flush=True)
    sums = {os.path.relpath(p, a.out): h for p, h in FILE_SHA.items()}      # for the weights tool
    with open(os.path.join(a.out, ".sha256.json.tmp"), "w") as f:
        json.dump(sums, f)
    os.replace(os.path.join(a.out, ".sha256.json.tmp"), os.path.join(a.out, ".sha256.json"))
    print(f"MX4_PACK_OK source {tag}: TP {tot_tp / 1e9:.2f} GB, PEX {tot_pex / 1e9:.2f} GB, scale-0 groups {tot_z} -> {a.out}")


# ------------------------------------------------------------------------------------------------ check
def cmd_check(a):
    bad = n = 0
    for path in a.files:
        hdr, base = st_header(path)
        want = {}
        with open(path + ".sha256") as f:
            for ln in f:
                if ln.startswith("#"): continue
                h, k = ln.split(None, 1); want[k.strip()] = h
        keys = [k for k in hdr if k != "__metadata__"]
        if set(keys) != set(want): print(f"{path}: tensors differ from the sidecar"); bad += 1; continue
        for k in keys:
            w = k.split(".")[7]
            N, K = slice_shape(w)
            b = st_read(path, hdr, base, k)
            if hdr[k]["data_offsets"][0] % 64 or base % 4096 or b.size != SLICE:
                print(f"{path}: {k} misplaced (offset {hdr[k]['data_offsets'][0]}, data at {base}, {b.size} bytes)"); bad += 1; continue
            wp, sc = tile_unpack(b, N, K)
            n += 1
            if src_sha(wp, sc) != want[k]: print(f"{path}: {k} sha256 mismatch"); bad += 1
            elif ((sc < 2) | (sc > 252)).any(): print(f"{path}: {k} has scales outside 2..252"); bad += 1
    print(("MX4_CHECK_OK" if not bad else "MX4_CHECK_FAILED") + f": {n} tensors of {len(a.files)} files, {bad} bad")
    sys.exit(1 if bad else 0)


# ------------------------------------------------------------------------------------------------ index
def cmd_index(a):
    import glob
    n_pex, home, owner = read_map(a.map)
    la, lb = layer_range(a.layers)
    ea, eb = layer_range(a.experts, 0, E - 1)
    root = os.path.expanduser(a.root)
    wm, bad = {}, []
    for L in range(la, lb + 1):
        files = sorted(glob.glob(f"{root}/expertsmx/L{L:02d}/src*.safetensors"))
        seen = {}
        for p in files:
            rel = os.path.relpath(p, root)
            hdr, base = st_header(p)
            if base % 4096: bad.append(f"{rel}: data section at {base} (want a multiple of 4096)")
            for k, v in hdr.items():
                if k == "__metadata__": continue
                parts = k.split(".")
                if len(parts) != 9 or parts[8] != "mx4" or int(parts[3]) != L: bad.append(f"{rel}: unexpected tensor {k}"); continue
                if k in wm: bad.append(f"{k} in {wm[k]} and {rel}"); continue
                if v["dtype"] != "U8" or v["shape"] != [SLICE] or v["data_offsets"][0] % 64: bad.append(f"{k}: dtype / shape / offset {v}"); continue
                wm[k] = rel
                seen.setdefault(int(parts[6]), set()).add(parts[7])
        want = [e for e in range(ea, eb + 1) if owner[L][e] < 0]
        miss = [e for e in want if seen.get(e) != set(WN)]
        extra = [e for e in seen if owner[L][e] >= 0]
        if miss: bad.append(f"L{L}: {len(miss)} TP experts missing or incomplete (first {miss[:5]})")
        if extra: bad.append(f"L{L}: {len(extra)} experts here that the map gives to PEX nodes (first {extra[:5]})")
        print(f"L{L}: {len(files)} files, {len(seen)} experts (map: {len(want)} on the TP ranks)", flush=True)
    if bad:
        print("MX4_INDEX_FAILED", *bad[:20], sep="\n  "); sys.exit(1)
    out = f"{root}/index.tp{a.rank}.{a.name}.json"
    json.dump({"metadata": {"format": "mx4t", "layers": f"{la}-{lb}", "rank": a.rank, "keys": len(wm), "map": os.path.basename(a.map)},
               "weight_map": wm}, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    print(f"MX4_INDEX_OK rank {a.rank}: {len(wm)} tensors of layers {la}-{lb} -> {out}")


# ------------------------------------------------------------------------------------------------ tests
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def dequant_bits(wp, sc):
    """the checkpoint's dequant as bf16 bits [N][K] (fp32 product, round to nearest even)"""
    N = wp.shape[0]
    nib = np.stack((wp & 15, wp >> 4), -1).reshape(N, -1)
    v = E2M1[nib & 7] * np.where(nib & 8, np.float32(-1), np.float32(1))
    s = (sc.astype(np.uint32) << 23).view(np.float32)
    with np.errstate(all="ignore"):
        p = (v.reshape(N, -1, 32) * s[:, :, None]).reshape(N, -1).astype(np.float32)
    u = p.view(np.uint32).astype(np.uint64)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def lut_bits(blob, N, K):
    """the engine's decode (mx4_fmt.h: table + scale term) of an MX4T slice -> bf16 bits [N][K]"""
    def half(n):
        c, s = n & 7, (n & 8) << 12
        return s if c == 0 else s | ((1 + (c >> 1)) << 7) | (0x40 if c >= 2 and c & 1 else 0) | 1
    lut = np.array([half(b & 15) | half(b >> 4) << 16 for b in range(256)], dtype=np.uint64)
    nt, nk = N // 16, K // 32
    b = blob.reshape(nk, nt, BLK)
    W = np.zeros((N, K), dtype=np.uint16)
    j, c = np.meshgrid(np.arange(nk), np.arange(nt), indexing="ij")
    for tile in range(2):
        for lane in range(32):
            for bp in range(4):
                byte = b[:, :, tile * 128 + 4 * lane + bp]
                sk = ((b[:, :, 256 + 2 * (lane >> 2) + (bp & 1)].astype(np.int64) - 2) << 7) - 1
                p = lut[byte]
                p = (p + (p & 0x00010001) * (sk.astype(np.uint64) & 0xffffffff)) & 0xffffffff
                row = 16 * c + (lane >> 2) + 8 * (bp & 1)
                col = 32 * j + 16 * tile + 2 * (lane & 3) + 8 * (bp >> 1)
                W[row, col] = (p & 0xffff).astype(np.uint16); W[row, col + 1] = (p >> 16).astype(np.uint16)
    return W


def fake_matrix(rng, N, K, zero_groups=0, lo=2, hi=252):
    wp = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    sc = rng.integers(lo, hi + 1, size=(N, K // 32), dtype=np.uint8)
    sc[rng.integers(0, N, 64), rng.integers(0, K // 32, 64)] = np.array([lo, hi] * 32, dtype=np.uint8)   # the range's ends
    for _ in range(zero_groups): sc[rng.integers(0, N), rng.integers(0, K // 32)] = 0
    return wp, sc


def cmd_selftest(a):
    rng = np.random.default_rng(31)
    for w in WN:
        N, K = SHAPES[w]
        wp0, sc0 = fake_matrix(rng, N, K, zero_groups=5)
        ref = dequant_bits(wp0, sc0)                         # the checkpoint's values, before any rewriting
        wp, sc, nz, bad = canon(wp0, sc0)
        assert nz >= 1 and bad == 0
        assert (dequant_bits(wp, sc) == ref).all(), "rewriting the scale-0 groups changed a value"
        for t, (sa, ss) in enumerate(slices(w, wp, sc)):
            Ns, Ks = slice_shape(w)
            blob = tile_pack(sa, ss)
            assert blob.size == SLICE and blob.dtype == np.uint8
            ua, us = tile_unpack(blob, Ns, Ks)
            assert (ua == sa).all() and (us == ss).all(), "unpack(pack) differs"
            if t in (0, 5):
                got = lut_bits(blob, Ns, Ks)
                want = ref[:, IR * t:IR * (t + 1)] if w == "w2" else ref[IR * t:IR * (t + 1)]
                assert (got == want).all(), f"{w} slice {t}: decode differs from the checkpoint's dequant"
        print(f"{w}: 8 slices round trip, decode of slices 0 and 5 == dequant bit for bit ({nz} scale-0 groups)")
    wp, sc = fake_matrix(rng, 32, 64); sc[3, 1] = 1; sc[9, 0] = 253
    assert canon(wp, sc)[3] == 2
    print("MX4_SELFTEST_OK")


def cmd_mkfake(a):
    """a tiny fake source (random bytes with the real shapes) and a map: experts e % 4 == 3 go to PEX node e % 2"""
    rng = np.random.default_rng(7)
    la, lb = layer_range(a.layers, 1, 2)
    ea, eb = layer_range(a.experts, 0, 15)
    slo, shi = layer_range(a.scales, 2, 252)
    os.makedirs(a.out, exist_ok=True)
    wm = {}
    for L in range(la, lb + 1):
        ts = []
        for e in range(ea, eb + 1):
            for w in WN:
                N, K = SHAPES[w]
                wp, sc = fake_matrix(rng, N, K, zero_groups=1 if e == ea else 0, lo=slo, hi=shi)
                ts += [(PFX.format(L=L, e=e) + w + ".weight_packed", wp, [N, K // 2]), (PFX.format(L=L, e=e) + w + ".weight_scale", sc, [N, K // 32])]
        meta, off = {}, 0
        for k, arr, shp in ts:
            meta[k] = {"dtype": "U8", "shape": shp, "data_offsets": [off, off + arr.size]}; off += arr.size
        hb = json.dumps(meta, separators=(",", ":")).encode()
        name = f"model-{L:05d}-of-fake.safetensors"
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(struct.pack("<Q", len(hb))); f.write(hb)
            for k, arr, shp in ts: f.write(arr.tobytes())
        for k, arr, shp in ts: wm[k] = name
    json.dump({"metadata": {"fake": True}, "weight_map": wm}, open(os.path.join(a.out, "model.safetensors.index.json"), "w"))
    owner = np.full((LAYERS, E), -1, dtype=np.int8)
    for e in range(E):
        if e % 4 == 3: owner[1:, e] = e % 2
    with open(os.path.join(a.out, "fake.map"), "wb") as f:
        f.write(b"PEXMAP1\0"); f.write(struct.pack("<i", 2)); f.write(struct.pack("<2i", 7, 6)); f.write(owner.tobytes())
    print(f"MX4_MKFAKE_OK layers {la}-{lb}, experts {ea}-{eb} -> {a.out} (map: {a.out}/fake.map)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("pack"); x.add_argument("--src", required=True); x.add_argument("--map", required=True); x.add_argument("--out", required=True)
    x.add_argument("--layers"); x.add_argument("--tp"); x.add_argument("--pex"); x.add_argument("--tag"); x.set_defaults(fn=cmd_pack)
    x = sp.add_parser("check"); x.add_argument("files", nargs="+"); x.set_defaults(fn=cmd_check)
    x = sp.add_parser("index"); x.add_argument("--rank", type=int, required=True); x.add_argument("--root", default="~/expertatlas/kimi31/tp8"); x.add_argument("--map", required=True)
    x.add_argument("--layers"); x.add_argument("--name", default="mx4"); x.add_argument("--experts"); x.set_defaults(fn=cmd_index)
    x = sp.add_parser("selftest"); x.set_defaults(fn=cmd_selftest)
    x = sp.add_parser("mkfake"); x.add_argument("--out", required=True); x.add_argument("--layers"); x.add_argument("--experts"); x.add_argument("--scales"); x.set_defaults(fn=cmd_mkfake)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
