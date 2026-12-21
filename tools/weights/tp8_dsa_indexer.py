#!/usr/bin/env python3
"""tp8_dsa_indexer.py: full (replicated) DSA indexer weights for every TP8 rank (Kimi-K3.1-Pro, k31 long-context phase).

The BF16 TP8 slices (tp8_reslice.py ne_rule) give rank t only 4 of the 32 index heads of
  language_model.model.layers.<L>.self_attn.indexer.wq_b.weight          [4096, 1536] -> rows 512t : 512t + 512
  language_model.model.layers.<L>.self_attn.indexer.weights_proj.weight  [32, 7168]   -> rows 4t : 4t + 4
for the 24 MLA layers (L % 4 == 3 and L = 92). Local top-k selection needs the full tensors on every rank (the long
context DSA spec 4.3 option A, 7.2 step 1). This writes them, un-sliced and byte-identical on every
rank, to <root>/tp8/dsa/dsa-indexer.tp<t>.safetensors and <root>/tp8/index.tp<t>.dsa.json. The engine loads that index
after index.tp<t>.even.json, so the full tensors replace the slices by key. Nothing existing is modified (the ne-even
files and the base index are only read).

Source: the rank's staged un-sliced source pieces <root>/ep8/mine (model.safetensors.index.json + model-*.safetensors),
the same pieces tp8_reslice.py cut the ne-even slices from.
File: BF16, key names unchanged, layer order, wq_b then weights_proj; every data offset is a multiple of 256 (both sizes
are), the data section starts at a 4096-byte file offset, no holes; __metadata__ carries no rank, so the file is the same
bytes on every rank.

  make   --rank t [--src DIR]            pure Python, CPU/disk only; refuses to overwrite
  verify --rank t [--expect_sha HEX]     shapes / dtypes / alignment, sha256, full == source, rank rows == ne-even slices
                                         -> one DSA_VERIFY PASS/FAIL line, <root>/tp8/verify.tp<t>.dsa.json
  stlib  --rank t                        (fleet image, CPU) safetensors + torch read every tensor back, bytes == own reader
<root> = /w inside the fleet container (~/expertatlas/kimi31 mounted), else ~/expertatlas/kimi31.
"""
import os, sys, json, struct, time, argparse, hashlib

ROOT = "/w" if os.path.isdir("/w/tp8") else os.path.expanduser("~/expertatlas/kimi31")
TP = 8
MLA_LAYERS = [L for L in range(93) if L == 92 or L % 4 == 3]
PARTS = {"wq_b.weight": [4096, 1536], "weights_proj.weight": [32, 7168]}      # full shapes; rows split evenly over TP
DATA_ALIGN, TENSOR_ALIGN = 4096, 256
FILE_META = {"format": "pt", "content": "DSA indexer wq_b + weights_proj, full (un-sliced), 24 MLA layers, BF16",
             "replicated": "true", "tp_world": str(TP), "note": "same bytes on every TP8 rank (tp8_dsa_indexer.py)"}


def key_of(L, part):
    return f"language_model.model.layers.{L}.self_attn.indexer.{part}"


KEYS = [key_of(L, p) for L in MLA_LAYERS for p in PARTS]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_tensor(path, hdr, base, key):
    a, b = hdr[key]["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        data = f.read(b - a)
    assert len(data) == b - a, (path, key)
    return data


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


OUT = None      # --out: the tp8 root


def paths(t):
    tp8 = OUT or os.path.join(ROOT, "tp8")
    rel = f"dsa/dsa-indexer.tp{t}.safetensors"
    return tp8, rel, os.path.join(tp8, rel), os.path.join(tp8, f"index.tp{t}.dsa.json")


def source_tensors(src):
    """-> {key: bytes} of the 48 full tensors from the staged source pieces (shape / dtype asserted)."""
    wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    hdrs, out = {}, {}
    for L in MLA_LAYERS:
        for part, shape in PARTS.items():
            k = key_of(L, part)
            f = os.path.join(src, wm[k])
            if f not in hdrs:
                hdrs[f] = read_header(f)
            h, base = hdrs[f]
            assert h[k]["dtype"] == "BF16" and h[k]["shape"] == shape, (k, h[k])
            out[k] = read_tensor(f, h, base, k)
            assert len(out[k]) == shape[0] * shape[1] * 2, k
    return out


def cmd_make(a):
    t = a.rank
    t0 = time.time()
    tp8, rel, path, idx_path = paths(t)
    if os.path.exists(path) or os.path.exists(idx_path):
        sys.exit(f"DSA_REFUSED existing outputs for rank {t} (move them to ~/trash/<date>/ first): {path} / {idx_path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    T = source_tensors(a.src)
    hdr, off = {}, 0
    for k in KEYS:
        assert off % TENSOR_ALIGN == 0 and len(T[k]) % TENSOR_ALIGN == 0, (k, off)
        hdr[k] = {"dtype": "BF16", "shape": PARTS[k.split("indexer.")[1]], "data_offsets": [off, off + len(T[k])]}
        off += len(T[k])
    hdr = {k: hdr[k] for k in sorted(hdr)}
    hdr["__metadata__"] = dict(FILE_META)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((DATA_ALIGN - (8 + len(hb)) % DATA_ALIGN) % DATA_ALIGN)
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    sha = hashlib.sha256()
    with open(tmp, "wb") as f:
        for blk in [struct.pack("<Q", len(hb)), hb] + [T[k] for k in KEYS]:
            f.write(blk)
            sha.update(blk)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    nb = 8 + len(hb) + off
    meta = {"tp_rank": t, "tp_world": TP, "set": "dsa", "content": FILE_META["content"], "replicated": True,
            "dtype": "BF16", "layers": MLA_LAYERS, "tensors": len(KEYS),
            "shapes": {"indexer." + p: s for p, s in PARTS.items()},
            "files": [{"file": rel, "bytes": nb, "tensors": len(KEYS), "sha256": sha.hexdigest()}], "bytes": nb,
            "source": "ep8/mine (staged un-sliced source pieces, model.safetensors.index.json)",
            "replaces": f"the 4-head slices of the same keys in index.tp{t}.even.json (wq_b rows {512 * t}:{512 * t + 512}, "
                        f"weights_proj rows {4 * t}:{4 * t + 4}); load this index after the base one",
            "alignment": "data_offsets multiples of 256 (relative to the data section, which starts at a 4096-byte file offset)",
            "paths": "relative to the tp8 directory (this file's directory)"}
    json.dump({"metadata": meta, "weight_map": {k: rel for k in sorted(KEYS)}}, open(idx_path + ".tmp", "w"), indent=0)
    os.replace(idx_path + ".tmp", idx_path)
    print(f"DSA_MAKE tp{t}: {len(KEYS)} tensors {nb} bytes sha256 {sha.hexdigest()} in {time.time() - t0:.1f} s -> {path}",
          flush=True)


def cmd_verify(a):
    t = a.rank
    t0 = time.time()
    tp8, rel, path, idx_path = paths(t)
    fails = []
    h, base = read_header(path)
    size = os.path.getsize(path)
    sha = sha256_file(path)
    # header: keys, dtypes, shapes, alignment, contiguity
    keys = sorted(k for k in h if k != "__metadata__")
    if keys != sorted(KEYS):
        fails.append(f"keys: {len(keys)} in file, expected {len(KEYS)}")
    if h.get("__metadata__") != FILE_META:
        fails.append(f"file metadata {h.get('__metadata__')}")
    if base % DATA_ALIGN:
        fails.append(f"data section at {base}")
    spans = sorted(tuple(h[k]["data_offsets"]) for k in keys)
    if spans[0][0] != 0 or any(x[1] != y[0] for x, y in zip(spans, spans[1:])) or base + spans[-1][1] != size:
        fails.append("data offsets not contiguous / size mismatch")
    for k in KEYS:
        v = h.get(k)
        shape = PARTS[k.split("indexer.")[1]]
        if v is None or v["dtype"] != "BF16" or v["shape"] != shape or v["data_offsets"][1] - v["data_offsets"][0] != shape[0] * shape[1] * 2:
            fails.append(f"{k}: {v}")
        elif v["data_offsets"][0] % TENSOR_ALIGN:
            fails.append(f"{k}: offset {v['data_offsets'][0]} not {TENSOR_ALIGN}-aligned")
    # index
    idx = json.load(open(idx_path))
    m = idx["metadata"]
    if sorted(idx["weight_map"]) != sorted(KEYS) or set(idx["weight_map"].values()) != {rel}:
        fails.append("index weight_map")
    if m.get("tp_rank") != t or m["files"][0]["sha256"] != sha or m["files"][0]["bytes"] != size:
        fails.append(f"index metadata (tp_rank {m.get('tp_rank')}, sha/bytes)")
    sha_ok = a.expect_sha is None or a.expect_sha == sha
    if not sha_ok:
        fails.append(f"sha256 {sha} != expected {a.expect_sha}")
    # data: full == source, rank rows == existing ne-even slices
    src = source_tensors(a.src)
    even = json.load(open(os.path.join(tp8, f"index.tp{t}.even.json")))["weight_map"]
    ehdr, n_src, n_slice = {}, 0, {p: 0 for p in PARTS}
    for k in KEYS:
        full = read_tensor(path, h, base, k)
        n_src += full == src[k]
        if full != src[k]:
            fails.append(f"{k}: differs from the source tensor")
        part = k.split("indexer.")[1]
        rows, cols = PARTS[part]
        per = rows // TP
        ef = os.path.join(tp8, even[k])
        if ef not in ehdr:
            ehdr[ef] = read_header(ef)
        eh, ebase = ehdr[ef]
        if eh[k]["dtype"] != "BF16" or eh[k]["shape"] != [per, cols]:
            fails.append(f"{k}: ne-even slice {eh[k]['dtype']} {eh[k]['shape']}")
            continue
        sl = read_tensor(ef, eh, ebase, k)
        ok = sl == full[per * t * cols * 2:per * (t + 1) * cols * 2]
        n_slice[part] += ok
        if not ok:
            fails.append(f"{k}: rows {per * t}:{per * (t + 1)} differ from the ne-even slice in {even[k]}")
    ok = not fails
    res = {"pass": ok, "rank": t, "file": rel, "bytes": size, "sha256": sha, "expect_sha": a.expect_sha, "tensors": len(keys),
           "full_eq_source": n_src, "slice_eq": n_slice, "wq_b_rows": [512 * t, 512 * t + 512],
           "weights_proj_rows": [4 * t, 4 * t + 4], "ne_even_files": sorted({even[k] for k in KEYS}), "fails": fails[:20],
           "sec": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(tp8, f"verify.tp{t}.dsa.json"), "w"), indent=1)
    print(f"DSA_VERIFY tp{t} {'PASS' if ok else 'FAIL'}: {len(keys)} tensors BF16 (24 x wq_b [4096, 1536] + 24 x weights_proj "
          f"[32, 7168]) offsets 256-aligned, {size} bytes sha256 {sha} ({'no expected sha given' if a.expect_sha is None else 'matches expected' if sha_ok else 'MISMATCH'}), "
          f"full == source {n_src}/48, ne-even slice == wq_b rows {512 * t}:{512 * t + 512} {n_slice['wq_b.weight']}/24, "
          f"== weights_proj rows {4 * t}:{4 * t + 4} {n_slice['weights_proj.weight']}/24, {time.time() - t0:.1f} s"
          + (f"  FAILS: {fails[:3]}" if fails else ""), flush=True)
    return ok


def cmd_stlib(a):
    import torch
    from safetensors import safe_open
    t = a.rank
    tp8, rel, path, _ = paths(t)
    h, base = read_header(path)
    bad = 0
    with safe_open(path, framework="pt", device="cpu") as f:
        ks = sorted(f.keys())
        for k in ks:
            x = f.get_tensor(k)
            if x.dtype != torch.bfloat16 or list(x.shape) != PARTS[k.split("indexer.")[1]] or \
                    x.contiguous().view(torch.int16).numpy().tobytes() != read_tensor(path, h, base, k):
                bad += 1
        meta = f.metadata()
    ok = bad == 0 and ks == sorted(KEYS) and meta == FILE_META
    print(f"DSA_STLIB tp{t} {'OK' if ok else 'FAIL'}: safetensors {len(ks)} tensors read back, {bad} differ from the raw bytes",
          flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "verify", "stlib"])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--src", default=os.path.join(ROOT, "ep8", "mine"))
    ap.add_argument("--expect_sha")
    ap.add_argument("--out", default=None, help="the tp8 root (default <root>/tp8)")
    a = ap.parse_args()
    global OUT
    OUT = a.out
    assert 0 <= a.rank < TP
    ok = {"make": lambda: cmd_make(a) or True, "verify": lambda: cmd_verify(a), "stlib": lambda: cmd_stlib(a)}[a.cmd]()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
