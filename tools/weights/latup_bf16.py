#!/usr/bin/env python3
"""latup_bf16.py extract RANK | index | check RANK   [--root DIR] [--expect SHA]

The BF16 latent-up slices of all 8 ranks on every node: what the sequence-parallel / asynchronous prefill of the k31
engine needs when the non-experts are BF16 (K31_NE=bf16; host/model.cpp reads index.latup.bf16.json and sets
m->latup_all = 2). The BF16 twin of ref/ours/tp8_latup_all.py (EXL3-5 slices, index.latup.json).

The routed-expert up projection W_up [7168, 3584] is TP8-sliced by output rows: rank t holds rows 896 t .. 896 t + 895
(index.tp<t>.even.json: ...block_sparse_moe.routed_expert_up_proj.weight, [896, 3584] BF16, 92 layers). In the
sequence-parallel prefill a rank applies the whole W_up to its OWN rows of the reduced latent, so it needs all 8 slices
(51.4 MB a layer, 4.73 GB; the engine does not load its own slice a second time: +4.14 GB a rank).

  extract RANK   on spark-(4+RANK): the rank's slices of index.tp<RANK>.even.json
                 -> ROOT/latup-bf16/latup.tp<RANK>.safetensors, keys "<key>@tp<RANK>" (the bytes as they are)
  -- then copy the 8 files into ROOT/latup-bf16/ of every TP node --
  index          on every node: ROOT/index.latup.bf16.json (key -> file; sha256 of the 8 files in its metadata).
                 Prints a combined sha256: it must be the same on all 8 nodes.
  check RANK     on spark-(4+RANK): 8 files, 92 slices [896, 3584] BF16 each, the files' sha256 as in the index, and
                 the own file byte-equal to the slices of index.tp<RANK>.even.json. Exit 1 on any difference.
                 A node can prove only its own file against real data: the other 7 files are right when all 8 nodes
                 pass AND print the same combined sha256. --expect SHA (the combined sha256 another node printed, or
                 its first digits) makes that comparison part of index / check: exit 1 when it differs.

ROOT: --root DIR (default /w/tp8, i.e. ~/expertatlas/kimi31/tp8 inside the fleet image). Plain Python 3, CPU only, no torch /
numpy: the slices are copied as raw bytes."""
import hashlib
import json
import os
import struct
import sys

KEY_PART = ".block_sparse_moe.routed_expert_up_proj.weight"
SHAPE = [896, 3584]
LAYERS = 92
SUB = "latup-bf16"
INDEX = "index.latup.bf16.json"
SLICE_BYTES = SHAPE[0] * SHAPE[1] * 2


def die(msg):
    print("LATUP_BF16 ERROR " + msg, flush=True)
    sys.exit(1)


def st_header(path):
    """(tensors {name: {dtype, shape, data_offsets}}, metadata, file offset of the data section)"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 1 << 30:
            die(f"{path}: not a safetensors file")
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {}) or {}
    return h, meta, 8 + n


def st_read(path, info, base):
    a, b = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        d = f.read(b - a)
    if len(d) != b - a:
        die(f"{path}: short read")
    return d


def st_write(path, tensors, meta):
    """tensors: [(name, dtype, shape, bytes)] -> a safetensors file (data from a 64-byte boundary, tmp + rename)"""
    hdr, off = {"__metadata__": meta}, 0
    for name, dtype, shape, data in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    js = json.dumps(hdr, separators=(",", ":")).encode()
    js += b" " * (-(8 + len(js)) % 64)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for _, _, _, data in tensors:
            f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def layer_of(key):
    p = key.find(".layers.")
    return int(key[p + 8:].split(".", 1)[0]) if p >= 0 else -1


def own_slices(root, rank):
    """[(key, file path, header info, data base)] of the rank's latent-up slices in the base index, by layer"""
    ip = os.path.join(root, f"index.tp{rank}.even.json")
    if not os.path.exists(ip):
        die(f"{ip} not found")
    wm = json.load(open(ip))["weight_map"]
    keys = sorted((k for k in wm if k.endswith(KEY_PART)), key=layer_of)
    if len(keys) != LAYERS or [layer_of(k) for k in keys] != list(range(1, LAYERS + 1)):
        die(f"{ip}: expected the up projections of layers 1..{LAYERS}, found {len(keys)}")
    heads, out = {}, []
    for k in keys:
        fp = os.path.join(root, wm[k])
        if fp not in heads:
            heads[fp] = st_header(fp)
        t, _, base = heads[fp]
        if k not in t:
            die(f"{k} not in {fp}")
        if t[k]["dtype"] != "BF16" or t[k]["shape"] != SHAPE or t[k]["data_offsets"][1] - t[k]["data_offsets"][0] != SLICE_BYTES:
            die(f"{k}: {t[k]['dtype']} {t[k]['shape']}, want BF16 {SHAPE}")
        out.append((k, fp, t[k], base))
    return out


def file_of(root, t):
    return os.path.join(root, SUB, f"latup.tp{t}.safetensors")


def extract(root, rank):
    sl = own_slices(root, rank)
    os.makedirs(os.path.join(root, SUB), exist_ok=True)
    tensors = [(f"{k}@tp{rank}", "BF16", SHAPE, st_read(fp, info, base)) for k, fp, info, base in sl]
    path = file_of(root, rank)
    st_write(path, tensors, {"what": "routed_expert_up_proj BF16 TP8 slice of this rank (rows 896 t .. of W_up)",
                             "tp_rank": str(rank), "tp_world": "8", "source": f"index.tp{rank}.even.json"})
    print(f"LATUP_BF16_EXTRACT rank {rank}: {len(tensors)} slices {SHAPE} BF16, {os.path.getsize(path) / 1e6:.1f} MB, "
          f"sha256 {sha256_file(path)[:16]} -> {path}", flush=True)


def read_set(root):
    """({key: relative file}, {file name: sha256}) of the 8 files, every tensor checked against the expected form"""
    wm, sums = {}, {}
    for t in range(8):
        f = file_of(root, t)
        if not os.path.exists(f):
            die(f"{f} not found (copy the 8 files of extract to every node first)")
        ten, meta, base = st_header(f)
        if os.path.getsize(f) != base + LAYERS * SLICE_BYTES:
            die(f"{f}: {os.path.getsize(f)} bytes, want {base + LAYERS * SLICE_BYTES} (a cut-off copy?)")
        if meta.get("tp_rank") != str(t):
            die(f"{f}: metadata tp_rank {meta.get('tp_rank')!r}, want {t}")
        sfx = f"@tp{t}"
        ks = sorted(ten, key=layer_of)
        if len(ks) != LAYERS or [layer_of(k) for k in ks] != list(range(1, LAYERS + 1)):
            die(f"{f}: expected layers 1..{LAYERS}, found {len(ks)} tensors")
        for k in ks:
            if (not k.endswith(KEY_PART + sfx) or ten[k]["dtype"] != "BF16" or ten[k]["shape"] != SHAPE
                    or ten[k]["data_offsets"][1] - ten[k]["data_offsets"][0] != SLICE_BYTES):
                die(f"{f}: unexpected tensor {k} {ten[k]['dtype']} {ten[k]['shape']}")
            wm[k] = f"{SUB}/latup.tp{t}.safetensors"
        sums[f"latup.tp{t}.safetensors"] = sha256_file(f)
    return wm, sums


def combined(sums):
    return hashlib.sha256("".join(sums[k] for k in sorted(sums)).encode()).hexdigest()


def expect_ok(sums, expect):
    if expect and not combined(sums).startswith(expect.lower()):
        die(f"combined sha256 {combined(sums)[:16]} differs from the expected {expect[:16]}: the 8 files here are not the other node's")


def index(root, expect=None):
    wm, sums = read_set(root)
    expect_ok(sums, expect)
    path = os.path.join(root, INDEX)
    with open(path + ".tmp", "w") as f:
        json.dump({"metadata": {"what": "routed_expert_up_proj BF16 slices of all 8 ranks (keys end in @tp<t>)",
                                "sha256": sums}, "weight_map": wm}, f)
    os.replace(path + ".tmp", path)
    print(f"LATUP_BF16_INDEX {len(wm)} tensors in 8 files, combined sha256 {combined(sums)[:16]} -> {path}", flush=True)


def check(root, rank, expect=None):
    ip = os.path.join(root, INDEX)
    if not os.path.exists(ip):
        die(f"{ip} not found (run index first)")
    idx = json.load(open(ip))
    wm, sums = read_set(root)
    if idx["weight_map"] != wm:
        die(f"{ip}: weight_map differs from the files (run index again)")
    if idx["metadata"]["sha256"] != sums:
        bad = [k for k in sums if idx["metadata"]["sha256"].get(k) != sums[k]]
        die(f"sha256 differs from the index: {bad}")
    expect_ok(sums, expect)
    ten, _, base = st_header(file_of(root, rank))
    n = 0
    for k, fp, info, b0 in own_slices(root, rank):
        if st_read(fp, info, b0) != st_read(file_of(root, rank), ten[f"{k}@tp{rank}"], base):
            die(f"layer {layer_of(k)}: latup.tp{rank}.safetensors differs from the slice of index.tp{rank}.even.json")
        n += 1
    print(f"LATUP_BF16_CHECK ok rank {rank}: 8 files x {LAYERS} slices, own file equals the base index ({n} slices), "
          f"combined sha256 {combined(sums)[:16]}", flush=True)


def main():
    a = sys.argv[1:]
    root = "/w/tp8"
    if "--root" in a:
        i = a.index("--root")
        root = a[i + 1]
        del a[i:i + 2]
    expect = None
    if "--expect" in a:
        i = a.index("--expect")
        expect = a[i + 1]
        del a[i:i + 2]
        if len(expect) < 8:
            die("--expect: give at least 8 hex digits")
    if len(a) == 2 and a[0] == "extract":
        extract(root, int(a[1]))
    elif len(a) == 1 and a[0] == "index":
        index(root, expect)
    elif len(a) == 2 and a[0] == "check":
        check(root, int(a[1]), expect)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
