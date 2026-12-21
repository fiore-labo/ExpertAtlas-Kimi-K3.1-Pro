#!/usr/bin/env python3
"""tp8_latup_all.py extract RANK | index  [--root ROOT]: replicated latent-up slices for the sequence-parallel prefill
of the k31 engine.

The routed-expert up projection W_up [7168, 3584] (EXL3-5) is TP8-sliced by output columns: rank t holds the trellis of
its 896 outputs (index.tp<t>.exl3-K5.json: ...routed_expert_up_proj.{trellis,suh,svh}). In the sequence-parallel
prefill a rank applies W_up to its OWN rows of the reduced latent and so needs all 8 slices (16 MB a layer, 1.5 GB).

  extract RANK   ROOT/index.tp<RANK>.exl3-K5.json -> ROOT/latup-all/latup.tp<RANK>.safetensors, keys "<key>@tp<RANK>"
  index          (once the 8 files are in ROOT/latup-all/) -> ROOT/index.latup.json (key -> file) + sha256 list

ROOT: --root DIR (default /w/tp8). Plain Python 3: no torch, no numpy
. The bytes are copied as they are. The file layout is the one safetensors' save_file wrote before (tensors
ordered by dtype, larger dtype first in safetensors' order, then by name; header padded with spaces to a multiple of
8), so the data section and the tensor table equal the earlier files; only the order of the two metadata entries can
differ (safetensors wrote them in hash order)."""
import hashlib
import json
import os
import struct
import sys

# safetensors' Dtype order (save_file sorts the tensors by dtype, the larger first, then by name)
DTYPE_ORDER = ["BOOL", "F4", "F6_E2M3", "F6_E3M2", "U8", "I8", "F8_E5M2", "F8_E4M3", "F8_E8M0", "I16", "U16", "F16",
               "BF16", "I32", "U32", "F32", "F64", "I64", "U64"]
DT_SIZE = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
           "F64": 8, "I64": 8, "U64": 8}
SUB = "latup-all"
INDEX = "index.latup.json"


def die(msg):
    print("LATUP_ALL ERROR " + msg, flush=True)
    sys.exit(1)


def st_header(path):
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
    """tensors {name: (dtype, shape, bytes)} -> a safetensors file in save_file's layout (tmp, fsync, rename)"""
    for k, (dt, shape, data) in tensors.items():
        n = DT_SIZE[dt]
        for s in shape:
            n *= s
        if n != len(data):
            die(f"{k}: {len(data)} bytes for {dt} {shape}")
    order = sorted(tensors, key=lambda k: (-DTYPE_ORDER.index(tensors[k][0]), k))
    hdr, off = {"__metadata__": meta}, 0
    for k in order:
        dt, shape, data = tensors[k]
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in order:
            f.write(tensors[k][2])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def extract(root, rank):
    ip = os.path.join(root, f"index.tp{rank}.exl3-K5.json")
    if not os.path.exists(ip):
        die(f"{ip} not found")
    idx = json.load(open(ip))["weight_map"]
    keys = sorted(k for k in idx if ".routed_expert_up_proj." in k and k.rsplit(".", 1)[1] in ("trellis", "suh", "svh"))
    if not keys or len(keys) % 3:
        die(f"{ip}: {len(keys)} latent-up tensors")
    heads, out = {}, {}
    for k in keys:
        fp = os.path.join(root, idx[k])
        if fp not in heads:
            heads[fp] = st_header(fp)
        t, _, base = heads[fp]
        if k not in t:
            die(f"{k} not in {fp}")
        out[f"{k}@tp{rank}"] = (t[k]["dtype"], t[k]["shape"], st_read(fp, t[k], base))
    os.makedirs(os.path.join(root, SUB), exist_ok=True)
    path = os.path.join(root, SUB, f"latup.tp{rank}.safetensors")
    st_write(path, out, {"what": "routed_expert_up_proj TP8 slice of this rank", "source": f"index.tp{rank}.exl3-K5.json"})
    k0 = keys[0] + f"@tp{rank}"
    print(f"LATUP_EXTRACT rank {rank}: {len(out)} tensors ({len(out) // 3} layers), first {keys[0]} "
          f"{tuple(out[k0][1])} {out[k0][0]}, {os.path.getsize(path) / 1e6:.1f} MB", flush=True)


def index(root):
    wm, sums = {}, {}
    for r in range(8):
        f = os.path.join(root, SUB, f"latup.tp{r}.safetensors")
        if not os.path.exists(f):
            die(f"{f} not found (the 8 files of extract first)")
        t, _, _ = st_header(f)
        for k in sorted(t):
            if not k.endswith(f"@tp{r}"):
                die(f"{f}: unexpected tensor {k}")
            wm[k] = f"{SUB}/latup.tp{r}.safetensors"
        sums[f"latup.tp{r}.safetensors"] = sha256_file(f)
    path = os.path.join(root, INDEX)
    with open(path + ".tmp", "w") as fh:
        json.dump({"metadata": {"what": "routed_expert_up_proj slices of all 8 ranks (keys end in @tp<t>)", "sha256": sums},
                   "weight_map": wm}, fh)
    os.replace(path + ".tmp", path)
    allsum = hashlib.sha256("".join(sums[k] for k in sorted(sums)).encode()).hexdigest()
    print(f"LATUP_INDEX {len(wm)} tensors in 8 files, combined sha256 {allsum[:16]}", flush=True)


def main():
    a = sys.argv[1:]
    root = "/w/tp8"
    if "--root" in a:
        i = a.index("--root")
        root = a[i + 1]
        del a[i:i + 2]
    if len(a) == 2 and a[0] == "extract":
        extract(root, int(a[1]))
    elif len(a) == 1 and a[0] == "index":
        index(root)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
