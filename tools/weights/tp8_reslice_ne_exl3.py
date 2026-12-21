#!/usr/bin/env python3
"""tp8_reslice_ne_exl3.py: TP8 rank slices of the non-expert EXL3 overlays (Kimi-K3.1-Pro, k31 engine). Own code.

Source (whole matrices, present on every rank): <root>/neq_all/ne-exl3-K{5,4}-L00..92.safetensors, ne-exl3-K6-head.safetensors
  keys language_model.model.layers.<L>.<module>.{trellis,suh,svh,mcg} and language_model.lm_head.{...}; exllamav3 1.6.6, mcg.
  EXL3 W [k, n] (y = x W): W = diag(suh) H W_hat H diag(svh), H block-diagonal 128 x 128; trellis int16 [k/16, n/16, 16K].
Split rule = tp8_reslice.ne_rule (the BF16 TP8 rule, latent down with latent_rows(t, "aligned")), on the torch weight
[out = n, in = k]:
  output split (torch dim 0, rows a:b):  trellis[:, a/16:b/16]   svh[a:b]   suh whole   mcg
  input split  (torch dim 1, cols a:b):  trellis[a/16:b/16]      suh[a:b]   svh whole   mcg
  exact only if a and b are multiples of 128 (Hadamard blocks): asserted for every matrix (so latent down must be "aligned").
Files: per-tensor data offsets are 256-byte aligned for trellis / suh / svh (all trellis first, then suh/svh, then the 4-byte
mcg markers), the data section starts at a 4096-byte file offset; a layer never straddles two files.

  slice  --rank t [--sets K5,K4,K6]  pure-bytes slicing -> <root>/tp8/{ne-exl3-K5,ne-exl3-K4,head-exl3-K6}/ and
                                     <root>/tp8/index.tp<t>.{exl3-K5,exl3-K4,head-K6}.json (refuses to overwrite)
  verify --rank t [--sets ...]       fleet image (torch, exllamav3 1.6.6, libk31exl3.so = kernels/exl3/exl3.cu):
                                     completeness/shapes/alignment, bytes, reconstruct(slice) == reconstruct(whole)[range]
                                     bit-exact (k31_exl3_reconstruct; exllamav3 cross-check on the first layer of each
                                     type), partial sums / concatenation of all 8 rank slices vs x @ W (one x per type).
                                     -> <root>/tp8/verify.tp<t>.exl3.json
  all    --rank t                    slice, then verify
<root> = /w inside the fleet container (~/expertatlas/kimi31 mounted), else ~/expertatlas/kimi31.
"""
import os, sys, json, struct, time, argparse, ast, glob

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/w" if os.path.isdir("/w/neq_all") else os.path.expanduser("~/expertatlas/kimi31")
SPLIT = "aligned"                  # latent down: 128-aligned blocks 4,4,4,4,3,3,3,3 (448 = 3.5 blocks is not exact)
PART_BYTES = 2.0e9                 # start a new part file at a layer boundary once a part holds >= 2 GB
DATA_ALIGN, TENSOR_ALIGN = 4096, 256

SETS = {  # set -> (source glob, out dir, index name, K)
    "K5": ("ne-exl3-K5-L??.safetensors", "ne-exl3-K5", "exl3-K5", 5),
    "K4": ("ne-exl3-K4-L??.safetensors", "ne-exl3-K4", "exl3-K4", 4),
    "K6": ("ne-exl3-K6-head.safetensors", "head-exl3-K6", "head-K6", 6),
}

MOE = ["block_sparse_moe.shared_experts.gate_proj", "block_sparse_moe.shared_experts.up_proj",
       "block_sparse_moe.shared_experts.down_proj", "block_sparse_moe.routed_expert_up_proj",
       "block_sparse_moe.routed_expert_down_proj"]
MODS = {"L0": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.g_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
        "KDA": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.g_proj", "self_attn.o_proj"] + MOE,
        "MLA": ["self_attn.q_b_proj", "self_attn.g_proj", "self_attn.o_proj"] + MOE}
KN = {  # module -> whole (k, n)
    "self_attn.q_proj": (7168, 12288), "self_attn.k_proj": (7168, 12288), "self_attn.v_proj": (7168, 12288),
    "self_attn.g_proj": (7168, 12288), "self_attn.o_proj": (12288, 7168), "self_attn.q_b_proj": (1536, 18432),
    "block_sparse_moe.shared_experts.gate_proj": (7168, 6144), "block_sparse_moe.shared_experts.up_proj": (7168, 6144),
    "block_sparse_moe.shared_experts.down_proj": (6144, 7168), "block_sparse_moe.routed_expert_up_proj": (3584, 7168),
    "block_sparse_moe.routed_expert_down_proj": (7168, 3584),
    "mlp.gate_proj": (7168, 33792), "mlp.up_proj": (7168, 33792), "mlp.down_proj": (33792, 7168),
    "lm_head": (7168, 163840)}
HEAD = "language_model.lm_head"
LATENT_DOWN = "block_sparse_moe.routed_expert_down_proj"


MEM_MIN_GB = 24                    # other jobs share these nodes (UMA): pause while MemAvailable is below this


def mem_guard(tag):
    """Block while host MemAvailable < MEM_MIN_GB (another job loading on the same node); prints WAIT_MEM lines."""
    waited = 0
    while True:
        try:
            av = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20
        except Exception:
            return
        if av >= MEM_MIN_GB:
            if waited:
                print(f"WAIT_MEM done {tag}: avail {av:.0f} GiB after {waited} s", flush=True)
            return
        if waited % 60 == 0:
            print(f"WAIT_MEM {tag}: avail {av:.0f} GiB < {MEM_MIN_GB}, pausing", flush=True)
        time.sleep(5); waited += 5


def layer_type(L):
    return "L0" if L == 0 else ("MLA" if L == 92 or L % 4 == 3 else "KDA")


def load_bf16_rules():
    """ne_rule / latent_rows / byte helpers from tp8_reslice.py (it parses argv at import time, so take only the defs)."""
    path = os.path.join(HERE, "tp8_reslice.py")
    tree = ast.parse(open(path).read(), path)
    want = {"ne_rule", "latent_rows", "read_header", "tensor_bytes", "slice_dim", "new_shape"}
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in want) or
            (isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id in ("TP", "DT_SIZE") for x in n.targets))]
    ns = {"os": os, "json": json, "struct": struct}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    assert want <= set(ns) and ns["TP"] == 8, "tp8_reslice.py helpers not found"
    return ns


R = load_bf16_rules()
TP, ne_rule, latent_rows, read_header, tensor_bytes, slice_dim = (R["TP"], R["ne_rule"], R["latent_rows"], R["read_header"],
                                                                 R["tensor_bytes"], R["slice_dim"])


def module_of(base):
    if base == HEAD:
        return None, "lm_head"
    s = base.split(".")
    return int(s[3]), ".".join(s[4:])


def expected_bases(set_name):
    if set_name == "K6":
        return [HEAD]
    return [f"language_model.model.layers.{L}.{m}" for L in range(93) for m in MODS[layer_type(L)]]


def rule_for(base, k, n, t):
    """-> (split 'out'|'in', torch dim, a, b) for rank t; asserts 128 alignment."""
    name = base[len("language_model."):] + ".weight"
    r = ne_rule(name, [n, k], t, SPLIT)
    assert r is not None, f"{base}: replicated in the BF16 rule, not expected for a quantized matrix"
    dim, a, b = r
    full = n if dim == 0 else k
    assert 0 <= a < b <= full and a % 128 == 0 and b % 128 == 0, f"{base}: rank {t} range {a}:{b} not 128-aligned"
    return ("out" if dim == 0 else "in"), dim, a, b


def slice_ranges(k, n, split, a, b):
    """-> slice spec per part: (dim, lo, hi) in the part's own units, or None (whole)."""
    if split == "out":
        return {"trellis": (1, a // 16, b // 16), "svh": (0, a, b), "suh": None, "mcg": None}, k, b - a
    return {"trellis": (0, a // 16, b // 16), "suh": (0, a, b), "svh": None, "mcg": None}, b - a, n


# ----------------------------------------------------------------------------- slice (pure bytes)
def write_st(path, tensors, meta):
    """tensors: [(key, dtype, shape, bytes)]. Data order: trellis, suh/svh, mcg; offsets 256-aligned (no holes)."""
    pri = {"trellis": 0, "suh": 1, "svh": 1, "mcg": 2}
    order = sorted(range(len(tensors)), key=lambda i: (pri[tensors[i][0].rsplit(".", 1)[1]], i))
    hdr, off = {}, 0
    for i in order:
        k, dt, shape, data = tensors[i]
        if pri[k.rsplit(".", 1)[1]] < 2:
            assert off % TENSOR_ALIGN == 0 and len(data) % TENSOR_ALIGN == 0, (k, off, len(data))
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    hdr = {k: hdr[k] for k in sorted(hdr)}
    hdr["__metadata__"] = {k: str(v) for k, v in meta.items()}
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((DATA_ALIGN - (8 + len(hb)) % DATA_ALIGN) % DATA_ALIGN)
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for i in order:
            f.write(tensors[i][3])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return 8 + len(hb) + off


def slice_matrix(fh, base_off, h, base, t, K):
    tr = h[base + ".trellis"]
    kt, nt, w16 = tr["shape"]
    k, n = kt * 16, nt * 16
    assert w16 == 16 * K and tr["dtype"] == "I16", (base, tr)
    assert (k, n) == KN[module_of(base)[1]], (base, k, n)
    assert h[base + ".suh"]["shape"] == [k] and h[base + ".svh"]["shape"] == [n] and h[base + ".mcg"]["shape"] == [], base
    split, dim, a, b = rule_for(base, k, n, t)
    spec, ks, ns = slice_ranges(k, n, split, a, b)
    out = []
    for part in ("trellis", "suh", "svh", "mcg"):
        info = h[base + "." + part]
        data = tensor_bytes(fh, base_off, info)
        r = spec[part]
        if r is None:
            out.append((base + "." + part, info["dtype"], info["shape"], data))
        else:
            d, lo, hi = r
            shape = list(info["shape"]); shape[d] = hi - lo
            out.append((base + "." + part, info["dtype"], shape,
                        slice_dim(data, info["shape"], R["DT_SIZE"][info["dtype"]], d, lo, hi)))
    rec = {"split": split, "torch_dim": dim, "range": [a, b], "k": ks, "n": ns, "k_whole": k, "n_whole": n, "K": K,
           "trellis": [ks // 16, ns // 16, 16 * K]}
    if module_of(base)[1] == LATENT_DOWN:
        rec["latent_split"] = SPLIT
        rec["even_range_not_exact"] = [448 * t, 448 * (t + 1)]
    return out, rec


def cmd_slice(a):
    t = a.rank
    tp8 = a.out or os.path.join(ROOT, "tp8")      # --out / --src
    for s in a.sets.split(","):
        src_glob, odir, iname, K = SETS[s]
        t0 = time.time()
        out_dir = os.path.join(tp8, odir)
        os.makedirs(out_dir, exist_ok=True)
        idx_path = os.path.join(tp8, f"index.tp{t}.{iname}.json")
        stale = glob.glob(os.path.join(out_dir, f"{odir}.tp{t}.*safetensors")) + glob.glob(idx_path)
        if stale:
            sys.exit(f"SLICE_REFUSED existing outputs for rank {t} (move them to ~/trash/<date>/ first): {stale[:3]}")
        srcs = sorted(glob.glob(os.path.join(a.src or os.path.join(ROOT, "neq_all"), src_glob)))
        assert len(srcs) == (1 if s == "K6" else 93), (s, len(srcs))
        wmap, mats, files, cur, cur_b, part, tot = {}, {}, [], [], 0, 0, 0

        def flush():
            nonlocal cur, cur_b, part, tot
            if not cur:
                return
            fn = f"{odir}.tp{t}.safetensors" if s == "K6" else f"{odir}.tp{t}.p{part:02d}.safetensors"
            rel = f"{odir}/{fn}"
            meta = {"format": "pt", "quant": f"exl3 K={K} mcg", "exllamav3": "1.6.6", "tp_rank": t, "tp_world": TP,
                    "latent_split": SPLIT, "note": "TP8 slice of the whole-matrix non-expert EXL3 overlay (tp8_reslice_ne_exl3.py)"}
            nb = write_st(os.path.join(out_dir, fn), cur, meta)
            for key, _, _, _ in cur:
                wmap[key] = rel
                mats[key.rsplit(".", 1)[0]]["file"] = rel
            files.append((rel, nb, len(cur)))
            tot += nb
            print(f"  {rel}: {len(cur)} tensors {nb / 1e9:.3f} GB", flush=True)
            cur, cur_b, part = [], 0, part + 1

        for p in srcs:
            mem_guard(os.path.basename(p))
            h, base_off = read_header(p)
            bases = sorted({k.rsplit(".", 1)[0] for k in h if k != "__metadata__"})
            with open(p, "rb") as fh:
                for base in bases:
                    tens, rec = slice_matrix(fh, base_off, h, base, t, K)
                    mats[base] = rec
                    cur += tens
                    cur_b += sum(len(x[3]) for x in tens)
            if cur_b >= PART_BYTES:
                flush()
        flush()
        exp = expected_bases(s)
        miss = [b for b in exp if b not in mats]
        extra = [b for b in mats if b not in set(exp)]
        assert not miss and not extra, f"{s}: missing {miss[:3]} extra {extra[:3]}"
        lat = {"routed_expert_down_proj": {"split": SPLIT, "starts": [latent_rows(i, SPLIT)[0] for i in range(TP)] + [3584],
                                           "rows": [latent_rows(i, SPLIT)[1] - latent_rows(i, SPLIT)[0] for i in range(TP)],
                                           "this_rank": list(latent_rows(t, SPLIT)),
                                           "note": "out 3584: even 448/rank is not 128-aligned (EXL3 Hadamard blocks), so it is "
                                                   "cut at 128-row block boundaries 4,4,4,4,3,3,3,3 blocks (512 x 4, 384 x 4); "
                                                   "the BF16 ne-even slices use 448/rank. The main session decides."}}
        meta = {"tp_rank": t, "tp_world": TP, "set": iname, "K": K, "quant": f"exl3 K={K} mcg", "exllamav3": "1.6.6",
                "source": f"neq_all/{src_glob}", "latent_split": SPLIT, "matrices": len(mats), "tensors": len(wmap),
                "files": [{"file": f, "bytes": b, "tensors": n} for f, b, n in files], "bytes": tot,
                "split_rule": "out (torch dim 0, rows a:b): trellis[:, a/16:b/16] svh[a:b] suh whole mcg; "
                              "in (torch dim 1, cols a:b): trellis[a/16:b/16] suh[a:b] svh whole mcg; a, b multiples of 128",
                "alignment": "trellis/suh/svh data_offsets multiples of 256 (relative to the data section, which starts at a "
                             "4096-byte file offset); mcg (int32 scalar) 4-byte aligned, stored last",
                "paths": "relative to the tp8 directory (this file's directory)"}
        if s != "K6":
            meta["latent_down"] = lat
        json.dump({"metadata": meta, "weight_map": dict(sorted(wmap.items())), "matrices": dict(sorted(mats.items()))},
                  open(idx_path + ".tmp", "w"), indent=0)
        os.replace(idx_path + ".tmp", idx_path)
        print(f"SLICE_DONE rank {t} {s}: {len(mats)} matrices {len(wmap)} tensors {len(files)} files {tot / 1e9:.3f} GB "
              f"in {time.time() - t0:.1f} s -> {idx_path}", flush=True)


# ----------------------------------------------------------------------------- verify (fleet image)
def cmd_verify(a):
    import ctypes
    import torch
    from safetensors import safe_open
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    lib = ctypes.CDLL(a.lib)

    class Mat(ctypes.Structure):
        _fields_ = [("trellis", ctypes.c_void_p), ("suh", ctypes.c_void_p), ("svh", ctypes.c_void_p),
                    ("k", ctypes.c_int), ("n", ctypes.c_int), ("K", ctypes.c_int), ("mcg", ctypes.c_int)]
    lib.k31_exl3_reconstruct.argtypes = [ctypes.POINTER(Mat), ctypes.c_void_p, ctypes.c_void_p]
    lib.k31_exl3_linear.argtypes = [ctypes.POINTER(Mat), ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p]

    def mat(tr, suh, svh):
        assert tr.is_contiguous() and suh.is_contiguous() and svh.is_contiguous()
        return Mat(tr.data_ptr(), suh.data_ptr(), svh.data_ptr(), tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2] // 16, 1)

    def stream():
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def recon(tr, suh, svh):
        m = mat(tr, suh, svh)
        out = torch.empty(m.k, m.n, dtype=torch.half, device=dev)
        rc = lib.k31_exl3_reconstruct(ctypes.byref(m), ctypes.c_void_p(out.data_ptr()), stream())
        assert rc == 0, f"k31_exl3_reconstruct rc {rc}"
        return out

    def linear(tr, suh, svh, x):          # x bf16 [M, k] (M <= 64: fused path, no workspace) -> fp32 [M, n]
        m = mat(tr, suh, svh)
        x = x.contiguous()
        y = torch.empty(x.shape[0], m.n, dtype=torch.float, device=dev)
        rc = lib.k31_exl3_linear(ctypes.byref(m), ctypes.c_void_p(x.data_ptr()), x.shape[0], ctypes.c_void_p(y.data_ptr()),
                                 None, stream())
        assert rc == 0, f"k31_exl3_linear rc {rc}"
        return y

    def mm64(x, w):                        # fp64 x @ w, column chunks (bounded memory)
        return torch.cat([x.double() @ w[:, c:c + 8192].double() for c in range(0, w.shape[1], 8192)], 1)

    def mm32(x, w):                        # fp32 x @ w, column chunks
        return torch.cat([x.float() @ w[:, c:c + 8192].float() for c in range(0, w.shape[1], 8192)], 1)

    def rel(y, ref):
        return ((y.double() - ref).norm() / ref.norm()).item()

    def ndiff16(p, q):
        return int((p.view(torch.int16) != q.view(torch.int16)).sum().item())

    def cut(T, spec, part):
        r = spec[part]
        if r is None:
            return T
        d, lo, hi = r
        return T.narrow(d, lo, hi - lo).contiguous()

    t = a.rank
    tp8 = os.path.join(ROOT, "tp8")
    res_path = os.path.join(tp8, f"verify.tp{t}.exl3.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    exl3_ok = True
    try:
        from exllamav3.modules.quant.exl3 import LinearEXL3
    except Exception as e:                  # exllamav3 cross-check is optional
        print("INFO exllamav3 unavailable:", e, flush=True); exl3_ok = False
    bf16_idx = os.path.join(tp8, f"index.tp{t}.even.json")
    bf16_map = json.load(open(bf16_idx))["weight_map"] if os.path.exists(bf16_idx) else {}
    bf16_hdr = {}

    def bf16_shape(key):
        f = bf16_map.get(key)
        if f is None:
            return None
        if f not in bf16_hdr:
            bf16_hdr[f] = read_header(os.path.join(tp8, f))[0]
        return bf16_hdr[f][key]["shape"]

    all_ok = True
    for s in a.sets.split(","):
        src_glob, odir, iname, K = SETS[s]
        t0 = time.time()
        fails, info = [], []
        idx = json.load(open(os.path.join(tp8, f"index.tp{t}.{iname}.json")))
        wmap, mats = idx["weight_map"], idx["matrices"]
        # ---- completeness, shapes, alignment, BF16 cross-check (headers only)
        exp = expected_bases(s)
        if sorted(mats) != sorted(exp):
            fails.append(f"matrix set: missing {sorted(set(exp) - set(mats))[:3]} extra {sorted(set(mats) - set(exp))[:3]}")
        want_keys = {b + "." + p for b in exp for p in ("trellis", "suh", "svh", "mcg")}
        if set(wmap) != want_keys:
            fails.append(f"weight_map keys: missing {sorted(want_keys - set(wmap))[:3]} extra {sorted(set(wmap) - want_keys)[:3]}")
        seen = {}
        for f in sorted(set(wmap.values())):
            h, base_off = read_header(os.path.join(tp8, f))
            if base_off % DATA_ALIGN:
                fails.append(f"{f}: data section at {base_off}")
            size = os.path.getsize(os.path.join(tp8, f))
            ends = sorted(tuple(v["data_offsets"]) for k, v in h.items() if k != "__metadata__")
            if ends[0][0] != 0 or any(x[1] != y[0] for x, y in zip(ends, ends[1:])) or base_off + ends[-1][1] != size:
                fails.append(f"{f}: data offsets not contiguous / size mismatch")
            if h["__metadata__"].get("tp_rank") != str(t):
                fails.append(f"{f}: tp_rank {h['__metadata__'].get('tp_rank')}")
            for k, v in h.items():
                if k == "__metadata__":
                    continue
                seen[k] = (f, v)
                al = 4 if k.endswith(".mcg") else TENSOR_ALIGN
                if v["data_offsets"][0] % al:
                    fails.append(f"{k}: offset {v['data_offsets'][0]} not {al}-aligned")
                if wmap.get(k) != f:
                    fails.append(f"{k}: in {f} but weight_map says {wmap.get(k)}")
        for b in exp:
            L, m = module_of(b)
            k0, n0 = KN[m]
            split, dim, ra, rb = rule_for(b, k0, n0, t)
            spec, ks, ns = slice_ranges(k0, n0, split, ra, rb)
            want = {"trellis": ("I16", [ks // 16, ns // 16, 16 * K]), "suh": ("F16", [ks]), "svh": ("F16", [ns]), "mcg": ("I32", [])}
            for p, (dt, shp) in want.items():
                v = seen.get(b + "." + p)
                if v is None or v[1]["dtype"] != dt or v[1]["shape"] != shp:
                    fails.append(f"{b}.{p}: {None if v is None else (v[1]['dtype'], v[1]['shape'])} != {(dt, shp)}")
            rec = mats.get(b, {})
            if (rec.get("split"), rec.get("range"), rec.get("k"), rec.get("n"), rec.get("K")) != (split, [ra, rb], ks, ns, K):
                fails.append(f"{b}: index record {rec}")
            bs = bf16_shape(b + ".weight")
            if bs is not None and bs != [ns, ks]:
                (info if m == LATENT_DOWN else fails).append(f"BF16 ne-even {b}.weight {bs} vs EXL3 slice [n, k] {[ns, ks]}")
        nbf = sum(1 for b in exp if bf16_shape(b + ".weight") is not None)
        print(f"VERIFY tp{t} {s}: headers checked ({len(set(wmap.values()))} files, {len(seen)} tensors), "
              f"BF16 shapes compared {nbf}/{len(exp)}, header fails {len(fails)}", flush=True)
        # ---- data: bytes, bit-exact reconstruct, exllamav3 cross-check, partial sums
        srcs = sorted(glob.glob(os.path.join(ROOT, "neq_all", src_glob)))
        handles = {}
        n_exact, n_bytes, n_mis, psum, exl3 = 0, 0, 0, {}, {}
        mcg_vals = set()
        first_of_type = {}
        for b in exp:
            L, m = module_of(b)
            ty = ("head" if L is None else layer_type(L)) + "." + m
            first_of_type.setdefault(ty, b)
        g = torch.Generator(device="cpu")
        for p in srcs:
            mem_guard(os.path.basename(p))
            h, _ = read_header(p)
            bases = sorted({k.rsplit(".", 1)[0] for k in h if k != "__metadata__"})
            with safe_open(p, framework="pt", device="cpu") as fw:
                for b in bases:
                    L, m = module_of(b)
                    W = {q: fw.get_tensor(b + "." + q).to(dev) for q in ("trellis", "suh", "svh", "mcg")}
                    k0, n0 = W["trellis"].shape[0] * 16, W["trellis"].shape[1] * 16
                    split, dim, ra, rb = rule_for(b, k0, n0, t)
                    spec, ks, ns = slice_ranges(k0, n0, split, ra, rb)
                    f = wmap[b + ".trellis"]
                    if f not in handles:
                        handles[f] = safe_open(os.path.join(tp8, f), framework="pt", device="cpu")
                    S = {q: handles[f].get_tensor(b + "." + q).to(dev) for q in ("trellis", "suh", "svh", "mcg")}
                    mcg_vals.add(int(W["mcg"].item()))
                    bok = torch.equal(S["mcg"], W["mcg"]) and all(
                        torch.equal(S[q].view(torch.int16), cut(W[q], spec, q).view(torch.int16)) for q in ("trellis", "suh", "svh"))
                    n_bytes += bok
                    if not bok:
                        fails.append(f"{b}: slice bytes differ from the whole matrix's range")
                    Ww = recon(W["trellis"], W["suh"], W["svh"])
                    Ws = recon(S["trellis"], S["suh"], S["svh"])
                    ref = Ww[:, ra:rb] if split == "out" else Ww[ra:rb, :]
                    nd = ndiff16(Ws, ref)
                    n_mis += nd
                    n_exact += nd == 0
                    if nd:
                        fails.append(f"{b}: reconstruct(slice) != reconstruct(whole)[{split} {ra}:{rb}]: {nd} mismatches")
                    ty = ("head" if L is None else layer_type(L)) + "." + m
                    if first_of_type.get(ty) == b:
                        # exllamav3 1.6.6 cross-check (whole and slice)
                        if exl3_ok:
                            def exl(T, kk, nn):
                                lin = LinearEXL3(None, in_features=kk, out_features=nn, suh=T["suh"], svh=T["svh"],
                                                 trellis=T["trellis"], mcg=T["mcg"], key=b)
                                return lin.get_weight_tensor()
                            es = exl(S, ks, ns)
                            exl3[ty] = {"exl3_slice_vs_k31": ndiff16(es, Ws)}
                            if k0 * n0 <= 4e8:     # whole-matrix exllamav3 reconstruct (head: skipped, ~10 GB transient)
                                ew = exl(W, k0, n0)
                                eref = ew[:, ra:rb] if split == "out" else ew[ra:rb, :]
                                exl3[ty].update(exl3_whole_vs_k31=ndiff16(ew, Ww), exl3_slice_vs_exl3_whole=ndiff16(es, eref))
                                del ew, eref
                            del es
                        if m == LATENT_DOWN:
                            # negative control: a tile-aligned cut at the even boundary 448 (= 3.5 Hadamard blocks), 384 wide
                            bad = recon(W["trellis"][:, 28:52].contiguous(), W["suh"], W["svh"][448:832].contiguous())
                            nb_ = ndiff16(bad, Ww[:, 448:832])
                            info.append(f"{ty}: negative control, cut at even boundary 448 (cols 448:832): {nb_} of "
                                        f"{bad.numel()} values differ ({nb_ / bad.numel():.1%}); max |diff| "
                                        f"{(bad.float() - Ww[:, 448:832].float()).abs().max().item():.3g}")
                            del bad
                        # partial sums / concatenation over all 8 rank slices, one random x
                        g.manual_seed(1000 * K + sum(map(ord, ty)))
                        x = torch.randn(1, k0, generator=g).to(torch.bfloat16).to(dev)
                        yref = mm64(x, Ww)
                        y32, yk = [], []
                        for tt in range(TP):
                            _, _, ta, tb = rule_for(b, k0, n0, tt)
                            sp = slice_ranges(k0, n0, split, ta, tb)[0]
                            T = S if tt == t else {q: cut(W[q], sp, q) for q in ("trellis", "suh", "svh")}
                            xs = x if split == "out" else x[:, ta:tb].contiguous()
                            Wt = recon(T["trellis"], T["suh"], T["svh"])
                            y32.append(xs.float() @ Wt.float())
                            yk.append(linear(T["trellis"], T["suh"], T["svh"], xs))
                            del Wt
                        if split == "out":
                            y32, yk = torch.cat(y32, 1), torch.cat(yk, 1)
                        else:
                            a32, ak = y32[0], yk[0]
                            for tt in range(1, TP):
                                a32, ak = a32 + y32[tt], ak + yk[tt]
                            y32, yk = a32, ak
                        ykw = linear(W["trellis"], W["suh"], W["svh"], x)
                        psum[ty] = {"layer": L, "split": split, "fp32_recon_slices_vs_fp64_whole": rel(y32, yref),
                                    "fp32_whole_vs_fp64_whole": rel(mm32(x, Ww), yref),
                                    "k31_linear_slices_vs_fp64_whole": rel(yk, yref),
                                    "k31_linear_whole_vs_fp64_whole": rel(ykw, yref),
                                    "k31_linear_slices_vs_k31_linear_whole": rel(yk, ykw.double())}
                        q = psum[ty]
                        if not (q["fp32_recon_slices_vs_fp64_whole"] < 1e-5 and q["k31_linear_slices_vs_fp64_whole"] < 1e-3):
                            fails.append(f"{ty}: partial sums {q}")
                        print(f"  PSUM tp{t} {s} {ty:52s} {split:3s} fp32 {q['fp32_recon_slices_vs_fp64_whole']:.2e} "
                              f"k31 slices {q['k31_linear_slices_vs_fp64_whole']:.2e} whole {q['k31_linear_whole_vs_fp64_whole']:.2e}"
                              + (f"  exl3 {exl3[ty]}" if ty in exl3 else ""), flush=True)
                        del x, yref, y32, yk, ykw
                    del W, S, Ww, Ws, ref
            if L is not None and (L % 10 == 0 or L == 92):
                print(f"VERIFY tp{t} {s} L{L:02d}: exact {n_exact} bytes_ok {n_bytes} mismatches {n_mis} "
                      f"{time.time() - t0:.0f} s", flush=True)
            torch.cuda.empty_cache()
        handles.clear()
        if len(mcg_vals) != 1:
            fails.append(f"mcg markers {mcg_vals}")
        ok = not fails and n_exact == len(exp) and n_bytes == len(exp)
        exl3_bad = sum(v for d in exl3.values() for v in d.values())
        results[s] = {"pass": ok, "matrices": len(exp), "bitexact": n_exact, "bytes_ok": n_bytes, "mismatches": n_mis,
                      "fails": fails[:20], "n_fails": len(fails), "info": info, "psum": psum, "exl3_crosscheck": exl3,
                      "exl3_crosscheck_mismatches": exl3_bad, "mcg": sorted(mcg_vals), "bytes": idx["metadata"]["bytes"],
                      "files": idx["metadata"]["files"], "sec": round(time.time() - t0, 1)}
        all_ok &= ok
        mx = lambda key: max(v[key] for v in psum.values()) if psum else float("nan")
        print(f"VERIFY_RESULT tp{t} {s} {'PASS' if ok else 'FAIL'}: matrices {len(exp)} bitexact {n_exact} bytes_ok {n_bytes} "
              f"mismatches {n_mis} psum_types {len(psum)} max_rel fp32 {mx('fp32_recon_slices_vs_fp64_whole'):.2e} "
              f"k31 {mx('k31_linear_slices_vs_fp64_whole'):.2e} exl3_xcheck_mismatches {exl3_bad} "
              f"{idx['metadata']['bytes'] / 1e9:.3f} GB {time.time() - t0:.0f} s" + (f"  FAILS: {fails[:3]}" if fails else ""),
              flush=True)
        for x in info:
            print(f"  INFO {x}", flush=True)
        json.dump(results, open(res_path + ".tmp", "w"), indent=1)
        os.replace(res_path + ".tmp", res_path)
    print(f"VERIFY_SUMMARY tp{t} {'PASS' if all_ok else 'FAIL'} " +
          " ".join(f"{s}:{'PASS' if results[s]['pass'] else 'FAIL'}" for s in a.sets.split(",")), flush=True)
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["slice", "verify", "all"])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--sets", default="K5,K4,K6")
    ap.add_argument("--lib", default=os.path.join(HERE, "lib", "libk31exl3.so"))
    ap.add_argument("--src", default=None, help="the whole-matrix overlays (default <root>/neq_all)")
    ap.add_argument("--out", default=None, help="the tp8 root to write (default <root>/tp8)")
    a = ap.parse_args()
    assert 0 <= a.rank < TP
    t0 = time.time()
    if a.cmd in ("slice", "all"):
        cmd_slice(a)
    ok = True
    if a.cmd in ("verify", "all"):
        ok = cmd_verify(a)
    print(f"DONE {a.cmd} tp{a.rank} {time.time() - t0:.0f} s", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
