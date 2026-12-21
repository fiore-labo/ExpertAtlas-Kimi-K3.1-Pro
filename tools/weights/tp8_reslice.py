#!/usr/bin/env python3
"""tp8_reslice.py: cut the Kimi-K3.1-Pro EXL3-2bit checkpoint into TP8 rank slices (pure Python, no numpy/torch).

 expert layout TP8 (each expert's intermediate 3072 -> 8 x 384, Hadamard-aligned).
Slicing (whole 16x16 trellis tiles; no requantization):
  w1 / w3 (output split):  trellis[:, 24t:24t+24, :]   suh whole        svh[384t:384t+384]   mcg
  w2      (input split):   trellis[24t:24t+24, :, :]   suh[384t:+384]   svh whole            mcg

  experts  [--layers 1-92] [--q DIR] [--dry]
      run on every node that holds quantized expert files (the ranks: experts-L??.rank?.safetensors, helpers:
      experts-L??.rank?.h.safetensors). For each local file, the 8 slices are streamed over ssh to the target ranks
      (their addresses in K31_RESLICE_ADDRS: 8 in rank order, this node's own rank empty; not used by the weights tool),
      landing as ~/expertatlas/kimi31/tp8/experts/L??/<source>.safetensors on rank t (one file per source, never merged).
  ne       --rank t [--src DIR] [--latent_split even|aligned]
      run on rank node t: slice every non-expert language-model tensor of the staged source pieces (BF16/F32,
      replicated to every rank) into ~/expertatlas/kimi31/tp8/ne-<split>/ne.tp<t>.p??.safetensors (~4 GB each).
  index    --rank t [--latent_split even|aligned]
      run on rank node t: verify completeness/shapes and write ~/expertatlas/kimi31/tp8/index.tp<t>.<split>.json {key: file}.
"""
import os, sys, json, struct, time, argparse, subprocess, glob

HOME = os.path.expanduser("~")
TP = 8
H, D, I, E = 7168, 3584, 3072, 896
DT_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I16": 2, "I64": 8, "U8": 1, "I8": 1}


# ----------------------------------------------------------------------------- safetensors (bytes only)
def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return h, 8 + n


def tensor_bytes(f, base, info):
    a, b = info["data_offsets"]
    f.seek(base + a)
    return f.read(b - a)


def build_st(tensors, meta):
    """tensors: list of (key, dtype, shape, bytes) -> safetensors file bytes"""
    hdr, off = {}, 0
    for k, dt, shape, data in tensors:
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    hdr["__metadata__"] = {k: str(v) for k, v in meta.items()}
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return b"".join([struct.pack("<Q", len(hb)), hb] + [t[3] for t in tensors])


def slice_dim(data, shape, esize, dim, a, b):
    """bytes of a C-contiguous tensor -> bytes of [.., a:b (on dim), ..]"""
    outer = 1
    for s in shape[:dim]:
        outer *= s
    inner = esize
    for s in shape[dim + 1:]:
        inner *= s
    row = shape[dim] * inner
    if outer == 1:
        return data[a * inner:b * inner]
    mv = memoryview(data)
    return b"".join(mv[o * row + a * inner:o * row + b * inner] for o in range(outer))


def new_shape(shape, dim, n):
    s = list(shape); s[dim] = n
    return s


# ----------------------------------------------------------------------------- experts
EXP_RULE = {  # part -> {linear: (dim, tiles or elements per rank, is_trellis)} ; None = whole
    "w1": {"trellis": (1, 24), "suh": None, "svh": (0, 384), "mcg": None},
    "w3": {"trellis": (1, 24), "suh": None, "svh": (0, 384), "mcg": None},
    "w2": {"trellis": (0, 24), "suh": (0, 384), "svh": None, "mcg": None},
}
EXP_SHAPE = {"w1": {"trellis": [224, 192, 32], "suh": [3584], "svh": [3072], "mcg": []},
             "w3": {"trellis": [224, 192, 32], "suh": [3584], "svh": [3072], "mcg": []},
             "w2": {"trellis": [192, 224, 32], "suh": [3072], "svh": [3584], "mcg": []}}


def slice_expert_file(path, t):
    h, base = read_header(path)
    meta = dict(h.get("__metadata__", {}))
    out = []
    with open(path, "rb") as f:
        for k in sorted(x for x in h if x != "__metadata__"):
            info = h[k]
            p = k.split(".")
            lin, part = p[7], p[8]
            assert info["shape"] == EXP_SHAPE[lin][part] and lin in EXP_RULE, (k, info["shape"])
            data = tensor_bytes(f, base, info)
            rule = EXP_RULE[lin][part]
            if rule is None:
                out.append((k, info["dtype"], info["shape"], data))
            else:
                dim, n = rule
                out.append((k, info["dtype"], new_shape(info["shape"], dim, n),
                            slice_dim(data, info["shape"], DT_SIZE[info["dtype"]], dim, n * t, n * (t + 1))))
    meta.update(tp_rank=t, tp_world=TP, tp_source=os.path.basename(path),
                tp_rule="w1/w3 trellis[:,24t:24t+24] svh[384t:+384] suh whole; w2 trellis[24t:24t+24] suh[384t:+384] svh whole")
    return build_st(out, meta)


SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
       "-o", f"UserKnownHostsFile={HOME}/.ssh/known_hosts_kimi31", "-o", "ControlMaster=auto",
       "-o", "ControlPath=/tmp/k31rs-%r@%h:%p", "-o", "ControlPersist=900", "-c", "aes128-gcm@openssh.com"]


def target_addr(t):      # the target ranks' addresses from K31_RESLICE_ADDRS (no fleet's own addresses here)
    a = os.environ.get("K31_RESLICE_ADDRS", "").split(",")
    if len(a) != 8:
        sys.exit("tp8_reslice.py experts: K31_RESLICE_ADDRS = 8 addresses in rank order (this node's own rank empty)")
    return a[t].strip() or None


def remote_ls(addr, d):
    cmd = f"mkdir -p {d} && cd {d} && find . -maxdepth 2 -name '*.safetensors' -printf '%P\\n'"
    if addr is None:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    else:
        r = subprocess.run(SSH + [addr, cmd], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"ls on {addr}: {r.stderr.strip()}")
    return set(r.stdout.split())


def cmd_experts(a):
    L0, L1 = (int(x) for x in a.layers.split("-"))
    dst = "~/expertatlas/kimi31/tp8/experts"
    files = sorted(glob.glob(os.path.join(a.q, "experts-L??.rank?.safetensors")) + glob.glob(os.path.join(a.q, "experts-L??.rank?.h.safetensors")))
    files = [p for p in files if L0 <= int(os.path.basename(p)[9:11]) <= L1]
    print(f"{len(files)} source files, layers {L0}-{L1}", flush=True)
    have = {t: remote_ls(target_addr(t), dst) for t in range(TP)}
    t0, nbytes, nsent, nskip = time.time(), 0, 0, 0
    from concurrent.futures import ThreadPoolExecutor
    def send_one(p, t, rel, src, L):
        blob = slice_expert_file(p, t)
        if a.dry:
            return t, len(blob), 0
        final = f"{dst}/L{L:02d}/{src}.safetensors"; tmp = f"{dst}/L{L:02d}/.{src}.tmp"
        sh = f"mkdir -p {dst}/L{L:02d} && cat > {tmp} && mv {tmp} {final}"
        addr = target_addr(t)
        pr = subprocess.Popen(["bash", "-c", sh] if addr is None else SSH + [addr, sh], stdin=subprocess.PIPE)
        pr.communicate(blob)
        return t, len(blob), pr.returncode
    with ThreadPoolExecutor(max_workers=TP) as ex:
        for p in files:
            L = int(os.path.basename(p)[9:11])
            src = os.path.basename(p)[len("experts-L00."):-len(".safetensors")]          # rank0 / rank0.h
            rel = f"L{L:02d}/{src}.safetensors"
            todo = [t for t in range(TP) if rel not in have[t]]
            nskip += TP - len(todo)
            for t, nb, rc in ex.map(lambda t: send_one(p, t, rel, src, L), todo):
                if rc != 0:
                    print(f"SEND_FAILED {rel} -> tp{t} rc {rc}", flush=True); sys.exit(2)
                nbytes += nb; nsent += 1
            try:
                fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
            dt = time.time() - t0
            print(f"  {rel}: sent {nsent} skipped {nskip} {nbytes / 1e9:.1f} GB {nbytes / 1e9 / max(dt, 1e-9):.2f} GB/s", flush=True)
    print(f"EXPERTS_DONE sent {nsent} skipped {nskip} {nbytes / 1e9:.1f} GB in {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------- non-experts
def latent_rows(t, split):
    if split == "even":
        return 448 * t, 448 * (t + 1)
    starts = [0, 512, 1024, 1536, 2048, 2432, 2816, 3200, 3584]       # 128-aligned blocks 4,4,4,4,3,3,3,3
    return starts[t], starts[t + 1]


def ne_rule(name, shape, t, split):
    """-> (dim, a, b) or None (replicate). Raises on unknown names."""
    s = name.split(".")
    if name.endswith((".input_layernorm.weight", ".post_attention_layernorm.weight", "_res_norm.weight", "_res_proj.weight",
                      "model.norm.weight")):
        return None
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return (0, 20480 * t, 20480 * (t + 1))
    leaf = ".".join(s[3:]) if ".layers." in name else name
    A = 12288
    rows = {
        # KDA
        "self_attn.q_proj.weight": (0, 1536), "self_attn.k_proj.weight": (0, 1536), "self_attn.v_proj.weight": (0, 1536),
        "self_attn.g_proj.weight": (0, 1536), "self_attn.f_b_proj.weight": (0, 1536), "self_attn.b_proj.weight": (0, 12),
        "self_attn.q_conv1d.weight": (0, 1536), "self_attn.k_conv1d.weight": (0, 1536), "self_attn.v_conv1d.weight": (0, 1536),
        "self_attn.o_proj.weight": (1, 1536),
        # MLA
        "self_attn.q_b_proj.weight": (0, 2304), "self_attn.kv_b_proj.weight": (0, 3072),
        "self_attn.indexer.wq_b.weight": (0, 512), "self_attn.indexer.weights_proj.weight": (0, 4),
        # MoE / MLP
        "block_sparse_moe.gate.weight": (0, 112), "block_sparse_moe.routed_expert_up_proj.weight": (0, 896),
        "block_sparse_moe.shared_experts.gate_proj.weight": (0, 768), "block_sparse_moe.shared_experts.up_proj.weight": (0, 768),
        "block_sparse_moe.shared_experts.down_proj.weight": (1, 768),
        "mlp.gate_proj.weight": (0, 4224), "mlp.up_proj.weight": (0, 4224), "mlp.down_proj.weight": (1, 4224),
    }
    repl = {"self_attn.f_a_proj.weight", "self_attn.A_log", "self_attn.o_norm.weight", "self_attn.q_a_proj.weight",
            "self_attn.q_a_layernorm.weight", "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight",
            "self_attn.indexer.wk.weight", "self_attn.indexer.k_norm.weight", "self_attn.indexer.k_norm.bias",
            "block_sparse_moe.gate.e_score_correction_bias", "block_sparse_moe.routed_expert_norm.weight",
            "model.output_attn_res_norm.weight", "model.output_attn_res_proj.weight"}
    if leaf in repl or name in repl:
        return None
    if leaf == "self_attn.dt_bias":
        return (0, shape[0] // TP * t, shape[0] // TP * (t + 1))        # [12288] or [96, 128]: split heads
    if leaf == "block_sparse_moe.routed_expert_down_proj.weight":
        a, b = latent_rows(t, split)
        return (0, a, b)
    if leaf in rows:
        dim, n = rows[leaf]
        assert shape[dim] == n * TP, (name, shape, n)
        return (dim, n * t, n * (t + 1))
    raise KeyError(f"no TP8 rule for {name} {shape}")


def cmd_ne_ranks(a, ranks):
    """ the same files as `ne --rank t` for
    every t in ranks, reading the source ONCE (was: once per rank; the non-experts are 114 GB, they do not stay in the
    page cache, so 8 ranks read 8 x 114 GB). Two passes: the headers alone decide every rank's parts (the same order and
    the same 4e9 cut as cmd_ne, the same header bytes as build_st), then each source tensor is read once and its slices
    are streamed into the ranks' part files (one writer thread a rank: write + sha256). The next shard's non-expert
    range is read ahead by 8 threads. Writes out_dir/.sha256.json {file name: sha256 of the whole file}."""
    import hashlib, queue, threading
    from concurrent.futures import ThreadPoolExecutor
    split = a.latent_split
    out_dir = os.path.join(a.out, f"ne-{split}")
    os.makedirs(out_dir, exist_ok=True)
    wm = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    keys = sorted(k for k in wm if k.startswith("language_model.") and ".block_sparse_moe.experts." not in k)
    by_file = {}
    for k in keys:
        by_file.setdefault(wm[k], []).append(k)
    files = sorted(by_file)
    hdrs = {f: read_header(os.path.join(a.src, f)) for f in files}
    # pass 1: every rank's parts, from the headers (cmd_ne's order and cut)
    plan = {}
    for t in ranks:
        parts, cur, cur_b = [], [], 0
        for f in files:
            h, _ = hdrs[f]
            for k in by_file[f]:
                info = h[k]
                r = ne_rule(k[len("language_model."):], info["shape"], t, split)
                if r is None:
                    shape = list(info["shape"])
                else:
                    shape = new_shape(info["shape"], r[0], r[2] - r[1])
                n = DT_SIZE[info["dtype"]]
                for d in shape:
                    n *= d
                cur.append((k, info["dtype"], shape, n)); cur_b += n
                if cur_b > 4e9:
                    parts.append(cur); cur, cur_b = [], 0
        if cur:
            parts.append(cur)
        plan[t] = parts

    def header(t, entries):
        hdr, off = {}, 0
        for k, dt, shape, n in entries:
            hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
            off += n
        meta = {"tp_rank": t, "tp_world": TP, "latent_split": split, "format": "pt", "note": "non-expert TP8 slice, source precision"}
        hdr["__metadata__"] = {k: str(v) for k, v in meta.items()}
        hb = json.dumps(hdr, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        return struct.pack("<Q", len(hb)) + hb, off

    sums, lock = {}, threading.Lock()

    class Writer(threading.Thread):
        """rank t's part files in order: the header, then the slices as they come (sha256 as written)"""
        def __init__(self, t):
            super().__init__(daemon=True)
            self.t, self.q, self.err = t, queue.Queue(maxsize=4), None

        def run(self):
            try:
                for pi, entries in enumerate(plan[self.t]):
                    name = f"ne.tp{self.t}.p{pi:02d}.safetensors"
                    tmp = os.path.join(out_dir, "." + name + ".tmp")
                    hb, nbytes = header(self.t, entries)
                    h = hashlib.sha256(hb)
                    with open(tmp, "wb") as fo:
                        fo.write(hb)
                        for k, dt, shape, n in entries:
                            key, data = self.q.get()
                            assert key == k and len(data) == n, f"rank {self.t} {name}: got {key} {len(data)}, want {k} {n}"
                            fo.write(data)
                            h.update(data)
                    os.replace(tmp, os.path.join(out_dir, name))
                    with lock:
                        sums[name] = h.hexdigest()
                    print(f"  {name}: {len(entries)} tensors {(len(hb) + nbytes) / 1e9:.2f} GB", flush=True)
            except BaseException as ex:      # reported by the main thread
                self.err = ex

    ws = {t: Writer(t) for t in ranks}
    for w in ws.values():
        w.start()

    def ahead(f):
        """read file f's non-expert range into the page cache, 8 readers of 64 MB"""
        h, base = hdrs[f]
        lo = min(base + h[k]["data_offsets"][0] for k in by_file[f])
        hi = max(base + h[k]["data_offsets"][1] for k in by_file[f])
        fd = os.open(os.path.join(a.src, f), os.O_RDONLY)
        try:
            def rd(x):
                a0, b0 = x
                while a0 < b0:
                    a0 += len(os.pread(fd, min(1 << 24, b0 - a0), a0))
            step = 64 << 20
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(rd, [(x, min(hi, x + step)) for x in range(lo, hi, step)]))
        finally:
            os.close(fd)

    pre = ThreadPoolExecutor(1)
    fut = pre.submit(ahead, files[0])
    nt = 0
    for i, f in enumerate(files):
        fut.result()
        if i + 1 < len(files):
            fut = pre.submit(ahead, files[i + 1])
        h, base = hdrs[f]
        with open(os.path.join(a.src, f), "rb") as fh:
            for k in by_file[f]:
                info = h[k]
                data = tensor_bytes(fh, base, info)
                name = k[len("language_model."):]
                for t in ranks:
                    r = ne_rule(name, info["shape"], t, split)
                    sl = data if r is None else slice_dim(data, info["shape"], DT_SIZE[info["dtype"]], r[0], r[1], r[2])
                    while True:
                        if ws[t].err:
                            raise RuntimeError(f"rank {t}: {ws[t].err!r}")
                        try:
                            ws[t].q.put((k, sl), timeout=5)
                            break
                        except queue.Full:
                            continue
                nt += 1
        try:
            fd = os.open(os.path.join(a.src, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
    pre.shutdown()
    for t, w in ws.items():
        w.join()
        if w.err:
            raise RuntimeError(f"rank {t}: {w.err!r}")
    old = {}
    sp = os.path.join(out_dir, ".sha256.json")
    if os.path.exists(sp):
        old = json.load(open(sp))
    old.update(sums)
    with open(sp + ".tmp", "w") as fo:
        json.dump(old, fo)
    os.replace(sp + ".tmp", sp)
    for t in ranks:
        print(f"NE_DONE rank {t} split {split}: {nt} tensors {sum(e[3] for p_ in plan[t] for e in p_) / 2**30:.2f} GiB in {len(plan[t])} files", flush=True)


def cmd_ne(a):
    if a.ranks:      # A-B or a,b,c
        if "-" in a.ranks:
            lo, _, hi = a.ranks.partition("-")
            return cmd_ne_ranks(a, list(range(int(lo), int(hi) + 1)))
        return cmd_ne_ranks(a, [int(x) for x in a.ranks.split(",") if x != ""])
    t, split = a.rank, a.latent_split
    out_dir = os.path.join(a.out, f"ne-{split}")      # --out: the tp8 root
    os.makedirs(out_dir, exist_ok=True)
    wm = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    keys = sorted(k for k in wm if k.startswith("language_model.") and ".block_sparse_moe.experts." not in k)
    by_file = {}
    for k in keys:
        by_file.setdefault(wm[k], []).append(k)
    hdrs = {f: read_header(os.path.join(a.src, f)) for f in by_file}
    if a.check:
        tot = [0] * TP
        for f in sorted(by_file):
            h, _ = hdrs[f]
            for k in by_file[f]:
                info = h[k]; name = k[len("language_model."):]
                for tt in range(TP):
                    r = ne_rule(name, info["shape"], tt, split)
                    n = 1
                    for d in info["shape"]:
                        n *= d
                    if r is not None:
                        n = n // info["shape"][r[0]] * (r[2] - r[1])
                    tot[tt] += n * DT_SIZE[info["dtype"]]
        print(f"NE_CHECK_OK {len(keys)} tensors; GiB per rank: " + " ".join(f"{x / 2**30:.2f}" for x in tot), flush=True)
        return
    cur, cur_b, part, nt, tot = [], 0, 0, 0, 0
    def flush():
        nonlocal cur, cur_b, part
        if not cur:
            return
        name = f"ne.tp{t}.p{part:02d}.safetensors"
        blob = build_st(cur, {"tp_rank": t, "tp_world": TP, "latent_split": split, "format": "pt",
                              "note": "non-expert TP8 slice, source precision"})
        with open(os.path.join(out_dir, "." + name + ".tmp"), "wb") as f:
            f.write(blob)
        os.replace(os.path.join(out_dir, "." + name + ".tmp"), os.path.join(out_dir, name))
        print(f"  {name}: {len(cur)} tensors {len(blob) / 1e9:.2f} GB", flush=True)
        cur, cur_b, part = [], 0, part + 1
    for f in sorted(by_file):
        h, base = hdrs[f]
        with open(os.path.join(a.src, f), "rb") as fh:
            for k in by_file[f]:
                info = h[k]
                name = k[len("language_model."):]
                data = tensor_bytes(fh, base, info)
                r = ne_rule(name, info["shape"], t, split)
                if r is None:
                    sl, shape = data, info["shape"]
                else:
                    dim, x0, x1 = r
                    sl = slice_dim(data, info["shape"], DT_SIZE[info["dtype"]], dim, x0, x1)
                    shape = new_shape(info["shape"], dim, x1 - x0)
                cur.append((k, info["dtype"], shape, sl)); cur_b += len(sl); nt += 1; tot += len(sl)
                if cur_b > 4e9:
                    flush()
        try:
            fd = os.open(os.path.join(a.src, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
    flush()
    print(f"NE_DONE rank {t} split {split}: {nt} tensors {tot / 2**30:.2f} GiB in {part} files", flush=True)


# ----------------------------------------------------------------------------- index / verify
def cmd_index(a):
    t, split = a.rank, a.latent_split
    root = a.out      # --out: the tp8 root
    wm, bad = {}, []
    want_e = {"w1": {"trellis": [224, 24, 32], "suh": [3584], "svh": [384], "mcg": []},
              "w3": {"trellis": [224, 24, 32], "suh": [3584], "svh": [384], "mcg": []},
              "w2": {"trellis": [24, 224, 32], "suh": [384], "svh": [3584], "mcg": []}}
    seen = set()
    for p in ([] if a.no_experts else sorted(glob.glob(os.path.join(root, "experts", "L??", "*.safetensors")))):
        h, _ = read_header(p)
        if h.get("__metadata__", {}).get("tp_rank") != str(t):
            bad.append(("tp_rank", p)); continue
        for k, v in h.items():
            if k == "__metadata__":
                continue
            s = k.split(".")
            L, e, lin, part = int(s[3]), int(s[6]), s[7], s[8]
            if v["shape"] != want_e[lin][part]:
                bad.append(("shape", k, v["shape"]))
            if k in wm:
                bad.append(("dup", k))
            wm[k] = os.path.relpath(p, root); seen.add((L, e, lin, part))
    miss = [(L, e, w, q) for L in range(1, 93) for e in range(E) for w in ("w1", "w2", "w3") for q in ("trellis", "suh", "svh", "mcg")
            if (L, e, w, q) not in seen] if not a.no_experts else []
    nne = 0
    for p in sorted(glob.glob(os.path.join(root, f"ne-{split}", f"ne.tp{t}.p??.safetensors"))):
        h, _ = read_header(p)
        for k in h:
            if k != "__metadata__":
                if k in wm:
                    bad.append(("dup", k))
                wm[k] = os.path.relpath(p, root); nne += 1
    out = os.path.join(root, f"index.tp{t}.{split}.json")
    json.dump({"metadata": {"tp_rank": t, "tp_world": TP, "latent_split": split, "expert_tensors": len(seen), "ne_tensors": nne},
               "weight_map": dict(sorted(wm.items()))}, open(out, "w"), indent=0)
    # --no-experts: a base index of the BF16 non-experts only (the experts come from an overlay
    # that covers all 92 layers, e.g. MXFP4 with K31_XMX=1)
    ok = not miss and not bad and nne == 2580
    print(json.dumps({"rank": t, "expert_tensors": len(seen), "expected": 0 if a.no_experts else 92 * E * 12, "missing": len(miss), "bad": len(bad),
                      "ne_tensors": nne, "examples": {"missing": miss[:3], "bad": bad[:3]}}))
    print("INDEX", "OK" if ok else "FAIL", out)
    sys.exit(0 if ok else 1)


ap = argparse.ArgumentParser()
sp = ap.add_subparsers(dest="cmd", required=True)
x = sp.add_parser("experts"); x.add_argument("--layers", default="1-92"); x.add_argument("--q", default=os.path.join(HOME, "expertatlas", "kimi31", "q")); x.add_argument("--dry", action="store_true")
x = sp.add_parser("ne"); x.add_argument("--rank", type=int); x.add_argument("--ranks", help="A-B: these ranks in one read of the source (2026-11-27)"); x.add_argument("--src", default=os.path.join(HOME, "expertatlas", "kimi31", "ep8", "mine")); x.add_argument("--latent_split", default="even", choices=["even", "aligned"]); x.add_argument("--check", action="store_true")
x.add_argument("--out", default=os.path.join(HOME, "expertatlas", "kimi31", "tp8"))
x = sp.add_parser("index"); x.add_argument("--rank", type=int, required=True); x.add_argument("--latent_split", default="even", choices=["even", "aligned"])
x.add_argument("--out", default=os.path.join(HOME, "expertatlas", "kimi31", "tp8")); x.add_argument("--no-experts", dest="no_experts", action="store_true")
a = ap.parse_args()
{"experts": cmd_experts, "ne": cmd_ne, "index": cmd_index}[a.cmd](a)
