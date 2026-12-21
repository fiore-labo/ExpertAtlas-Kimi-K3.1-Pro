#!/usr/bin/env python3
"""k31_wrecv.py: the receiving end of the weights tool (k31_weights.py) on a node.

Plain Python 3, no packages: k31_weights.py runs it on the node's host python3 over ssh (the source is sent along,
python3 -c), or as a local process for the head's own share. One call does one thing:

  put ROOT REL SIZE SHA256 TAG    stdin -> ROOT/REL.part.TAG; size and sha256 checked; fsync; rename to ROOT/REL;
                                  fsync of the folder; prints {"ok": true}. Any other ROOT/REL.part.* is removed first.
  putmany ROOT TAG                several files in one connection: stdin is, for each file, a line of JSON
                                  {"rel", "size", "sha256"} then exactly size bytes; each is put as above and answered
                                  with a line {"rel", "ok"[, "why"]} at once; a header line that is empty ends it
  link ROOT REL SIZE SHA256 TAG SRC  (local) a hard link of SRC (the same bytes: no reading), else a copy (checked)
 a link made but not renamed: the link name is removed and the
                                  call fails; a copy only when the link cannot be made, into a new file (O_EXCL)
  renames ROOT                    stdin: JSON [[src, dst, size], ...] relative to ROOT:
                                  dst there with its size: done; else src there with its size: dst's folder made, src
                                  renamed to dst (the same file system; never over a file); then every folder changed is
                                  fsync'd -> JSON [[src, dst, "done" | "moved" | why], ...]
  rmempty ROOT SUB                the empty folders under ROOT/SUB removed (bottom up; a folder with a file stays)
  query ROOT [--sha] [--cold]     stdin: JSON [[rel, size], ...] -> JSON [[rel, size or -1, sha256 or null], ...];
                                  --cold: each file's pages dropped from the page cache first (read from disk)
  list ROOT                       every file under ROOT: JSON [[rel, size], ...] (.part.* files too)
  free ROOT                       {"free": bytes free on ROOT's file system, "mem": MemAvailable bytes}
  move ROOT DEST                  rename ROOT to DEST (the same file system; DEST's folder is made)
  extract ROOT                    stdin: JSON [{"rel", "tensors": [[source,
                                  key, out_key], ...]}, ...]; source: a file under ROOT, {"index": REL} (the file REL's
                                  weight_map names for key, under REL's folder) or {"any": [REL, ...]} (the first that has
                                  key) -> stdout, for each: a line {"rel", "size", "sha256"} then the file (a safetensors:
                                  data at a multiple of 4096, every tensor at a multiple of 256), then an empty line: what
                                  putmany reads (ssh A extract | ssh B putmany). Nothing is written on this node
  pxindex ROOT BASE OUT           stdin: JSON {"drop": [[layer, expert], ...], "add": {key: file}} -> ROOT/OUT:
                                  the index ROOT/BASE without the keys of those experts, with the added ones (fsync, rename)

Exit status 0 = done; 3 = the data did not match (nothing was renamed); 2 = usage; 1 = an error (message on stderr)."""
import hashlib
import json
import os
import struct
import sys

CHUNK = 1 << 24


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha_of(path, cold=False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if cold:      # clean pages of this file out of the cache: the bytes come from the disk
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_rel(rel):
    if rel.startswith("/") or ".." in rel.split("/") or not rel:
        raise SystemExit(f"k31_wrecv: bad path {rel!r}")
    return rel


def clear_parts(dst):
    d, base = os.path.split(dst)
    if os.path.isdir(d):
        for x in os.listdir(d):
            if x.startswith(base + ".part."):
                os.remove(os.path.join(d, x))


def finish(tmp, dst, sync=True):
    os.replace(tmp, dst)
    if sync:
        fsync_dir(os.path.dirname(dst))


def cmd_put(root, rel, size, sha, tag):
    dst = os.path.join(root, safe_rel(rel))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    clear_parts(dst)
    tmp = f"{dst}.part.{tag}"
    h, n = hashlib.sha256(), 0
    inp = sys.stdin.buffer
    with open(tmp, "xb") as f:      # a new file: never the bytes of another name
        while True:
            b = inp.read(CHUNK)
            if not b:
                break
            n += len(b)
            if n > size:
                break
            f.write(b)
            h.update(b)
        f.flush()
        os.fsync(f.fileno())
    if n != size or h.hexdigest() != sha:
        os.remove(tmp)
        out({"ok": False, "why": f"got {n} bytes sha256 {h.hexdigest()[:16]}, want {size} {sha[:16]}"})
        return 3
    finish(tmp, dst)
    out({"ok": True})
    return 0


def put_stream(root, rel, size, sha, tag, inp):
    """exactly size bytes of inp -> ROOT/REL (checked, fsync, rename) -> (ok, why); the bytes are read even on a mismatch"""
    dst = os.path.join(root, safe_rel(rel))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    clear_parts(dst)
    tmp = f"{dst}.part.{tag}"
    h, n = hashlib.sha256(), 0
    with open(tmp, "xb") as f:      # a new file: never the bytes of another name
        while n < size:
            b = inp.read(min(CHUNK, size - n))
            if not b:
                break
            n += len(b)
            f.write(b)
            h.update(b)
        f.flush()
        os.fsync(f.fileno())
    if n != size or h.hexdigest() != sha:
        os.remove(tmp)
        return False, f"got {n} bytes sha256 {h.hexdigest()[:16]}, want {size} {sha[:16]}", n == size
    finish(tmp, dst)
    return True, "", True


def cmd_putmany(root, tag):
    inp = sys.stdin.buffer
    k = 0
    while True:
        line = inp.readline()
        if not line.strip():
            return 0
        m = json.loads(line)
        k += 1
        ok, why, whole = put_stream(root, m["rel"], int(m["size"]), m["sha256"], f"{tag}.{k}", inp)
        out({"rel": m["rel"], "ok": ok, **({"why": why} if why else {})})
        if not whole:                # the stream was cut: nothing after this can be read in step
            return 3


def cmd_link(root, rel, size, sha, tag, src):
    dst = os.path.join(root, safe_rel(rel))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    clear_parts(dst)
    tmp = f"{dst}.part.{tag}"
    if os.path.getsize(src) != size:
        out({"ok": False, "why": f"{src}: {os.path.getsize(src)} bytes, want {size}"})
        return 3
    try:
        os.link(src, tmp)               # the same inode: the bytes the sender hashed
    except OSError:                     # no link made (another file system, ...): a copy below, into a new file
        pass
    else:
        try:
            os.replace(tmp, dst)        # no fsync here: the head's writers would wait for each journal
        except OSError as ex:           # tmp IS src's inode: remove the name, never write it
            try:
                os.unlink(tmp)
            except OSError:
                pass
            out({"ok": False, "why": f"rename {tmp}: {ex}"})
            return 3
        out({"ok": True})               # commit; the tool syncs once at the end of its make
        return 0
    if True:                            # the copy
        h, n = hashlib.sha256(), 0
        with open(src, "rb") as fi, open(tmp, "xb") as fo:
            while True:
                b = fi.read(CHUNK)
                if not b:
                    break
                fo.write(b)
                h.update(b)
                n += len(b)
        if n != size or h.hexdigest() != sha:
            os.remove(tmp)
            out({"ok": False, "why": f"copy of {src}: {n} bytes sha256 {h.hexdigest()[:16]}, want {size} {sha[:16]}"})
            return 3
    try:
        finish(tmp, dst, sync=False)    # no fsync each file: the tool syncs once at the end of its make
    except OSError as ex:
        os.remove(tmp)                  # our own new file
        out({"ok": False, "why": f"rename {tmp}: {ex}"})
        return 3
    out({"ok": True})
    return 0


def cmd_renames(root):
    """ a weight set's files moved into its parts (k31_weights.py adopt): see the top"""
    res, dirs = [], set()
    for src, dst, size in json.loads(sys.stdin.read() or "[]"):
        s, d = os.path.join(root, safe_rel(src)), os.path.join(root, safe_rel(dst))
        try:
            if os.path.isfile(d) and os.path.getsize(d) == size:
                res.append([src, dst, "done"])
                continue
            if os.path.lexists(d):
                res.append([src, dst, f"{dst} is there with another size"])
                continue
            if not os.path.isfile(s) or os.path.getsize(s) != size:
                res.append([src, dst, f"{src} not there with {size} bytes"])
                continue
            dd = os.path.dirname(d)
            p = dd
            while not os.path.isdir(p):
                dirs.add(os.path.dirname(p))
                p = os.path.dirname(p)
            os.makedirs(dd, exist_ok=True)
            os.rename(s, d)
            dirs |= {dd, os.path.dirname(s)}
            res.append([src, dst, "moved"])
        except OSError as ex:
            res.append([src, dst, f"{ex.strerror}"])
    for x in sorted(dirs, key=len, reverse=True):
        if os.path.isdir(x):
            fsync_dir(x)
    out(res)
    return 0


def cmd_rmempty(root, sub):
    base = os.path.join(root, safe_rel(sub))
    n = 0
    if os.path.isdir(base):
        for d, _dirs, files in os.walk(base, topdown=False):
            if not files and not os.listdir(d):
                os.rmdir(d)
                n += 1
    out({"ok": True, "removed": n, "left": os.path.isdir(base)})
    return 0


def cmd_query(root, with_sha, cold=False):
    want = json.loads(sys.stdin.read() or "[]")
    res = []
    for rel, _size in want:
        p = os.path.join(root, safe_rel(rel))
        try:
            st = os.stat(p)
        except FileNotFoundError:
            res.append([rel, -1, None])
            continue
        res.append([rel, st.st_size, sha_of(p, cold) if with_sha else None])
    out(res)
    return 0


def cmd_list(root):
    res = []
    if os.path.isdir(root):
        for d, _dirs, files in os.walk(root):
            for x in files:
                p = os.path.join(d, x)
                res.append([os.path.relpath(p, root), os.path.getsize(p)])
    out(sorted(res))
    return 0


def cmd_free(root):
    p = root
    while not os.path.exists(p):
        p = os.path.dirname(p) or "/"
    st = os.statvfs(p)
    mem = -1
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable"):
                mem = int(ln.split()[1]) * 1024
    except OSError:
        pass
    out({"free": st.f_bavail * st.f_frsize, "mem": mem})
    return 0


def cmd_move(root, dest):
    if not os.path.isdir(root):
        out({"ok": False, "why": f"{root} not found"})
        return 3
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        out({"ok": False, "why": f"{dest} exists"})
        return 3
    os.rename(root, dest)
    fsync_dir(os.path.dirname(dest))
    out({"ok": True})
    return 0


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def cmd_extract(root):
    spec = json.loads(sys.stdin.read() or "[]")
    hdrs, idxs, fds = {}, {}, {}

    def hdr(rel):
        if rel not in hdrs:
            p = os.path.join(root, safe_rel(rel))
            hdrs[rel] = st_header(p) if os.path.exists(p) else None
        return hdrs[rel]

    def where(src, key):
        if isinstance(src, str):
            cands = [src]
        elif "index" in src:
            ir = safe_rel(src["index"])
            if ir not in idxs:
                idxs[ir] = json.load(open(os.path.join(root, ir)))["weight_map"]
            f = idxs[ir].get(key)
            if f is None:
                raise SystemExit(f"k31_wrecv: {key} is not in {ir}")
            cands = [os.path.join(os.path.dirname(ir), f)]
        else:
            cands = src["any"]
        for rel in cands:
            h = hdr(rel)
            if h and key in h[1]:
                return rel, h[0], h[1][key]
        raise SystemExit(f"k31_wrecv: {key} is in none of {cands[:3]}")

    o = sys.stdout.buffer
    for fs in spec:
        items = []
        for src, key, okey in fs["tensors"]:
            rel, base, ent = where(src, key)
            b0, b1 = ent["data_offsets"]
            items.append((okey, ent["dtype"], ent["shape"], rel, base + b0, b1 - b0))
        meta, off, pos = {}, 0, []
        for okey, dt, sh, _rel, _o, n in items:
            off = (off + 255) & ~255
            meta[okey] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + n]}
            pos.append(off)
            off += n
        hj = json.dumps(meta, separators=(",", ":")).encode()
        hj += b" " * ((-(8 + len(hj))) % 4096)
        d0 = 8 + len(hj)
        body = bytearray(d0 + off)
        struct.pack_into("<Q", body, 0, len(hj))
        body[8:d0] = hj
        for (okey, _dt, _sh, rel, at, n), p in zip(items, pos):
            if rel not in fds:
                fds[rel] = os.open(os.path.join(root, rel), os.O_RDONLY)
            b = os.pread(fds[rel], n, at)
            if len(b) != n:
                raise SystemExit(f"k31_wrecv: {rel}: short read of {okey}")
            body[d0 + p:d0 + p + n] = b
            os.posix_fadvise(fds[rel], at, n, os.POSIX_FADV_DONTNEED)
        o.write((json.dumps({"rel": fs["rel"], "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}) + "\n").encode())
        o.write(body)
        o.flush()
    o.write(b"\n")
    o.flush()
    for fd in fds.values():
        os.close(fd)
    return 0


def cmd_pxindex(root, base, outrel):
    req = json.loads(sys.stdin.read() or "{}")
    j = json.load(open(os.path.join(root, safe_rel(base))))
    drop = set((int(L), int(e)) for L, e in req.get("drop", []))
    wm, nd = {}, 0
    for k, v in j["weight_map"].items():
        a, b = k.find(".layers."), k.find(".experts.")
        if a >= 0 and b >= 0:
            L = int(k[a + 8:k.index(".", a + 8)]); e = int(k[b + 9:k.index(".", b + 9)])
            if (L, e) in drop:
                nd += 1
                continue
        wm[k] = v
    add = req.get("add", {})
    for k, v in add.items():
        if k in wm:
            out({"ok": False, "why": f"{k} is in {base} already"})
            return 3
        wm[k] = v
    j["weight_map"] = wm
    j["metadata"] = dict(j.get("metadata") or {}, placement_of=base)
    dst = os.path.join(root, safe_rel(outrel))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part.idx"
    with open(tmp, "w") as f:
        json.dump(j, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    finish(tmp, dst)
    out({"ok": True, "keys": len(wm), "dropped": nd, "added": len(add)})
    return 0


def main(a):
    if len(a) == 6 and a[0] == "put":
        return cmd_put(a[1], a[2], int(a[3]), a[4], a[5])
    if len(a) == 3 and a[0] == "putmany":
        return cmd_putmany(a[1], a[2])
    if len(a) == 7 and a[0] == "link":
        return cmd_link(a[1], a[2], int(a[3]), a[4], a[5], a[6])
    if len(a) == 2 and a[0] == "renames":
        return cmd_renames(a[1])
    if len(a) == 3 and a[0] == "rmempty":
        return cmd_rmempty(a[1], a[2])
    if 2 <= len(a) <= 4 and a[0] == "query" and set(a[2:]) <= {"--sha", "--cold"}:
        return cmd_query(a[1], "--sha" in a[2:], "--cold" in a[2:])
    if len(a) == 2 and a[0] == "list":
        return cmd_list(a[1])
    if len(a) == 2 and a[0] == "free":
        return cmd_free(a[1])
    if len(a) == 3 and a[0] == "move":
        return cmd_move(a[1], a[2])
    if len(a) == 2 and a[0] == "extract":
        return cmd_extract(a[1])
    if len(a) == 4 and a[0] == "pxindex":
        return cmd_pxindex(a[1], a[2], a[3])
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
