#!/usr/bin/env python3
"""k31_weights.py: the K3.1 weights tool. It cuts the un-sliced weights on the head into
weight PARTS (the parts design v2), streams every node its share over ssh (CX7) into
~/expertatlas/kimi31/weights/parts/<part>/ and keeps the record of each part on the head only (weights/catalog/<part>.json). It
never writes conf/k31.conf: the launch screen and the engine settings do.

  --data DIR      the head's K3.1 root as this process sees it (default /d in the job container, else ~/expertatlas/kimi31):
                  DIR/source (read only), DIR/weights (parts/, catalog/, sources/, jobs/, .work/), DIR/conf/topology.yaml
  --topology F    another topology.yaml (tests)        --lock F   the common lock (default /run/k31/ctl.lock)

The parts: base (non-expert BF16 with the BF16 head, latent up BF16, DSA indexer, the model's small files), ne5
(non-expert EXL3-5 and its latent up), head6 (head EXL3-6), dspark (DSpark), experts-<format>-<assignment id> (the
experts cut for one map: the TP share on the TP nodes, each slot's share on its Pendant, the map itself as map.bin).
TP is 8 nodes, rank r the topology's r-th TP node (the head rank 0); a map's slot p is on the Pendant cabled to the TP
node of rank home[p] (0 to 8 Pendants). The assignment id: the sha256 of the map's Pendant count and owners (8 hex),
not of its homes; the part also records the homes it was placed by.

  source add NAME PATH        register an un-sliced source (PATH under DIR/source): sizes, dates and sha256 of its files
  source check NAME [--sha]   the files against the list (sizes and dates; --sha reads them again)
  plan REQ [--json]           the parts REQ makes, the bytes per node against the free space
  make REQ [--layers A-B] [--nodes 4,5] [--budget GB] [--no-verify]
                              cut, stream, check, record. REQ: "base,ne5,head6,dspark,experts" (experts with --map
                              NAME and --format mxfp4 | exl3-2 | exl3-3 | exl3-4, default mxfp4; --source ROLE=NAME for
                              another source), a request .json or its JSON, or the ID of a
                              job that stopped. A part already checked is not made again; a make that stopped goes on
                              from where it was. --layers / --nodes make a trial in weights/.trial/<job>/ (never a part)
  verify PART [--quick] [--nodes ...]   every file of the part read back on its node (sha256), or names and sizes
  check --experts PART [--non-expert bf16|exl3-5] [--head bf16|exl3-6] [--dspark 0|1]
                              the start's check (k31ctl.sh): the parts checked, placed as the topology says, every
                              node's files there with their sizes (nothing read)
  adopt SET_ID --confirm NAME a weight set of before (weights/<ID>/) moved into its parts: renames on
                              every node, the catalog from its record (sha256 kept), then names and sizes checked
  status [--json]             sources, parts, the jobs
  nodes [--json]              every node's free space
  stop JOB                    ask the running make / verify to stop (after the files in flight)
  remove PART --confirm PART  (by hand only) move every node's parts/PART to its ~/trash/<date>/ (deleting is by hand)

The cutting tools (tools/weights/*.py, inputs and outputs as arguments, the cutting rules unchanged): base ->
tp8_reslice.py ne / index --no-experts, latup_bf16.py, tp8_dsa_indexer.py; ne5 -> tp8_reslice_ne_exl3.py slice,
tp8_latup_all.py; head6 -> tp8_reslice_ne_exl3.py slice; experts mxfp4 -> mx4_pack.py pack per source share Q (a
"view": the original's index cut to E % 8 == Q, links to the shards) and index on header stubs; experts exl3-K
 -> x3_pack.py pack per layer from an EXL3 experts source (the quantizer's
experts-L??.rank<R>.safetensors, kind exl3-experts; read one file at a time, each checked against its listed sha256) and
index on header stubs (index.tp<t>.x3.json, the engine's K31_X3); model, dspark, map copied."""
import argparse
import pwd
import re
import base64
import datetime
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

TOOLS = os.path.dirname(os.path.abspath(__file__))
RECV = os.path.join(TOOLS, "k31_wrecv.py")
PY = sys.executable or "python3"
TP, NPEX, E, LAYERS = 8, 8, 896, 92
GB = 1e9
SET_SCHEMA, PART_SCHEMA = 1, 1
PART_KINDS = ("base", "ne5", "head6", "dspark", "experts")
PARTS_DIR, CAT_DIR = "parts", "catalog"
ENGINE_CONTAINERS = ("k31-run", "k31-pexd", "k31-front")
MODEL_SKIP_PREFIX = ("model-",)          # the original's shards are not part of model/
# the experts' formats: mxfp4 (the original's experts, mx4_pack.py) and EXL3 with K bits (x3_pack.py, from an
# exl3-experts source); the bytes of one expert's TP slice (3 matrices; a Pendant holds its 8 slices)
XK = {"exl3-2": 2, "exl3-3": 3, "exl3-4": 4}
X_SLICE = lambda K: 3 * (172032 * K + 7168 + 768 + 4)      # trellis [224,24,16K] I16 + suh / svh F16 (3584 + 384) + mcg I32
MX_SLICE = 3 * 731136
ARQ_SLICE = lambda codec="pair_tcq": 3 * ((215040 if codec == "pair_tcq" else 172032) + 168)

# ------------------------------------------------------------------------------------------------- small helpers
_log_lock = threading.Lock()
LOG = {"fh": None, "tail": []}


def now():
    return datetime.datetime.now().strftime("%H:%M:%S")


def log(msg):
    line = f"{now()} {msg}"
    with _log_lock:
        print(line, flush=True)
        LOG["tail"] = (LOG["tail"] + [line])[-50:]
        if LOG["fh"]:
            LOG["fh"].write(line + "\n")
            LOG["fh"].flush()


def die(msg, code=1):
    log("ERROR " + msg)
    sys.exit(code)


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def write_json(path, obj, indent=1, sync=True):
    """tmp + rename (never half a file); sync=False: no fsync (the job's record while it runs: every fsync makes the
    file system's journal commit, and every writer of the head waits for it, the cutting tools too, T6)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        if sync:
            f.flush()
            os.fsync(f.fileno())
    os.replace(tmp, path)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def layer_range(s, lo=1, hi=LAYERS):
    if not s:
        return lo, hi
    a, _, b = s.partition("-")
    return int(a), int(b or a)


def recv_boot():
    """python3 -c code that runs k31_wrecv.py's source (sent along: nothing is installed on the nodes)"""
    b64 = base64.b64encode(open(RECV, "rb").read()).decode()
    return f"import base64;exec(compile(base64.b64decode('{b64}'),'k31_wrecv','exec'))"


# ------------------------------------------------------------------------------------------------- topology / nodes
class Node:
    def __init__(self, nid, name, addr, root, ssh=None, local=False, role=None, rank=None, slot=None, peer=None):
        self.id, self.name, self.addr, self.root = nid, name, addr, root
        self.ssh, self.local = ssh, local
        self.role, self.rank, self.slot, self.peer = role, rank, slot, peer
        self.test_free_gb = None

    def label(self):
        return f"{self.name} ({'TP ' + str(self.rank) if self.role == 'tp' else 'PEN ' + str(self.slot)})"


class Fleet:
    """the topology, the placement (TP rank r = the r-th TP node, the head first; Pendant slot p = the Pendant on the
    cable of the TP node with rank home[p]) and the way to reach every node"""

    def __init__(self, a, topo_path):
        import yaml
        self.data = a.data
        t = yaml.safe_load(open(topo_path))
        self.topo = t
        self.test = bool(t.get("test"))
        self.user = t.get("user") or os.environ.get("USER") or pwd.getpwuid(os.getuid()).pw_name
        self.host_root = t["host_root"]
        self.head = int(t["head"])
        self.local_id = int(a.local_node) if getattr(a, "local_node", None) is not None else self.head
        self.nodes = {int(n["id"]): n for n in t["nodes"]}
        if self.head not in self.nodes:
            raise ValueError(f"topology: head {self.head} is not a node")
        roles = (t.get("roles") or {}).get("tp_nodes")
        self.tp_ids = [int(x) for x in roles.split()] if roles else \
            [self.head] + [i for i in self.nodes if self.nodes[i].get("tp") and i != self.head]
        if len(self.tp_ids) not in (4, TP) or len(set(self.tp_ids)) != len(self.tp_ids) or self.tp_ids[0] != self.head:
            raise ValueError(f"topology: {len(self.tp_ids)} TP nodes {self.tp_ids} (want 4 or {TP}, distinct, the head first)")
        for i in self.tp_ids:
            if i not in self.nodes or not self.nodes[i].get("tp"):
                raise ValueError(f"topology: TP node {i} has no tp entry")
        self.pen_of_tp = {}
        for i, n in self.nodes.items():
            pr = (n.get("link") or {}).get("peer")
            if pr is not None:
                if int(pr) in self.pen_of_tp:
                    raise ValueError(f"topology: two Pendant nodes on the cable of {pr}")
                self.pen_of_tp[int(pr)] = i
        key = os.path.join(a.data, "conf", "ssh", "k31_ed25519")
        kh = os.path.join(a.data, "conf", "ssh", "known_hosts")
        self.ssh_key = t.get("ssh_key", key)
        self.known_hosts = t.get("known_hosts", kh)

    def placement(self, home):
        if len(home) > NPEX:
            raise ValueError(f"map: {len(home)} Pendant slots (at most {NPEX})")
        pl = {}
        for r, i in enumerate(self.tp_ids):
            pl[i] = {"role": "tp", "rank": r}
        for p, r in enumerate(home):
            if not 0 <= r < TP:
                raise ValueError(f"map: home[{p}] = {r}")
            tp = self.tp_ids[r]
            pen = self.pen_of_tp.get(tp)
            if pen is None:
                raise ValueError(f"topology: no Pendant node on the cable of {self.nodes[tp]['name']} (rank {r}, slot {p})")
            if pen in pl:
                raise ValueError(f"placement: {self.nodes[pen]['name']} would hold two roles")
            pl[pen] = {"role": "pendant", "slot": p, "tp_peer": tp}
        return pl

    def ssh_opts(self, alias):
        return ["-F", "/dev/null", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-i", self.ssh_key,
                "-o", f"UserKnownHostsFile={self.known_hosts}", "-o", "StrictHostKeyChecking=yes",
                "-o", f"HostKeyAlias={alias}", "-o", "ControlMaster=no", "-o", "ControlPath=none",
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                "-c", "aes128-gcm@openssh.com", "-l", self.user]

    def copy_addr(self, i, k=0):
        """the address a copy to TP node i uses: topology 'copy' (a list: the head's switch ports alternate by rank),
        else its tp address, else its management address"""
        n = self.nodes[i]
        c = n.get("copy")
        if isinstance(c, list) and c:
            return c[k % len(c)]
        if isinstance(c, str):
            return c
        tp_ent = n.get("tp")
        tp_addr = tp_ent.get("addr") if isinstance(tp_ent, dict) else None
        return tp_addr or n["addr"]

    def node(self, i, pl, set_dir):
        nd = self.node_(i, pl, set_dir)
        if self.test:
            nd.test_free_gb = self.nodes[i].get("test_free_gb")
        return nd

    def node_(self, i, pl, set_dir):
        n = self.nodes[i]
        role = pl[i]
        loc = n.get("local_root")              # tests: the node is a folder on this machine
        if i == self.local_id and not loc and os.access(os.path.join(self.data, "weights"), os.W_OK):
            return Node(i, n["name"], n["addr"], os.path.join(self.data, "weights", set_dir), local=True,
                        role=role["role"], rank=role.get("rank"), slot=role.get("slot"), peer=role.get("tp_peer"))
        if loc:
            return Node(i, n["name"], n["addr"], os.path.join(loc, set_dir), local=True, role=role["role"],
                        rank=role.get("rank"), slot=role.get("slot"), peer=role.get("tp_peer"))
        root = os.path.join(n.get("host_root", self.host_root), "weights", set_dir)
        if role["role"] == "tp":
            argv = ["ssh"] + self.ssh_opts(n["addr"]) + [self.copy_addr(i, role["rank"])]
        else:
            peer = role["tp_peer"]
            link = n["link"]["addr"]
            if peer == self.local_id:                          # this node's own cable
                argv = ["ssh"] + self.ssh_opts(n["addr"]) + [link]
            else:                                              # through its TP node (ssh -W: the key stays here)
                jump = " ".join(shlex.quote(x) for x in ["ssh"] + self.ssh_opts(self.nodes[peer]["addr"]) +
                                ["-W", "%h:%p", self.copy_addr(peer, pl[peer]["rank"])])
                argv = ["ssh"] + self.ssh_opts(n["addr"]) + ["-o", f"ProxyCommand={jump}", link]
        return Node(i, n["name"], n["addr"], root, ssh=argv, role=role["role"], rank=role.get("rank"),
                    slot=role.get("slot"), peer=role.get("tp_peer"))

    def host_node(self, i, pl, set_dir):
        """the node's set folder by its host path over the management address (remove, compare: the head too, whose
        host paths a job container does not see); tests: the local folder"""
        n = self.nodes[i]
        if n.get("local_root") or (self.test and i == self.head):
            return self.node_(i, pl, set_dir)
        return Node(i, n["name"], n["addr"], os.path.join(n.get("host_root", self.host_root), "weights", set_dir),
                    ssh=self.mgmt_argv(i), role=pl[i]["role"], rank=pl[i].get("rank"), slot=pl[i].get("slot"))

    def mgmt_argv(self, i):
        n = self.nodes[i]
        return ["ssh"] + self.ssh_opts(n["addr"]) + [n["addr"]]


_BOOT = None


def recv(node, args, stdin=None, timeout=120, input_text=None):
    """run k31_wrecv.py on the node -> (rc, parsed stdout or None, stderr)"""
    global _BOOT
    if node.local:
        argv = [PY, "-B", RECV] + args
    else:
        if _BOOT is None:
            _BOOT = recv_boot()
        argv = node.ssh + ["python3 -B -c " + shlex.quote(_BOOT) + " " + " ".join(shlex.quote(x) for x in args)]
    kw = {"input": input_text.encode()} if input_text is not None else {"stdin": stdin if stdin is not None else subprocess.DEVNULL}
    try:
        p = subprocess.run(argv, capture_output=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired:
        return 124, None, "timeout"
    outp = None
    for ln in p.stdout.decode(errors="replace").splitlines()[::-1]:
        try:
            outp = json.loads(ln)
            break
        except ValueError:
            continue
    return p.returncode, outp, p.stderr.decode(errors="replace").strip()[-400:]


# ------------------------------------------------------------------------------------------------- sources
def sources_dir(a):
    return os.path.join(a.data, "weights", "sources")


def walk_source(path):
    if os.path.isfile(path):
        return [os.path.basename(path)], os.path.dirname(path)
    out = []
    for d, dirs, files in os.walk(path):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))     # .cache/ (huggingface's) is not the model
        for x in sorted(files):
            if not x.startswith("."):
                out.append(os.path.relpath(os.path.join(d, x), path))
    return sorted(out), path


def source_content(path, rels):
    """ what a source holds, for the panel's choices: an HF checkpoint's tensors (non-experts, MXFP4
    experts, layers), EXL3 overlays (K5 layers, K6 head), a DSpark model, a PEXMAP1 map"""
    c = {}
    if os.path.isfile(path):
        try:
            with open(path, "rb") as f:
                is_map = f.read(8) == b"PEXMAP1\0"
            if is_map:
                try:
                    m = map_info(path)
                    c.update(kind="map", pendant=m["n"], home=m["home"], aid=m["aid"])
                except ValueError as ex:
                    c.update(kind="map", bad=str(ex)[:200])
        except OSError:
            pass
        return c
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx)).get("weight_map", {})
        ex = [k for k in wm if ".block_sparse_moe.experts." in k]
        ids = {int(k.split(".block_sparse_moe.experts.")[1].split(".")[0]) for k in ex}
        c.update(kind="checkpoint", tensors=len(wm),
                 non_expert=sum(1 for k in wm if k.startswith("language_model.") and ".block_sparse_moe.experts." not in k),
                 experts_mxfp4=sum(1 for k in ex if k.endswith(".weight_packed")),
                 layers=len({k.split(".layers.")[1].split(".")[0] for k in ex}),
                 expert_ids=[min(ids), max(ids)] if ids else None)
    k5 = [r for r in rels if r.startswith("ne-exl3-K5-L") and r.endswith(".safetensors")]
    k6 = [r for r in rels if r.startswith("ne-exl3-K6-head") and r.endswith(".safetensors")]
    if k5 or k6:
        c.update(kind="exl3", k5_files=len(k5), k6_head=bool(k6))
    # whole EXL3 experts as the quantizer wrote them (experts-L??.rank<R>.safetensors): their K from a header
    xs = [r for r in rels if re.fullmatch(r"experts-L\d\d\.rank\d\.safetensors", r)]
    if xs and not c:
        K = None
        try:
            h, _ = read_st_header(os.path.join(path, xs[0]))
            K = next(v["shape"][2] for k, v in h.items() if k.endswith(".trellis")) // 16
        except (OSError, ValueError, StopIteration, KeyError, IndexError):
            pass
        c.update(kind="exl3-experts", K=K, layers=len({r[9:11] for r in xs}), shares=len({r[16] for r in xs}), files=len(xs))
    # whole un-sliced ARQ D1 residual experts (experts-d1-L??.rank<R>.safetensors)
    arqs = [r for r in rels if re.fullmatch(r"experts-d1-L\d\d\.rank\d\.safetensors", r)]
    if arqs and not c:
        codec = "pair_tcq"
        try:
            h, _ = read_st_header(os.path.join(path, arqs[0]))
            tw = next(v["shape"][3] for k, v in h.items() if k.endswith(".d1"))
            codec = "pair_tcq" if tw == 20 else "trellis"
        except (OSError, ValueError, StopIteration, KeyError, IndexError):
            pass
        c.update(kind="arq-experts", codec=codec, layers=len({r[12:14] for r in arqs}), shares=len({r[19] for r in arqs}), files=len(arqs))
    if "model.safetensors" in rels and not c:
        c.update(kind="dspark" if "dspark" in path.lower() else "model")
    return c


def cmd_source_add(a):
    path = a.path if os.path.isabs(a.path) else os.path.join(a.data, "source", a.path)
    if not os.path.exists(path):
        die(f"{path} not found")
    rels, base = walk_source(path)
    sizes = {r: os.path.getsize(os.path.join(base, r)) for r in rels}
    total = sum(sizes.values())
    log(f"source {a.name}: {len(rels)} files {total / GB:.1f} GB under {path}; sha256 of all of them ({a.threads} threads)")
    t0, done, lk = time.time(), [0, 0], threading.Lock()
    prog = os.path.join(a.data, "weights", "jobs", f"source-{a.name}.json")      # the panel's progress

    def note(state, why=None):
        write_json(prog, {"name": a.name, "path": os.path.relpath(path, os.path.join(a.data, "source")), "state": state,
                          "done_bytes": done[0], "total_bytes": total, "done_files": done[1], "files": len(rels),
                          "started_unix": int(t0), "updated_unix": int(time.time()), **({"why": why} if why else {})}, indent=None)

    note("running")
    last = [0.0]

    def one(rel):
        p = os.path.join(base, rel)
        st = os.stat(p)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                b = f.read(1 << 24)
                if not b:
                    break
                h.update(b)
                with lk:
                    done[0] += len(b)
                    if time.time() - last[0] > 2:
                        last[0] = time.time()
                        note("running")
        with lk:
            done[1] += 1
        return [rel, st.st_size, st.st_mtime_ns, h.hexdigest()]

    try:
        with ThreadPoolExecutor(a.threads) as ex:
            files = list(ex.map(one, rels))
    except BaseException as ex:
        note("failed", repr(ex)[:300])
        raise
    tot = sum(f[1] for f in files)
    lst = [[f[0], f[1], f[3]] for f in files]
    rec = {"schema": 1, "name": a.name, "path": os.path.relpath(path, os.path.join(a.data, "source")),
           "kind": "file" if os.path.isfile(path) else "dir", "files": files, "bytes": tot,
           "list_sha256": hashlib.sha256(canon(lst).encode()).hexdigest(), "made_unix": int(time.time()),
           "content": source_content(path, rels)}
    write_json(os.path.join(sources_dir(a), f"{a.name}.json"), rec)
    note("done")
    log(f"SOURCE_ADDED {a.name}: {len(files)} files {tot / GB:.3f} GB in {time.time() - t0:.0f} s, "
        f"list {rec['list_sha256'][:16]}")


CATALOG = os.path.join(TOOLS, "sources")      # the package's lists of the known sources


def source_candidates(data):
    """folders under DATA/source (two levels) that hold weights, and *.bin files (maps): [rel path]"""
    src = os.path.join(data, "source")
    out = []

    def look(rel, depth):
        p = os.path.join(src, rel)
        try:
            ents = sorted(os.scandir(p), key=lambda e: e.name)
        except OSError:
            return
        files = [e for e in ents if e.is_file(follow_symlinks=True) and not e.name.startswith(".")]
        if any(e.name.endswith((".safetensors", ".index.json")) for e in files):
            out.append(rel)
            return
        out.extend(os.path.join(rel, e.name) if rel else e.name for e in files if e.name.endswith(".bin"))
        if depth < 2:
            for e in ents:
                if e.is_dir(follow_symlinks=True) and not e.name.startswith("."):
                    look(os.path.join(rel, e.name) if rel else e.name, depth + 1)

    look("", 0)
    return out


def as_is(kind, rel):
    """is file rel of a source of this kind sent as it is (so its sha256 is needed): the checkpoint's own small files
    (not its shards), every file of a DSpark / model, a map"""
    if kind in ("dspark", "model", "map"):
        return True
    return kind == "checkpoint" and "/" not in rel and not rel.endswith(".safetensors")


def cmd_source_auto(a):
    """    every folder under source/ that is not registered yet: one whose file names and sizes are a package list's (tools/weights/
    sources/*.json) is that source at once (the list's sha256 kept: the same set IDs; nothing read); a folder at a list's
    own path that does not match it is not registered (a copy not finished or broken: reported); any other folder that has
    not changed for 5 minutes is registered with the sha256 of the files sent as they are only (a checkpoint's small files,
    a DSpark, a map). Prints one JSON line {registered, mismatch, waiting}"""
    reg = {}
    for f in os.listdir(sources_dir(a)) if os.path.isdir(sources_dir(a)) else []:
        if f.endswith(".json"):
            r = json.load(open(os.path.join(sources_dir(a), f)))
            reg[r["path"]] = r["name"]
    gone = []
    for path_, name_ in list(reg.items()):      # a registration whose folder / file is gone: moved aside
        if not os.path.exists(os.path.join(a.data, "source", path_)):
            g = os.path.join(sources_dir(a), ".gone")
            os.makedirs(g, exist_ok=True)
            os.replace(os.path.join(sources_dir(a), f"{name_}.json"), os.path.join(g, f"{name_}.{int(time.time())}.json"))
            del reg[path_]
            gone.append(name_)
            log(f"SOURCE_GONE {name_}: source/{path_} is not there (its registration moved to sources/.gone/)")
    cats = []
    for f in sorted(os.listdir(CATALOG)) if os.path.isdir(CATALOG) else []:
        if f.endswith(".json"):
            cats.append(json.load(open(os.path.join(CATALOG, f))))
    done, mismatch, waiting = [], [], []
    for rel in source_candidates(a.data):
        if rel in reg:
            continue
        path = os.path.join(a.data, "source", rel)
        rels, base = walk_source(path)
        stats = {r: os.stat(os.path.join(base, r)) for r in rels}
        have = {r: st.st_size for r, st in stats.items()}
        cat = next((c for c in cats if {x[0]: x[1] for x in c["files"]} == have), None)
        if cat is not None and cat["name"] not in reg.values():
            sha = {x[0]: x[2] for x in cat["files"]}
            rec = {"schema": 1, "name": cat["name"], "path": rel, "kind": "file" if os.path.isfile(path) else "dir",
                   "files": [[r, have[r], stats[r].st_mtime_ns, sha[r]] for r in rels], "bytes": sum(have.values()),
                   "list_sha256": cat["list_sha256"], "made_unix": int(time.time()), "content": cat.get("content") or {},
                   "matched": "the package's list (names and sizes)"}
            if (rec["content"] or {}).get("kind") == "map":      # a map read again (small): its assignment id
                rec["content"] = source_content(path, rels)
            write_json(os.path.join(sources_dir(a), f"{cat['name']}.json"), rec)
            reg[rel] = cat["name"]
            done.append(cat["name"])
            log(f"SOURCE_MATCHED {cat['name']}: source/{rel} = the package's list ({len(rels)} files, {rec['bytes'] / GB:.1f} GB)")
            continue
        own = next((c for c in cats if c.get("default_path") == rel), None)
        if own is not None:
            want = {x[0]: x[1] for x in own["files"]}
            miss = [r for r in want if r not in have]
            diff = [r for r in want if r in have and have[r] != want[r]]
            extra = [r for r in have if r not in want]
            mismatch.append({"path": rel, "name": own["name"], "missing": len(miss), "size_differs": len(diff), "extra": len(extra),
                             "examples": (miss + diff + extra)[:3]})
            continue
        if time.time() - max((st.st_mtime for st in stats.values()), default=0) < 300:
            waiting.append(rel)
            continue
        name = re.sub(r"[^A-Za-z0-9._-]", "-", os.path.basename(rel)[:-4] if rel.endswith(".bin") else os.path.basename(rel))[:64]
        while name in reg.values():
            name += "-2"
        content = source_content(path, rels)
        kind = content.get("kind", "")
        files = [[r, have[r], stats[r].st_mtime_ns, sha_file(os.path.join(base, r)) if as_is(kind, r) else None] for r in rels]
        lst = [[f[0], f[1], f[3]] for f in files]
        rec = {"schema": 1, "name": name, "path": rel, "kind": "file" if os.path.isfile(path) else "dir", "files": files,
               "bytes": sum(have.values()), "list_sha256": hashlib.sha256(canon(lst).encode()).hexdigest(),
               "made_unix": int(time.time()), "content": content, "matched": "names and sizes; sha256 of the files sent as they are"}
        write_json(os.path.join(sources_dir(a), f"{name}.json"), rec)
        reg[rel] = name
        done.append(name)
        log(f"SOURCE_ADDED {name}: source/{rel} ({len(rels)} files, {rec['bytes'] / GB:.1f} GB, no sha256 of the rest)")
    print(json.dumps({"registered": done, "mismatch": mismatch, "waiting": waiting, "gone": gone}))
    return 0


def cmd_source_content(a):
    """ add the content of every registered source that has none (no reading of the data)"""
    for f in sorted(os.listdir(sources_dir(a))):
        if f.endswith(".json"):
            p = os.path.join(sources_dir(a), f)
            r = json.load(open(p))
            if "content" not in r:
                path = os.path.join(a.data, "source", r["path"])
                r["content"] = source_content(path, [x[0] for x in r["files"]])
                write_json(p, r)
                log(f"content {r['name']}: {r['content']}")


def load_source(a, name):
    p = os.path.join(sources_dir(a), f"{name}.json")
    if not os.path.exists(p):
        raise ValueError(f"source {name} is not registered (source add {name} PATH)")
    s = json.load(open(p))
    s["abs"] = os.path.join(a.data, "source", s["path"])
    s["base"] = os.path.dirname(s["abs"]) if s["kind"] == "file" else s["abs"]
    return s


def check_source(a, s, with_sha=False):
    bad = []
    for rel, size, mt, h in s["files"]:
        p = os.path.join(s["base"], rel)
        try:
            st = os.stat(p)
        except FileNotFoundError:
            bad.append(f"{rel}: missing")
            continue
        if st.st_size != size or st.st_mtime_ns != mt:
            bad.append(f"{rel}: size / date changed")
        elif with_sha and sha_file(p) != h:
            bad.append(f"{rel}: sha256 differs")
    return bad


def cmd_source_check(a):
    s = load_source(a, a.name)
    bad = check_source(a, s, a.sha)
    if bad:
        die(f"source {a.name}: {len(bad)} files differ from the list: {bad[:5]} (source add again)")
    log(f"SOURCE_OK {a.name}: {len(s['files'])} files {s['bytes'] / GB:.3f} GB{' (sha256 read again)' if a.sha else ''}")


# ------------------------------------------------------------------------------------------------- sets
def map_info(path):
    """a PEXMAP1 map, checked -> {n, home, aid, sha256}. aid, the assignment id: the sha256 of its
    Pendant count and owners (not its homes: which TP rank's cable a slot uses), 8 hex digits"""
    with open(path, "rb") as f:
        b = f.read()
    if b[:8] != b"PEXMAP1\0":
        raise ValueError(f"{path}: not a PEXMAP1 file")
    n = struct.unpack("<i", b[8:12])[0]
    if not 1 <= n <= NPEX:
        raise ValueError(f"{path}: {n} Pendant slots (1..{NPEX}; no Pendant: no map)")
    if len(b) != 12 + 4 * n + (LAYERS + 1) * E:
        raise ValueError(f"{path}: {len(b)} bytes (want {12 + 4 * n + (LAYERS + 1) * E})")
    home = list(struct.unpack(f"<{n}i", b[12:12 + 4 * n]))
    if len(set(home)) != n or not all(0 <= r < TP for r in home):
        raise ValueError(f"{path}: homes {home} (distinct TP ranks 0..{TP - 1})")
    ob = b[12 + 4 * n:]
    own = [[x - 256 if x > 127 else x for x in ob[L * E:(L + 1) * E]] for L in range(LAYERS + 1)]
    for L in range(1, LAYERS + 1):
        bad = [e for e in range(E) if not -1 <= own[L][e] < n]
        if bad:
            raise ValueError(f"{path}: layer {L}: owners of experts {bad[:4]} outside -1..{n - 1}")
        if min(own[L]) >= 0:
            raise ValueError(f"{path}: layer {L} keeps no expert on TP")
    return {"n": n, "home": home, "owner": own, "aid": hashlib.sha256(b[8:12] + ob).hexdigest()[:8],
            "sha256": hashlib.sha256(b).hexdigest()}


def read_map(path):
    m = map_info(path)
    return m["home"], m["owner"]


# what each part is in the cutting tools' terms (the description's flags the Maker reads)
PART_FLAGS = {"base": {"base": {"format": "bf16", "latent_split": "even"}, "latup": ["bf16"], "dsa": True, "model": True},
              "ne5": {"ne": {"format": "exl3-5"}, "latup": ["exl3-5"]},
              "head6": {"head": {"format": "bf16", "also": ["exl3-6"]}},
              "dspark": {"dspark": True}}
PART_FORMAT = {"base": "bf16", "ne5": "exl3-5", "head6": "exl3-6", "dspark": "dspark"}


def part_kind(part):
    return "experts" if part.startswith("experts-") else part


def part_rel(rel, xpart):
    """a file's place among the parts: the Maker's set-relative path (tp/..., pex/...) -> <part>/<path in the part>
    (the same names the engine's indexes use: a part's folders and indexes are given to the engine at /w/tp8/<name>)"""
    if rel.startswith("tp/"):
        x = rel[3:]
        top = x.split("/", 1)[0]
        if top in ("ne-even", "latup-bf16", "dsa", "model") or re.fullmatch(r"index\.tp\d+\.(even|dsa)\.json|index\.latup\.bf16\.json", x):
            return "base/" + x
        if top in ("ne-exl3-K5", "latup-all") or re.fullmatch(r"index\.tp\d+\.exl3-K5\.json|index\.latup\.json", x):
            return "ne5/" + x
        if top == "head-exl3-K6" or re.fullmatch(r"index\.tp\d+\.head-K6\.json", x):
            return "head6/" + x
        if top == "dspark":
            return "dspark/" + x
        if xpart and (top == "expertsmx" or re.fullmatch(r"index\.tp\d+\.mx4\.json", x)):
            return f"{xpart}/{x}"
        if xpart and (re.fullmatch(r"experts\d", top) or re.fullmatch(r"index\.tp\d+\.x3\.json", x)):      # EXL3
            return f"{xpart}/{x}"
        if xpart and (top == "expertsarq" or re.fullmatch(r"index\.tp\d+\.d1s?\.json", x)):                # ARQ
            return f"{xpart}/{x}"
        if xpart and "/" not in x and x.endswith(".bin"):
            return f"{xpart}/map.bin"
    elif rel.startswith("pex/") and xpart:
        x = rel[4:]
        if "/" not in x and x.endswith(".bin"):
            return f"{xpart}/map.bin"
        if re.match(r"p\d+/", x):
            return f"{xpart}/pex/{x}"
    raise ValueError(f"no part holds {rel}")


def source_of_kind(a, kind, pred=None):
    """the one registered source of this content kind (a request's default), else None"""
    d, got = sources_dir(a), []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            s = json.load(open(os.path.join(d, f)))
            c = s.get("content") or {}
            if c.get("kind") == kind and (pred is None or pred(c)):
                got.append(s["name"])
    return got[0] if len(got) == 1 else None


def request_desc(a, req):
    """a make request -> the description the Maker cuts (the flags of its parts, its sources). req: {"parts": [base, ne5,
    head6, dspark, experts], "experts": {"format": "mxfp4", "map": NAME, "layers": "A-B"}, "sources": {role: NAME}}"""
    parts = list(dict.fromkeys(req.get("parts") or []))
    bad = [p for p in parts if p not in PART_KINDS]
    if bad or not parts:
        raise ValueError(f"parts: {bad or 'none'} (from {', '.join(PART_KINDS)})")
    flags, latup = {"head": {"format": "bf16"}}, []
    for p in parts:
        if p == "experts":
            ex = dict(req.get("experts") or {})
            ex.setdefault("format", "mxfp4")
            if ex["format"] not in ("mxfp4", "arq") and ex["format"] not in XK:
                raise ValueError(f"experts format {ex['format']} (mxfp4, arq, {', '.join(XK)})")
            if not ex.get("map"):
                raise ValueError("experts need a map (--map NAME)")
            ex.setdefault("layers", f"1-{LAYERS}")
            flags["experts"], flags["map"] = ex, True
            continue
        for k, v in PART_FLAGS[p].items():
            if k == "latup":
                latup += [x for x in v if x not in latup]
            else:
                flags[k] = v
    if latup:
        flags["latup"] = latup
    src, need = dict(req.get("sources") or {}), []
    efmt = (flags.get("experts") or {}).get("format")
    xk = XK.get(efmt)      # EXL3 experts: from an exl3-experts source
    is_arq = efmt == "arq"
    if "base" in parts or ("experts" in parts and not xk and not is_arq):
        need.append("original")
    if "ne5" in parts or "head6" in parts:
        need.append("ne")
    if "dspark" in parts:
        need.append("dspark")
    if xk:
        need.append("exl3")
    if is_arq:
        need.append("arq")
    if "experts" in parts:
        src["map"] = flags["experts"]["map"]
        need.append("map")
    dflt = {"original": lambda: source_of_kind(a, "checkpoint", lambda c: c.get("experts_mxfp4")),
            "ne": lambda: source_of_kind(a, "exl3"), "dspark": lambda: source_of_kind(a, "dspark"),
            "exl3": lambda: source_of_kind(a, "exl3-experts", lambda c: c.get("K") == xk),
            "arq": lambda: source_of_kind(a, "arq-experts")}
    for r in need:
        if not src.get(r):
            src[r] = dflt[r]()
            if not src[r]:
                raise ValueError(f"no source for {r} (--source {r}=NAME)")
    return {"schema": SET_SCHEMA, "name": "+".join(parts), "parts": flags, "sources": {r: src[r] for r in need}}


class Set:
    """what a make cuts: the description (request_desc), its sources, its job ID, the parts it makes"""

    def __init__(self, a, desc):
        if desc.get("schema") != SET_SCHEMA:
            raise ValueError(f"request: schema {desc.get('schema')} (want {SET_SCHEMA})")
        self.desc = desc
        self.parts = desc["parts"]
        self.src = {k: load_source(a, v) for k, v in desc["sources"].items()}
        if self.parts.get("base", {}).get("format", "bf16") != "bf16":
            raise ValueError("base format must be bf16")
        ident = {"schema": SET_SCHEMA, "parts": self.parts,
                 "sources": {k: f"{v['name']}@{v['list_sha256']}" for k, v in sorted(self.src.items())}}
        self.full_id = hashlib.sha256(canon(ident).encode()).hexdigest()
        self.id = self.full_id[:8]
        self.ident = ident
        ex = self.parts.get("experts")
        self.layers = layer_range((ex or {}).get("layers"))
        self.ex_range = layer_range((ex or {}).get("experts"), 0, E - 1)      # tests: a source with a few experts
        self.home, self.owner, self.map, self.map_path = [], None, None, None
        if ex:
            mp = self.src["map"]
            self.map_path = os.path.join(mp["base"], mp["files"][0][0])
            self.map = map_info(self.map_path)
            self.home, self.owner = self.map["home"], self.map["owner"]
        self.xpart = f"experts-{ex['format']}-{self.map['aid']}" if ex else None
        self.K = XK.get((ex or {}).get("format"))      # EXL3 experts: their K; None for MXFP4 / ARQ
        self.is_arq = (ex or {}).get("format") == "arq"
        self.arq_codec = "pair_tcq"
        if self.K:
            c = self.src["exl3"].get("content") or {}
            if c.get("kind") != "exl3-experts" or c.get("K") != self.K:
                raise ValueError(f"source {self.src['exl3']['name']} is not EXL3 experts with K {self.K} ({c})")
        if self.is_arq:
            c = self.src["arq"].get("content") or {}
            if c.get("kind") != "arq-experts":
                raise ValueError(f"source {self.src['arq']['name']} is not ARQ experts ({c})")
            self.arq_codec = c.get("codec") or "pair_tcq"
        self.name = "+".join(self.part_names())

    def x_tp_bytes(self):
        """one expert's TP slice in this set's experts format (a Pendant holds the 8 slices of its experts)"""
        return ARQ_SLICE(self.arq_codec) if self.is_arq else (X_SLICE(self.K) if self.K else MX_SLICE)

    def part_names(self):
        return [p for p, f in (("base", "base"), ("ne5", "ne"), ("head6", "head-k6"), ("dspark", "dspark")) if self.has(f)] \
            + ([self.xpart] if self.xpart else [])

    def head_formats(self):
        return head_formats(self.parts)

    def has(self, part):
        return parts_has(self.parts, part)


def head_formats(parts):
    h = parts.get("head") or {}
    return [h.get("format", "bf16")] + list(h.get("also", []))


def parts_has(parts, part):
    """does a set description's parts hold this part (base, ne, head-k6, latup-exl3, latup-bf16, dsa, experts, ...)"""
    if part == "latup-exl3":
        return "exl3-5" in (parts.get("latup") or [])
    if part == "latup-bf16":
        return "bf16" in (parts.get("latup") or [])
    if part == "ne":
        return (parts.get("ne") or {}).get("format") == "exl3-5"
    if part == "head-k6":
        return "exl3-6" in head_formats(parts)
    return bool(parts.get(part))


def load_set(a, ref):
    """a make request: "base,ne5,..." (with --map / --source), a request .json or its JSON, or the ID of a job (a make
    that stopped)"""
    jp = os.path.join(a.data, "weights", "jobs", f"{ref}.json")
    if re.fullmatch(r"[0-9a-f]{8}", ref) and os.path.exists(jp):
        return Set(a, json.load(open(jp))["set"])
    if ref.lstrip().startswith("{"):
        req = json.loads(ref)
    elif os.path.exists(ref):
        req = json.load(open(ref))
    else:
        req = {"parts": [x for x in ref.split(",") if x]}
    if isinstance(req.get("parts"), dict):      # a description as it is (tests)
        return Set(a, req)
    if getattr(a, "map", None):
        req.setdefault("experts", {})["map"] = a.map
    if getattr(a, "format", None):      # the experts' format (default mxfp4)
        req.setdefault("experts", {})["format"] = a.format
    for kv in getattr(a, "source", None) or []:
        k, _, v = kv.partition("=")
        req.setdefault("sources", {})[k] = v
    return Set(a, request_desc(a, req))


# ------------------------------------------------------------------------------------------------- the lock / the fleet
_HELD = {}      # the locks this process holds: a second take (the MXFP4 make after the EXL3-3 one) keeps it


class Lock:
    def __init__(self, path):
        self.path = path
        self.fd = None

    def take(self, what):
        if self.path in _HELD:
            self.fd = _HELD[self.path]
            os.ftruncate(self.fd, 0)
            os.write(self.fd, f"k31_weights {what} pid {os.getpid()} since {now()}\n".encode())
            return
        d = os.path.dirname(self.path)
        if not os.path.isdir(d):
            die(f"the lock's folder {d} is not there (refusing to work without the common lock)")
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o664)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = ""
            try:
                holder = open(self.path).read().strip()[:200]
            except OSError:
                pass
            die(f"the lock {self.path} is held (its last note: {holder or '-'}): refusing")
        os.ftruncate(self.fd, 0)
        os.write(self.fd, f"k31_weights {what} pid {os.getpid()} since {now()}\n".encode())
        _HELD[self.path] = self.fd


def engine_running(fl, ids):
    """-> [why] for every node where an engine / pexd / front container or a GPU process runs, or that does not answer"""
    if fl.test:
        return []
    cmd = ("docker ps --format '{{.Names}}'; echo ---; "
           "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || echo NVSMI_FAIL")

    def one(i):
        try:
            p = subprocess.run(fl.mgmt_argv(i) + [cmd], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return f"{fl.nodes[i]['name']}: no answer"
        if p.returncode != 0:
            return f"{fl.nodes[i]['name']}: no answer (ssh {p.returncode})"
        txt = p.stdout.decode(errors="replace")
        names, _, gpu = txt.partition("---")
        run = [x for x in names.split() if x.startswith(ENGINE_CONTAINERS)]
        procs = [ln.strip() for ln in gpu.splitlines() if ln.strip() and ln.strip() != "NVSMI_FAIL"]
        if run or procs:
            return f"{fl.nodes[i]['name']}: {' '.join(run)} {'; '.join(procs)}".strip()
        return None

    with ThreadPoolExecutor(16) as ex:
        return [x for x in ex.map(one, ids) if x]


# ------------------------------------------------------------------------------------------------- the job
class Job:
    """the job's record on the head (weights/jobs/<ID>[-trial].json): units done, files confirmed on every node"""

    def __init__(self, a, st, trial, tag=""):
        self.a, self.set, self.trial = a, st, trial
        self.name = f"{st.id}-trial{tag}" if trial else st.id
        self.path = os.path.join(a.data, "weights", "jobs", f"{self.name}.json")
        self.work = os.path.join(a.data, "weights", ".work", self.name)
        self.stop_path = os.path.join(a.data, "weights", "jobs", f"{self.name}.stop")
        self.lock = threading.Lock()
        self.last_save = 0.0
        if os.path.exists(self.path):
            self.rec = json.load(open(self.path))
            if self.rec.get("set_id") != st.full_id:
                die(f"{self.path} is of another set")
            self.rec["runs"].append({"start": int(time.time())})
        else:
            self.rec = {"schema": 1, "set_id": st.full_id, "id": st.id, "name": st.name, "trial": trial, "state": "new", "set": st.desc,
                        "units": {}, "files": {}, "runs": [{"start": int(time.time())}], "progress": {}}
        self.rec["state"] = "running"
        self.rec["pid"] = os.getpid()
        self.save(force=True)

    def save(self, force=False):
        """every 10 s at most while it runs, without fsync; with fsync once it is not running"""
        with self.lock:
            t = time.time()
            if not force and t - self.last_save < 10:
                return
            self.last_save = t
            self.rec["log_tail"] = LOG["tail"][-50:]
            self.rec["updated_unix"] = int(t)
            write_json(self.path, self.rec, indent=None, sync=self.rec.get("state") != "running")

    def done_file(self, nid, rel, size, sha):
        with self.lock:
            self.rec["files"].setdefault(str(nid), {})[rel] = [size, sha]
        self.save()

    def has_file(self, nid, rel, size, sha):
        with self.lock:
            return self.rec["files"].get(str(nid), {}).get(rel) == [size, sha]

    def unit_done(self, u, info=True):
        with self.lock:
            self.rec["units"][u] = info
        self.save()

    def is_done(self, u):
        with self.lock:
            return u in self.rec["units"]

    def stopping(self):
        return os.path.exists(self.stop_path)


class Sender:
    """streams files to the nodes: one sending thread per node (a Pendant's route goes through its own TP node, so the
    routes do not share a hop), at most `streams` remote streams at once, a staging budget on the head, retries, and
    the 'lost reply' query"""

    def __init__(self, job, nodes, budget, streams=16):
        import queue
        self.job, self.nodes = job, nodes
        self.budget = budget
        self.staged = 0
        self.cv = threading.Condition()
        self.streams = threading.Semaphore(streams)
        self.errors = []
        self.sent_bytes = 0
        self.t0 = time.time()
        self.seq = 0
        self.q = {i: queue.Queue() for i in nodes}
        self.listing = {}                        # node id -> {rel: size} of what is there when its first file comes
        self.threads = [threading.Thread(target=self.worker, args=(i,), daemon=True) for i in nodes]
        for t in self.threads:
            t.start()

    def worker(self, i):
        """a node's files: what is queued (up to 32 files / 4 GB) goes in one connection (putmany); a file without a
        good answer there goes again alone (put: retries, the lost-reply query)"""
        import queue
        node = self.nodes[i]
        while True:
            it = self.q[i].get()
            if it is None:
                return
            batch, end = [it], False
            while len(batch) < 32 and sum(x[2] for x in batch) < 4e9:
                try:
                    nx = self.q[i].get_nowait()
                except queue.Empty:
                    break
                if nx is None:
                    end = True
                    break
                batch.append(nx)
            done = {}
            if len(batch) - len(done) > 1 and not node.local and not self.errors:
                try:
                    done.update(self.put_many([x for x in batch if not done.get(x[1])], node))
                except Exception as ex:                   # noqa: BLE001 - the files go again one by one
                    log(f"PUTMANY {node.name}: {ex!r}; one by one")
            for path, rel, size, sha, fut, cb in batch:
                ok = done.get(rel, False)
                if not ok:
                    try:
                        ok = self.put(path, rel, size, sha, node)
                    except Exception as ex:               # noqa: BLE001 - reported, the job stops
                        self.fail(f"{node.name} {rel}: {ex!r}")
                fut.set_result(ok)
                cb()
            if end:
                return

    def put_many(self, batch, node):
        """the files of batch that are not there yet, in one ssh connection -> {rel: True} for those confirmed"""
        job = self.job
        self.listed(node)
        todo, done = [], {}
        for path, rel, size, sha, _, _ in batch:
            if job.has_file(node.id, rel, size, sha):
                done[rel] = True
            elif self.listing[node.id].get(rel) == size:
                pass                                       # there with its size: put() asks for its sha256
            else:
                todo.append((path, rel, size, sha))
        if not todo:
            return done
        with self.cv:
            self.seq += 1
            tag = f"{job.name}.{os.getpid()}.m{self.seq}"
        global _BOOT
        if _BOOT is None:
            _BOOT = recv_boot()
        argv = node.ssh + ["python3 -B -c " + shlex.quote(_BOOT) + " putmany " + shlex.quote(node.root) + " " + tag]
        total = sum(x[2] for x in todo)
        with self.streams:
            p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            killer = threading.Timer(120 + total / 50e6, p.kill)
            killer.start()
            try:
                for path, rel, size, sha in todo:
                    p.stdin.write((json.dumps({"rel": rel, "size": size, "sha256": sha}) + "\n").encode())
                    with open(path, "rb") as fh:
                        left = size
                        while left > 0:
                            b = fh.read(min(1 << 24, left))
                            if not b:
                                raise RuntimeError(f"{path}: shorter than {size}")
                            p.stdin.write(b)
                            left -= len(b)
                p.stdin.write(b"\n")
            except (BrokenPipeError, OSError):
                pass
            try:
                p.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            p.stdin = None                                 # communicate() must not touch it again
            outp, err = p.communicate()
            killer.cancel()
        for ln in outp.decode(errors="replace").splitlines():
            try:
                m = json.loads(ln)
            except ValueError:
                continue
            if m.get("ok"):
                sz, h = next((x[2], x[3]) for x in todo if x[1] == m["rel"])
                job.done_file(node.id, m["rel"], sz, h)
                done[m["rel"]] = True
                if not node.local:
                    with self.cv:
                        self.sent_bytes += sz
            else:
                log(f"RESEND {node.name} {m.get('rel')}: {m.get('why')}")
        if p.returncode not in (0, 3):
            log(f"PUTMANY {node.name}: exit {p.returncode} {err.decode(errors='replace')[-200:]}; the rest one by one")
        return done

    def listed(self, node):
        if node.id not in self.listing:
            rc, lst, err = recv(node, ["list", node.root], timeout=300)
            if rc != 0 or lst is None:
                raise RuntimeError(f"cannot list {node.root}: {err or rc}")
            self.listing[node.id] = {r: n for r, n in lst if ".part." not in r}

    def close(self):
        for i in self.q:
            self.q[i].put(None)
        for t in self.threads:
            t.join()

    # the staging budget: the producer holds bytes until every destination of a file has it
    def reserve(self, n):
        with self.cv:
            while self.staged + n > self.budget and self.staged > 0 and not self.errors:
                self.cv.wait(5)
            self.staged += n

    def release(self, n):
        with self.cv:
            self.staged -= n
            self.cv.notify_all()

    def send(self, path, rel, size, sha, dests, after=None):
        """queue one local file for every node in dests; after() runs once all of them are through (ok or not)"""
        from concurrent.futures import Future
        if not dests:
            if after:
                after()
            return []
        left = [len(dests)]
        lk = threading.Lock()

        def cb():
            with lk:
                left[0] -= 1
                last = left[0] == 0
            if last and after:
                after()

        futs = []
        for i in dests:
            f = Future()
            futs.append(f)
            self.q[i].put((path, rel, size, sha, f, cb))
        return futs

    def fail(self, why):
        with self.cv:
            self.errors.append(why)
            self.cv.notify_all()
        log(f"SEND_FAILED {why}")

    def query(self, node, rel, size, with_sha):
        args = ["query", node.root] + (["--sha"] if with_sha else [])
        rc, q, _ = recv(node, args, input_text=json.dumps([[rel, size]]), timeout=60 + (size / 100e6 if with_sha else 0))
        return q[0] if rc == 0 and q else None

    def put(self, path, rel, size, sha, node, tries=3):
        job = self.job
        if job.has_file(node.id, rel, size, sha):
            return True
        # a file that is already there (a make that stopped after the rename but before the record): one listing of
        # the node's set folder per run, then the sha256 only of a file with the right size
        self.listed(node)
        if self.listing[node.id].get(rel) == size:
            q2 = self.query(node, rel, size, True)
            if q2 and q2[2] == sha:
                job.done_file(node.id, rel, size, sha)
                return True
        for k in range(tries):
            if self.errors:
                return False
            with self.cv:
                self.seq += 1
                tag = f"{job.name}.{os.getpid()}.{self.seq}"
            t = time.time()
            if node.local:
                rc, o, err = recv(node, ["link", node.root, rel, str(size), sha, tag, path], timeout=600)
            else:
                with self.streams, open(path, "rb") as fh:
                    rc, o, err = recv(node, ["put", node.root, rel, str(size), sha, tag], stdin=fh,
                                      timeout=120 + size / 50e6)
            if rc == 0 and o and o.get("ok"):
                job.done_file(node.id, rel, size, sha)
                if not node.local:
                    with self.cv:
                        self.sent_bytes += size
                return True
            why = (o or {}).get("why") or err or f"rc {rc}"
            if rc != 3:                                   # the reply was lost (ssh, timeout): ask before deciding
                q3 = self.query(node, rel, size, True)
                if q3 and q3[1] == size and q3[2] == sha:
                    job.done_file(node.id, rel, size, sha)
                    return True
            log(f"RESEND {node.name} {rel} ({k + 1}/{tries}): {why} after {time.time() - t:.0f} s")
            time.sleep(3 * (k + 1))
        self.fail(f"{node.name} {rel}: {tries} tries failed")
        return False

    def wait_idle(self):
        with self.cv:
            while self.staged > 0 and not self.errors:
                self.cv.wait(5)


# ------------------------------------------------------------------------------------------------- the parts
def run_tool(args, logf, what):
    """a cutting tool (tools/weights/*.py) as a process; its output goes to the job's log"""
    t = time.time()
    with open(logf, "a") as lf:
        lf.write(f"\n### {now()} {what}: {' '.join(args)}\n")
        lf.flush()
        p = subprocess.run([PY, "-B"] + args, cwd=TOOLS, stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"{what}: exit {p.returncode} (see {logf})")
    return time.time() - t


def files_under(root, sub=""):
    """the files under root/sub (relative to root), the tools' own dot files (.sha256.json) left out"""
    base = os.path.join(root, sub)
    out = []
    if os.path.isdir(base):
        for d, _, fs in os.walk(base):
            for x in fs:
                if not x.startswith("."):
                    out.append(os.path.relpath(os.path.join(d, x), root))
    return sorted(out)


def read_st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


RAM = "/ram"      # a tmpfs the job container mounts: the experts' staging (written, sent, deleted in seconds)


def clear_dir(d):
    """the job's own scratch folder: remove its files (never outside .work/ or the RAM staging)"""
    if not os.path.isdir(d):
        return
    if "/.work/" not in d + "/" and not (d + "/").startswith(RAM + "/"):
        raise RuntimeError(f"clear_dir outside .work: {d}")
    for root, dirs, files in os.walk(d, topdown=False):
        for x in files:
            os.remove(os.path.join(root, x))
        for x in dirs:
            p = os.path.join(root, x)
            if os.path.islink(p):
                os.remove(p)
            else:
                os.rmdir(p)


def unit_of(rel, node):
    """the unit that makes file rel (its path among the parts, as the job records it) of node (repairs)"""
    m = re.match(r"experts-[^/]+/expertsmx/L(\d+)/src(\d+)\.", rel) or re.match(r"experts-[^/]+/pex/p\d+/L(\d+)\.q(\d+)\.", rel)
    if m:
        return f"B:{int(m.group(1))}:{int(m.group(2))}"
    if re.match(r"experts-[^/]+/index\.tp\d+\.mx4\.json$", rel):
        return f"B:index:{node.rank}"
    # EXL3: a layer's unit makes its TP files and its Pendant files
    m = re.match(r"experts-[^/]+/experts\d/L(\d+)/src\d+\.", rel) or re.match(r"experts-[^/]+/pex/p\d+/L(\d+)\.s\d+\.", rel)
    if m:
        return f"X:{int(m.group(1))}"
    if re.match(r"experts-[^/]+/index\.tp\d+\.x3\.json$", rel):
        return f"X:index:{node.rank}"
    # ARQ: a layer's unit makes its TP files and its Pendant files
    m = re.match(r"experts-[^/]+/expertsarq/L(\d+)/src\d+\.", rel) or re.match(r"experts-[^/]+/pex/p\d+/L(\d+)\.d1\.s\d+\.", rel)
    if m:
        return f"Q:{int(m.group(1))}"
    if re.match(r"experts-[^/]+/index\.tp\d+\.d1s?\.json$", rel):
        return f"Q:index:{node.rank}"
    if rel.startswith(("base/model/", "dspark/")) or rel.endswith("/map.bin"):
        return "C"
    if rel.startswith(("base/latup-bf16/", "ne5/latup-all/", "base/index.latup", "ne5/index.latup")):
        return "A:shared"
    return f"A:{node.rank}"


def make_view(st, work, q):
    """a source share like the 11-12 ep8/rank<Q>: the original's index cut to the non-experts + experts E % 8 == Q,
    and links to the original's shards (nothing is copied)"""
    v = os.path.join(work, "view", f"rank{q}")
    if os.path.exists(os.path.join(v, "model.safetensors.index.json")):
        return v
    os.makedirs(v, exist_ok=True)
    o = st.src["original"]["abs"]
    wm = json.load(open(os.path.join(o, "model.safetensors.index.json")))["weight_map"]

    def route(k):
        if not k.startswith("language_model."):
            return False
        if ".block_sparse_moe.experts." in k:
            return int(k.split(".block_sparse_moe.experts.")[1].split(".")[0]) % TP == q
        return True

    sub = {k: f for k, f in wm.items() if route(k)}
    for f in sorted(set(wm.values())):
        ln = os.path.join(v, f)
        if not os.path.lexists(ln):
            os.symlink(os.path.join(o, f), ln)
    write_json(os.path.join(v, "model.safetensors.index.json"),
               {"metadata": {"rank": q, "world": TP, "note": "view: non-expert + experts with E % 8 == rank"},
                "weight_map": sub})
    return v


def stub(path, stub_path):
    """a header-only copy of a safetensors file with its full size (sparse): mx4_pack.py index reads only headers"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(0)
        head = f.read(8 + n)
    size = os.path.getsize(path)
    os.makedirs(os.path.dirname(stub_path), exist_ok=True)
    tmp = stub_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(head)
        f.truncate(size)
    os.replace(tmp, stub_path)


class Maker:
    def __init__(self, a, fl, st, job, nodes, pl, layers, parts, budget):
        self.a, self.fl, self.st, self.job, self.nodes, self.pl = a, fl, st, job, nodes, pl
        self.L0, self.L1 = layers
        self.parts = parts
        self.tp = {n.rank: n.id for n in nodes.values() if n.role == "tp"}
        self.pen = {n.slot: n.id for n in nodes.values() if n.role == "pendant"}
        # the experts' staging in RAM when the container gives a tmpfs at /ram (no disk writes for 1.45 TB
        # that live seconds: the head's disk then only reads the source); the budget and the units in flight fit in it
        self.bdir = os.path.join(job.work, "b")
        # EXL3: a unit is a whole layer (its 8 source files in, all its slices out: 11.3 GB at K = 3), and the
        # source is read one file at a time (a NAS: 0.23 GB/s with one reader, much less with several): --x-jobs (default 1)
        self.jobs = max(1, getattr(a, "x_jobs", 1) if (st.K or st.is_arq) else a.pack_jobs)
        if os.path.ismount(RAM) and os.access(RAM, os.W_OK):
            st_ = os.statvfs(RAM)
            ram = st_.f_blocks * st_.f_frsize
            self.bdir = os.path.join(RAM, job.name, "b")
            if st.K or st.is_arq:
                unit = (st.ex_range[1] - st.ex_range[0] + 1) * TP * st.x_tp_bytes()
                budget = min(budget, max(4 * GB, ram - (self.jobs + 1) * unit - 2 * GB))
            else:
                budget = min(budget, max(4 * GB, ram - (a.pack_jobs + 2) * 2.5 * GB))
            log(f"experts staged in RAM ({RAM}, {ram / GB:.0f} GB): budget {budget / GB:.0f} GB, {self.jobs} units at once")
        self.sender = Sender(job, nodes, budget, streams=getattr(a, "streams", 16))
        self.logf = os.path.join(job.work, "tools.log")
        self.produced = {}                       # node id -> {rel: (size, sha)} of everything this make sends
        self.unit_rels = {}                      # unit -> [[node id, rel]]: what a repair has to make again
        self.plk = threading.Lock()
        os.makedirs(job.work, exist_ok=True)

    def want(self, part):
        return (self.parts is None or part in self.parts) and self.st.has(part)

    def tp_dests(self):
        return [self.tp[r] for r in range(TP) if r in self.tp]

    def check(self):
        if self.sender.errors:
            raise RuntimeError(f"sending failed: {self.sender.errors[:3]}")
        if self.job.stopping():
            raise KeyboardInterrupt("stop asked")

    def note(self, unit, rel, dests, size, sha):
        with self.plk:
            for i in dests:
                self.produced.setdefault(i, {})[rel] = (size, sha)
                self.unit_rels.setdefault(unit, []).append([i, rel])

    def offer(self, path, rel, dests, unit, keep=False, after=None, sha=None):
        """reserve a produced file in the budget, send it to dests; then delete it (unless keep). sha: its sha256 as
        the cutting tool wrote it (else it is read again here)"""
        size = os.path.getsize(path)
        sha = sha or sha_file(path)
        rel = part_rel(rel, self.st.xpart)      # its place among the parts
        self.note(unit, rel, dests, size, sha)
        self.sender.reserve(size)

        def done():
            try:
                if after:
                    after()
                if not keep and os.path.exists(path):
                    os.remove(path)
            finally:
                self.sender.release(size)

        return self.sender.send(path, rel, size, sha, dests, after=done)

    def offer_source(self, s, rel_src, rel_dst, dests, unit):
        """a source file as it is (its sha256 from the source list; checked against the file's size and date at start)"""
        ent = next(f for f in s["files"] if f[0] == rel_src)
        path = os.path.join(s["base"], rel_src)
        rel_dst = part_rel(rel_dst, self.st.xpart)
        self.note(unit, rel_dst, dests, ent[1], ent[3])
        return self.sender.send(path, rel_dst, ent[1], ent[3], dests)

    # ---- C: model, dspark, map
    def unit_copies(self):
        futs = []
        st = self.st
        tpd = self.tp_dests()
        if self.want("map"):
            m = st.src["map"]
            mf = m["files"][0][0]      # the map keeps its file name in the set (was map8.bin always)
            futs += self.offer_source(m, mf, f"tp/{mf}", tpd, "C")
            futs += self.offer_source(m, mf, f"pex/{mf}", [self.pen[p] for p in sorted(self.pen)], "C")
        if self.want("model"):
            o = st.src["original"]
            for f in o["files"]:
                if "/" not in f[0] and not f[0].startswith(MODEL_SKIP_PREFIX):
                    futs += self.offer_source(o, f[0], f"tp/model/{f[0]}", tpd, "C")
        if self.want("dspark"):
            d = st.src["dspark"]
            for f in d["files"]:
                futs += self.offer_source(d, f[0], f"tp/dspark/{f[0]}", tpd, "C")
        return futs

    # ---- A: the non-experts. the BF16 base of every rank in ONE
    # read of the original (tp8_reslice.py ne --ranks: 114 GB read once, was 8 x 114 GB; 116 s for 8 ranks against 8 min,
    # the same bytes), into one folder shared by the ranks (every file name has its rank); then each rank's own steps
    def root_a(self):
        return os.path.join(self.job.work, "a", "root")

    def base_all(self, ranks):
        root = self.root_a()
        t = run_tool(["tp8_reslice.py", "ne", "--ranks", ",".join(map(str, ranks)), "--latent_split", "even",
                      "--src", self.st.src["original"]["abs"], "--out", root], self.logf, f"base ne ranks {ranks}")
        log(f"A base: {len(ranks)} ranks in one read of the original, {t:.0f} s")

    def unit_rank(self, t):
        u = f"A:{t}"
        out = self.root_a()
        shared = os.path.join(self.job.work, "shared")
        if self.job.is_done(u):
            return []
        tl = []
        if self.want("base") or self.want("latup-bf16"):
            run_tool(["tp8_reslice.py", "index", "--rank", str(t), "--latent_split", "even", "--out", out, "--no-experts"],
                     self.logf, f"base index tp{t}")
        if self.want("latup-bf16"):
            run_tool(["latup_bf16.py", "--root", out, "extract", str(t)], self.logf, f"latup bf16 tp{t}")
            os.makedirs(os.path.join(shared, "latup-bf16"), exist_ok=True)
            os.replace(os.path.join(out, "latup-bf16", f"latup.tp{t}.safetensors"),
                       os.path.join(shared, "latup-bf16", f"latup.tp{t}.safetensors"))
        sets = (["K5"] if self.want("ne") or self.want("latup-exl3") else []) + (["K6"] if self.want("head-k6") else [])
        if sets:
            tl.append(("ne", run_tool(["tp8_reslice_ne_exl3.py", "slice", "--rank", str(t), "--sets", ",".join(sets),
                                       "--src", self.st.src["ne"]["abs"], "--out", out], self.logf, f"ne exl3 tp{t}")))
        if self.want("latup-exl3"):
            run_tool(["tp8_latup_all.py", "extract", str(t), "--root", out], self.logf, f"latup exl3 tp{t}")
            os.makedirs(os.path.join(shared, "latup-all"), exist_ok=True)
            os.replace(os.path.join(out, "latup-all", f"latup.tp{t}.safetensors"),
                       os.path.join(shared, "latup-all", f"latup.tp{t}.safetensors"))
        if self.want("dsa"):
            tl.append(("dsa", run_tool(["tp8_dsa_indexer.py", "make", "--rank", str(t), "--src", self.st.src["original"]["abs"], "--out", out],
                                       self.logf, f"dsa tp{t}")))
        # what rank t gets from this unit (its own files of the shared folder; latent-up files go to every rank later)
        mine = lambda sub, stem: [r for r in files_under(out, sub) if os.path.basename(r).startswith(stem)]
        keep = set()
        if self.want("base"):
            keep |= {f"index.tp{t}.even.json"} | set(mine("ne-even", f"ne.tp{t}."))
        if self.want("ne"):
            keep |= {f"index.tp{t}.exl3-K5.json"} | set(mine("ne-exl3-K5", f"ne-exl3-K5.tp{t}."))
        if self.want("head-k6"):
            keep |= {f"index.tp{t}.head-K6.json"} | set(mine("head-exl3-K6", f"head-exl3-K6.tp{t}."))
        if self.want("dsa"):
            keep |= {f"index.tp{t}.dsa.json"} | set(mine("dsa", f"dsa-indexer.tp{t}."))
        shas = {}
        try:
            shas = {f"ne-even/{k}": v for k, v in json.load(open(os.path.join(out, "ne-even", ".sha256.json"))).items()}
        except (OSError, ValueError):
            pass
        futs = []
        dest = self.tp.get(t)
        for rel in sorted(keep):
            if dest is not None:      # the indexes kept for the completeness check
                futs += self.offer(os.path.join(out, rel), f"tp/{rel}", [dest], u, sha=shas.get(rel), keep=rel.startswith("index."))
        log(f"A tp{t}: {len(keep)} files, " + " ".join(f"{k} {v:.0f} s" for k, v in tl))
        return futs, u

    def unit_shared(self):
        u = "A:shared"
        if self.job.is_done(u):
            return [], u
        shared = os.path.join(self.job.work, "shared")
        futs = []
        if self.want("latup-exl3"):
            run_tool(["tp8_latup_all.py", "index", "--root", shared], self.logf, "latup exl3 index")
        if self.want("latup-bf16"):
            run_tool(["latup_bf16.py", "--root", shared, "index"], self.logf, "latup bf16 index")
        for rel in (["index.latup.json"] + files_under(shared, "latup-all") if self.want("latup-exl3") else []) + \
                   (["index.latup.bf16.json"] + files_under(shared, "latup-bf16") if self.want("latup-bf16") else []):
            futs += self.offer(os.path.join(shared, rel), f"tp/{rel}", self.tp_dests(), u, keep=rel.startswith("index."))
        return futs, u

    # ---- B: the experts of layer L from source share Q
    def unit_experts(self, L, q):
        u = f"B:{L}:{q}"
        if self.job.is_done(u):
            return [], u
        out = os.path.join(self.bdir, f"L{L:02d}q{q}")
        stubs = os.path.join(self.job.work, "stubs")
        clear_dir(out)
        view = make_view(self.st, self.job.work, q)
        run_tool(["mx4_pack.py", "pack", "--src", view, "--map", self.st.map_path, "--out", out, "--layers", f"{L}-{L}",
                  "--tag", str(q)], self.logf, f"mx4 L{L} q{q}")
        try:      # the whole files' sha256 as mx4_pack wrote them: not read again
            shas = json.load(open(os.path.join(out, ".sha256.json")))
        except (OSError, ValueError):
            shas = {}
        futs = []
        for rel in files_under(out):
            p = os.path.join(out, rel)
            parts = rel.split("/")
            if parts[0].startswith("tp"):                       # tp<t>/expertsmx/L??/src<Q>.safetensors(.sha256)
                t = int(parts[0][2:])
                dst = f"tp/{'/'.join(parts[1:])}"
                ids = [self.tp[t]] if t in self.tp else []
                if rel.endswith(".safetensors"):
                    sp = os.path.join(stubs, parts[0], *parts[1:])
                    futs += self.offer(p, dst, ids, u, after=lambda p=p, sp=sp: stub(p, sp), sha=shas.get(rel))
                else:
                    futs += self.offer(p, dst, ids, u)
            elif parts[0] == "pex":                             # pex/p<p>/L??.q<Q>.safetensors(.sha256)
                pp = int(parts[1][1:])
                ids = [self.pen[pp]] if pp in self.pen else []
                futs += self.offer(p, rel, ids, u, sha=shas.get(rel) if rel.endswith(".safetensors") else None)
        return futs, u

    def prefetch_layer(self, L):
        """ layer L's experts read into the page cache by 8 readers (64 MB each) ahead of its units: one
        reader gets 1.4 GB/s from the head's disk, 8 get 4.8 GB/s; the units then read from memory"""
        o = self.st.src["original"]["abs"]
        if not hasattr(self, "_xr"):
            wm = json.load(open(os.path.join(o, "model.safetensors.index.json")))["weight_map"]
            self._xr, hs = {}, {}
            for k, f in wm.items():
                if ".block_sparse_moe.experts." in k:
                    Lk = int(k.split(".layers.")[1].split(".")[0])
                    if f not in hs:
                        hs[f] = read_st_header(os.path.join(o, f))
                    h, base = hs[f]
                    a0, b0 = h[k]["data_offsets"]
                    r = self._xr.setdefault(Lk, {}).setdefault(f, [1 << 62, 0])
                    r[0], r[1] = min(r[0], base + a0), max(r[1], base + b0)
        chunks = []
        for f, (lo, hi) in sorted(self._xr.get(L, {}).items()):
            chunks += [(f, x, min(hi, x + (64 << 20))) for x in range(lo, hi, 64 << 20)]

        def rd(c):
            f, a0, b0 = c
            fd = os.open(os.path.join(o, f), os.O_RDONLY)
            try:
                while a0 < b0:
                    a0 += len(os.pread(fd, min(1 << 24, b0 - a0), a0))
            finally:
                os.close(fd)

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(rd, chunks))

    def unit_mx4_index(self, t):
        u = f"B:index:{t}"
        if self.job.is_done(u):
            return [], u
        root = os.path.join(self.job.work, "stubs", f"tp{t}")
        run_tool(["mx4_pack.py", "index", "--rank", str(t), "--root", root, "--map", self.st.map_path,
                  "--layers", f"{self.L0}-{self.L1}", "--experts", "%d-%d" % self.st.ex_range], self.logf, f"mx4 index tp{t}")
        p = os.path.join(root, f"index.tp{t}.mx4.json")
        return self.offer(p, f"tp/index.tp{t}.mx4.json", [self.tp[t]] if t in self.tp else [], u, keep=True), u

    # ---- X: the EXL3 experts of layer L, from the source's 8 files of the layer
    def x_sums(self):
        """the source's listed sha256 of its files ({name: sha256}) for x3_pack.py, written once into the job's work folder"""
        p = os.path.join(self.job.work, "x3-sums.json")
        if not os.path.exists(p):
            write_json(p, {os.path.basename(f[0]): f[3] for f in self.st.src["exl3"]["files"] if f[3]}, indent=None)
        return p

    def unit_x3(self, L):
        u = f"X:{L}"
        if self.job.is_done(u):
            return [], u
        out = os.path.join(self.bdir, f"L{L:02d}x")
        stubs = os.path.join(self.job.work, "stubs")
        clear_dir(out)
        args = ["x3_pack.py", "pack", "--src", self.st.src["exl3"]["abs"], "--map", self.st.map_path, "--out", out,
                "--layer", str(L), "--K", str(self.st.K), "--sums", self.x_sums()]
        if tuple(self.st.ex_range) != (0, E - 1):
            args += ["--experts", "%d-%d" % self.st.ex_range]
        run_tool(args, self.logf, f"x3 L{L}")
        try:
            shas = json.load(open(os.path.join(out, ".sha256.json")))
        except (OSError, ValueError):
            shas = {}
        futs = []
        for rel in files_under(out):
            p = os.path.join(out, rel)
            parts = rel.split("/")
            if parts[0].startswith("tp"):                       # tp<t>/experts<K>/L??/src<R>.safetensors
                t = int(parts[0][2:])
                dst = f"tp/{'/'.join(parts[1:])}"
                sp = os.path.join(stubs, parts[0], *parts[1:])
                futs += self.offer(p, dst, [self.tp[t]] if t in self.tp else [], u, after=lambda p=p, sp=sp: stub(p, sp),
                                   sha=shas.get(rel))
            elif parts[0] == "pex":                             # pex/p<p>/L??.s<t>.safetensors
                pp = int(parts[1][1:])
                futs += self.offer(p, rel, [self.pen[pp]] if pp in self.pen else [], u, sha=shas.get(rel))
        return futs, u

    def prefetch_x3(self, L):
        """layer L's 8 source files read ahead into the page cache by ONE reader, one file after the other (a NAS gives
        0.23 GB/s to one reader and less in all to several); x3_pack then reads them from memory"""
        for r in range(TP):
            p = os.path.join(self.st.src["exl3"]["abs"], f"experts-L{L:02d}.rank{r}.safetensors")
            try:
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue                                        # x3_pack reports it
            try:
                while os.read(fd, 1 << 24):
                    pass
            finally:
                os.close(fd)

    def unit_x3_index(self, t):
        u = f"X:index:{t}"
        if self.job.is_done(u):
            return [], u
        root = os.path.join(self.job.work, "stubs", f"tp{t}")
        run_tool(["x3_pack.py", "index", "--rank", str(t), "--root", root, "--map", self.st.map_path, "--K", str(self.st.K),
                  "--layers", f"{self.L0}-{self.L1}", "--experts", "%d-%d" % self.st.ex_range], self.logf, f"x3 index tp{t}")
        p = os.path.join(root, f"index.tp{t}.x3.json")
        return self.offer(p, f"tp/index.tp{t}.x3.json", [self.tp[t]] if t in self.tp else [], u, keep=True), u

    # ---- Q: the ARQ D1 residual experts of layer L, from the source's 8 files of the layer
    def arq_sums(self):
        p = os.path.join(self.job.work, "arq-sums.json")
        if not os.path.exists(p):
            write_json(p, {os.path.basename(f[0]): f[3] for f in self.st.src["arq"]["files"] if f[3]}, indent=None)
        return p

    def unit_arq(self, L):
        u = f"Q:{L}"
        if self.job.is_done(u):
            return [], u
        out = os.path.join(self.bdir, f"L{L:02d}q")
        stubs = os.path.join(self.job.work, "stubs")
        clear_dir(out)
        args = ["arq_pack.py", "pack", "--src", self.st.src["arq"]["abs"], "--map", self.st.map_path, "--out", out,
                "--layer", str(L), "--sums", self.arq_sums()]
        if tuple(self.st.ex_range) != (0, E - 1):
            args += ["--experts", "%d-%d" % self.st.ex_range]
        run_tool(args, self.logf, f"arq L{L}")
        try:
            shas = json.load(open(os.path.join(out, ".sha256.json")))
        except (OSError, ValueError):
            shas = {}
        futs = []
        for rel in files_under(out):
            p = os.path.join(out, rel)
            parts = rel.split("/")
            if parts[0].startswith("tp"):                       # tp<t>/expertsarq/L??/src<R>.safetensors
                t = int(parts[0][2:])
                dst = f"tp/{'/'.join(parts[1:])}"
                sp = os.path.join(stubs, parts[0], *parts[1:])
                futs += self.offer(p, dst, [self.tp[t]] if t in self.tp else [], u, after=lambda p=p, sp=sp: stub(p, sp),
                                   sha=shas.get(rel))
            elif parts[0] == "pex":                             # pex/p<p>/L??.d1.s<t>.safetensors
                pp = int(parts[1][1:])
                futs += self.offer(p, rel, [self.pen[pp]] if pp in self.pen else [], u, sha=shas.get(rel))
        return futs, u

    def prefetch_arq(self, L):
        for r in range(TP):
            p = os.path.join(self.st.src["arq"]["abs"], f"experts-d1-L{L:02d}.rank{r}.safetensors")
            try:
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue
            try:
                while os.read(fd, 1 << 24):
                    pass
            finally:
                os.close(fd)

    def unit_arq_index(self, t):
        u = f"Q:index:{t}"
        if self.job.is_done(u):
            return [], u
        root = os.path.join(self.job.work, "stubs", f"tp{t}")
        run_tool(["arq_pack.py", "index", "--rank", str(t), "--root", root, "--map", self.st.map_path,
                  "--layers", f"{self.L0}-{self.L1}", "--experts", "%d-%d" % self.st.ex_range], self.logf, f"arq index tp{t}")
        futs = []
        for suf in ("d1", "d1s"):
            p = os.path.join(root, f"index.tp{t}.{suf}.json")
            futs += self.offer(p, f"tp/index.tp{t}.{suf}.json", [self.tp[t]] if t in self.tp else [], u, keep=True)
        return futs, u

    def run(self):
        """C, A (the base of every rank in one read, then per rank), shared, B (per layer and share, without waiting for a
        layer to end; the next layer read ahead), the MXFP4 indexes; units are recorded when every file of theirs is on
        its node(s)"""
        from concurrent.futures import wait, FIRST_COMPLETED
        pending = []                                 # (unit, futures)
        pr = self.job.rec["progress"]

        def settle(block=False):
            keep = []
            for u, fs in pending:
                if block:
                    for f in fs:
                        f.result()
                if all(f.done() for f in fs):
                    if all(f.result() for f in fs):
                        self.job.unit_done(u, self.unit_rels.get(u, []))
                else:
                    keep.append((u, fs))
            pending[:] = keep
            pr.update({"sent_gb": round(self.sender.sent_bytes / GB, 1),
                       "gbps": round(self.sender.sent_bytes / GB / max(1, time.time() - self.sender.t0), 2)})
            self.check()

        pr["stage"] = "copies"
        if not self.job.is_done("C"):
            pending.append(("C", self.unit_copies()))
        if any(self.want(p) for p in ("base", "ne", "head-k6", "dsa", "latup-exl3", "latup-bf16")):
            ranks = [t for t in range(TP) if not self.job.is_done(f"A:{t}")]
            pr.update({"stage": "non-expert", "ranks": f"{TP - len(ranks)}/{TP}"})
            self.job.save(force=True)
            if ranks:
                clear_dir(self.root_a())
                os.makedirs(self.root_a(), exist_ok=True)
                if self.want("base") or self.want("latup-bf16"):
                    self.base_all(ranks)
            with ThreadPoolExecutor(max(1, self.a.rank_jobs)) as ex:
                for k, r in enumerate(ex.map(self.unit_rank, ranks)):
                    if r:
                        pending.append((r[1], r[0]))
                    pr["ranks"] = f"{TP - len(ranks) + k + 1}/{TP}"
                    settle()
            if (self.want("latup-exl3") or self.want("latup-bf16")) and not self.job.is_done("A:shared"):
                fs, u = self.unit_shared()
                pending.append((u, fs))
        if self.want("experts"):
            # MXFP4: a unit per layer and source share (B:L:q); EXL3/ARQ: a unit per layer (X:L / Q:L, q None)
            xk = bool(self.st.K)
            aq = bool(self.st.is_arq)
            by_layer = xk or aq
            par = self.jobs
            uname = lambda L, q: (f"Q:{L}" if aq else f"X:{L}") if q is None else f"B:{L}:{q}"
            prefetch = self.prefetch_arq if aq else (self.prefetch_x3 if xk else self.prefetch_layer)
            allu = [(L, q) for L in range(self.L0, self.L1 + 1) for q in ([None] if by_layer else range(TP))]
            todo = [x for x in allu if not self.job.is_done(uname(*x))]
            layers = sorted({L for L, _ in todo})
            pr.update({"stage": "experts", "experts_units": f"{len(allu) - len(todo)}/{len(allu)}"})
            self.job.save(force=True)
            pf = ThreadPoolExecutor(1)
            pfs = {}
            if layers:
                pfs[layers[0]] = pf.submit(prefetch, layers[0])
            ndone, inflight = len(allu) - len(todo), []

            def harvest(block):
                nonlocal ndone
                if not inflight:
                    return
                if block:
                    wait(inflight, timeout=5, return_when=FIRST_COMPLETED)
                for f in [f for f in inflight if f.done()]:
                    inflight.remove(f)
                    fs, u = f.result()
                    pending.append((u, fs))
                    ndone += 1
                    if by_layer or ndone % TP == 0:
                        pr["experts_units"] = f"{ndone}/{len(allu)}"
                        log(f"{u.split(':')[0]} {u.split(':')[1]}: {ndone}/{len(allu)} units, sent {pr.get('sent_gb')} GB ({pr.get('gbps')} GB/s), "
                            f"staged {self.sender.staged / GB:.1f} GB")
                settle()

            with ThreadPoolExecutor(par) as ex:
                for li, L in enumerate(layers):
                    while len(inflight) >= par + (1 if by_layer else 2):      # (EXL3/ARQ: the read-ahead at most 2 layers ahead)
                        harvest(True)
                    if li + 1 < len(layers) and layers[li + 1] not in pfs:
                        pfs[layers[li + 1]] = pf.submit(prefetch, layers[li + 1])
                    pfs[L].result()                       # this layer's shard in memory before its units start
                    for q in [q for LL, q in todo if LL == L]:
                        inflight.append(ex.submit(self.unit_arq, L) if aq else (ex.submit(self.unit_x3, L) if xk else ex.submit(self.unit_experts, L, q)))
                    harvest(False)
                while inflight:
                    harvest(True)
            pf.shutdown()
            pr["experts_units"] = f"{ndone}/{len(allu)}"
            settle(block=True)
            pr["stage"] = "index"
            for t in range(TP):
                fs, u = self.unit_arq_index(t) if aq else (self.unit_x3_index(t) if xk else self.unit_mx4_index(t))
                pending.append((u, fs))
        settle(block=True)
        self.sender.close()
        os.sync()                                    # the head's own files (received without fsync each), once
        pr.update({"stage": "sent", "sent_gb": round(self.sender.sent_bytes / GB, 1), "seconds": int(time.time() - self.sender.t0)})
        for d in (self.bdir,):
            for root, dirs, files in os.walk(d, topdown=False):
                for x in dirs:
                    p = os.path.join(root, x)
                    if not os.listdir(p):
                        os.rmdir(p)
        if self.sender.errors:
            raise RuntimeError(f"sending failed: {self.sender.errors[:3]}")


# ------------------------------------------------------------------------------------------------- completeness
def expected(st, placement, layers=None, parts=None):
    """the structural file set the description and the map require: {node id: set of rels} (index-referenced files
    are added from the indexes themselves, see complete())"""
    L0, L1 = layers or st.layers
    ea, eb = st.ex_range
    want = {}
    tps = {v["rank"]: int(k) for k, v in placement.items() if v["role"] == "tp"}
    pens = {v["slot"]: int(k) for k, v in placement.items() if v["role"] == "pendant"}

    def has(p):
        return (parts is None or p in parts) and st.has(p)

    for t, i in tps.items():
        w = want.setdefault(i, set())
        if has("base"):
            w.add(f"tp/index.tp{t}.even.json")
        if has("ne"):
            w.add(f"tp/index.tp{t}.exl3-K5.json")
        if has("head-k6"):
            w.add(f"tp/index.tp{t}.head-K6.json")
        if has("dsa"):
            w.add(f"tp/index.tp{t}.dsa.json")
        if has("latup-exl3"):
            w |= {"tp/index.latup.json"} | {f"tp/latup-all/latup.tp{r}.safetensors" for r in range(TP)}
        if has("latup-bf16"):
            w |= {"tp/index.latup.bf16.json"} | {f"tp/latup-bf16/latup.tp{r}.safetensors" for r in range(TP)}
        if has("map"):
            w.add("tp/" + os.path.basename(st.map_path))
        if has("model"):
            w.add("tp/model/config.json")
        if has("dspark"):
            w.add("tp/dspark/model.safetensors")
        if has("experts"):
            if st.is_arq:
                w.add(f"tp/index.tp{t}.d1.json")
                w.add(f"tp/index.tp{t}.d1s.json")
                xd = "expertsarq"
            else:
                # EXL3: experts<K>/L??/src<q> and index.tp<t>.x3.json (x3_pack.py); MXFP4: expertsmx/, .mx4.json
                xd, xi = (f"experts{st.K}", "x3") if st.K else ("expertsmx", "mx4")
                w.add(f"tp/index.tp{t}.{xi}.json")
            for L in range(L0, L1 + 1):
                for q in range(TP):
                    if any(st.owner[L][e] < 0 for e in range(q, E, TP) if ea <= e <= eb):
                        w.add(f"tp/{xd}/L{L:02d}/src{q}.safetensors")
    for p, i in pens.items():
        w = want.setdefault(i, set())
        if has("map"):
            w.add("pex/" + os.path.basename(st.map_path))
        if has("experts") and st.is_arq:
            for L in range(L0, L1 + 1):
                if any(st.owner[L][e] == p for e in range(ea, eb + 1)):
                    w |= {f"pex/p{p}/L{L:02d}.d1.s{t}.safetensors" for t in range(TP)}
        elif has("experts") and st.K:      # EXL3: the 8 slices of a layer where the slot has an expert
            for L in range(L0, L1 + 1):
                if any(st.owner[L][e] == p for e in range(ea, eb + 1)):
                    w |= {f"pex/p{p}/L{L:02d}.s{t}.safetensors" for t in range(TP)}
        elif has("experts"):
            for L in range(L0, L1 + 1):
                for q in range(TP):
                    if any(st.owner[L][e] == p for e in range(q, E, TP) if ea <= e <= eb):
                        w.add(f"pex/p{p}/L{L:02d}.q{q}.safetensors")
    return want


def index_refs(path):
    """the files an engine index (index.*.json) points at, relative to tp/"""
    try:
        wm = json.load(open(path))["weight_map"]
    except (OSError, ValueError, KeyError):
        return None
    return {f"tp/{v}" for v in wm.values()}


# ------------------------------------------------------------------------------------------------- commands
def nodes_for(fl, st, set_dir, only=None):
    pl = fl.placement(st.home)
    nodes = {i: fl.node(i, pl, set_dir) for i in pl if only is None or i in only}
    return pl, nodes


def plan_need(st, nodes, have=None):
    """(rows, nodes short of space (x1.1), total GB): the bytes every node gets (estimates for the non-experts; the
    experts exactly from the map) against its free space"""
    pen_cnt, tp_cnt = {p: 0 for p in range(len(st.home))}, 0
    for L in range(st.layers[0], st.layers[1] + 1) if st.owner else []:
        for e in range(st.ex_range[0], st.ex_range[1] + 1):
            ow = st.owner[L][e]
            if ow < 0:
                tp_cnt += 1
            else:
                pen_cnt[ow] += 1
    xb = st.x_tp_bytes() if st.has("experts") else 0      # one expert's TP slice in the set's format
    mx_tp = tp_cnt * xb / GB
    est_tp = mx_tp + (14.0 if st.has("base") else 0) + (4.2 if st.has("ne") else 0) + (0.11 if st.has("head-k6") else 0) \
        + (1.5 if st.has("latup-exl3") else 0) + (4.73 if st.has("latup-bf16") else 0) + (0.31 if st.has("dsa") else 0) \
        + (st.src["dspark"]["bytes"] / GB if st.has("dspark") else 0)

    def free_of(n):
        tf = n.test_free_gb
        if tf is not None:
            return float(tf)
        rc, f, err = recv(n, ["free", n.root], timeout=30)
        return f["free"] / GB if rc == 0 and f else None

    with ThreadPoolExecutor(16) as ex:
        frees = dict(zip(nodes, ex.map(lambda i: free_of(nodes[i]), nodes)))
    rows, short = [], []
    for i, n in sorted(nodes.items(), key=lambda x: (x[1].role != "tp", x[1].rank if x[1].role == "tp" else x[1].slot)):
        need = est_tp if n.role == "tp" else pen_cnt[n.slot] * TP * xb / GB
        need = max(0.0, need - (have or {}).get(i, 0.0))
        fr = frees[i]
        rows.append(f"  {n.label():<22} {need:8.1f} GB   free {'?' if fr is None else f'{fr:,.0f} GB'}")
        if fr is None or fr < need * 1.1:
            short.append(n.name)
    tot = est_tp * TP + sum(pen_cnt.values()) * TP * xb / GB
    return rows, short, tot


def plan_json(a, st, nodes):
    """the plan as one JSON line: every node's bytes against its free space (x1.1, less what it already has of this
    set), the total, a time estimate"""
    have = {}
    jp = os.path.join(a.data, "weights", "jobs", f"{st.id}.json")
    if os.path.exists(jp):
        for k, v in json.load(open(jp)).get("files", {}).items():
            have[int(k)] = sum(x[0] for x in v.values()) / GB
    nf = plan_numbers(st, nodes)
    out, short = [], []
    for i, n in sorted(nodes.items(), key=lambda x: (x[1].role != "tp", x[1].rank if x[1].role == "tp" else x[1].slot)):
        need, free = nf[i]["need_gb"], nf[i]["free_gb"]
        left = max(0.0, need - have.get(i, 0.0))
        bad = free is None or free < left * 1.1
        if bad:
            short.append(n.name)
        out.append({"node": i, "name": n.name, "role": n.role, "rank": n.rank, "slot": n.slot, "need_gb": need,
                    "have_gb": round(have.get(i, 0.0), 1), "free_gb": free, "short": bad})
    tot = sum(x["need_gb"] for x in out)
    ex_gb = nf.get("_experts_gb", tot)
    es = est_of(st)
    est_min = round(es["fixed_min"] + (es["nonexpert_min"] if st.has("base") else 0) + ex_gb / es["experts_gbps"] / 60)
    there = {p: (catalog_read(a, p) or {}).get("state") for p in st.part_names()}
    r = {"id": st.id, "name": st.name, "parts": st.part_names(), "nodes": out, "total_gb": round(tot, 1),
         "est_min": est_min, "ok": not short, "short": short, "there": there,
         "original_gb": round(st.src["original"]["bytes"] / GB, 1) if "original" in st.src else None}
    if getattr(a, "_quiet", False):
        return r
    print(json.dumps(r))
    return 0 if not short else 1


# the time estimate of a make, measured on the head (T6, 16 nodes): the non-experts 4.2 min (the base
# in one read 2 min, the ranks' own steps 2 min), the experts sent at 1.63 GB/s (staged in RAM), then the last sends,
# the indexes and the verify 3.4 min
EST = {"fixed_min": 3.5, "nonexpert_min": 4.5, "experts_gbps": 1.6}
# EXL3 experts: the source read one file at a time (the fleet's NAS gives one reader 0.23 GB/s, 955 GB for EXL3-3,
# about 1.04 TB of slices sent): about 0.25 GB/s of slices [est.]; a source on the head's disk is faster
EST_X_GBPS = 0.25


def est_of(st):
    e = dict(EST)
    if st.K or st.is_arq:
        e["experts_gbps"] = 0.8 if st.is_arq else EST_X_GBPS
    return e


def plan_numbers(st, nodes):
    """{node id: {need_gb, free_gb}} (plan_need's numbers)"""
    pen_cnt, tp_cnt = {p: 0 for p in range(len(st.home))}, 0
    for L in range(st.layers[0], st.layers[1] + 1) if st.owner else []:
        for e in range(st.ex_range[0], st.ex_range[1] + 1):
            ow = st.owner[L][e]
            if ow < 0:
                tp_cnt += 1
            else:
                pen_cnt[ow] += 1
    xb = st.x_tp_bytes() if st.has("experts") else 0
    mx_tp = tp_cnt * xb / GB
    est_tp = mx_tp + (14.0 if st.has("base") else 0) + (4.2 if st.has("ne") else 0) + (0.11 if st.has("head-k6") else 0) \
        + (1.5 if st.has("latup-exl3") else 0) + (4.73 if st.has("latup-bf16") else 0) + (0.31 if st.has("dsa") else 0) \
        + (st.src["dspark"]["bytes"] / GB if st.has("dspark") else 0)

    def free_of(n):
        if n.test_free_gb is not None:
            return float(n.test_free_gb)
        rc, f, err = recv(n, ["free", n.root], timeout=30)
        return f["free"] / GB if rc == 0 and f else None

    with ThreadPoolExecutor(16) as ex:
        frees = dict(zip(nodes, ex.map(lambda i: free_of(nodes[i]), nodes)))
    out = {i: {"need_gb": round(est_tp if n.role == "tp" else pen_cnt[n.slot] * TP * xb / GB, 1),
               "free_gb": None if frees[i] is None else round(frees[i], 1)} for i, n in nodes.items()}
    out["_experts_gb"] = mx_tp * TP + sum(pen_cnt.values()) * TP * xb / GB
    return out


# the experts in both forms in one job: the
# request's experts format "exl3-3+mxfp4" is two makes, EXL3-3 with the parts asked, then MXFP4 (the experts only), and then
# their combination (k31_mix.py combo make: the display name, the first table from the memory budgets)
DUAL = "exl3-3+mxfp4"
DUAL_ARQ = "exl3-3+arq"


def dual_reqs(a):
    """-> (the EXL3-3 request, the MXFP4/ARQ request) when the request asks for both forms, else None"""
    ref = a.set
    try:
        req = json.loads(ref) if ref.lstrip().startswith("{") else json.load(open(ref)) if os.path.exists(ref) else None
    except (OSError, ValueError):
        return None
    fmt = (getattr(a, "format", None) or ((req or {}).get("experts") or {}).get("format") or "")
    if fmt not in (DUAL, DUAL_ARQ) or not req:
        return None
    r1 = json.loads(json.dumps(req)); r1.setdefault("experts", {})["format"] = "exl3-3"
    r2 = {"parts": ["experts"], "experts": dict(r1["experts"], format="arq" if fmt == DUAL_ARQ else "mxfp4")}
    if req.get("sources"):
        r2["sources"] = req["sources"]
    return r1, r2


def mix_tool():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "k31_mix.py")


def cmd_combo(a):
    """ the experts combinations (k31_mix.py combo make | label | list) on this tool's data"""
    r = subprocess.run([sys.executable, "-B", mix_tool(), "--data", a.data, "combo"] + a.rest)
    return r.returncode


def cmd_plan(a):
    d = dual_reqs(a)
    if d:      # the two plans, every node's need summed
        a.format, a._quiet = None, True
        ps = []
        for rq in d:
            a.set = json.dumps(rq)
            fl = Fleet(a, a.topology)
            st = load_set(a, a.set)
            ps.append(plan_json(a, st, nodes_for(fl, st, PARTS_DIR)[1]))
        by = {}
        for p in ps:
            for n in p["nodes"]:
                b = by.setdefault(n["node"], dict(n, need_gb=0.0, have_gb=0.0))
                b["need_gb"] = round(b["need_gb"] + n["need_gb"], 1); b["have_gb"] = round(b["have_gb"] + n["have_gb"], 1)
        out = sorted(by.values(), key=lambda x: (x["role"] != "tp", x["rank"] if x["role"] == "tp" else x["slot"]))
        for n in out:
            n["short"] = n["free_gb"] is None or n["free_gb"] < max(0.0, n["need_gb"] - n["have_gb"]) * 1.1
        short = [n["name"] for n in out if n["short"]]
        r = {"id": "+".join(p["id"] for p in ps), "name": " + ".join(p["name"] for p in ps), "parts": ps[0]["parts"] + ps[1]["parts"][-1:],
             "nodes": out, "total_gb": round(sum(p["total_gb"] for p in ps), 1), "est_min": sum(p["est_min"] for p in ps),
             "ok": not short, "short": short, "there": dict(ps[0]["there"], **ps[1]["there"]), "original_gb": ps[0].get("original_gb"), "dual": True}
        if getattr(a, "json", False):
            print(json.dumps(r))
        else:
            log(f"PLAN {r['id']} ({r['name']}): about {r['total_gb']:,.0f} GB; " + (f"SHORT: {' '.join(short)}" if short else "space OK"))
        return 1 if short else 0
    fl = Fleet(a, a.topology)
    st = load_set(a, a.set)
    pl, nodes = nodes_for(fl, st, PARTS_DIR)
    if getattr(a, "json", False):      # the panel's table
        return plan_json(a, st, nodes)
    rows, short, tot = plan_need(st, nodes)
    log(f"parts {st.name}, job {st.id} ({st.full_id[:16]}…)")
    print("\n".join(rows))
    log(f"PLAN {st.id} ({st.name}): about {tot:,.0f} GB to {len(nodes)} nodes; "
        + (f"SHORT of space (x1.1): {' '.join(short)}" if short else "space OK on every node"))
    return 1 if short else 0


def cmd_make(a):
    d = dual_reqs(a)
    if d:      # EXL3-3 (with the parts asked), MXFP4 or ARQ (the experts), then combination if MXFP4
        a.format = None
        names = []
        for rq in d:
            a.set = json.dumps(rq)
            rc = cmd_make(a)
            if rc:
                die(f"the {rq['experts']['format']} experts were not made (exit {rc})")
            names.append(load_set(a, a.set).xpart)
        if d[1]["experts"]["format"] == "arq":
            log(f"ARQ_DUAL_OK {names[0]} + {names[1]}")
            return 0
        label = a.label or f"{names[0][len('experts-exl3-3-'):]} EXL3-3/4"
        # a combination of these two parts there already (the release's presets: init / upgrade put the publishers'
        # combination of pendant4-map, its tables and placement under weights/): kept as it is
        cid = "combo-" + hashlib.sha256(f"{names[0]}|{names[1]}".encode()).hexdigest()[:8]
        cp = os.path.join(a.data, "weights", "combos", f"{cid}.json")
        if os.path.exists(cp):
            try:
                cl = json.load(open(cp)).get("label")
            except (OSError, ValueError):
                cl = "?"
            log(f"COMBO {cid} {cl}: {names[0]} + {names[1]} is a combination already (kept; its tables and placements as they are)")
            return 0
        r = subprocess.run([sys.executable, "-B", mix_tool(), "--data", a.data, "combo", "make", "--base", names[0], "--mx", names[1],
                            "--label", label, "--tp-gb", str(a.tp_gb), "--pendant-gb", str(a.pendant_gb)], capture_output=True, text=True)
        log((r.stdout + r.stderr).strip()[-400:] or f"combo make: exit {r.returncode}")
        if r.returncode:
            die(f"the parts are made, the combination is not (make it in [ WEIGHTS ]): {(r.stdout + r.stderr).strip()[-200:]}")
        return 0
    fl = Fleet(a, a.topology)
    st = load_set(a, a.set)
    only = {int(x) for x in a.nodes.split(",")} if a.nodes else None
    layers = layer_range(a.layers) if a.layers else st.layers
    part_of_all = st.xpart is None or ((layers[0], layers[1]) == (1, LAYERS) and tuple(st.ex_range) == (0, E - 1))
    trial = bool(only or (a.layers and layers != st.layers) or (not part_of_all and not fl.test))
    tag = f"-L{layers[0]}-{layers[1]}" + (f"-n{'-'.join(map(str, sorted(only)))}" if only else "")
    lock = Lock(a.lock)
    lock.take(f"make {st.id}")
    # the experts part's display name: --label, else
    # the one it had (a part made again keeps it); its ID (the folders on the nodes) stays the cut's own
    xlabel = label_check(a.label) if getattr(a, "label", None) is not None else (catalog_read(a, st.xpart) or {}).get("label") if st.xpart else None
    there = [p for p in st.part_names() if (catalog_read(a, p) or {}).get("state") == "verified"]
    if st.xpart in there and (catalog_read(a, st.xpart).get("map") or {}).get("home") != st.home:
        die(f"{st.xpart} is there, placed by the homes {catalog_read(a, st.xpart)['map']['home']}; this map's homes are "
            f"{st.home} (the same assignment on other Pendants): remove the part first, then make it again")
    if there and not trial:
        if len(there) == len(st.part_names()):
            log(f"PARTS_THERE {' '.join(there)}: made and checked already, nothing to make")
            return 0
        die(f"made and checked already: {' '.join(there)} (make only the others, or remove these first)")
    set_dir = os.path.join(".trial", st.id + tag) if trial else PARTS_DIR
    pl, nodes = nodes_for(fl, st, set_dir, only)
    bad = engine_running(fl, sorted(nodes))
    if bad:
        die(f"the engine (or something on a GPU) runs, or a node does not answer: {bad[:4]}")
    for k, s in st.src.items():
        b = check_source(a, s)
        if b:
            die(f"source {s['name']} differs from its list ({len(b)}: {b[:3]}): source add {s['name']} again")
    if st.K:      # x3_pack checks every file it reads against its listed sha256: a list without them is refused
        nosha = [f[0] for f in st.src["exl3"]["files"] if f[0].endswith(".safetensors") and not f[3]]
        if nosha:
            die(f"source {st.src['exl3']['name']}: {len(nosha)} files without a sha256 in its list ({nosha[:2]}): "
                f"source add {st.src['exl3']['name']} PATH (reads them all), or the package's list")
    if st.is_arq:
        nosha = [f[0] for f in st.src["arq"]["files"] if f[0].endswith(".safetensors") and not f[3]]
        if nosha:
            die(f"source {st.src['arq']['name']}: {len(nosha)} files without a sha256 in its list ({nosha[:2]}): "
                f"source add {st.src['arq']['name']} PATH (reads them all), or the package's list")
    if not a.no_space_check and not trial:
        have = {}
        jp = os.path.join(a.data, "weights", "jobs", f"{st.id}.json")
        if os.path.exists(jp):
            for k, v in json.load(open(jp)).get("files", {}).items():
                have[int(k)] = sum(x[0] for x in v.values()) / GB
        rows, short, tot = plan_need(st, nodes, have)
        if short:
            die(f"not enough free space (x1.1 of what they still get): {' '.join(short)}")
    job = Job(a, st, trial, tag)
    job.rec["parts"] = st.part_names()
    os.makedirs(job.work, exist_ok=True)
    LOG["fh"] = open(os.path.join(job.work, "make.log"), "a")
    if os.path.exists(job.stop_path):
        os.remove(job.stop_path)
    log(f"MAKE {st.name} job {st.id} {'TRIAL ' if trial else ''}layers {layers[0]}-{layers[1]} nodes {len(nodes)} -> weights/{set_dir}/")
    watch_stop = threading.Event()

    def watcher():
        while not watch_stop.wait(30):
            b = engine_running(fl, sorted(nodes))
            if b:
                log(f"ENGINE_SEEN {b[:3]}: stopping after the files in flight")
                open(job.stop_path, "w").write("engine seen\n")
                return

    threading.Thread(target=watcher, daemon=True).start()
    if not trial:
        for p in st.part_names():      # a part a verify found bad: its bad files and their units made again
            old = catalog_read(a, p) or {}
            bad = {nd["id"]: [f"{p}/{r}" for r in nd.get("bad") or []] for nd in (old.get("nodes") or {}).values() if nd.get("bad")}
            if bad:
                n = 0
                for i, rels in bad.items():
                    for r in rels:
                        n += job.rec["files"].get(str(i), {}).pop(r, None) is not None
                redo = {unit_of(r, nodes[i]) for i, rels in bad.items() if i in nodes for r in rels}
                if "A:shared" in redo:      # its inputs are every rank's extraction, sent and deleted: made again too
                    redo |= {u for u in job.rec["units"] if u.startswith("A:")}
                redo = sorted(redo & set(job.rec["units"]))
                for u in redo:
                    del job.rec["units"][u]
                log(f"REPAIR {p}: {n} files found bad by verify, units made again: {' '.join(redo) or '-'}")
            held = [i for i in pl if p == st.xpart or pl[i]["role"] == "tp"]      # where it goes: a remove finds it
            write_json(catalog_path(a, p), dict({"schema": PART_SCHEMA, "name": p, "kind": part_kind(p), "state": "making",
                                                 "job": job.name, "updated_unix": int(time.time()),
                                                 "placement": {fl.nodes[i]["name"]: dict(pl[i], id=i) for i in sorted(held)}},
                                                **({"label": xlabel} if p == st.xpart and xlabel else {})))
        job.rec["planned_gb"] = round(plan_need(st, nodes)[2], 1)
    job.rec["est"] = est_of(st)      # the panel's time left until the expert stage's speed has settled
    mk = Maker(a, fl, st, job, nodes, pl, layers, None, a.budget * GB)
    t0 = time.time()
    try:
        mk.run()
    except KeyboardInterrupt as ex:
        job.rec["state"] = "stopped"
        job.save(force=True)
        die(f"MAKE_STOPPED {st.id} ({ex}); make again to go on", 4)
    except Exception as ex:                                   # noqa: BLE001
        job.rec["state"] = "failed"
        job.rec["why"] = str(ex)[:500]
        job.save(force=True)
        die(f"MAKE_FAILED {st.id}: {ex}")
    finally:
        watch_stop.set()
    files = {i: job.rec["files"].get(str(i), {}) for i in nodes}
    miss = complete(st, pl, nodes, files, layers, None, job.work)
    job.rec["state"] = "made" if not miss else "incomplete"
    job.rec["missing"] = miss[:50]
    job.save(force=True)
    gb = sum(v[0] for fs in files.values() for v in fs.values()) / GB
    log(f"MADE {st.name}: {gb:,.1f} GB on {len(nodes)} nodes in {(time.time() - t0) / 60:.1f} min"
        + (f"; INCOMPLETE {len(miss)}: {miss[:4]}" if miss else ""))
    if trial:
        write_json(os.path.join(a.data, "weights", "jobs", f"{job.name}.files.json"),
                   {"placement": pl, "files": {str(i): sorted([r, s, h] for r, (s, h) in fs.items()) for i, fs in files.items()}})
        log(f"TRIAL_DONE {st.id}: weights/{set_dir}/ (not a part: compare / delete by hand)")
        return 0 if not miss else 1
    # the catalog (head only): each part's placement, every node's files in it, the state
    by_part = {}
    for i, fs in files.items():
        for rel, (s, h) in fs.items():
            p, _, inner = rel.partition("/")
            by_part.setdefault(p, {}).setdefault(i, []).append([inner, s, h])
    recipe = recipe_of()[0]
    for p in st.part_names():
        held = by_part.get(p, {})
        write_json(catalog_path(a, p), {
            "schema": PART_SCHEMA, "name": p, "kind": part_kind(p),
            "format": st.parts["experts"]["format"] if p == st.xpart else PART_FORMAT[p],
            "map": ({"aid": st.map["aid"], "sha256": st.map["sha256"], "n_pex": st.map["n"], "home": st.home,
                     "source": st.src["map"]["name"]} if p == st.xpart else None),
            "layers": f"{layers[0]}-{layers[1]}" if p == st.xpart else None,
            "state": "made" if not miss else "broken",
            "placement": {fl.nodes[i]["name"]: dict(pl[i], id=i) for i in sorted(held)},
            "nodes": {fl.nodes[i]["name"]: {"id": i, "files": sorted(fs), "bytes": sum(f[1] for f in fs), "verify": None,
                                            "verified_unix": None} for i, fs in sorted(held.items())},
            "sources": {k: f"{v['name']}@{v['list_sha256']}" for k, v in st.src.items()},
            "recipe": recipe, "made_by": os.environ.get("K31_RELEASE", "dev"), "made_unix": int(time.time()), "job": job.name,
            **({"label": xlabel} if p == st.xpart and xlabel else {})})
    if miss:
        die(f"the parts are not complete: {miss[:5]}")
    rc = 0
    if not a.no_verify:
        job.rec["progress"]["stage"] = "verify"
        job.save(force=True)
        for p in st.part_names():
            rc |= do_verify(a, fl, p, None, lock_held=True, full=False)
    job.rec["progress"]["stage"] = "done" if rc == 0 else "verify-failed"
    job.save(force=True)
    return rc


# ------------------------------------------------------------------------------------------------- the recipe
# what cut a part (kept in its catalog entry, for reading later: nothing is decided by it): this file's cutting code,
# the cutting tools, Python and NumPy
CUT_TOOLS = ("tp8_reslice.py", "tp8_reslice_ne_exl3.py", "tp8_dsa_indexer.py", "tp8_latup_all.py", "latup_bf16.py", "mx4_pack.py",
             "x3_pack.py", "arq_pack.py")


def recipe_of():
    """(recipe id, its parts)"""
    import inspect
    try:
        import numpy
        npv = numpy.__version__
    except Exception:                                         # noqa: BLE001
        npv = None
    gen = "".join(inspect.getsource(f) for f in (make_view, stub, files_under, unit_of, part_rel, Maker)) + repr((TP, NPEX, E, MODEL_SKIP_PREFIX))
    h = {"gen": hashlib.sha256(gen.encode()).hexdigest(), "tools": {t: sha_file(os.path.join(TOOLS, t)) for t in CUT_TOOLS},
         "env": {"python": sys.version.split()[0], "numpy": npv}}
    return hashlib.sha256(canon(h).encode()).hexdigest()[:16], h


def complete(st, pl, nodes, have, layers, parts, work):
    """-> [what is missing]: the structural set of expected() and every file the indexes sent to a node point at (have:
    {node id: {rel among the parts: ...}})"""
    R = lambda r: part_rel(r, st.xpart)
    miss = []
    want = expected(st, pl, layers, parts)
    for i, w in want.items():
        if i not in nodes:
            continue
        h = have.get(i, {})
        for rel in sorted(w):
            if R(rel) not in h:
                miss.append(f"{nodes[i].name}: {R(rel)}")
        for rel in h:
            name = rel.split("/", 1)[1] if "/" in rel else rel
            if name.startswith("index.") and name.endswith(".json") and "/" not in name:
                src = local_copy_of(work, nodes[i], name)
                refs = index_refs(src) if src else None
                if refs is None:
                    continue
                for r in sorted({R(x) for x in refs} - set(h)):
                    miss.append(f"{nodes[i].name}: {r} (in {rel})")
    return miss


def local_copy_of(work, node, name):
    """the head's copy of an index (its file name) sent to node (the job's work folder keeps the indexes)"""
    for p in (os.path.join(work, "a", "root", name), os.path.join(work, "a", f"tp{node.rank}", name), os.path.join(work, "shared", name),
              os.path.join(work, "stubs", f"tp{node.rank}", name)):
        if os.path.exists(p):
            return p
    return None


def catalog_path(a, part):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", part):
        raise ValueError(f"part name {part!r}")
    return os.path.join(a.data, "weights", CAT_DIR, f"{part}.json")


def catalog_read(a, part):
    p = catalog_path(a, part)
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def load_part(a, part):
    c = catalog_read(a, part)
    if not c:
        raise ValueError(f"no part {part} in the catalog")
    return c


def placement_of(rec):
    return {v["id"]: {k: v[k] for k in ("role", "rank", "slot", "tp_peer") if k in v} for v in (rec.get("placement") or {}).values()}


def do_verify(a, fl, part, only, lock_held=False, full=True):
    """full: every node reads its files of the part again from the disk (their pages dropped from the cache first), their
    sha256 against the catalog. Not full (the end of a make, an adopt): every node's folder of the part against the
    catalog: names and sizes, nothing missing, nothing more"""
    rec = load_part(a, part)
    pl = placement_of(rec)
    if not lock_held:
        Lock(a.lock).take(f"verify {part}")
        bad = engine_running(fl, sorted(pl))
        if bad:
            die(f"the engine runs or a node does not answer: {bad[:4]}")
    t0 = time.time()

    def one(name):
        nd = rec["nodes"][name]
        node = fl.node(nd["id"], pl, os.path.join(PARTS_DIR, part))
        files = nd["files"]
        rc2, lst, err2 = recv(node, ["list", node.root], timeout=120)
        if rc2 != 0 or lst is None:
            return name, f"no answer ({err2 or rc2})", []
        have = {x[0]: x[1] for x in lst if ".part." not in x[0]}
        if full:
            rc, q, err = recv(node, ["query", node.root, "--sha", "--cold"], input_text=json.dumps([[f[0], f[1]] for f in files]),
                              timeout=600 + nd["bytes"] / 200e6)
            if rc != 0 or q is None:
                return name, f"no answer ({err or rc})", []
            got = {r: (s, h) for r, s, h in q}
            bad = [f[0] for f in files if got.get(f[0]) != (f[1], f[2])]
        else:
            bad = [f[0] for f in files if have.get(f[0]) != f[1]]
        extra = sorted(set(have) - set(f[0] for f in files))
        return name, None, bad + [f"extra {x}" for x in extra]

    names = [n for n in rec["nodes"] if only is None or rec["nodes"][n]["id"] in only]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, names))
    ok = True
    for name, err, bad in res:
        nd = rec["nodes"][name]
        nd["verify"] = "ok" if not err and not bad else (err or f"{len(bad)} bad: {bad[:5]}")
        if not full and nd.get("verify_kind") == "sha256" and nd.get("bad"):      # still bad until made again
            bad = sorted(set(bad) | set(nd["bad"]))
            nd["verify"] = f"{len(bad)} bad: {bad[:5]}"
        nd["bad"] = [x for x in bad if not x.startswith("extra ")]
        nd["verified_unix"] = int(time.time())
        nd["verify_kind"] = "sha256" if full or (nd.get("verify_kind") == "sha256" and nd["bad"]) else "names-sizes"
        ok = ok and nd["verify"] == "ok"
        log(f"  {name:<9} {len(nd['files']):5d} files {nd['bytes'] / GB:7.1f} GB  {nd['verify']}")
    allok = all(rec["nodes"][n]["verify"] == "ok" for n in rec["nodes"])
    rec["state"] = "verified" if allok else ("broken" if not ok else rec["state"])
    write_json(catalog_path(a, part), rec)
    log(f"VERIFY {part}: {'OK' if ok else 'FAILED'} ({len(names)} nodes, {time.time() - t0:.0f} s, "
        f"{'sha256 read from the disks' if full else 'names and sizes'}); state {rec['state']}")
    return 0 if ok else 1


def cmd_verify(a):
    fl = Fleet(a, a.topology)
    only = {int(x) for x in a.nodes.split(",")} if a.nodes else None
    return do_verify(a, fl, a.part, only, full=not a.quick)


def conf_values(path):
    """KEY="value" lines of a k31.conf (read only: the tool never writes it)"""
    out = {}
    for ln in open(path) if os.path.exists(path) else []:
        m = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", ln.strip())
        if m:
            v = m.group(2).strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            out[m.group(1)] = v
    return out


def conf_parts(vals):
    """the parts a start with these settings (k31.conf, schema 4) uses: the experts part, base, ne5 / head6 / dspark / arq as chosen"""
    x = vals.get("EXPERTS", "")
    if not x:
        return []
    return [x, "base"] + (["ne5"] if vals.get("NON_EXPERT", "bf16") == "exl3-5" else []) + (["head6"] if vals.get("HEAD", "bf16") == "exl3-6" else []) \
        + (["dspark"] if str(vals.get("DSPARK", "1")) == "1" else []) + ([vals["EXPERTS_ARQ"]] if vals.get("EXPERTS_ARQ") else [])


def cmd_check(a):
    """the start's check (k31ctl.sh): the chosen parts (the experts part, base, ne5 / head6 / dspark as chosen) checked in
    the catalog; their TP ranks the topology's TP nodes in order (the head rank 0); each Pendant slot on the Pendant cabled
    to the TP node of its home rank; every node's files there with their sizes (nothing read). Lines "NODE <id> ok|ng
    <why>", then "PARTS_OK <parts>" or "FAILED <why>" (exit 1)"""
    def fail(why):
        print(f"FAILED {why}", flush=True)
        return 1
    if not a.experts:
        return fail("no experts part chosen (the launch screen)")
    want = conf_parts({"EXPERTS": a.experts, "NON_EXPERT": a.non_expert, "HEAD": a.head, "DSPARK": a.dspark,
                       "EXPERTS_ARQ": getattr(a, "arq", "") or ""})
    fl = Fleet(a, a.topology)
    recs = {}
    for p in want:
        c = catalog_read(a, p)
        if not c:
            return fail(f"the part {p} is not there")
        if c.get("state") != "verified":
            return fail(f"the part {p} is {c.get('state')}")
        recs[p] = c
    xm = recs[a.experts].get("map")
    home = (xm or {}).get("home") or []
    for p, c in recs.items():
        for name, v in c["placement"].items():
            if v["role"] == "tp" and fl.tp_ids[v["rank"]] != v["id"]:
                return fail(f"{p}: rank {v['rank']} is on {name}, the topology's rank {v['rank']} is {fl.nodes[fl.tp_ids[v['rank']]]['name']}")
            if v["role"] == "pendant":
                if v["slot"] >= len(home):
                    return fail(f"{p}: slot {v['slot']} on {name}, the map has {len(home)}")
                peer = (fl.nodes.get(v["id"], {}).get("link") or {}).get("peer")
                if peer is None or int(peer) != fl.tp_ids[home[v["slot"]]]:
                    return fail(f"{p}: slot {v['slot']} is on {name} (cabled to {peer}), its home rank {home[v['slot']]} is "
                                f"{fl.nodes[fl.tp_ids[home[v['slot']]]]['name']}")
    work = [(p, name) for p, c in recs.items() for name in c["nodes"]]

    def one(pn):
        p, name = pn
        nd = recs[p]["nodes"][name]
        node = fl.host_node(nd["id"], placement_of(recs[p]), os.path.join(PARTS_DIR, p))
        rc, q, err = recv(node, ["query", node.root], input_text=json.dumps([[f[0], f[1]] for f in nd["files"]]), timeout=60)
        if rc != 0 or q is None:
            return nd["id"], p, f"no answer ({err[-120:] if err else rc})"
        got = {r: sz for r, sz, _ in q}
        miss = [f[0] for f in nd["files"] if got.get(f[0]) != f[1]]
        return nd["id"], p, (f"{p}: {len(miss)} files missing or of another size: {miss[:3]}" if miss else None)

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, work))
    per = {}
    for i, p, w in res:
        per.setdefault(i, []).append((p, w))
    bad = 0
    for i in sorted(per):
        ws = [w for _p, w in per[i] if w]
        print(f"NODE {i} {'ng ' + '; '.join(ws) if ws else 'ok ' + ' '.join(sorted(p for p, _w in per[i]))}", flush=True)
        bad += bool(ws)
    if bad:
        return fail(f"the parts differ from the catalog on {bad} nodes")
    print(f"PARTS_OK {' '.join(want)}", flush=True)
    return 0


def cmd_adopt(a):
    """ a weight set of before (weights/<ID>/tp, pex) moved into its parts on every node: renames
    on the same disk (nothing copied or read), the catalog from the set's record (its files' sha256 kept), then names and
    sizes checked. Stopped half way: adopt again goes on (a file already moved is counted)"""
    rp = os.path.join(a.data, "weights", "records", f"{a.id}.json")
    if not os.path.exists(rp):
        die(f"no record of the set {a.id}")
    rec = json.load(open(rp))
    if a.confirm != rec["name"]:
        die(f"--confirm must be the set's name ({rec['name']})")
    if rec.get("state") not in ("verified", "adopting", "adopted"):
        die(f"the set {a.id} is {rec.get('state')}")
    parts = rec["set"]["parts"]
    ex = parts.get("experts") or {}
    xpart = None
    if ex:
        msha, mp = rec["map"]["sha256"], None
        for f in sorted(os.listdir(sources_dir(a))):
            if f.endswith(".json"):
                s = json.load(open(os.path.join(sources_dir(a), f)))
                if (s.get("content") or {}).get("kind") == "map" and s["files"] and s["files"][0][3] == msha:
                    mp = load_source(a, s["name"])
        if mp is None:
            die(f"the set's map (sha256 {msha[:16]}) is not a registered source")
        m = map_info(os.path.join(mp["base"], mp["files"][0][0]))
        if m["home"] != rec["map"]["home"]:
            die(f"the map's homes {m['home']} are not the record's {rec['map']['home']}")
        xpart = f"experts-{ex.get('format', 'mxfp4')}-{m['aid']}"
    moves, by_part = {}, {}
    for name, nd in rec["nodes"].items():
        for rel, size, sha in nd["files"]:
            pr = part_rel(rel, xpart)
            p, _, inner = pr.partition("/")
            moves.setdefault(nd["id"], []).append([f"{a.id}/{rel}", f"{PARTS_DIR}/{pr}", size])
            by_part.setdefault(p, {}).setdefault(nd["id"], []).append([inner, size, sha])
    mine = [p for p in ("base", "ne5", "head6", "dspark", xpart) if p in by_part]      # the parts its files are in
    for p in mine:
        c = catalog_read(a, p)
        if c and not (c.get("from") == a.id or (c.get("adopted") or {}).get("from") == a.id):
            die(f"the part {p} is there already ({c.get('state')}): not over it")
    fl = Fleet(a, a.topology)
    pl = placement_of(rec)
    Lock(a.lock).take(f"adopt {a.id}")
    bad = engine_running(fl, sorted(pl))
    if bad:
        die(f"the engine runs or a node does not answer: {bad[:4]}")
    for name, v in rec["placement"].items():
        if v["role"] == "tp" and fl.tp_ids[v["rank"]] != v["id"]:
            die(f"rank {v['rank']} is on {name}, the topology's rank {v['rank']} is {fl.nodes[fl.tp_ids[v['rank']]]['name']}")
    for p in mine:
        write_json(catalog_path(a, p), {"schema": PART_SCHEMA, "name": p, "kind": part_kind(p), "state": "adopting", "from": a.id,
                                        "updated_unix": int(time.time())})
    rec["state"] = "adopting"
    write_json(rp, rec)
    log(f"ADOPT {a.id} ({rec['name']}) -> {' '.join(mine)}: {sum(len(v) for v in moves.values())} files on {len(moves)} nodes")

    def one(i):
        node = fl.host_node(i, pl, "")
        why = []
        for c in range(0, len(moves[i]), 2000):
            rc, res, err = recv(node, ["renames", node.root], input_text=json.dumps(moves[i][c:c + 2000]), timeout=600)
            if rc != 0 or not isinstance(res, list):
                return i, [f"renames: rc {rc} {(err or '')[-200:]}"]
            why += [f"{s} -> {d}: {w}" for s, d, w in res if w not in ("moved", "done")]
        if not why:
            recv(node, ["rmempty", node.root, a.id], timeout=120)
        return i, why

    with ThreadPoolExecutor(16) as exr:
        res = dict(exr.map(one, sorted(moves)))
    for i, why in sorted(res.items()):
        log(f"  {fl.nodes[i]['name']:<9} {len(moves[i]):5d} files  {'ok' if not why else why[:3]}")
    if any(res.values()):
        die(f"ADOPT_FAILED {a.id}: {sum(1 for v in res.values() if v)} nodes (adopt again goes on)")
    for p in mine:
        held = by_part.get(p, {})
        write_json(catalog_path(a, p), {
            "schema": PART_SCHEMA, "name": p, "kind": part_kind(p),
            "format": ex.get("format", "mxfp4") if p == xpart else PART_FORMAT[p],
            "map": ({"aid": m["aid"], "sha256": m["sha256"], "n_pex": m["n"], "home": m["home"], "source": mp["name"]} if p == xpart else None),
            "layers": ex.get("layers") if p == xpart else None, "state": "made",
            "placement": {fl.nodes[i]["name"]: dict(pl[i], id=i) for i in sorted(held)},
            "nodes": {fl.nodes[i]["name"]: {"id": i, "files": sorted(fs), "bytes": sum(f[1] for f in fs), "verify": None,
                                            "verified_unix": None} for i, fs in sorted(held.items())},
            "sources": rec["ident"]["sources"], "recipe": rec.get("recipe"), "made_by": rec.get("made_by"),
            "made_unix": rec.get("made_unix"), "job": rec.get("job"),
            "adopted": {"from": a.id, "unix": int(time.time()),
                        "sha256_checked_unix": max((v.get("verified_unix") or 0) for v in rec["nodes"].values())}})
    rc = 0
    for p in mine:
        rc |= do_verify(a, fl, p, None, lock_held=True, full=False)
    if rc:
        die(f"ADOPT_CHECK_FAILED {a.id} (adopt again goes on)")
    rec["state"], rec["adopted"] = "adopted", {"parts": mine, "unix": int(time.time())}
    write_json(rp, rec)
    log(f"ADOPTED {a.id} -> {' '.join(mine)}")
    return 0


def cmd_status(a):
    out = {"sources": {}, "parts": {}, "jobs": {}}
    sd = sources_dir(a)
    for f in sorted(os.listdir(sd)) if os.path.isdir(sd) else []:
        if f.endswith(".json"):
            s = json.load(open(os.path.join(sd, f)))
            out["sources"][s["name"]] = {"files": len(s["files"]), "bytes": s["bytes"], "list": s["list_sha256"][:16]}
    cd = os.path.join(a.data, "weights", CAT_DIR)
    for f in sorted(os.listdir(cd)) if os.path.isdir(cd) else []:
        if f.endswith(".json"):
            r = json.load(open(os.path.join(cd, f)))
            out["parts"][r["name"]] = {"kind": r.get("kind"), "format": r.get("format"), "state": r.get("state"), "map": r.get("map"),
                                       "nodes": {n: {"bytes": v.get("bytes"), "verify": v.get("verify")} for n, v in (r.get("nodes") or {}).items()}}
    jd = os.path.join(a.data, "weights", "jobs")
    for f in sorted(os.listdir(jd)) if os.path.isdir(jd) else []:
        if f.endswith(".json") and not f.endswith((".files.json", ".compare.json")) and not f.startswith("source-"):
            j = json.load(open(os.path.join(jd, f)))
            out["jobs"][j.get("id", f) + ("-trial" if j.get("trial") else "")] = {
                "state": j.get("state"), "parts": j.get("parts"), "units": len(j.get("units", {})), "progress": j.get("progress"),
                "updated_unix": j.get("updated_unix")}
    if a.json:
        print(json.dumps(out, indent=1))
    else:
        for k, v in out["sources"].items():
            print(f"source {k:<24} {v['files']:4d} files {v['bytes'] / GB:10.1f} GB  {v['list']}")
        for k, v in out["parts"].items():
            print(f"part   {k:<24} {v['state'] or '':<10} {sum(x['bytes'] or 0 for x in v['nodes'].values()) / GB:10.1f} GB  "
                  f"{len(v['nodes'])} nodes")
        for k, v in out["jobs"].items():
            print(f"job    {k:<14} {v['state'] or '':<10} {v['units']} units {v['progress'] or ''}")
    return 0


def cmd_nodes(a):
    """every node of the topology: the free space of its weights folder and the set folders there (the panel's view)"""
    fl = Fleet(a, a.topology)

    def one(i):
        n = fl.nodes[i]
        if n.get("local_root") or (fl.test and i == fl.head):
            node = Node(i, n["name"], n["addr"], n.get("local_root") or os.path.join(a.data, "weights"), local=True)
        else:
            node = Node(i, n["name"], n["addr"], os.path.join(n.get("host_root", fl.host_root), "weights"), ssh=fl.mgmt_argv(i))
        rc, f, err = recv(node, ["free", node.root], timeout=20)
        if rc != 0 or not f:
            return {"node": i, "name": n["name"], "error": (err or f"rc {rc}")[-160:]}
        return {"node": i, "name": n["name"], "free": f["free"], "mem": f["mem"]}

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, sorted(fl.nodes)))
    if a.json:
        print(json.dumps({"nodes": res}))
    else:
        for r in res:
            print(f"{r['name']:<9} " + (f"free {r['free'] / GB:8,.0f} GB" if "free" in r else r["error"]))
    return 0


def cmd_stop(a):
    for nm in (a.id, f"{a.id}-trial"):
        jp = os.path.join(a.data, "weights", "jobs", f"{nm}.json")
        if os.path.exists(jp) and json.load(open(jp)).get("state") == "running":
            open(os.path.join(a.data, "weights", "jobs", f"{nm}.stop"), "w").write(f"stop asked {now()}\n")
            log(f"STOP_ASKED {nm}")
            return 0
    die(f"no running job of {a.id}")


def label_check(t):
    """ a part's display name: printable, one line, 64 characters at most ("" = none)"""
    t = (t or "").strip()
    if len(t) > 64 or any(ord(ch) < 32 or ord(ch) == 127 for ch in t):
        raise ValueError("a label: one line of 64 characters at most")
    return t


def cmd_label(a):
    """ a part's display name in its catalog entry
    (the launch screen and [ WEIGHTS ] show it); "" takes it away. Its ID and files stay"""
    rec = load_part(a, a.part)
    t = label_check(a.text)
    Lock(a.lock).take(f"label {a.part}")
    if t:
        rec["label"] = t
    else:
        rec.pop("label", None)
    write_json(catalog_path(a, a.part), rec)
    log(f"LABEL {a.part}: {t or '(none)'}")
    return 0


def cmd_remove(a):
    rec = load_part(a, a.part)
    if a.confirm != a.part:
        die(f"--confirm must be the part's name ({a.part})")
    if a.part in conf_parts(conf_values(os.path.join(a.data, "conf", "k31.conf"))):
        die(f"the part {a.part} is one the next start uses (k31.conf): refusing")
    fl = Fleet(a, a.topology)
    pl, day, failed = placement_of(rec), time.strftime("%Y-%m-%d"), []
    Lock(a.lock).take(f"remove {a.part}")
    bad = engine_running(fl, sorted(pl))
    if bad:
        die(f"the engine runs or a node does not answer: {bad[:4]}")
    rec["state"] = "removing"
    write_json(catalog_path(a, a.part), rec)
    for i in sorted(pl):      # every node it is placed on (a part being made has no file lists yet)
        name = fl.nodes[i]["name"]
        node = fl.host_node(i, pl, os.path.join(PARTS_DIR, a.part))
        k = node.root.rfind("/weights/")
        base = node.root[:k] if k >= 0 else os.path.dirname(os.path.dirname(node.root))
        uhome = f"/home/{fl.user}" if not fl.test and base.startswith(f"/home/{fl.user}/") else os.path.dirname(base)
        trash = os.path.join(uhome, "trash", day, f"weights-{a.part}-{name}-{int(time.time())}")
        rc, o, err = recv(node, ["move", node.root, trash], timeout=120)
        why = (o or {}).get("why") or err or f"rc {rc}"
        gone = rc != 0 and "not found" in why
        log(f"  {name}: {'moved to ' + trash if rc == 0 else 'not there' if gone else why}")
        if rc != 0 and not gone:
            failed.append(name)
    if failed:
        die(f"REMOVE_FAILED {a.part} on {' '.join(failed)}: remove again goes on (its catalog entry stays, state removing)")
    hist = os.path.join(a.data, "weights", CAT_DIR, "history")
    os.makedirs(hist, exist_ok=True)
    os.replace(catalog_path(a, a.part), os.path.join(hist, f"{a.part}.{int(time.time())}.json"))
    jd = os.path.join(a.data, "weights", "jobs")      # a make of it again starts afresh (not from this one's units)
    for f in sorted(os.listdir(jd)) if os.path.isdir(jd) else []:
        if f.endswith(".json") and not f.startswith("source-"):
            try:
                j = json.load(open(os.path.join(jd, f)))
            except (OSError, ValueError):
                continue
            if a.part in (j.get("parts") or []):
                os.makedirs(os.path.join(jd, "history"), exist_ok=True)
                os.replace(os.path.join(jd, f), os.path.join(jd, "history", f"{f[:-5]}.{int(time.time())}.json"))
    log(f"REMOVED {a.part} (in each node's trash/{day}/; its catalog entry in catalog/history/)")
    return 0


# ------------------------------------------------------------------------------------------------- placements
# a placement's files on the nodes (weights/placements/<name>/): the slices of the
# experts that move between the TP and a Pendant against the parts' map, copied from the node that has them (no cut):
#   TP rank t:  place/L??.p<p>.safetensors (slice t of the experts Pendant p gives to the TP: EXL3 tensors as they are,
#               MXFP4 "...mx4"), index.tp<t>.x3.json / .mx4.json (the parts' indexes without the experts gone to a
#               Pendant, with these), map.bin, PLACE.json
#   Pendant p:  pex/p<p>/L??.s<t>.safetensors and L??.q<t>.safetensors (EXL3 / MXFP4 slice t of the experts it gets from
#               the TP, from TP rank t; MXFP4 "...mx4@tp<t>"), map.bin, PLACE.json
# The head relays every stream (ssh A extract | ssh B putmany). PLACE.json comes last: a node with it holds the placement.
PLACE_DIR = "placements"
WX = ("w1", "w2", "w3")
X3P = ("trellis", "suh", "svh", "mcg")


def place_load(a, name):
    if not re.match(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$", name or ""):
        die(f"{name!r} is not a placement's name")
    for d in ("weights", "panel"):
        pj = os.path.join(a.data, d, PLACE_DIR, f"{name}.json")
        if os.path.exists(pj):
            return json.load(open(pj)), pj[:-5] + ".map"
    die(f"no placement {name} (weights/{PLACE_DIR}/ or panel/{PLACE_DIR}/)")


def place_mod():
    sys.path.insert(0, os.path.dirname(TOOLS))
    import k31_place
    return k31_place


def ekey(L, e, w, part):
    return f"language_model.model.layers.{L}.block_sparse_moe.experts.{e}.{w}.{part}"


def place_plan(a, fl, name):
    """-> (rec, map bytes, the parts' placement, nodes {id: role}, streams {(src, dst): [file spec]}, indexes {tp id: (drop, add3, addm)})"""
    K = place_mod()
    rec, mp = place_load(a, name)
    mb = open(mp, "rb").read()
    if hashlib.sha256(mb).hexdigest() != rec.get("map_sha256"):
        die(f"{mp}: not the map its record names")
    npx, homes, own = K.read_map(mp)
    rb = load_part(a, rec["base"])
    if rb.get("state") != "verified":
        die(f"{rb['name']} is not verified ({rb.get('state')})")
    mx_name = rec.get("mx") or ""
    rm = catalog_read(a, mx_name) if mx_name else None
    has_mx = bool(rm and rm.get("state") == "verified")
    if has_mx and (rb.get("map") or {}).get("aid") != (rm.get("map") or {}).get("aid"):
        die(f"{rb['name']} and {rm['name']} are not of one map")
    _n, hb, base = K.read_map(os.path.join(a.data, "weights", PARTS_DIR, rb["name"], "map.bin"))
    if _n != npx or hb != homes:
        die(f"{name}: its Pendants are not the parts' ({_n} {hb} / {npx} {homes})")
    arr = K.arrivals(base, own, npx)
    pl = placement_of(rb)
    tp = {v["rank"]: i for i, v in pl.items() if v["role"] == "tp"}
    pen = {v["slot"]: i for i, v in pl.items() if v["role"] == "pendant"}
    x3, mx = rb["name"], (rm["name"] if has_mx else "")
    streams = {}
    by = {}
    for L, e, p in arr["tp"]:
        by.setdefault(p, {}).setdefault(L, []).append(e)
    for p, layers in sorted(by.items()):
        for t in range(TP):
            specs = []
            for L, es in sorted(layers.items()):
                ts = []
                for e in sorted(es):
                    for w in WX:
                        for part in X3P:
                            k = ekey(L, e, w, part)
                            ts.append([f"{x3}/pex/p{p}/L{L:02d}.s{t}.safetensors", k, k])
                        if has_mx:
                            ts.append([{"any": [f"{mx}/pex/p{p}/L{L:02d}.q{q}.safetensors" for q in range(8)]}, ekey(L, e, w, f"mx4@tp{t}"), ekey(L, e, w, "mx4")])
                specs.append({"rel": f"place/L{L:02d}.p{p}.safetensors", "tensors": ts})
            streams[(pen[p], tp[t])] = specs
    for p in range(npx):
        layers = {}
        for L, e in arr[p]:
            layers.setdefault(L, []).append(e)
        if not layers:
            continue
        for t in range(TP):
            specs = []
            for L, es in sorted(layers.items()):
                t3, tm = [], []
                for e in sorted(es):
                    for w in WX:
                        for part in X3P:
                            k = ekey(L, e, w, part)
                            t3.append([{"index": f"{x3}/index.tp{t}.x3.json"}, k, k])
                        if has_mx:
                            tm.append([{"index": f"{mx}/index.tp{t}.mx4.json"}, ekey(L, e, w, "mx4"), ekey(L, e, w, f"mx4@tp{t}")])
                specs.append({"rel": f"pex/p{p}/L{L:02d}.s{t}.safetensors", "tensors": t3})
                if has_mx:
                    specs.append({"rel": f"pex/p{p}/L{L:02d}.q{t}.safetensors", "tensors": tm})
            streams[(tp[t], pen[p])] = specs
    drop = [[L, e] for p in range(npx) for L, e in arr[p]]
    idx = {}
    for t in range(TP):
        a3, am = {}, {}
        for L, e, p in arr["tp"]:
            f = f"place/L{L:02d}.p{p}.safetensors"
            for w in WX:
                for part in X3P:
                    a3[ekey(L, e, w, part)] = f
                if has_mx:
                    am[ekey(L, e, w, "mx4")] = f
        idx[tp[t]] = (t, drop, a3, am)
    return rec, mb, pl, tp, pen, streams, idx


def wrecv_argv(node, args):
    global _BOOT
    if node.local:
        return [PY, "-B", RECV] + args
    if _BOOT is None:
        _BOOT = recv_boot()
    return node.ssh + ["python3 -B -c " + shlex.quote(_BOOT) + " " + " ".join(shlex.quote(x) for x in args)]


def place_stream(src, dst, specs, tag):
    """ssh src extract | ssh dst putmany -> (files, bytes, why or None)"""
    p1 = subprocess.Popen(wrecv_argv(src, ["extract", src.root]), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p2 = subprocess.Popen(wrecv_argv(dst, ["putmany", dst.root, tag]), stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p1.stdout.close()
    p1.stdin.write(json.dumps(specs).encode())
    p1.stdin.close()
    ok, nf, bad = 0, 0, []
    for ln in p2.stdout:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        nf += 1
        if r.get("ok"):
            ok += 1
        else:
            bad.append(f"{r.get('rel')}: {r.get('why')}")
    e2 = p2.stderr.read().decode(errors="replace").strip()[-300:]
    e1 = p1.stderr.read().decode(errors="replace").strip()[-300:]
    r1, r2 = p1.wait(), p2.wait()
    if r1 or r2 or bad or ok != len(specs):
        return ok, f"extract rc {r1} {e1} / putmany rc {r2} {e2} / {len(bad)} bad {bad[:2]} / {ok} of {len(specs)} files"
    return ok, None


def place_nodes(fl, pl, name, ids):
    return {i: fl.node(i, pl, f"{PLACE_DIR}/{name}") for i in ids}, {i: fl.node(i, pl, PARTS_DIR) for i in ids}


def place_check(a, fl, name, quiet=False):
    rec, mb, pl, tp, pen, _streams, _idx = place_plan(a, fl, name)
    ids = sorted(set(tp.values()) | set(pen.values()))
    dst, _ = place_nodes(fl, pl, name, ids)
    want = hashlib.sha256(mb).hexdigest()

    def one(i):
        rc, q, err = recv(dst[i], ["query", dst[i].root, "--sha"], input_text=json.dumps([["map.bin", 0], ["PLACE.json", 0]]), timeout=60)
        if rc != 0 or q is None:
            return i, f"no answer ({err or rc})"
        got = {r: (s, h) for r, s, h in q}
        if got["PLACE.json"][0] < 0:
            return i, "not there"
        if got["map.bin"][1] != want:
            return i, "another map"
        return i, "ok"

    with ThreadPoolExecutor(16) as ex:
        res = dict(ex.map(one, ids))
    out = {"name": name, "ok": all(v == "ok" for v in res.values()), "nodes": {fl.nodes[i]["name"]: v for i, v in res.items()}}
    if not quiet:
        print(json.dumps(out))
    return out


def place_arq_plan(a, fl, name, arq_part_opt=""):
    """-> (rec, arq_name, mb, pl, tp, pen, streams, idx) for non-destructive ARQ placement overlay (PLACE_ARQ.json)"""
    K = place_mod()
    rec, mp = place_load(a, name)
    mb = open(mp, "rb").read()
    if hashlib.sha256(mb).hexdigest() != rec.get("map_sha256"):
        die(f"{mp}: not the map its record names")
    npx, homes, own = K.read_map(mp)
    rb = load_part(a, rec["base"])
    aid = (rb.get("map") or {}).get("aid")
    arq_name = arq_part_opt or f"experts-arq-{aid}"
    rq = load_part(a, arq_name)
    for r in (rb, rq):
        if r.get("state") != "verified":
            die(f"{r['name']} is not verified ({r.get('state')})")
    if (rq.get("map") or {}).get("aid") != aid:
        die(f"{rb['name']} and {rq['name']} are not of one map")
    _n, hb, base = K.read_map(os.path.join(a.data, "weights", PARTS_DIR, rb["name"], "map.bin"))
    if _n != npx or hb != homes:
        die(f"{name}: its Pendants are not the parts' ({_n} {hb} / {npx} {homes})")
    arr = K.arrivals(base, own, npx)
    pl = placement_of(rb)
    tp = {v["rank"]: i for i, v in pl.items() if v["role"] == "tp"}
    pen = {v["slot"]: i for i, v in pl.items() if v["role"] == "pendant"}
    streams = {}
    by = {}
    for L, e, p in arr["tp"]:
        by.setdefault(p, {}).setdefault(L, []).append(e)
    for p, layers in sorted(by.items()):
        for t in range(TP):
            specs = []
            for L, es in sorted(layers.items()):
                ts = []
                for e in sorted(es):
                    for w in WX:
                        for part in ("d1", "d1s"):
                            k = ekey(L, e, w, part)
                            ts.append([f"{arq_name}/pex/p{p}/L{L:02d}.d1.s{t}.safetensors", k, k])
                specs.append({"rel": f"place_arq/L{L:02d}.p{p}.d1.safetensors", "tensors": ts})
            streams[(pen[p], tp[t])] = specs
    for p in range(npx):
        layers = {}
        for L, e in arr[p]:
            layers.setdefault(L, []).append(e)
        if not layers:
            continue
        for t in range(TP):
            specs = []
            for L, es in sorted(layers.items()):
                td = []
                for e in sorted(es):
                    for w in WX:
                        kd = ekey(L, e, w, "d1")
                        ks = ekey(L, e, w, "d1s")
                        td.append([{"index": f"{arq_name}/index.tp{t}.d1.json"}, kd, kd])
                        td.append([{"index": f"{arq_name}/index.tp{t}.d1s.json"}, ks, ks])
                specs.append({"rel": f"pex_arq/p{p}/L{L:02d}.d1.s{t}.safetensors", "tensors": td})
            streams[(tp[t], pen[p])] = specs
    drop = [[L, e] for p in range(npx) for L, e in arr[p]]
    idx = {}
    for t in range(TP):
        ad1, ad1s = {}, {}
        for L, e, p in arr["tp"]:
            f = f"place_arq/L{L:02d}.p{p}.d1.safetensors"
            for w in WX:
                ad1[ekey(L, e, w, "d1")] = f
                ad1s[ekey(L, e, w, "d1s")] = f
        idx[tp[t]] = (t, drop, ad1, ad1s)
    return rec, arq_name, mb, pl, tp, pen, streams, idx


def place_arq_check(a, fl, name, arq_part_opt="", quiet=False):
    rec, arq_name, mb, pl, tp, pen, _streams, _idx = place_arq_plan(a, fl, name, arq_part_opt)
    ids = sorted(set(tp.values()) | set(pen.values()))
    dst, _ = place_nodes(fl, pl, name, ids)
    want = hashlib.sha256(mb).hexdigest()

    def one(i):
        rc, q, err = recv(dst[i], ["query", dst[i].root, "--sha"], input_text=json.dumps([["map.bin", 0], ["PLACE_ARQ.json", 0]]), timeout=60)
        if rc != 0 or q is None:
            return i, f"no answer ({err or rc})"
        got = {r: (s, h) for r, s, h in q}
        if got["PLACE_ARQ.json"][0] < 0:
            return i, "not there"
        if got["map.bin"][1] != want:
            return i, "another map"
        return i, "ok"

    with ThreadPoolExecutor(16) as ex:
        res = dict(ex.map(one, ids))
    out = {"name": name, "arq": arq_name, "ok": all(v == "ok" for v in res.values()), "nodes": {fl.nodes[i]["name"]: v for i, v in res.items()}}
    if not quiet:
        print(json.dumps(out))
    return out


def cmd_place_arq(a, fl):
    arq_opt = getattr(a, "arq_part", "") or ""
    if a.sub == "check":
        return 0 if place_arq_check(a, fl, a.name, arq_opt)["ok"] else 1
    if not a.caller_holds_lock:
        Lock(a.lock).take(f"place build --arq {a.name}")
    rec, arq_name, mb, pl, tp, pen, streams, idx = place_arq_plan(a, fl, a.name, arq_opt)
    ids = sorted(set(tp.values()) | set(pen.values()))
    bad = engine_running(fl, ids)
    if bad:
        die(f"the engine runs or a node does not answer: {bad[:4]}")
    if not a.force and place_arq_check(a, fl, a.name, arq_opt, quiet=True)["ok"]:
        log(f"PLACE_ARQ {a.name}: on every node already")
        return 0
    dst, src = place_nodes(fl, pl, a.name, ids)
    t0 = time.time()
    tag = f"pla{os.getpid()}"
    order = sorted(streams, key=lambda k: (k[1], k[0]))
    done = {"n": 0, "files": 0}
    lk = threading.Lock()
    errs = []

    def one(k):
        s, d = k
        nf, why = place_stream(src[s], dst[d], streams[k], tag)
        with lk:
            done["n"] += 1
            done["files"] += nf
            log(f"PLACE_ARQ {done['n']}/{len(order)} {fl.nodes[s]['name']} -> {fl.nodes[d]['name']}: {nf} files" + (f" FAILED {why}" if why else ""))
            if why:
                errs.append(f"{fl.nodes[s]['name']} -> {fl.nodes[d]['name']}: {why}")

    with ThreadPoolExecutor(a.streams) as ex:
        list(ex.map(one, order))
    if errs:
        die(f"PLACE_ARQ {a.name}: {len(errs)} streams failed: {errs[:3]}")
    for i, (t, drop, ad1, ad1s) in sorted(idx.items()):
        for base_idx, out_idx, add in ((f"{arq_name}/index.tp{t}.d1.json", f"index.tp{t}.d1.json", ad1),
                                       (f"{arq_name}/index.tp{t}.d1s.json", f"index.tp{t}.d1s.json", ad1s)):
            root = os.path.dirname(src[i].root)
            rc, r, err = recv(fl.node(i, pl, ""), ["pxindex", root, f"{PARTS_DIR}/{base_idx}", f"{PLACE_DIR}/{a.name}/{out_idx}"],
                              input_text=json.dumps({"drop": drop, "add": add}), timeout=300)
            if rc != 0 or not r or not r.get("ok"):
                die(f"{fl.nodes[i]['name']}: {out_idx}: {err or r}")
            log(f"PLACE_ARQ {fl.nodes[i]['name']} {out_idx}: {r['keys']} keys ({r['dropped']} out, {r['added']} in)")
    for i in ids:
        role = pl[i]
        pj = json.dumps({"name": a.name, "map_sha256": rec["map_sha256"], "base": rec["base"], "arq": arq_name, "role": role["role"],
                         **({"rank": role["rank"]} if "rank" in role else {"slot": role["slot"]}), "made_unix": int(time.time())}, indent=1).encode()
        body = b""
        keep = "pex_arq/.keep" if role["role"] == "pendant" else "place_arq/.keep"
        for rel, data in ((keep, b""), ("map.bin", mb), ("PLACE_ARQ.json", pj)):
            body += (json.dumps({"rel": rel, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}) + "\n").encode() + data
        body += b"\n"
        p = subprocess.run(wrecv_argv(dst[i], ["putmany", dst[i].root, tag]), input=body, capture_output=True, timeout=120)
        oks = sum(1 for ln in p.stdout.decode().splitlines() if '"ok": true' in ln)
        if p.returncode != 0 or oks != 3:
            die(f"{fl.nodes[i]['name']}: map.bin / PLACE_ARQ.json: {p.stderr.decode()[-200:]}")
    chk = place_arq_check(a, fl, a.name, arq_opt, quiet=True)
    log(f"PLACE_ARQ {a.name}: {'OK' if chk['ok'] else 'FAILED'} on {len(ids)} nodes, {done['files']} files in {time.time() - t0:.0f} s"
        + ("" if chk["ok"] else f" {chk['nodes']}"))
    return 0 if chk["ok"] else 1


def cmd_place(a):
    fl = Fleet(a, a.topology)
    if getattr(a, "arq", False):
        return cmd_place_arq(a, fl)
    if a.sub == "check":
        return 0 if place_check(a, fl, a.name)["ok"] else 1
    if not a.caller_holds_lock:
        Lock(a.lock).take(f"place build {a.name}")
    rec, mb, pl, tp, pen, streams, idx = place_plan(a, fl, a.name)
    ids = sorted(set(tp.values()) | set(pen.values()))
    bad = engine_running(fl, ids)
    if bad:
        die(f"the engine runs or a node does not answer: {bad[:4]}")
    if not a.force and place_check(a, fl, a.name, quiet=True)["ok"]:
        log(f"PLACE {a.name}: on every node already")
        return 0
    dst, src = place_nodes(fl, pl, a.name, ids)
    t0 = time.time()
    tag = f"pl{os.getpid()}"
    for i in ids:      # a new start: the node's folder of this placement emptied (moved to its trash) first
        rc, r, err = recv(dst[i], ["list", dst[i].root], timeout=60)
        if rc == 0 and r:
            k = dst[i].root.rfind("/weights/")
            base = dst[i].root[:k] if k >= 0 else os.path.dirname(os.path.dirname(os.path.dirname(dst[i].root)))
            home = f"/home/{fl.user}" if not fl.test and base.startswith(f"/home/{fl.user}/") else os.path.dirname(base)
            rc, r, err = recv(dst[i], ["move", dst[i].root, os.path.join(home, "trash", time.strftime("%Y-%m-%d"), f"placement-{a.name}-{int(time.time())}")], timeout=60)
            if rc != 0:
                die(f"{fl.nodes[i]['name']}: the old {a.name} folder could not be moved away ({err or rc})")
    order = sorted(streams, key=lambda k: (k[1], k[0]))
    done = {"n": 0, "files": 0}
    lk = threading.Lock()
    errs = []

    def one(k):
        s, d = k
        nf, why = place_stream(src[s], dst[d], streams[k], tag)
        with lk:
            done["n"] += 1
            done["files"] += nf
            log(f"PLACE {done['n']}/{len(order)} {fl.nodes[s]['name']} -> {fl.nodes[d]['name']}: {nf} files" + (f" FAILED {why}" if why else ""))
            if why:
                errs.append(f"{fl.nodes[s]['name']} -> {fl.nodes[d]['name']}: {why}")

    with ThreadPoolExecutor(a.streams) as ex:
        list(ex.map(one, order))
    if errs:
        die(f"PLACE {a.name}: {len(errs)} streams failed: {errs[:3]}")
    for i, (t, drop, a3, am) in sorted(idx.items()):
        x3, mx = rec["base"], (rec.get("mx") or "")
        idx_jobs = [(f"{x3}/index.tp{t}.x3.json", f"index.tp{t}.x3.json", a3)]
        if mx and am:
            idx_jobs.append((f"{mx}/index.tp{t}.mx4.json", f"index.tp{t}.mx4.json", am))
        for base_idx, out_idx, add in idx_jobs:
            # the index is written under the placement's folder; its base is under parts/ (one root above both)
            root = os.path.dirname(src[i].root)
            rc, r, err = recv(fl.node(i, pl, ""), ["pxindex", root, f"{PARTS_DIR}/{base_idx}", f"{PLACE_DIR}/{a.name}/{out_idx}"],
                              input_text=json.dumps({"drop": drop, "add": add}), timeout=300)
            if rc != 0 or not r or not r.get("ok"):
                die(f"{fl.nodes[i]['name']}: {out_idx}: {err or r}")
            log(f"PLACE {fl.nodes[i]['name']} {out_idx}: {r['keys']} keys ({r['dropped']} out, {r['added']} in)")
    # the map, then PLACE.json last: a node with it holds the placement
    for i in ids:
        rc, lst, err = recv(dst[i], ["list", dst[i].root], timeout=60)
        files = [x for x in (lst or []) if ".part." not in x[0] and not x[0].endswith(".keep")]
        role = pl[i]
        pj = json.dumps({"name": a.name, "map_sha256": rec["map_sha256"], "base": rec["base"], "mx": rec["mx"], "role": role["role"],
                         **({"rank": role["rank"]} if "rank" in role else {"slot": role["slot"]}), "files": files + [["map.bin", len(mb)]],
                         "made_unix": int(time.time())}, indent=1).encode()
        body = b""
        keep = "pex/.keep" if role["role"] == "pendant" else "place/.keep"      # the folder k31ctl.sh mounts, even with nothing in it
        for rel, data in ((keep, b""), ("map.bin", mb), ("PLACE.json", pj)):
            body += (json.dumps({"rel": rel, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}) + "\n").encode() + data
        body += b"\n"
        p = subprocess.run(wrecv_argv(dst[i], ["putmany", dst[i].root, tag]), input=body, capture_output=True, timeout=120)
        oks = sum(1 for ln in p.stdout.decode().splitlines() if '"ok": true' in ln)
        if p.returncode != 0 or oks != 3:
            die(f"{fl.nodes[i]['name']}: map.bin / PLACE.json: {p.stderr.decode()[-200:]}")
    chk = place_check(a, fl, a.name, quiet=True)
    log(f"PLACE {a.name}: {'OK' if chk['ok'] else 'FAILED'} on {len(ids)} nodes, {done['files']} files in {time.time() - t0:.0f} s"
        + ("" if chk["ok"] else f" {chk['nodes']}"))
    return 0 if chk["ok"] else 1


def main():
    home = os.path.expanduser("~")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/d" if os.path.isdir("/d/weights") else os.path.join(home, "expertatlas", "kimi31"))
    ap.add_argument("--topology")
    ap.add_argument("--local-node", dest="local_node", type=int, default=None)
    ap.add_argument("--lock", default="/run/k31/ctl.lock")
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("source")
    ss = s.add_subparsers(dest="sub", required=True)
    x = ss.add_parser("add")
    x.add_argument("name")
    x.add_argument("path")
    x.add_argument("--threads", type=int, default=6)
    x.set_defaults(fn=cmd_source_add)
    x = ss.add_parser("auto")
    x.set_defaults(fn=cmd_source_auto)
    x = ss.add_parser("content")
    x.set_defaults(fn=cmd_source_content)
    x = ss.add_parser("check")
    x.add_argument("name")
    x.add_argument("--sha", action="store_true")
    x.set_defaults(fn=cmd_source_check)
    for name, fn in (("plan", cmd_plan), ("make", cmd_make)):
        x = sp.add_parser(name)
        x.add_argument("set", help="base,ne5,head6,dspark,experts | a request .json or its JSON | a job ID")
        x.add_argument("--map", help="the experts' map (a registered source)")
        x.add_argument("--format", choices=["mxfp4", "arq"] + list(XK) + [DUAL, DUAL_ARQ], help="the experts' format (default mxfp4; exl3-K from an exl3 source; arq from an arq source; exl3-3+mxfp4 / exl3-3+arq: both)")
        x.add_argument("--source", action="append", help="ROLE=NAME (original, ne, dspark, exl3, arq)")
        x.set_defaults(fn=fn)
        if name == "plan":
            x.add_argument("--json", action="store_true")
            continue
        x.add_argument("--layers")
        x.add_argument("--nodes")
        x.add_argument("--label", help="(2026-12-03) the experts part's display name (default: the one it had)")
        x.add_argument("--tp-gb", dest="tp_gb", type=float, default=8.7, help="(2026-12-03) EXL3-3 + MXFP4: the first table's MXFP4 GB a TP rank")
        x.add_argument("--pendant-gb", dest="pendant_gb", type=float, default=3.0, help="(2026-12-03) ... and a Pendant")
        x.add_argument("--budget", type=float, default=48.0, help="GB staged on the head at most")
        x.add_argument("--pack-jobs", dest="pack_jobs", type=int, default=8)
        x.add_argument("--x-jobs", dest="x_jobs", type=int, default=1, help="EXL3: layers at once (the source read one file at a time)")
        x.add_argument("--rank-jobs", dest="rank_jobs", type=int, default=4, help="ranks' own steps at once (the base is cut for all in one read)")
        x.add_argument("--streams", type=int, default=16, help="remote ssh streams at once (one a node)")
        x.add_argument("--no-verify", dest="no_verify", action="store_true", help="not even the names-and-sizes check at the end")
        x.add_argument("--no-space-check", dest="no_space_check", action="store_true")
    x = sp.add_parser("verify")
    x.add_argument("part")
    x.add_argument("--nodes")
    x.add_argument("--quick", action="store_true", help="names and sizes only (as at the end of a make), no reading")
    x.set_defaults(fn=cmd_verify)
    x = sp.add_parser("check")
    x.add_argument("--experts", default="")
    x.add_argument("--arq", default="")
    x.add_argument("--non-expert", dest="non_expert", default="bf16")
    x.add_argument("--head", default="bf16")
    x.add_argument("--dspark", default="0")
    x.set_defaults(fn=cmd_check)
    x = sp.add_parser("adopt")
    x.add_argument("id")
    x.add_argument("--confirm", required=True)
    x.set_defaults(fn=cmd_adopt)
    x = sp.add_parser("status")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_status)
    x = sp.add_parser("nodes")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_nodes)
    x = sp.add_parser("stop")
    x.add_argument("id")
    x.set_defaults(fn=cmd_stop)
    x = sp.add_parser("combo", help="(2026-12-03) the experts combinations: k31_mix.py combo make | label | list")
    x.add_argument("rest", nargs=argparse.REMAINDER)
    x.set_defaults(fn=cmd_combo)
    x = sp.add_parser("label")
    x.add_argument("part")
    x.add_argument("text", help="the display name (\"\" takes it away)")
    x.set_defaults(fn=cmd_label)
    x = sp.add_parser("place", help="(2026-12-04) a placement's files on the nodes: place build NAME | place check NAME")
    ps = x.add_subparsers(dest="sub", required=True)
    y = ps.add_parser("build")
    y.add_argument("name")
    y.add_argument("--arq", action="store_true", help="build ARQ overlay files (place_arq / pex_arq / PLACE_ARQ.json) for this placement")
    y.add_argument("--arq-part", dest="arq_part", default="")
    y.add_argument("--streams", type=int, default=8, help="streams (ssh A extract | ssh B putmany) at once")
    y.add_argument("--force", action="store_true", help="again, even when every node holds it")
    y.add_argument("--caller-holds-lock", dest="caller_holds_lock", action="store_true", help="k31ctl holds the common lock")
    y.set_defaults(fn=cmd_place)
    y = ps.add_parser("check")
    y.add_argument("name")
    y.add_argument("--arq", action="store_true")
    y.add_argument("--arq-part", dest="arq_part", default="")
    y.set_defaults(fn=cmd_place)
    x = sp.add_parser("remove")
    x.add_argument("part")
    x.add_argument("--confirm", required=True)
    x.set_defaults(fn=cmd_remove)
    a = ap.parse_args()
    a.topology = a.topology or os.path.join(a.data, "conf", "topology.yaml")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    try:
        sys.exit(a.fn(a) or 0)
    except ValueError as ex:
        die(str(ex))


if __name__ == "__main__":
    main()
