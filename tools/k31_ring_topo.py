#!/usr/bin/env python3
"""4-node switchless TP4 Ring (`ring4` / `auto` / `full`) cabling probe & validator for Kimi K3.1.

Modeled on GLM-5.3's `tools/topology.py` (`RING.md` / `RING.ja.md`):
- Supports both LLDP (`lldpctl -f keyvalue`) and IPv4 subnet-based cable tracing (when `lldpd` is absent).
- Validates dual-half ConnectX-7 links (`rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1`), crossed ports (`p0 <-> p1`),
  IPv4 RoCE v2 GIDs on all 4 halves, closed 4-node cycle, and zero shared CX7 subnets between opposite nodes `(0,2)` & `(1,3)`.
- Under `want="auto"`, distinguishes switched (`full`) vs switchless 4-node ring (`ring4`), automatically sorting the 4 TP
  nodes into physical ring order while keeping Rank 0 (`head`) fixed, and never silently falling back on broken cabling.
"""

import argparse
import ipaddress
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time

CX7_SPECS = (
    ("p0", 0, "enp1s0f0np0",   "rocep1s0f0"),
    ("p0", 1, "enP2p1s0f0np0", "roceP2p1s0f0"),
    ("p1", 0, "enp1s0f1np1",   "rocep1s0f1"),
    ("p1", 1, "enP2p1s0f1np1", "roceP2p1s0f1"),
)
CX7_NET_RE = re.compile(r"^en[pP].*s0f([01])np[01]$")

REMOTE_PROBE_SH = r"""
MGMT_IP="$1"
echo "HOST $(hostname 2>/dev/null || echo -)"
mif=$(ip -4 -o addr show 2>/dev/null | awk -v want="$MGMT_IP" '{split($4,a,"/"); if (a[1]==want) {print $2; exit}}')
if [ -z "$mif" ]; then
  mif=$(ip route show default 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}')
fi
echo "MGMT_IF ${mif:--}"
fenced="-"
for fp in "$HOME/fenced-nccl/libnccl.so.2.30.7" "$HOME/nccl-fenced/libnccl.so.2.30.7" "/opt/nccl-fenced/libnccl.so.2.30.7" "/opt/nccl-fenced/libnccl.so.2"; do
  if [ -r "$fp" ]; then fenced="$fp"; break; fi
done
echo "FENCED $fenced"
for spec in "0 0 enp1s0f0np0 rocep1s0f0" "0 1 enP2p1s0f0np0 roceP2p1s0f0" "1 0 enp1s0f1np1 rocep1s0f1" "1 1 enP2p1s0f1np1 roceP2p1s0f1"; do
  set -- $spec
  pt=$1; h=$2; ifn=$3; dev=$4
  car=$(cat /sys/class/net/$ifn/carrier 2>/dev/null || echo 0)
  op=$(cat /sys/class/net/$ifn/operstate 2>/dev/null || echo down)
  sp=$(cat /sys/class/net/$ifn/speed 2>/dev/null || echo -1)
  cidr=$(ip -4 -o addr show dev $ifn 2>/dev/null | awk '{print $4}' | head -1)
  mac=$(cat /sys/class/net/$ifn/address 2>/dev/null || echo -)
  rst=$(cat /sys/class/infiniband/$dev/ports/1/state 2>/dev/null | awk '{print $2}')
  gid=-
  for g in /sys/class/infiniband/$dev/ports/1/gid_attrs/types/*; do
    t=$(cat "$g" 2>/dev/null) || continue
    [ "$t" = "RoCE v2" ] || continue
    i=${g##*/}
    case $(cat "/sys/class/infiniband/$dev/ports/1/gids/$i" 2>/dev/null) in
      0000:0000:0000:0000:0000:ffff:*) gid=$i ;;
    esac
  done
  echo "HALF p$pt $h $ifn $dev $car $op $sp ${cidr:--} ${mac:--} ${rst:--} $gid"
done
if command -v lldpctl >/dev/null 2>&1; then
  lldpctl -f keyvalue 2>/dev/null | awk '/^lldp\.en[pP].*s0f[01]np[01]\.(chassis\.name|port\.descr|port\.id\.value)=/{print "LLDP " $0}'
fi
"""


def subnet_key(addr, prefix):
    if not addr or not prefix:
        return ""
    try:
        net = ipaddress.IPv4Network(f"{addr}/{int(prefix)}", strict=False)
        return f"{net.network_address}/{net.prefixlen}"
    except Exception:
        return ""


def port_of_ifname(ifn):
    m = CX7_NET_RE.match(ifn or "")
    return f"p{m.group(1)}" if m else ""


def parse_probe_output(txt):
    host = ""
    mgmt_if = ""
    fenced = ""
    halves = []
    lldp_raw = {}
    for raw in (txt or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("HOST "):
            host = line[5:].strip()
            if host == "-":
                host = ""
        elif line.startswith("MGMT_IF "):
            v = line[8:].strip()
            mgmt_if = "" if v == "-" else v
        elif line.startswith("FENCED "):
            v = line[7:].strip()
            fenced = "" if v == "-" else v
        elif line.startswith("HALF "):
            f = line.split()
            if len(f) != 12:
                continue
            _, pt, h_s, ifn, dev, car_s, op, sp_s, cidr, mac, rst, gid_s = f
            addr, pref = "", 0
            if cidr != "-" and "/" in cidr:
                a_s, p_s = cidr.split("/", 1)
                addr = a_s
                pref = int(p_s) if p_s.isdigit() else 0
            elif cidr != "-":
                addr = cidr
                pref = 24
            up = (car_s == "1" or op == "up") and rst == "ACTIVE"
            halves.append({
                "port": pt,
                "half": int(h_s),
                "net": ifn,
                "dev": dev,
                "carrier": car_s == "1",
                "operstate": op,
                "speed": int(sp_s) if sp_s.lstrip("-").isdigit() else -1,
                "addr": addr,
                "prefix": pref,
                "subnet": subnet_key(addr, pref),
                "mac": "" if mac == "-" else mac,
                "rdma": "" if rst == "-" else rst,
                "gid": int(gid_s) if gid_s.isdigit() else None,
                "up": up,
                "peer": None,
            })
        elif line.startswith("LLDP lldp."):
            kv = line[5:]
            if "=" not in kv:
                continue
            k, v = kv.split("=", 1)
            parts = k.split(".")
            if len(parts) < 4:
                continue
            ifn = parts[1]
            rest = ".".join(parts[2:])
            # An interface on DGX Spark can report its own sibling PCIe half via internal loopback LLDP;
            # keep external peers separately and filter self-chassis later once `host` is known.
            lldp_raw.setdefault(ifn, []).append((rest, v.strip()))

    # Reconstruct LLDP peers per CX7 netdev, ignoring self-loopback entries (`chassis.name == host`)
    for h in halves:
        evs = lldp_raw.get(h["net"]) or []
        if not evs:
            continue
        # Group consecutive chassis.name / port.descr pairs
        recs = []
        cur = {}
        for k, v in evs:
            if k == "chassis.name":
                if cur.get("name"):
                    recs.append(cur)
                    cur = {}
                cur["name"] = v
            elif k in ("port.descr", "port.id.value") and "pdescr" not in cur:
                cur["pdescr"] = v
        if cur:
            recs.append(cur)
        ext = [r for r in recs if r.get("name") and r.get("name") != host]
        if not ext:
            continue
        chosen = ext[0]
        p_port = port_of_ifname(chosen.get("pdescr", ""))
        h["peer"] = {
            "kind": "gb10" if p_port else "switch",
            "name": chosen["name"],
            "port": p_port or chosen.get("pdescr", ""),
        }

    return {
        "access": "ok" if halves else "ssh",
        "host": host,
        "mgmt_if": mgmt_if,
        "fenced_nccl": fenced,
        "halves": halves,
    }


def probe_tp4_nodes(tp_ids, nodes_meta, ssh_base=None, timeout=12):
    """Probe 4 TP nodes in parallel over SSH; returns {nid: parsed_probe_dict}."""
    base = list(ssh_base) if ssh_base else ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    out = {}
    lock = threading.Lock()

    def one(nid):
        addr = nodes_meta[nid]["addr"]
        cmd = base + [addr, f"bash -c {shlex.quote(REMOTE_PROBE_SH)} bash {shlex.quote(addr)}"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            pr = parse_probe_output(r.stdout) if r.returncode == 0 else {"access": "ssh", "host": "", "mgmt_if": "", "fenced_nccl": "", "halves": []}
        except Exception:
            pr = {"access": "ssh", "host": "", "mgmt_if": "", "fenced_nccl": "", "halves": []}
        with lock:
            out[nid] = pr

    ths = [threading.Thread(target=one, args=(nid,), daemon=True) for nid in tp_ids]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return out


def analyze_tp4_probes(tp_ids, nodes_meta, probes, want="auto"):
    """Analyze 4 TP nodes' CX7 cabling (`want` in {'auto', 'full', 'ring4'}).

    Returns a dict with:
      ok: bool
      mode: 'full' | 'ring4' | None
      verdict: 'switch' | 'ring4' | 'conflict' | 'broken' | 'none'
      why: str (empty when ok)
      order: [nid0, nid1, nid2, nid3] (in ring order when mode == 'ring4', keeping tp_ids[0] at rank 0)
      hca: comma-separated RDMA devices
      ring_ifnames: list of CX7 netdevs active in ring4
      mgmt_if: {nid: ifname}
      fenced_nccl: {nid: path}
      facing_ip: {'src->dst': dst_cx7_ipv4} for adjacent ring4 neighbors
      links: list of 4 ring4 link dicts
      problems: list of structured problem dicts
    """
    want = (want or "auto").strip().lower()
    if want == "ring":
        want = "ring4"
    tp_ids = list(tp_ids)
    probs = []

    def nm(nid):
        return (nodes_meta.get(nid) or {}).get("name") or f"node-{nid}"

    def problem(what, nid, msg, fix, **extra):
        probs.append(dict({"what": what, "node": nid, "msg": msg, "fix": fix}, **extra))

    mgmt_if = {nid: (probes.get(nid) or {}).get("mgmt_if") or "" for nid in tp_ids}
    fenced_nccl = {nid: (probes.get(nid) or {}).get("fenced_nccl") or "" for nid in tp_ids}
    res = {
        "ok": False,
        "want": want,
        "mode": None,
        "verdict": "none",
        "why": "",
        "order": list(tp_ids),
        "hca": "",
        "ring_ifnames": [],
        "mgmt_if": mgmt_if,
        "fenced_nccl": fenced_nccl,
        "facing_ip": {},
        "links": [],
        "opposite": [],
        "problems": probs,
    }

    if len(tp_ids) != 4 or len(set(tp_ids)) != 4:
        res["why"] = f"TP4 リング判定には異なる 4 台の TP ノードが必要です（現在: {tp_ids}）"
        return res

    ok_ids = [nid for nid in tp_ids if (probes.get(nid) or {}).get("access") == "ok"]
    for nid in tp_ids:
        if nid not in ok_ids:
            problem("ssh", nid, f"{nm(nid)} に SSH で接続できません", f"{nm(nid)} の電源と管理 LAN ({nodes_meta[nid]['addr']}) を確認")

    if want == "full":
        res.update(ok=(len(ok_ids) == 4), mode="full", verdict="switch", why="" if len(ok_ids) == 4 else probs[0]["msg"])
        return res

    def up_halves(nid):
        return [h for h in (probes.get(nid) or {}).get("halves", []) if h["up"] and h["addr"] and h["gid"] is not None]

    # Map hostname / configured node name -> nid for LLDP neighbor resolution
    id_by_name = {}
    for nid in tp_ids:
        id_by_name[nm(nid)] = nid
        id_by_name[nm(nid).split(".")[0]] = nid
        ph = (probes.get(nid) or {}).get("host") or ""
        if ph:
            id_by_name[ph] = nid
            id_by_name[ph.split(".")[0]] = nid

    holders = {}
    for nid in ok_ids:
        for h in up_halves(nid):
            if h["subnet"]:
                holders.setdefault(h["subnet"], set()).add(nid)

    lldp_gb = any(
        h.get("peer") and h["peer"]["kind"] == "gb10" and id_by_name.get(h["peer"]["name"].split(".")[0]) in tp_ids
        for nid in ok_ids for h in (probes[nid].get("halves") or [])
    )
    lldp_sw = any(
        h.get("peer") and h["peer"]["kind"] == "switch"
        for nid in ok_ids for h in (probes[nid].get("halves") or [])
    )
    wide_subs = sorted(s for s, hs in holders.items() if len(hs) >= 3)
    # Only count 2-node subnets where BOTH nodes are in `tp_ids` (ignores a Pendant cable on p0 whose other end is not in tp_ids!)
    pair_subs = sorted(s for s, hs in holders.items() if len(hs) == 2)

    # Auto-detect switched full topology: >= 3 TP4 nodes share a common subnet, no TP-to-TP GB10 direct LLDP, and no 2-TP-node cable subnets
    if want == "auto" and len(ok_ids) == 4 and not lldp_gb and (lldp_sw or (wide_subs and not pair_subs)):
        res.update(ok=True, mode="full", verdict="switch", why="")
        return res

    if len(ok_ids) < 4:
        res.update(verdict="broken", why=probs[0]["msg"])
        return res

    # Ring walk starting at head = tp_ids[0], port p0
    def get_half(nid, port, half):
        return next((h for h in probes[nid]["halves"] if h["port"] == port and h["half"] == half), None)

    def find_nb(nid, port):
        hs = [h for h in probes[nid]["halves"] if h["port"] == port]
        for h in hs:
            pr = h.get("peer")
            if pr and pr["kind"] == "gb10":
                pid = id_by_name.get(pr["name"]) or id_by_name.get(pr["name"].split(".")[0])
                if pid in tp_ids and pid != nid:
                    return {"nid": pid, "port": pr["port"], "via": "lldp"}
        for h in hs:
            if h["up"] and h["subnet"] and not h.get("peer"):
                others = holders.get(h["subnet"], set()) - {nid}
                if len(others) == 1:
                    pid = next(iter(others))
                    yh = next((x for x in up_halves(pid) if x["subnet"] == h["subnet"]), None)
                    if yh:
                        return {"nid": pid, "port": yh["port"], "via": "subnet"}
        return None

    def check_link(a_id, pa, b_id, pb, via):
        lanes, subs = [], []
        addrs_a, addrs_b, gids_a, gids_b, devs_a, devs_b = [], [], [], [], [], []
        for hh in (0, 1):
            ha = get_half(a_id, pa, hh)
            hb = get_half(b_id, pb, hh)
            sa = ha["subnet"] if ha else ""
            sb = hb["subnet"] if hb else ""
            ok_a = bool(ha and ha["up"] and ha["addr"] and ha["gid"] is not None and sa)
            ok_b = bool(hb and hb["up"] and hb["addr"] and hb["gid"] is not None and sb)
            good = ok_a and ok_b and (sa == sb)
            lanes.append(good)
            subs.append(sa or sb)
            addrs_a.append(ha["addr"] if ha else "")
            addrs_b.append(hb["addr"] if hb else "")
            gids_a.append(ha["gid"] if ha else None)
            gids_b.append(hb["gid"] if hb else None)
            devs_a.append(ha["dev"] if ha else "")
            devs_b.append(hb["dev"] if hb else "")
            if not good:
                if not ok_a or not ok_b:
                    bad_side = f"{nm(a_id)} {pa}.{hh}" if not ok_a else f"{nm(b_id)} {pb}.{hh}"
                    problem("half", a_id,
                            f"リング線 {nm(a_id)} {pa}.{hh} ↔ {nm(b_id)} {pb}.{hh}: {bad_side} が DOWN または IPv4 RoCE v2 GID 未設定です",
                            f"ケーブルと両端の /24 IPv4 アドレス設定（MTU 9000）を確認してください",
                            port=pa, half=hh, other=b_id)
                else:
                    problem("half", a_id,
                            f"リング線 {nm(a_id)} {pa}.{hh} ({sa}) ↔ {nm(b_id)} {pb}.{hh} ({sb}): 両端のサブネットが一致していません",
                            f"同じリンクの半分 {hh} には両端で同一の /24 サブネットを割り当ててください",
                            port=pa, half=hh, subnet=sa, other=b_id)
        return {
            "a": a_id, "b": b_id, "pa": pa, "pb": pb,
            "lanes": lanes, "subnets": subs, "crossed": pa != pb, "via": via,
            "addrs_a": addrs_a, "addrs_b": addrs_b,
            "gids_a": gids_a, "gids_b": gids_b,
            "devs_a": devs_a, "devs_b": devs_b,
        }

    head = tp_ids[0]
    order = [head]
    links = []
    closed = False
    opens = []

    cur, port = head, "p0"
    for _ in range(8):
        nb = find_nb(cur, port)
        if not nb:
            opens.append((cur, port))
            break
        nx = nb["nid"]
        links.append(check_link(cur, port, nx, nb["port"], nb["via"]))
        if nx == head:
            closed = True
            break
        if nx in order:
            break
        order.append(nx)
        cur = nx
        port = "p0" if nb["port"] == "p1" else "p1"

    if not closed:
        cur, port, back = head, "p1", []
        for _ in range(8):
            nb = find_nb(cur, port)
            if not nb:
                if cur != head or not links:
                    opens.append((cur, port))
                break
            nx = nb["nid"]
            if len(order) > 1 and nx == order[-1]:
                links.append(check_link(cur, port, nx, nb["port"], nb["via"]))
                closed = True
                break
            if nx in order:
                break
            links.append(check_link(cur, port, nx, nb["port"], nb["via"]))
            back.append(nx)
            cur = nx
            port = "p0" if nb["port"] == "p1" else "p1"
        order += back[::-1]

    for c_nid, c_pt in opens:
        problem("open", c_nid, f"{nm(c_nid)} {c_pt}: リング対向の TP ノードが見つかりません（リングが開いています）",
                f"{nm(c_nid)} {c_pt} のケーブル接続・IPv4 設定・lldpd を確認してください", port=c_pt)

    # Note: uncrossed links (p0<->p0 or p1<->p1) are normalized automatically via per-rank NCCL_TOPO_FILE port swap
    # (port_swap[nid] = True whenever node nid's outgoing clockwise ring link uses p1 instead of p0).

    if len(order) == 4 and closed:
        for x, y in ((order[0], order[2]), (order[1], order[3])):
            sx = {h["subnet"] for h in probes[x]["halves"] if h["subnet"]}
            sy = {h["subnet"] for h in probes[y]["halves"] if h["subnet"]}
            shared = sorted(sx & sy)
            res["opposite"].append({"a": x, "b": y, "shared": shared})
            for s in shared:
                problem("opposite", x,
                        f"向かいどうしのノード {nm(x)} と {nm(y)} がサブネット {s} を共有しています",
                        f"4 本のリング線 × 2 半分（計 8 サブネット）にはそれぞれ独立した /24 を割り当ててください",
                        subnet=s, other=y)

    for nid in tp_ids:
        if not mgmt_if.get(nid):
            problem("mgmt", nid, f"{nm(nid)}: 管理アドレス {nodes_meta[nid]['addr']} を持つ管理 LAN インターフェースが見つかりません",
                    f"topology.yaml の addr ({nodes_meta[nid]['addr']}) を確認してください")

    mixed = lldp_gb and len(holders) == 1
    if mixed:
        only_sub = next(iter(holders))
        res.update(verdict="conflict",
                   why=f"LLDP は直結リング配線を示していますが、全ノードのアドレスが単一サブネット {only_sub} にあります（線・半分ごとに独立した /24 を設定してください）")
        return res

    # If explicitly TOPOLOGY=ring4, check whether configured tp_ids order matches physical ring order (or its reverse)
    if closed and len(order) == 4 and want == "ring4":
        rev_order = [order[0], order[3], order[2], order[1]]
        if order != tp_ids and rev_order == tp_ids:
            # Walked p0 first, while user listed p1 direction first: reverse link walk to match user's valid ring order!
            order = rev_order
            links = [
                {
                    "a": lk["b"], "b": lk["a"], "pa": lk["pb"], "pb": lk["pa"],
                    "lanes": lk["lanes"], "subnets": lk["subnets"], "crossed": lk["crossed"], "via": lk["via"],
                    "addrs_a": lk["addrs_b"], "addrs_b": lk["addrs_a"],
                    "gids_a": lk["gids_b"], "gids_b": lk["gids_a"],
                    "devs_a": lk["devs_b"], "devs_b": lk["devs_a"],
                }
                for lk in reversed(links)
            ]
        elif order != tp_ids:
            exp_names = " -> ".join(nm(x) for x in order)
            cur_names = " -> ".join(nm(x) for x in tp_ids)
            problem("order", head,
                    f"TOPOLOGY=ring4 のノード順 ({cur_names}) が物理リング配線順 ({exp_names}) と一致していません",
                    f"roles.tp_nodes をリング順 \"{ ' '.join(map(str, order)) }\" に並べるか、TOPOLOGY=auto を使用してください")

    full_order = order + [x for x in tp_ids if x not in order]
    res.update(order=full_order, links=links)

    if closed and len(order) == 4 and not probs:
        hcas = [dev for _, _, _, dev in CX7_SPECS]
        ifns = [ifn for _, _, ifn, _ in CX7_SPECS]
        facing = {}
        port_swap = {}
        for lk in links:
            a_id, b_id = lk["a"], lk["b"]
            port_swap[a_id] = (lk["pa"] == "p1")
            if lk["addrs_b"][0]:
                facing[f"{a_id}->{b_id}"] = lk["addrs_b"][0]
            if lk["addrs_a"][0]:
                facing[f"{b_id}->{a_id}"] = lk["addrs_a"][0]
        res.update(
            ok=True,
            mode="ring4",
            verdict="ring4",
            why="",
            order=order,
            hca=",".join(hcas),
            ring_ifnames=ifns,
            facing_ip=facing,
            port_swap=port_swap,
        )
    else:
        res["verdict"] = "broken"
        res["why"] = probs[0]["msg"] if probs else f"4 台の閉じたリングを検出できませんでした（検出数: {len(order)}/4）"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Probe & validate 4-node switchless TP4 ring vs switch topology.")
    ap.add_argument("--topo", default="", help="Path to topology.yaml (defaults to $K31_DATA/conf/topology.yaml)")
    ap.add_argument("--want", default="auto", choices=("auto", "full", "ring4"), help="Desired topology mode")
    ap.add_argument("--nodes", default="", help="Space/comma-separated 4 TP node IDs (defaults to first 4 TP nodes)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args(argv)

    data_dir = os.environ.get("K31_DATA") or os.path.expanduser("~/expertatlas/kimi31")
    tpath = args.topo or os.path.join(data_dir, "conf", "topology.yaml")
    import yaml
    raw = yaml.safe_load(open(tpath))
    nodes_meta = {int(x["id"]): {"id": int(x["id"]), "name": str(x["name"]), "addr": str(x["addr"])} for x in raw["nodes"]}
    if args.nodes:
        tp_ids = [int(x) for x in re.findall(r"[0-9]+", args.nodes)]
    else:
        ro = str((raw.get("roles") or {}).get("tp_nodes") or "").split()
        tp_ids = [int(x) for x in ro[:4]] if ro else [int(raw["head"])] + [i for i in nodes_meta if i != int(raw["head"])][:3]

    ssh_cfg = os.environ.get("K31_SSH_CONFIG") or os.path.join(data_dir, "conf", "ssh", "config")
    ssh_base = ["ssh", "-n", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else None
    t0 = time.monotonic()
    probes = probe_tp4_nodes(tp_ids, nodes_meta, ssh_base=ssh_base)
    res = analyze_tp4_probes(tp_ids, nodes_meta, probes, want=args.want)
    res["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        nms = " -> ".join(nodes_meta[i]["name"] for i in res["order"] if i in nodes_meta)
        if res["ok"]:
            print(f"OK: mode={res['mode']} verdict={res['verdict']} order=[{nms}] ({res['elapsed_ms']} ms)")
            if res["mode"] == "ring4":
                print(f"  HCA={res['hca']}")
                sw_nodes = [nodes_meta[k]["name"] for k, v in (res.get("port_swap") or {}).items() if v and k in nodes_meta]
                if sw_nodes:
                    print(f"  NCCL_TOPO_FILE port-swap ranks: {', '.join(sw_nodes)}")
                for lk in res["links"]:
                    a_nm, b_nm = nodes_meta[lk["a"]]["name"], nodes_meta[lk["b"]]["name"]
                    print(f"  link {a_nm} {lk['pa']} <-> {b_nm} {lk['pb']}: {', '.join(lk['subnets'])}")
        else:
            print(f"NG: verdict={res['verdict']} — {res['why']}", file=sys.stderr)
            for p in res["problems"]:
                print(f"  * {p['msg']} (対処: {p['fix']})", file=sys.stderr)
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
