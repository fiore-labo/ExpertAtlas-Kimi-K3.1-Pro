#!/usr/bin/env python3
"""k31_place.py
a placement of the experts (which go to
the Pendants) for a target share of the picks the Pendants take.

The share of a layer = the scores of its experts on the Pendants / the scores of the layer (a score: the counts, a decode row
0.7 and a prompt row 0.3, as k31_mix.scores and the front's expert最適化); the share of a placement = the mean of its
layers. Every Pendant keeps as many experts a layer as the parts' map gives it (its memory), and an expert moves only between
the TP and a Pendant against the parts' map (never from a Pendant to another): the parts hold every expert as the same 8
slices on either side, so a placement needs no cut, only the slices of the moved experts copied (k31_weights.py place build).

  k31_place.py [--data DIR] make --combo ID --target PCT [--usage FILE ...] [--name NAME] [--label TEXT] [--note TEXT]
      a placement of the combination's two parts (weights/placements/NAME.json + .map) and its first table of 3 / 4 bits
      (weights/mixes/, "placement": NAME; as many MXFP4 on each place as the combination's first table, chosen as the
      front chooses them, so a start with it and an expert最適化 at once change nothing)
  k31_place.py [--data DIR] list | show NAME
As a module: read_map, write_map, compute (the front uses it with the counts since its start)."""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

E, NL, LAYERS = 896, 93, 92
NM = LAYERS * E
MAGIC = b"PEXMAP1\0"
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")      # as the front's (k31_panel.NAME_RE)


def die(msg):
    print(f"k31_place: {msg}", file=sys.stderr)
    sys.exit(1)


def read_map(path):
    """-> (n_pex, homes, own [93][896]: -1 = TP, p = Pendant slot p)"""
    b = open(path, "rb").read()
    if b[:8] != MAGIC:
        raise ValueError(f"{path} is not a map (PEXMAP1)")
    n = struct.unpack_from("<i", b, 8)[0]
    homes = list(struct.unpack_from(f"<{n}i", b, 12))
    o = 12 + 4 * n
    if len(b) != o + NL * E:
        raise ValueError(f"{path}: {len(b)} bytes")
    own = struct.unpack_from(f"<{NL * E}b", b, o)
    return n, homes, [list(own[L * E:(L + 1) * E]) for L in range(NL)]


def map_bytes(n, homes, own):
    return MAGIC + struct.pack("<i", n) + struct.pack(f"<{n}i", *homes) + b"".join(struct.pack(f"<{E}b", *own[L]) for L in range(NL))


def write_map(path, n, homes, own):
    b = map_bytes(n, homes, own)
    with open(path + ".tmp", "wb") as f:
        f.write(b)
    os.replace(path + ".tmp", path)
    return hashlib.sha256(b).hexdigest()


def shares(own, sc):
    """the Pendants' share of every layer 1..92 (None: a layer without scores)"""
    out = []
    for L in range(1, NL):
        o = L * E
        t = sum(sc[o:o + E])
        out.append(sum(sc[o + e] for e in range(E) if own[L][e] >= 0) / t if t > 0 else None)
    return out


def compute(base, cur, sc, target, npx):
    """base: the parts' map; cur: the placement to start from (the running one, else base); sc [93 * 896]
    (layer 0 empty); target 0..1. -> (own [93][896], stats). A layer: from cur's Pendant set, the TP's most scored against
    the Pendants' least (or the other way when it is above the target) while that brings the share nearer; then every
    expert that was on a Pendant in base stays on that Pendant, and the ones come from the TP fill the free places of
    their layer, the heaviest first to the Pendant with the least load (a layer waits for its slowest Pendant)."""
    own = [list(r) for r in base]
    st = {"layers": [], "moved_vs_cur": 0, "moved_vs_base": 0, "unreachable": 0, "reach_min": [], "reach_max": []}
    for L in range(1, NL):
        o = L * E
        s = [sc[o + e] for e in range(E)]
        tot = sum(s)
        S = set(e for e in range(E) if cur[L][e] >= 0)
        k = len(S)
        if tot <= 0 or not k:
            st["layers"].append({"L": L, "before": None, "after": None, "why": "no counts" if k else "no Pendant"})
            continue
        srt = sorted(s, reverse=True)
        st["reach_max"].append(sum(srt[:k]) / tot); st["reach_min"].append(sum(srt[E - k:]) / tot)
        share0 = share = sum(s[e] for e in S) / tot
        why, n = "reached", 0
        if share < target:
            tp = sorted((e for e in range(E) if e not in S), key=lambda e: (-s[e], e))
            px = sorted(S, key=lambda e: (s[e], e))
            for a, b in zip(tp, px):
                d = (s[a] - s[b]) / tot
                if d <= 0:
                    why = "limit"; break
                if share + d >= target:
                    if share + d - target < target - share:
                        S.discard(b); S.add(a); share += d; n += 1
                    break
                S.discard(b); S.add(a); share += d; n += 1
            else:
                why = "limit"
        elif share > target:
            tp = sorted((e for e in range(E) if e not in S), key=lambda e: (s[e], e))
            px = sorted(S, key=lambda e: (-s[e], e))
            for a, b in zip(tp, px):
                d = (s[b] - s[a]) / tot
                if d <= 0:
                    why = "limit"; break
                if share - d <= target:
                    if target - (share - d) < share - target:
                        S.discard(b); S.add(a); share -= d; n += 1
                    break
                S.discard(b); S.add(a); share -= d; n += 1
            else:
                why = "limit"
        # the nodes, against base
        free = [0] * npx
        load = [0.0] * npx
        for e in range(E):
            if base[L][e] >= 0:
                free[base[L][e]] += 1
        row = [-1] * E
        for e in S:
            if base[L][e] >= 0:
                row[e] = base[L][e]; free[base[L][e]] -= 1; load[base[L][e]] += s[e]
        for e in sorted((e for e in S if base[L][e] < 0), key=lambda e: (-s[e], e)):
            p = min((q for q in range(npx) if free[q] > 0), key=lambda q: (load[q], q))
            row[e] = p; free[p] -= 1; load[p] += s[e]
        own[L] = row
        st["moved_vs_cur"] += n
        st["moved_vs_base"] += sum(1 for e in range(E) if (row[e] >= 0) != (base[L][e] >= 0))
        mean = sum(load) / npx
        st["layers"].append({"L": L, "before": share0, "after": share, "why": why, "balance": (max(load) / mean) if mean > 0 else None})
        if why == "limit" and abs(share - target) > 0.005:
            st["unreachable"] += 1
    a = [x["after"] for x in st["layers"] if x["after"] is not None]
    b = [x["before"] for x in st["layers"] if x["before"] is not None]
    bal = [x["balance"] for x in st["layers"] if x.get("balance")]
    st["share"] = {"before": sum(b) / len(b) if b else None, "after": sum(a) / len(a) if a else None,
                   "after_min": min(a) if a else None, "after_max": max(a) if a else None}
    st["balance_mean"] = sum(bal) / len(bal) if bal else None
    st["balance_worst"] = max(bal) if bal else None
    return own, st


def arrivals(base, own, npx):
    """the experts each place gets against base: {"tp": [(L, e, from p)], p: [(L, e)]}"""
    out = {"tp": []}
    for p in range(npx):
        out[p] = []
    for L in range(1, NL):
        for e in range(E):
            b, n = base[L][e], own[L][e]
            if b == n:
                continue
            if b >= 0 and n >= 0:
                raise ValueError(f"L{L} expert {e}: Pendant {b} -> Pendant {n} (a placement moves between the TP and a Pendant only)")
            if n < 0:
                out["tp"].append((L, e, b))
            else:
                out[n].append((L, e))
    return out


# ---- the CLI (on the head: the weights tool's records) ----
def tools_dir():
    return os.path.dirname(os.path.abspath(__file__))


def mixmod():
    sys.path.insert(0, tools_dir())
    import k31_mix
    return k31_mix


def place_rec(data, name):
    for d in ("weights", "panel"):
        p = os.path.join(data, d, "placements", f"{name}.json")
        if os.path.exists(p):
            return json.load(open(p)), p
    return None, None


def first_table(data, M, rb, rm, own, npx, sc, like_rec, name, usage):
    """the placement's first table: as many MXFP4 on each place as the combination's first table, chosen by the front's
    rule (k31_panel.choose_bits, live) until it is its own answer; written with "placement": name and its counts"""
    sys.path.insert(0, tools_dir())
    import k31_panel
    place = [own[L][e] for L in range(1, NL) for e in range(E)]
    key = lambda i: "tp" if place[i] < 0 else f"p{place[i]}"
    left = {k: v["mx"] for k, v in like_rec["nodes"].items()}
    s = sc[E:]
    plain = bytearray(NM)
    for i in sorted(range(NM), key=lambda i: (-s[i], i)):
        if left.get(key(i), 0) > 0:
            left[key(i)] -= 1; plain[i] = 1
    cur = plain
    for _ in range(6):
        nxt = k31_panel.choose_bits(s, [4 if v else 3 for v in cur], place, True)
        if nxt == cur:
            break
        cur = nxt
    else:
        die("the first table does not settle (6 rounds)")
    u8 = bytearray(E) + cur
    tot = sum(s)
    share = sum(s[i] for i in range(NM) if cur[i]) / tot if tot else 0.0
    tname, trec = M.write_set(data, u8, rb["name"], rm["name"], {"kind": "placement", "placement": name, "from": [os.path.basename(f) for f in usage],
                                                               "decode": 0.7, "prompt": 0.3, "role": "first"}, None, round(share, 4),
                              own=own, npx=npx, extra={"placement": name})
    rows, dec, pre = M.usage_sum(usage)
    up = os.path.join(data, "weights", "mixes", f"{tname}.usage")
    if not os.path.exists(up):
        import base64
        M.write_json(up, {"format": "k31-usage", "version": 1, "name": "+".join(os.path.basename(f)[:-5] for f in usage), "kind": "set",
                          "mix": tname, "layers": [1, 92], "experts": E, "rows": rows,
                          "total": {"decode": base64.b64encode(struct.pack(f"<{92 * E}Q", *dec)).decode(),
                                    "prompt": base64.b64encode(struct.pack(f"<{92 * E}Q", *pre)).decode()}})
    return tname, share


def cmd_make(a):
    M = mixmod()
    cp = os.path.join(a.data, "weights", "combos", f"{a.combo}.json")
    try:
        combo = json.load(open(cp))
    except (OSError, ValueError):
        die(f"no combination {a.combo}")
    rb, rm = M.parts_of(a.data, combo["base"], combo["mx"])
    like, _ = M.set_rec(a.data, combo["first"])
    if not like:
        die(f"the combination's first table {combo['first']} is not there")
    if not 0 < a.target < 100:
        die("--target: a percentage (0-100)")
    npx, homes, base = read_map(os.path.join(a.data, "weights", "parts", combo["base"], "map.bin"))
    usage = a.usage or M.default_usage(a.data)
    sc = M.scores(usage, 0.7, 0.3)
    # --table-usage: the first table's 4 bit chosen by other counts than the placement
    tusage = a.table_usage or usage
    tsc = M.scores(tusage, 0.7, 0.3) if a.table_usage else sc
    own, st = compute(base, base, sc, a.target / 100.0, npx)
    arr = arrivals(base, own, npx)
    sha = hashlib.sha256(map_bytes(npx, homes, own)).hexdigest()
    name = a.name or f"place-{int(round(a.target))}-{sha[:8]}"
    if not NAME_RE.match(name):
        die(f"{name}: letters, digits, . _ - (64 at most)")
    d = os.path.join(a.data, "weights", "placements")
    os.makedirs(d, exist_ok=True)
    pj, pm = os.path.join(d, f"{name}.json"), os.path.join(d, f"{name}.map")
    if os.path.exists(pj) or os.path.exists(pm):
        if os.path.exists(pm) and hashlib.sha256(open(pm, "rb").read()).hexdigest() == sha:
            print(f"SAME {name} (already there)")
            return
        die(f"{name} is there with other contents")
    xb3, xbm = M.expert_bytes(rb), M.expert_bytes(rm)
    recv = {"tp_rank": int(round(len(arr["tp"]) * (xb3 + xbm) / 8))}
    for p in range(npx):
        recv[f"p{p}"] = int(round(len(arr[p]) * (xb3 + xbm)))
    tname, share4 = first_table(a.data, M, rb, rm, own, npx, tsc, like, name, tusage)
    write_map(pm, npx, homes, own)
    rec = {"schema": 1, "name": name, "kind": "placement", "label": M.label_check(a.label) if a.label else "", "note": a.note or "",
           "base": rb["name"], "mx": rm["name"], "aid": (rb.get("map") or {}).get("aid"), "combo": a.combo, "map_sha256": sha,
           "n_pex": npx, "homes": homes, "target": a.target,
           "share": {k: (round(v * 100, 2) if v is not None else None) for k, v in st["share"].items()},
           "reach": {"min": round(sum(st["reach_min"]) / len(st["reach_min"]) * 100, 2), "max": round(sum(st["reach_max"]) / len(st["reach_max"]) * 100, 2)},
           "unreachable": st["unreachable"], "moved": len(arr["tp"]) + sum(len(arr[p]) for p in range(npx)),
           "to_tp": len(arr["tp"]), "to_pendant": {f"p{p}": len(arr[p]) for p in range(npx)}, "recv_bytes": recv,
           "balance": {"mean": round(st["balance_mean"], 4), "worst": round(st["balance_worst"], 4)},
           "first": tname, "first_share4": round(share4 * 100, 2), "usage": [os.path.basename(f) for f in usage],
           **({"table_usage": [os.path.basename(f) for f in tusage]} if a.table_usage else {}),
           "made_by": "k31_place.py", "made_unix": int(time.time())}
    M.write_json(pj, rec)
    print(f"PLACEMENT {name}: Pendant share {rec['share']['before']} -> {rec['share']['after']} % (target {a.target}, layers "
          f"{rec['share']['after_min']}-{rec['share']['after_max']}), {rec['moved']} experts moved ({rec['to_tp']} to the TP), "
          f"{rec['unreachable']} layers short of it; a TP rank receives {recv['tp_rank'] / 1e9:.1f} GB, a Pendant "
          + "/".join(f"{recv[f'p{p}'] / 1e9:.1f}" for p in range(npx)) + f" GB; first table {tname} (4 bit picks {rec['first_share4']} %)")


def cmd_list(a):
    for d in ("weights", "panel"):
        pd = os.path.join(a.data, d, "placements")
        for f in sorted(os.listdir(pd)) if os.path.isdir(pd) else []:
            if f.endswith(".json"):
                r = json.load(open(os.path.join(pd, f)))
                print(f"{r['name']}\t{d}\t{r.get('label', '')}\ttarget {r.get('target')} %\tshare {(r.get('share') or {}).get('after')} %\t"
                      f"moved {r.get('moved')}\tfirst {r.get('first')}")


def cmd_show(a):
    r, p = place_rec(a.data, a.name)
    if not r:
        die(f"no placement {a.name}")
    print(json.dumps(r, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser(prog="k31_place.py")
    ap.add_argument("--data", default=os.path.expanduser("~/expertatlas/kimi31"))
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("--combo", required=True)
    m.add_argument("--target", type=float, required=True)
    m.add_argument("--usage", nargs="*")
    m.add_argument("--table-usage", dest="table_usage", nargs="*", help="the first table's counts (default: --usage)")
    m.add_argument("--name")
    m.add_argument("--label", default="")
    m.add_argument("--note", default="")
    sp.add_parser("list")
    s = sp.add_parser("show"); s.add_argument("name")
    a = ap.parse_args()
    {"make": cmd_make, "list": cmd_list, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    main()
