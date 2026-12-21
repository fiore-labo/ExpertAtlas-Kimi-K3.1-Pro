#!/usr/bin/env python3
"""k31_mix.py: the mixed sets of the experts' bits.

A mixed set is DATA/weights/mixes/<name>.json + <name>.u8 on the head: u8 [93][896] (the engine's K31_XMIX: 1 = the expert in
MXFP4 from the set's `mx` part, 0 = in EXL3-3 from its `base` part; layer 0 all 0). The launcher's EXPERTS_MIX names one; a
start copies the u8 to every node (k31ctl.sh). Only this tool writes mixes/ (k31.conf is the launch screen's).

  k31_mix.py [--data DIR] import --u8 FILE --base PART --mx PART [--name N] [--from TEXT]   a chosen set as it is
  k31_mix.py [--data DIR] select --usage FILE [FILE ...] (--like SET | --base PART --mx PART --tp-gb G --pendant-gb G)
                                 [--decode 0.7] [--prompt 0.3] [--name N] [--dry]          the experts most used, in MXFP4:
                                 --like: as many on each place (TP, every Pendant slot) as SET has there (the same memory:
                                 a live swap exchanges pairs on one node); else as many as each budget holds (the greedy
                                 pick of the lab's mkmix.py / select_a.py)
  k31_mix.py [--data DIR] list | show NAME
  k31_mix.py [--data DIR] combo make --base PART --mx PART --label TEXT (--tp-gb G --pendant-gb G | --like SET) [--usage FILE ...]
  k31_mix.py [--data DIR] combo label ID TEXT | combo first ID SET | combo list
 an experts combination: an EXL3-3 part and an MXFP4 part of one map under a
                                 display name (DATA/weights/combos/<id>.json), with its first table: the experts most used in
                                 MXFP4 as each place's budget holds (the usage default: DATA/panel/usage/seed-ops8.json, else
                                 every file there), or a set of the same map copied (--like). Its tables are the mixed sets of
                                 its two parts (the panel's optimisations saved later among them); the launch screen lists it

A usage file: {"decode": base64 u64 LE [92 x 896], "prompt": same, "rows": {...}} (the front's GET /v1/experts/usage, layers
1 .. 92; a saved run's record under DATA/panel/usage/ has the same keys). Its score: the picks, a decode row weighed 0.7 and a
prompt row 0.3, summed over the files. Every layer has the same picks a row (16), so the scores of different layers
compare. Standard library only."""
import argparse, base64, hashlib, json, os, struct, sys, time

NL, E = 93, 896                  # the engine's layers (0 = dense) and experts a layer
DATA = os.environ.get("K31_DATA") or os.path.join(os.path.expanduser("~"), "expertatlas", "kimi31")


def die(msg):
    print("FAILED " + msg)
    sys.exit(1)


def part_rec(data, name):
    try:
        return json.load(open(os.path.join(data, "weights", "catalog", f"{name}.json")))
    except (OSError, ValueError):
        return None


def owners(data, part):
    """the part's map: owner per (layer, expert), -1 = TP (split over the 8 ranks), p = Pendant slot p; and the slots"""
    p = os.path.join(data, "weights", "parts", part, "map.bin")
    try:
        b = open(p, "rb").read()
    except OSError as e:
        die(f"{p}: {e.strerror}")
    if b[:8] != b"PEXMAP1\0":
        die(f"{p} is not a map (PEXMAP1)")
    npx = struct.unpack_from("<i", b, 8)[0]
    own = struct.unpack_from(f"<{NL * E}b", b, 12 + 4 * npx)
    return [list(own[L * E:(L + 1) * E]) for L in range(NL)], npx


def expert_bytes(rec):
    """an expert's bytes in this part: the part's bytes over its experts (92 x 896)"""
    tot = sum((v.get("bytes") or 0) for v in (rec.get("nodes") or {}).values())
    if not tot:
        die(f"{rec.get('name')}: the catalog has no sizes")
    return tot / (92 * E)


def parts_of(data, base, mx):
    rb, rm = part_rec(data, base), part_rec(data, mx)
    if not rb or rb.get("kind") != "experts" or rb.get("format") != "exl3-3":
        die(f"{base} is not an EXL3-3 experts part")
    if not rm or rm.get("kind") != "experts" or rm.get("format") != "mxfp4":
        die(f"{mx} is not an MXFP4 experts part")
    if (rb.get("map") or {}).get("aid") != (rm.get("map") or {}).get("aid"):
        die(f"{base} and {mx} are not of one map")
    for r in (rb, rm):
        if r.get("state") != "verified":
            die(f"{r['name']} is not verified ({r.get('state')})")
    return rb, rm


def per_node(own, npx, mix, dmb):
    """the MXFP4 experts and the extra bytes on each place: tp (all 8 ranks together) and every Pendant slot"""
    out = {"tp": {"mx": 0, "extra_bytes": 0}}
    for p in range(npx):
        out[f"p{p}"] = {"mx": 0, "extra_bytes": 0}
    for L in range(1, NL):
        for e in range(E):
            if mix[L * E + e]:
                k = "tp" if own[L][e] < 0 else f"p{own[L][e]}"
                out[k]["mx"] += 1
    for v in out.values():
        v["extra_bytes"] = int(round(v["mx"] * dmb))
    out["tp"]["extra_bytes_a_rank"] = out["tp"]["extra_bytes"] // 8
    return out


def write_set(data, mix, base, mx, source, name=None, usage_share=None, own=None, npx=None, extra=None):
    """ own / npx: a placement's map instead of the parts' (k31_place.py); extra: more fields ("placement")"""
    rb, rm = parts_of(data, base, mx)
    b = bytes(mix)
    sha = hashlib.sha256(b).hexdigest()
    n = sum(b)
    name = name or f"mix-{n}-{sha[:8]}"
    if own is None:
        own, npx = owners(data, base)
    dmb = expert_bytes(rm) - expert_bytes(rb)
    rec = {"schema": 1, "name": name, "kind": "mix", "base": base, "mx": mx, "aid": (rb.get("map") or {}).get("aid"), "n_mx": n,
           "sha256": sha, "extra_bytes_an_expert": int(round(dmb)), "nodes": per_node(own, npx, b, dmb),
           "layers_mixed": sum(1 for L in range(1, NL) if 0 < sum(b[L * E:(L + 1) * E]) < E),
           "source": dict(source, made_unix=int(time.time())), **({"usage_share": usage_share} if usage_share is not None else {}),
           **(extra or {})}
    d = os.path.join(data, "weights", "mixes")
    os.makedirs(d, exist_ok=True)
    pj, pu = os.path.join(d, f"{name}.json"), os.path.join(d, f"{name}.u8")
    if os.path.exists(pj) or os.path.exists(pu):
        old = open(pu, "rb").read() if os.path.exists(pu) else None
        if old == b:
            print(f"SAME {name} (already there)")
            return name, rec
        die(f"{name} is there with other contents")
    for p, body in ((pu, b), (pj, (json.dumps(rec, ensure_ascii=False, indent=1) + "\n").encode())):
        with open(p + ".tmp", "wb") as f:
            f.write(body)
        os.replace(p + ".tmp", p)
    print(f"MADE {name}: {n} experts in MXFP4, {rec['layers_mixed']} layers mixed; extra bytes " +
          ", ".join(f"{k} {v['extra_bytes'] / 1e9:.2f} GB" + (f" ({v['extra_bytes_a_rank'] / 1e9:.2f} a rank)" if k == "tp" else "")
                    for k, v in rec["nodes"].items()))
    return name, rec


def u64s(s):
    b = base64.b64decode(s)
    if len(b) != 92 * E * 8:
        die(f"a usage array of {len(b)} bytes (92 x 896 u64 expected)")
    return struct.unpack(f"<{92 * E}Q", b)


def scores(files, wd, wp):
    sc = [0.0] * (NL * E)
    for f in files:
        try:
            j = json.load(open(f))
        except (OSError, ValueError) as e:
            die(f"{f}: {e}")
        j = j.get("usage", j)      # the front's answer, or a saved record
        tot = j.get("total", j)
        for key, w in (("decode", wd), ("prompt", wp)):      # a weight a row (decode 0.7, prompt 0.3), not a share a source
            if not tot.get(key) or not w:
                continue
            v = u64s(tot[key])
            for i, x in enumerate(v):
                if x:
                    sc[E + i] += w * x
    return sc


def usage_sum(files):
    """the files' counts summed: (rows, decode [92 x 896], prompt [92 x 896])"""
    rows, dec, pre = {"decode": 0, "prompt": 0}, [0] * (92 * E), [0] * (92 * E)
    for f in files:
        try:
            j = json.load(open(f))
        except (OSError, ValueError) as e:
            die(f"{f}: {e}")
        j = j.get("usage", j)
        tot = j.get("total", j)
        for key, acc in (("decode", dec), ("prompt", pre)):
            if tot.get(key):
                for i, x in enumerate(u64s(tot[key])):
                    if x:
                        acc[i] += x
        for k in rows:
            rows[k] += int((j.get("rows") or {}).get(k) or 0)
    return rows, dec, pre


def select_mix(data, base, mx, usage, wd, wp, tp_gb=None, pendant_gb=None, like=None):
    """the experts most scored in MXFP4: as many on each place as the set `like` (a dict) has there, else as each budget
    holds (GB a TP rank, GB a Pendant). -> (u8 bytearray, share of the score, what is left a place)"""
    rb, rm = parts_of(data, base, mx)
    own, npx = owners(data, base)
    dmb = expert_bytes(rm) - expert_bytes(rb)
    sc = scores(usage, wd, wp)
    if not any(sc[E:]):
        sc = [0.0] * E + [1.0] * ((NL - 1) * E)
    if like:      # counts a place
        left = {k: v["mx"] for k, v in like["nodes"].items()}
        cost = 1
    else:
        left = {"tp": tp_gb * 1e9 * 8}
        for p in range(npx):
            left[f"p{p}"] = pendant_gb * 1e9
        cost = dmb
    mix = bytearray(NL * E)
    for i in sorted(range(E, NL * E), key=lambda i: (-sc[i], i)):
        if sc[i] <= 0:
            break
        L, e = divmod(i, E)
        k = "tp" if own[L][e] < 0 else f"p{own[L][e]}"
        if left.get(k, 0) >= cost:
            left[k] -= cost
            mix[i] = 1
    tot = sum(sc)
    return mix, (sum(sc[i] for i in range(NL * E) if mix[i]) / tot if tot else 0.0), left


def cmd_select(a):
    like = None
    if a.like:
        try:
            like = json.load(open(os.path.join(a.data, "weights", "mixes", f"{a.like}.json")))
        except (OSError, ValueError) as e:
            die(f"the set {a.like}: {e}")
        a.base, a.mx = like["base"], like["mx"]
    elif not (a.base and a.mx and a.tp_gb is not None and a.pendant_gb is not None):
        die("select takes --like SET, or --base, --mx, --tp-gb and --pendant-gb")
    mix, share, left = select_mix(a.data, a.base, a.mx, a.usage, a.decode, a.prompt, a.tp_gb, a.pendant_gb, like)
    print(f"SELECT {sum(mix)} experts in MXFP4 ({share:.3f} of the score); left " +
          ", ".join(f"{k} {v}" if like else f"{k} {v / 1e9:.2f} GB" for k, v in left.items()))
    if like:
        old = open(os.path.join(a.data, "weights", "mixes", f"{a.like}.u8"), "rb").read()
        print(f"CHANGES against {a.like}: {sum(1 for i in range(NL * E) if mix[i] and not old[i])} experts to MXFP4, "
              f"{sum(1 for i in range(NL * E) if old[i] and not mix[i])} to EXL3-3")
    if a.dry:
        return 0
    write_set(a.data, mix, a.base, a.mx, {"kind": "usage", "from": [os.path.basename(f) for f in a.usage], "decode": a.decode,
                                         "prompt": a.prompt, **({"like": a.like} if like else {"tp_gb": a.tp_gb, "pendant_gb": a.pendant_gb})},
              a.name, round(share, 4))
    return 0


def cmd_import(a):
    try:
        b = open(a.u8, "rb").read()
    except OSError as e:
        die(f"{a.u8}: {e.strerror}")
    if len(b) != NL * E or any(v > 1 for v in b) or any(b[:E]):
        die(f"{a.u8}: not a K31_XMIX file (93 x 896, 0 / 1, layer 0 all 0)")
    write_set(a.data, bytearray(b), a.base, a.mx, {"kind": "lab", "from": a.from_ or os.path.basename(a.u8)}, a.name)
    return 0


def cmd_list(a):
    for d in (os.path.join(a.data, "weights", "mixes"), os.path.join(a.data, "panel", "mixes")):      # the panel's choices too
      for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            r = json.load(open(os.path.join(d, f)))
            print(f"{r['name']}: {r['n_mx']} MXFP4 over {r['base']} + {r['mx']}, from {r.get('source', {}).get('kind')} "
                  f"{r.get('source', {}).get('from')} ({os.path.basename(os.path.dirname(d))}/mixes)")
    return 0


def cmd_show(a):
    try:
        print(json.dumps(json.load(open(os.path.join(a.data, "weights", "mixes", f"{a.name}.json"))), ensure_ascii=False, indent=1))
    except (OSError, ValueError) as e:
        die(str(e))
    return 0


# ----
# the experts combinations
def combo_id(base, mx):
    return "combo-" + hashlib.sha256(f"{base}|{mx}".encode()).hexdigest()[:8]


def label_check(t):
    t = (t or "").strip()
    if not t or len(t) > 64 or any(ord(ch) < 32 or ord(ch) == 127 for ch in t):
        die("a name: one line of 1 to 64 characters")
    return t


def set_rec(data, name):
    for d in ("weights", "panel"):
        p = os.path.join(data, d, "mixes", f"{name}.json")
        if os.path.exists(p):
            return json.load(open(p)), p
    return None, None


def default_usage(data):
    """the counts a first table is chosen by: the ops text's (seed-ops8, the counts set A was chosen by), else every saved run (or uniform fallback)"""
    d = os.path.join(data, "panel", "usage")
    seed = os.path.join(d, "seed-ops8.json")
    if os.path.exists(seed):
        return [seed]
    fs = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
    if fs:
        return fs
    wm = os.path.join(data, "weights", "mixes")
    us = sorted(os.path.join(wm, f) for f in os.listdir(wm) if f.endswith(".usage")) if os.path.isdir(wm) else []
    return us[:1]


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)


def make_combo(data, base, mx, label, tp_gb=None, pendant_gb=None, like=None, usage=None, wd=0.7, wp=0.3):
    """an experts combination with its first table; -> (id, record)"""
    label = label_check(label)
    rb, rm = parts_of(data, base, mx)
    cid = combo_id(base, mx)
    cp = os.path.join(data, "weights", "combos", f"{cid}.json")
    if os.path.exists(cp):
        die(f"{base} + {mx} is a combination already: {json.load(open(cp)).get('label')} ({cid})")
    if like:      # a set of the same map: as it is (its parts are these two), else its table over these parts
        lr, _ = set_rec(data, like)
        if not lr:
            die(f"no set {like}")
        if (rb.get("map") or {}).get("aid") != lr.get("aid"):
            die(f"{like} is of another map ({lr.get('aid')})")
        if lr.get("base") == base and lr.get("mx") == mx:
            first = like
        else:
            d = os.path.dirname(set_rec(data, like)[1])
            first, _ = write_set(data, bytearray(open(os.path.join(d, f"{like}.u8"), "rb").read()), base, mx, {"kind": "copy", "from": like})
        how = {"like": like}
    else:
        if tp_gb is None or pendant_gb is None:
            die("a first table takes --tp-gb and --pendant-gb (or --like SET)")
        usage = usage or default_usage(data)
        mix, share, left = select_mix(data, base, mx, usage, wd, wp, tp_gb, pendant_gb)
        first, _ = write_set(data, mix, base, mx, {"kind": "usage", "from": [os.path.basename(f) for f in usage], "decode": wd, "prompt": wp,
                                                  "tp_gb": tp_gb, "pendant_gb": pendant_gb, "role": "first"}, None, round(share, 4))
        # its optimisation data: the counts it was chosen by (a start with it begins with them, as set A with seed-ops8)
        rows, dec, pre = usage_sum(usage)
        up = os.path.join(data, "weights", "mixes", f"{first}.usage")
        if usage and not os.path.exists(up):
            write_json(up, {"format": "k31-usage", "version": 1, "name": "+".join(os.path.basename(f)[:-5] for f in usage), "kind": "set",
                            "mix": first, "layers": [1, 92], "experts": E, "rows": rows,
                            "total": {"decode": base64.b64encode(struct.pack(f"<{92 * E}Q", *dec)).decode(),
                                      "prompt": base64.b64encode(struct.pack(f"<{92 * E}Q", *pre)).decode()}})
        how = {"tp_gb": tp_gb, "pendant_gb": pendant_gb, "usage": [os.path.basename(f) for f in usage]}
    m = rb.get("map") or {}
    rec = {"schema": 1, "id": cid, "kind": "combo", "label": label, "base": base, "mx": mx, "aid": m.get("aid"),
           "map_src": m.get("source") or "", "n_pex": int(m.get("n_pex") or 0), "first": first, "first_how": how,
           "made_unix": int(time.time())}
    write_json(cp, rec)
    print(f"COMBO {cid} {label}: {base} + {mx}, first table {first}")
    return cid, rec


def cmd_combo(a):
    if a.ccmd == "make":
        make_combo(a.data, a.base, a.mx, a.label, a.tp_gb, a.pendant_gb, a.like, a.usage, a.decode, a.prompt)
    elif a.ccmd == "first":      # its coding default (the first table) another set of its two parts
        cp = os.path.join(a.data, "weights", "combos", f"{a.id}.json")
        try:
            rec = json.load(open(cp))
        except (OSError, ValueError):
            die(f"no combination {a.id}")
        sr, _ = set_rec(a.data, a.set)
        if not sr or sr.get("base") != rec["base"] or sr.get("mx") != rec["mx"]:
            die(f"{a.set} is not a set of {rec['base']} + {rec['mx']}")
        rec["first_was"], rec["first"], rec["first_how"] = rec.get("first"), a.set, {"set": a.set, "unix": int(time.time())}
        write_json(cp, rec)
        print(f"FIRST {a.id}: {a.set} (was {rec['first_was']})")
    elif a.ccmd == "label":
        cp = os.path.join(a.data, "weights", "combos", f"{a.id}.json")
        try:
            rec = json.load(open(cp))
        except (OSError, ValueError):
            die(f"no combination {a.id}")
        rec["label"] = label_check(a.text)
        write_json(cp, rec)
        print(f"LABEL {a.id}: {rec['label']}")
    else:
        d = os.path.join(a.data, "weights", "combos")
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(".json"):
                r = json.load(open(os.path.join(d, f)))
                print(f"{r['id']}: {r['label']} = {r['base']} + {r['mx']} (Pendant {r['n_pex']} {r['map_src'] or r['aid']}), first {r['first']}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("import"); s.add_argument("--u8", required=True); s.add_argument("--base", required=True)
    s.add_argument("--mx", required=True); s.add_argument("--name"); s.add_argument("--from", dest="from_")
    s = sub.add_parser("select"); s.add_argument("--usage", nargs="+", required=True); s.add_argument("--like"); s.add_argument("--base")
    s.add_argument("--mx"); s.add_argument("--tp-gb", type=float); s.add_argument("--pendant-gb", type=float)
    s.add_argument("--decode", type=float, default=0.7); s.add_argument("--prompt", type=float, default=0.3); s.add_argument("--name")
    s.add_argument("--dry", action="store_true")
    sub.add_parser("list")
    s = sub.add_parser("show"); s.add_argument("name")
    s = sub.add_parser("combo"); cs = s.add_subparsers(dest="ccmd", required=True)
    c = cs.add_parser("make"); c.add_argument("--base", required=True); c.add_argument("--mx", required=True); c.add_argument("--label", required=True)
    c.add_argument("--tp-gb", type=float); c.add_argument("--pendant-gb", type=float); c.add_argument("--like"); c.add_argument("--usage", nargs="+")
    c.add_argument("--decode", type=float, default=0.7); c.add_argument("--prompt", type=float, default=0.3)
    c = cs.add_parser("label"); c.add_argument("id"); c.add_argument("text")
    c = cs.add_parser("first"); c.add_argument("id"); c.add_argument("set")
    cs.add_parser("list")
    a = ap.parse_args()
    return {"import": cmd_import, "select": cmd_select, "list": cmd_list, "show": cmd_show, "combo": cmd_combo}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
