#!/usr/bin/env python3
"""k31-launch: the launch screen and [ NODE ]'s buttons from the command line
. It calls the launcher's own HTTP, the same calls as the panel, so a start from here
goes through the same checks, the same lock and the same memory watch as one from the panel. On the head it runs in the
launcher's container (~/expertatlas/kimi31/bin/k31-launch, as k31ctl).

  k31-launch status                     the engine, the release, the weight set, why a start would be refused
  k31-launch parts                      the parts (checked or not) and the saved weight sets
  k31-launch choose [--tp 4|8] [--pendants IDS|none|tp4|tp8|pen4|all] [--format FMT]
                    [--set NAME] [--experts PART|only] [--non-expert bf16|exl3-5] [--head bf16|exl3-6] [--dspark 0|1]
                    [--spec-tree auto|config|on|off] [--kv-size N|auto] [--lanes 1..8] [--live-mix 0|1]
                    [--combo ID|NAME [--placement NAME|none] [--mix SET]] [--usage NAME|none]
                                        the weight set of the next start (as [ LAUNCH ]'s ウェイト; "only": the one checked
                                        experts part there is). --combo: an experts combination (EXL3-3 + MXFP4, the 3/4-bit
                                        experts): its EXL3-3 part, with --placement its placement and that placement's table,
                                        else the combination's first table (--mix: another table of its two parts).
                                        --usage (--learn): the usage data the next start reads (as [ LAUNCH ]'s 使用頻度データ; default none)
  k31-launch save NAME [--note TEXT] [--overwrite]
                                        keep the four choices of now as a weight set (as 名前を付けて保存)
  k31-launch get [KEY ...]              the settings: value, default, the automatic value
  k31-launch set KEY=VALUE ...          change settings (as the engine settings screen, with its checks)
  k31-launch start [--no-wait] [--check] [--timeout S]
                                        start (one command, no second press) and follow its phases until Running;
                                        --check: then the health check
  k31-launch stop [--no-wait]           stop
  k31-launch restart [--no-wait] [--check]
  k31-launch check                      the health check (a short inference)

Exit status: 0 done, 1 refused or failed, 2 wrong use.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

CONF = "/w/conf/k31.conf"      # the launcher's container; --conf or --url elsewhere


def base_url(a):
    if a.url:
        return a.url.rstrip("/")
    port = os.environ.get("K31_LAUNCHER_PORT", "")
    if not port:
        try:
            for line in open(a.conf):
                m = re.match(r'^LAUNCHER_PORT="?([0-9]+)"?\s*$', line)
                if m:
                    port = m.group(1)
        except OSError:
            pass
    return f"http://127.0.0.1:{port or 8141}"


def call(a, method, path, body=None, timeout=30):
    """(HTTP code, JSON) from the launcher; (0, {error}) when it does not answer"""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base_url(a) + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except ValueError:
            return e.code, {"error": {"message": f"HTTP {e.code}"}}
    except (OSError, ValueError) as e:
        return 0, {"error": {"message": f"the launcher does not answer at {base_url(a)} ({e}): ~/expertatlas/kimi31/bin/k31-install.sh status"}}


def why_of(j):
    e = (j or {}).get("error")
    return e.get("message", str(e)) if isinstance(e, dict) else str(e or j)


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def status(a):
    code, s = call(a, "GET", "/v1/launch/status")
    if code != 200:
        print("ERROR", why_of(s)); sys.exit(1)
    return s


def show_status(a):
    s = status(a)
    rel = s.get("release") or {}
    print(f"state     {s['state']}" + (f" ({s['phase']})" if s.get("phase") else "") + (f", run {s['run']}" if s.get("run") else ""))
    print(f"release   running {rel.get('running') or '-'}, next start {rel.get('next') or '-'}" + (f" (dev {rel['next_dev']})" if rel.get("next_dev") else ""))
    c = s.get("choice") or {}
    ng = s.get("node_grid") or {}
    tp_w = ng.get("tp_world") or ng.get("n_tp") or (4 if c.get("EXPERTS") == "experts-s8-tp4" else 8)
    tp_nms = [p["tp"]["name"] for p in (ng.get("pairs") or []) if (p.get("tp") or {}).get("selected", True)]
    if tp_nms:
        print(f"tp        TP{tp_w} ({len(tp_nms)} nodes): {' · '.join(tp_nms)}")
    ds_s = f"on (SpecTree {c.get('SPEC_TREE') or 'auto'})" if str(c.get("DSPARK")) == "1" else "off"
    print(f"weights   experts {c.get('EXPERTS') or '(not chosen)'}, non-expert {c.get('NON_EXPERT')}, head {c.get('HEAD')}, "
          f"DSpark {ds_s}" + (f"  [set {s['set_name']}]" if s.get("set_name") else ""))
    if c.get("EXPERTS_MIX") or c.get("PLACEMENT"):      # the 3/4-bit experts: the combination's table and placement
        k = next((x for x in s.get("combos") or [] if x.get("base") == c.get("EXPERTS")), None)
        print(f"mixed     {k['label'] + ' (' + k['id'] + '), ' if k else ''}table {c.get('EXPERTS_MIX') or '-'}, placement {c.get('PLACEMENT') or '(the parts map)'}")
    if s.get("pendants"):
        print(f"pendants  {s.get('n_pex')}: {' · '.join(s['pendants'])}")
    if "LEARN" in c:      # the usage data the next start reads (default: none)
        r = next((x for x in s.get("learns") or [] if x.get("name") == c["LEARN"]), None)
        rows = (r or {}).get("rows") or {}
        print(f"usage     {c['LEARN'] or '(none)'}" + (f": decode {rows.get('decode', 0):,}, prompt {rows.get('prompt', 0):,} rows" if r else ""))
    for k, v in (s.get("start_why") or {}).items():
        print(f"REFUSED   {k}: {v}")
    if s.get("weights_job"):
        print(f"weights job running: {s['weights_job']}")
    for k in ("error", "warn", "hang", "env_warn", "weights_error"):
        if s.get(k):
            print(f"{k:9s} {s[k]}")
    return 0 if not s.get("start_why") else 1


def show_parts(a):
    s = status(a)
    print(f"{'part':28s} {'state':10s} {'GB, all':>8s}  pendants")
    for p in s.get("parts") or []:
        pd = f"{p['n_pex']}: {' · '.join(p.get('pendants') or [])}" if p.get("kind") == "experts" else ""
        print(f"{p['name']:28s} {p.get('state') or '-':10s} {(p.get('bytes') or 0) / 1e9:8.1f}  {pd}")
    for k in s.get("combos") or []:      # the experts combinations (3/4 bit) and their placements
        pls = [x["name"] for x in s.get("placements") or [] if x.get("base") == k.get("base") and x.get("mx") == k.get("mx")]
        print(f"combo     {k.get('id')} \"{k.get('label')}\": {k.get('base')} + {k.get('mx')}, first table {k.get('first')}"
              + (f", placements {', '.join(pls)}" if pls else "") + ("" if k.get("ok") else f"  ({k.get('why')})"))
    sets = s.get("sets") or []
    print("sets      " + (", ".join(f"{x['name']}{'' if x.get('ok') else ' (' + x.get('why', '') + ')'}" for x in sets) or "(none)")
          + (f"  [now: {s['set_name']}]" if s.get("set_name") else ""))
    return 0


def choose(a):
    if a.set:
        code, j = call(a, "POST", "/v1/launch/sets", {"op": "apply", "name": a.set})
        if code >= 300:
            print("ERROR", why_of(j)); return 1
        print(f"set {a.set} chosen")
    vals = {}
    if a.combo:      # as the launch screen's combination: EXPERTS its EXL3-3 part, EXPERTS_MIX a table, PLACEMENT
        if a.experts:
            print("ERROR choose: --combo or --experts, not both"); return 2
        s = status(a)
        ks = [k for k in s.get("combos") or [] if a.combo in (k.get("id"), k.get("label"))]
        if len(ks) != 1:
            have = ", ".join(f"{k.get('id')} ({k.get('label')})" for k in s.get("combos") or []) or "none (k31-weights make --format exl3-3+mxfp4)"
            print(f"ERROR --combo {a.combo}: " + ("names more than one" if ks else f"no such combination; there are: {have}")); return 1
        k = ks[0]
        if not k.get("ok"):
            print(f"ERROR --combo {a.combo}: {k.get('why')}"); return 1
        vals.update(EXPERTS=k["base"], PLACEMENT="", EXPERTS_MIX=k.get("first") or "")
        if a.placement and a.placement != "none":
            pr = next((x for x in s.get("placements") or [] if x.get("name") == a.placement), None)
            if not pr or pr.get("base") != k["base"] or pr.get("mx") != k["mx"]:
                have = ", ".join(x["name"] for x in s.get("placements") or [] if x.get("base") == k["base"] and x.get("mx") == k["mx"]) or "none"
                print(f"ERROR --placement {a.placement}: not a placement of {k['id']} (its placements: {have})"); return 1
            vals.update(PLACEMENT=pr["name"], EXPERTS_MIX=pr.get("first") or "")
        if a.mix:
            vals["EXPERTS_MIX"] = a.mix      # the launcher checks it is a table of these parts and of this placement
    else:
        if a.placement is not None:
            vals["PLACEMENT"] = "" if a.placement == "none" else a.placement
        if a.mix is not None:
            vals["EXPERTS_MIX"] = "" if a.mix == "none" else a.mix
    if a.experts:
        x = a.experts
        if x == "only":
            ok = [p["name"] for p in status(a).get("parts") or [] if p.get("kind") == "experts" and p.get("state") in ("verified", "source")]
            if len(ok) != 1:
                print("ERROR --experts only: " + (f"{len(ok)} checked experts parts ({', '.join(ok)}): name one" if ok else "no checked experts part (k31-weights)"))
                return 1
            x = ok[0]
        vals.update(EXPERTS=x, EXPERTS_MIX="", PLACEMENT="")      # a part alone: every expert in its form (as the launch screen)
    if getattr(a, "tp", None) is not None:
        vals["TP_WORLD"] = a.tp
        if a.tp == "4" and getattr(a, "pendants", None) is None:
            vals["PENDANTS"] = "none"
    if getattr(a, "pendants", None) is not None:
        pv = a.pendants.strip()
        if pv == "tp4":
            vals["TP_WORLD"] = "4"
            vals["PENDANTS"] = "none"
        elif pv in ("none", "tp8", "0"):
            if pv == "tp8" and getattr(a, "tp", None) is None:
                vals["TP_WORLD"] = "8"
            vals["PENDANTS"] = "none"
        elif pv in ("pen4", "all"):
            if getattr(a, "tp", None) is None:
                vals["TP_WORLD"] = "8"
            ng = (status(a).get("node_grid") or {}).get("presets") or {}
            ids = ng.get(pv)
            if not ids:
                print(f"ERROR --pendants {pv}: preset not available on this topology"); return 1
            vals["PENDANTS"] = ",".join(map(str, ids))
        else:
            if getattr(a, "tp", None) is None:
                vals["TP_WORLD"] = "8"
            vals["PENDANTS"] = pv
    if getattr(a, "format", None) is not None:
        vals["EXPERT_FMT"] = a.format
    for k, v in (("NON_EXPERT", a.non_expert), ("HEAD", a.head), ("DSPARK", a.dspark), ("SPEC_TREE", a.spec_tree), ("LIVE_MIX", a.live_mix)):
        if v is not None:
            vals[k] = v
    if a.kv_size is not None:
        kv_v = 0 if a.kv_size == "auto" else int(a.kv_size)
        vals["KV_SIZE"] = kv_v
        if kv_v > 0:
            cur_ctx = int(((status(a).get("choice") or {}).get("CONTEXT_LENGTH")) or 1048576)
            if kv_v < cur_ctx:
                vals["CONTEXT_LENGTH"] = kv_v
    if a.lanes is not None:
        vals["LANES"] = a.lanes
    if a.learn is not None:      # the usage data of the next start (one, or none)
        if a.learn != "none" and not any(x.get("name") == a.learn for x in status(a).get("learns") or []):
            have = ", ".join(x["name"] for x in status(a).get("learns") or []) or "none"
            print(f"ERROR --usage {a.learn}: no such usage data (there are: {have})"); return 1
        vals["LEARN"] = "" if a.learn == "none" else a.learn
    if not vals and not a.set:
        print("ERROR choose: --tp, --pendants, --format, --set, --experts, --combo, --non-expert, --head, --dspark, --spec-tree, --kv-size, --lanes, --live-mix or --usage"); return 2
    if vals:
        code, j = call(a, "POST", "/v1/launch/settings", {"values": vals})
        if code >= 300:
            print("ERROR", why_of(j)); return 1
    return show_status(a)


def save(a):
    code, j = call(a, "POST", "/v1/launch/sets", {"op": "save", "name": a.name, "note": a.note or "", "overwrite": a.overwrite})
    if code >= 300:
        print("ERROR", why_of(j)); return 1
    print(f"set {a.name} saved"); return 0


def get(a):
    code, j = call(a, "GET", "/v1/launch/settings")
    if code != 200:
        print("ERROR", why_of(j)); return 1
    want = set(a.keys)
    for k in j.get("keys") or []:
        if want and k["key"] not in want:
            continue
        auto = f", auto -> {k['resolved']}" if "resolved" in k and str(k["value"]) in ("0", "") else ""
        print(f"{k['key']:22s} {str(k['value']):24s} (default {k['default']}{auto}; {k['when']}{', set' if k.get('set') else ''})  {k.get('label', '')}")
    missing = want - {k["key"] for k in j.get("keys") or []}
    for k in sorted(missing):
        print(f"ERROR no setting {k}")
    if j.get("pending"):
        print("pending (the next start): " + ", ".join(j["pending"]))
    return 1 if missing else 0


def set_(a):
    vals = {}
    for kv in a.pairs:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            print(f"ERROR {kv}: KEY=VALUE"); return 2
        vals[k] = v
    code, j = call(a, "POST", "/v1/launch/settings", {"values": vals})
    if code >= 300:
        print("ERROR", why_of(j)); return 1
    print("set: " + ", ".join(f"{k}={v}" for k, v in vals.items()) + (f"  (now: {', '.join(j['applied'])})" if j.get("applied") else ""))
    return 0


def step_progress(s, ph):
    """this step's own progress, as the panel shows it: "8/8 (node-0: 103.32 GB of slices loaded in 117.5 s)" """
    p = (s.get("progress") or {}).get(ph) if isinstance(s.get("progress"), dict) else None
    if not isinstance(p, dict):
        return ""
    n = f"{p['done']}/{p['total']}" if p.get("total") else ""
    return " ".join(x for x in (n, f"({p['text']})" if p.get("text") else "") if x)


def follow(a, want, t0):
    """the phases until the state is want (running: ready too); 0, or 1 when it ended otherwise or took too long"""
    last, beat, hang = None, time.time(), None
    while True:
        s = status(a)
        st = s["state"]
        ph = (s.get("phase") or "") if st in ("starting", "running") else ""      # a restart's stopping keeps "ready"
        if (st, ph) != last:
            eta = f", ETA {s['eta_s']} s" if s.get("eta_s") is not None else ""
            say(f"{st.upper()} {ph}".rstrip() + f"  ({int(time.time() - t0)} s{eta})")
            last, beat = (st, ph), time.time()
        elif time.time() - beat >= 30:
            eta = f", ETA {s['eta_s']} s" if s.get("eta_s") is not None else ""
            pr = step_progress(s, ph)
            say(f"  ... {ph or st} {s.get('phase_s') or 0} s in this step{eta}" + (f"; {ph} {pr}" if pr else ""))
            beat = time.time()
        if s.get("hang") and s["hang"] != hang:
            say(f"NOTE {s['hang']}")
        hang = s.get("hang")
        if st == want and (want != "running" or ph in ("ready", "")):
            return 0
        if st in ("stopped", "failed") and want == "running":      # a restart goes from stopping to starting in one step
            say(f"FAILED {s.get('error') or st}")
            for line in (s.get("lines") or [])[-8:]:
                print("   ", line)
            return 1
        if time.time() - t0 > a.timeout:
            say(f"FAILED not {want} after {a.timeout} s (state {st} {ph}); the start goes on: k31-launch status")
            return 1
        time.sleep(2)


def start(a, kind="start"):
    t0 = time.time()
    code, j = call(a, "POST", f"/v1/launch/{kind}", {})
    if code >= 300 or code == 0:
        print("ERROR", why_of(j))
        if kind == "start":
            for k, v in (status(a).get("start_why") or {}).items():
                print(f"REFUSED   {k}: {v}")
        return 1
    say(f"{kind}: {j.get('state', 'ok')}")
    if a.no_wait:
        return 0
    rc = follow(a, "running", t0)
    if rc == 0:
        code, j = call(a, "GET", "/v1/launch/settings")
        port = next((k["value"] for k in (j or {}).get("keys") or [] if k.get("key") == "FRONT_PORT"), None) if code == 200 else None
        say(f"RUNNING in {int(time.time() - t0)} s" + (f": the API on the head's port {port} (/v1/chat/completions)" if port else ""))
        if a.check:
            rc = check(a)
    return rc


def stop(a):
    t0 = time.time()
    code, j = call(a, "POST", "/v1/launch/stop", {})
    if code >= 300 or code == 0:
        print("ERROR", why_of(j)); return 1
    say(f"stop: {j.get('state', 'ok')}")
    if a.no_wait:
        return 0
    while True:
        s = status(a)
        if s["state"] in ("stopped", "failed"):
            say(f"STOPPED in {int(time.time() - t0)} s" + (f" ({s['error']})" if s.get("error") else "")); return 0
        if time.time() - t0 > a.timeout:
            say(f"FAILED still {s['state']} after {a.timeout} s"); return 1
        time.sleep(2)


def check(a):
    code, j = call(a, "POST", "/v1/launch/inference-check", {})
    if code >= 300 or code == 0:
        print("ERROR", why_of(j)); return 1
    t0 = time.time()
    while True:
        time.sleep(1)
        code, v = call(a, "GET", "/v1/launch/inference-check")
        if code == 200 and v.get("state") not in ("checking",):
            break
        if time.time() - t0 > 300:
            say("FAILED the health check took over 300 s"); return 1
    if v.get("ok"):
        say(f"INFERENCE OK ({v.get('prompt_tokens')} + {v.get('completion_tokens')} tokens, {v.get('ms', 0) / 1000:.1f} s)"); return 0
    say(f"INFERENCE NG: {v.get('why') or v}"); return 1


def show_dist(a):
    code, j = call(a, "POST", "/v1/launch/dist-check", {"force": True}, timeout=30)
    if code != 200:
        print("ERROR", why_of(j)); return 1
    ok = j.get("ok", j.get("combo_ok", True))
    errs = j.get("errors") or ([j["combo_why"]] if j.get("combo_why") and not ok else [])
    mem = j.get("memory") or {}
    print("verdict   " + ("OK" if ok else "NG: " + " / ".join(errs)))
    if mem.get("text"):
        print(f"memory    {mem['text']}" + (f"  ({mem['note']})" if mem.get("note") else ""))
    if j.get("actions"):
        print("actions   " + " / ".join(j["actions"]))
    print(f"weights   {j.get('state')}  ({j.get('ready_nodes')}/{j.get('total_nodes')} ready, need_dist={j.get('need_dist_nodes')}, blocked={j.get('blocked_nodes')})")
    print(f"summary   {j.get('summary')}")
    for n in j.get("nodes") or []:
        gb = (n.get("bytes") or 0) / 1e9
        fr = f"  ram={n['free_gb']:.1f}G" if n.get("free_gb") is not None else ""
        dk = f"  nvme={n['disk_free_gb']:.0f}G" if n.get("disk_free_gb") is not None else ""
        rel = "" if n.get("rel_ok", True) else ", auto-push:image"
        pl = ", auto-copy:placement" if n.get("place_need") else ""
        miss = (", missing: " + ",".join(n["missing"])) if n.get("missing") else ""
        why = f" ({n['why']})" if n.get("why") else ""
        print(f"  {n['name']:12s} {n['role']:8s} #{n['idx']}  {n['state']:12s} {gb:6.1f} GB{fr}{dk}{rel}{pl}{miss}{why}")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(prog="k31-launch", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    p.add_argument("--url", help="the launcher (default http://127.0.0.1:<LAUNCHER_PORT of the conf>)")
    p.add_argument("--conf", default=CONF, help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status"); sub.add_parser("parts"); sub.add_parser("check"); sub.add_parser("dist-check"); sub.add_parser("precheck")
    c = sub.add_parser("choose")
    c.add_argument("--tp", choices=["4", "8"], help="TP node count: 4 (4-node TP4 Slice-8) or 8 (8-node TP8)")
    c.add_argument("--pendants", help="Pendant node IDs (e.g. 12,13,14,15), or none | tp4 | tp8 | pen4 | all")
    c.add_argument("--format", choices=["exl3-3+mxfp4", "exl3-3", "mxfp4", "exl3-3+arq", "exl3-2+arq", "exl3-2", "exl3-1+2+arq"])
    c.add_argument("--set"); c.add_argument("--experts"); c.add_argument("--non-expert", choices=["bf16", "exl3-5"])
    c.add_argument("--head", choices=["bf16", "exl3-6"]); c.add_argument("--dspark", choices=["0", "1"])
    c.add_argument("--spec-tree", choices=["auto", "config", "on", "off"])
    c.add_argument("--kv-size"); c.add_argument("--lanes", type=int, choices=range(1, 9)); c.add_argument("--live-mix", choices=["0", "1"])
    c.add_argument("--combo"); c.add_argument("--placement"); c.add_argument("--mix"); c.add_argument("--usage", "--learn", dest="learn")
    s = sub.add_parser("save"); s.add_argument("name"); s.add_argument("--note"); s.add_argument("--overwrite", action="store_true")
    g = sub.add_parser("get"); g.add_argument("keys", nargs="*")
    t = sub.add_parser("set"); t.add_argument("pairs", nargs="+", metavar="KEY=VALUE")
    for n in ("start", "restart", "stop"):
        x = sub.add_parser(n)
        x.add_argument("--no-wait", action="store_true")
        x.add_argument("--timeout", type=int, default=14400, help="seconds to wait (default 14400)")
        if n != "stop":
            x.add_argument("--check", action="store_true")
    a = p.parse_args()
    fn = {"status": show_status, "parts": show_parts, "dist-check": show_dist, "precheck": show_dist, "choose": choose, "save": save, "get": get, "set": set_,
          "start": start, "restart": lambda a: start(a, "restart"), "stop": stop, "check": check}[a.cmd]
    sys.exit(fn(a))


if __name__ == "__main__":
    main()
