#!/usr/bin/env python3
"""k31_hf_pull.py: Hugging Face weight downloader and verifier for designated K3.1 storage nodes.

Runs inside the k31:<release> container (which bundles huggingface_hub and hf-xet) on each explicitly
designated weight storage node, writing directly into <host_root>/source/ without host pip/pipx setup.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES_SPEC_DIR = os.path.join(HERE, "sources")

CATALOG = {
    "original": {
        "repo": "moonshotai/Kimi-K3.1-Pro",
        "revision": "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e",
        "mode": "direct",
        "target": "original/Kimi-K3.1-Pro",
        "alt_targets": ["original", "Kimi-K3.1-Pro"],
        "files": 111,
        "bytes": 1561355965369,
        "catalog": "Kimi-K3.1-Pro.json",
        "desc": "Base model BF16 non-expert + MXFP4 experts",
    },
    "ne-exl3": {
        "repo": "fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit",
        "revision": None,
        "mode": "subdir",
        "subdir": "ne-exl3-v3",
        "target": "ne-exl3-v3",
        "alt_targets": ["ne-exl3"],
        "files": 188,
        "bytes": 33974460742,
        "catalog": "ne-exl3-v3.json",
        "desc": "Non-expert EXL3 5-bit + lm_head EXL3 6-bit",
    },
    "dspark": {
        "repo": "Inferact/Kimi-K3.1-Pro-DSpark",
        "revision": "e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f",
        "mode": "direct",
        "target": "dspark/Kimi-K3.1-Pro-DSpark",
        "alt_targets": ["dspark"],
        "files": 5,
        "bytes": 4959970337,
        "catalog": "Kimi-K3.1-Pro-DSpark.json",
        "desc": "DSpark speculative drafter",
    },
    "exl3-3": {
        "repo": "fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit",
        "revision": None,
        "mode": "subdir",
        "subdir": "exl3-3-v3",
        "target": "exl3-3-v3",
        "alt_targets": ["exl3-3-v3/experts"],
        "files": 1472,
        "bytes": 1024474049790,
        "catalog": "Kimi-K3.1-Pro-EXL3-3bit-v3cal-experts.json",
        "desc": "Routed experts EXL3 3-bit",
    },
    "exl3-2": {
        "repo": "fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit",
        "revision": None,
        "mode": "subdir",
        "subdir": "exl3-2-v3",
        "target": "exl3-2-v3",
        "alt_targets": ["exl3-2-v3/experts", "exl3-2"],
        "files": 1472,
        "bytes": 684131158053,
        "catalog": "Kimi-K3.1-Pro-experts-EXL3-2bit.json",
        "desc": "Routed experts EXL3 2-bit",
    },
    "exl3-1": {
        "repo": "fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit",
        "revision": None,
        "mode": "subdir",
        "subdir": "exl3-1-v3",
        "target": "exl3-1-v3",
        "alt_targets": ["exl3-1-v3/experts", "exl3-1"],
        "files": 1472,
        "bytes": 343788316666,
        "catalog": "Kimi-K3.1-Pro-experts-EXL3-1bit.json",
        "desc": "Routed experts EXL3 1-bit",
    },
    "arq-r1": {
        "repo": "fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit",
        "revision": None,
        "mode": "subdir",
        "subdir": "arq-k2r1",
        "target": "arq-k2r1",
        "alt_targets": ["arq-r1"],
        "files": 1472,
        "bytes": 340784077185,
        "catalog": "Kimi-K3.1-Pro-experts-ARQ-R1-3bit.json",
        "desc": "Routed experts ARQ R1 3-bit residuals",
    },
    "arq-r2": {
        "repo": "fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit",
        "revision": None,
        "mode": "subdir",
        "subdir": "arq-k2r2",
        "target": "arq-k2r2",
        "alt_targets": ["arq-r2"],
        "files": 1472,
        "bytes": 681088290751,
        "catalog": "Kimi-K3.1-Pro-experts-ARQ-R2-4bit.json",
        "desc": "Routed experts ARQ R2 4-bit residuals",
    },
}

PROFILES = {
    "tp4": ["original", "ne-exl3", "exl3-1", "exl3-2", "arq-r1", "arq-r2", "dspark"],
    "tp8": ["original", "ne-exl3", "exl3-2", "arq-r1", "arq-r2", "dspark"],
    "tp8-exl3-2": ["original", "ne-exl3", "exl3-2", "dspark"],
    "tp8-pen4": ["original", "ne-exl3", "exl3-3", "dspark"],
    "tp8-pen8": ["original", "ne-exl3", "dspark"],
}


def _load_catalog_spec(key):
    item = CATALOG[key]
    cfn = item.get("catalog")
    if not cfn:
        return None
    p = os.path.join(SOURCES_SPEC_DIR, cfn)
    if not os.path.isfile(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _walk_visible_files(root_dir):
    """Return {rel_path: size_bytes} for all non-hidden files under root_dir."""
    if not os.path.isdir(root_dir):
        return {}
    out = {}
    for base, dirs, files in os.walk(root_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            fp = os.path.join(base, fn)
            try:
                st = os.stat(fp)
            except OSError:
                continue
            if os.path.isfile(fp):
                rel = os.path.relpath(fp, root_dir).replace(os.sep, "/")
                out[rel] = st.st_size
    return out


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_folder_complete(source_dir, key, verify_sha256=False, sha256sums_path=None):
    """Verify whether source_dir holds a complete, byte-accurate copy of weight set `key`.
    Returns (ok: bool, found_rel_dir: str, reason: str).
    """
    item = CATALOG[key]
    spec = _load_catalog_spec(key)
    cands = [item["target"]] + [x for x in item.get("alt_targets", []) if x != item["target"]]
    last_reason = "not present"
    for rel in cands:
        d = os.path.join(source_dir, rel)
        if not os.path.isdir(d):
            continue
        got = _walk_visible_files(d)
        if not got:
            continue
        if spec and spec.get("files"):
            want = {f[0]: (int(f[1]), f[2] if len(f) > 2 else None) for f in spec["files"]}
            miss = [k for k in want if k not in got]
            bad_sz = [k for k, (sz, _) in want.items() if k in got and got[k] != sz]
            if miss or bad_sz:
                last_reason = f"{rel}: missing {len(miss)} file(s), size mismatch {len(bad_sz)} file(s)"
                continue
            if verify_sha256:
                pairs = [(k, sha) for k, (_, sha) in want.items() if sha]
                bad_sha = _verify_sha_pairs(d, pairs, key)
                if bad_sha:
                    return False, rel, f"{rel}: sha256 mismatch on {', '.join(bad_sha[:4])}"
            return True, rel, "ok"
        tot_b = sum(got.values())
        if len(got) != item["files"] or tot_b != item["bytes"]:
            last_reason = (f"{rel}: files={len(got)} (want {item['files']}), "
                           f"bytes={tot_b} (want {item['bytes']})")
            continue
        if verify_sha256 and sha256sums_path and os.path.isfile(sha256sums_path):
            sub_pfx = (item.get("subdir") or "").rstrip("/") + "/"
            pairs = []
            with open(sha256sums_path, encoding="utf-8", errors="replace") as sf:
                for ln in sf:
                    pts = ln.strip().split(None, 1)
                    if len(pts) != 2:
                        continue
                    sha, rpath = pts[0].lower(), pts[1].lstrip("*").strip()
                    if sub_pfx and rpath.startswith(sub_pfx):
                        rpath = rpath[len(sub_pfx):]
                    if rpath in got and len(sha) == 64:
                        pairs.append((rpath, sha))
            if len(pairs) != item["files"]:
                return False, rel, f"{rel}: SHA256SUMS has {len(pairs)} matching entries (want {item['files']})"
            bad_sha = _verify_sha_pairs(d, pairs, key)
            if bad_sha:
                return False, rel, f"{rel}: sha256 mismatch on {', '.join(bad_sha[:4])}"
        return True, rel, "ok"
    return False, "", last_reason


def _verify_sha_pairs(base_dir, pairs, label):
    if not pairs:
        return []
    bad = []
    tot = len(pairs)
    done = 0
    t0 = time.time()
    print(f"[verify] {label}: checking SHA-256 of {tot} file(s)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        fut_map = {ex.submit(_sha256_file, os.path.join(base_dir, rel)): (rel, want_sha) for rel, want_sha in pairs}
        for fut in concurrent.futures.as_completed(fut_map):
            rel, want_sha = fut_map[fut]
            done += 1
            try:
                got_sha = fut.result()
            except Exception:
                bad.append(rel)
                continue
            if got_sha.lower() != want_sha.lower():
                bad.append(rel)
            if done == tot or done % max(1, tot // 10) == 0:
                print(f"[verify] {label}: {done}/{tot} ({time.time() - t0:.1f} s)", flush=True)
    return sorted(bad)


def resolve_keys(profile="", weights_csv="", no_ne_exl3=False, no_dspark=False):
    keys = []
    if profile:
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r} (choose from {', '.join(PROFILES)})")
        for k in PROFILES[profile]:
            if no_ne_exl3 and k == "ne-exl3":
                continue
            if no_dspark and k == "dspark":
                continue
            if k not in keys:
                keys.append(k)
    if weights_csv:
        for raw in weights_csv.split(","):
            k = raw.strip()
            if not k:
                continue
            if k not in CATALOG:
                raise ValueError(f"unknown weight key {k!r} (choose from {', '.join(CATALOG)})")
            if k not in keys:
                keys.append(k)
    if not keys:
        raise ValueError("specify --profile <tp4|tp8|tp8-pen4|tp8-pen8> or --weights <key,...>")
    return keys


def cmd_list(args):
    if args.json:
        print(json.dumps({"profiles": PROFILES, "catalog": CATALOG}, indent=2))
        return 0
    print("Profiles:")
    for p, ks in PROFILES.items():
        tot_gb = sum(CATALOG[k]["bytes"] for k in ks) / 1e9
        print(f"  {p:<10} ({tot_gb:6.1f} GB): {', '.join(ks)}")
    print("\nWeight sets:")
    for k, it in CATALOG.items():
        gb = it["bytes"] / 1e9
        rev = f" @ {it['revision'][:10]}" if it["revision"] else ""
        print(f"  {k:<10} {gb:7.2f} GB  source/{it['target']:<28} {it['repo']}{rev}")
    return 0


def cmd_resolve(args):
    try:
        keys = resolve_keys(args.profile, args.weights, args.no_ne_exl3, args.no_dspark)
    except ValueError as e:
        sys.stderr.write(f"ERROR {e}\n")
        return 2
    out = [{"key": k, **CATALOG[k]} for k in keys]
    print(json.dumps({"keys": keys, "items": out}))
    return 0


def cmd_probe(args):
    sdir = args.source_dir
    os.makedirs(sdir, exist_ok=True)
    free_b = shutil.disk_usage(sdir).free
    have = {}
    for k in CATALOG:
        ok, rel, why = check_folder_complete(sdir, k, verify_sha256=False)
        have[k] = {"ok": ok, "path": rel, "why": why}
    res = {"source_dir": sdir, "free_bytes": free_b, "have": have}
    if args.json:
        print("K31HFP|" + json.dumps(res))
    else:
        print(f"source_dir={sdir} free={free_b / 1e9:.1f} GB")
        for k, v in have.items():
            if v["ok"]:
                print(f"  [OK] {k:<10} source/{v['path']}")
    return 0


def cmd_pull(args):
    sdir = args.source_dir
    os.makedirs(sdir, exist_ok=True)
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    for k in keys:
        if k not in CATALOG:
            sys.stderr.write(f"ERROR unknown weight key: {k}\n")
            return 2
    rev_overrides = {}
    for rv in args.revision or []:
        if "=" not in rv:
            sys.stderr.write(f"ERROR --revision expects KEY=REV, got {rv!r}\n")
            return 2
        rk, rval = rv.split("=", 1)
        rev_overrides[rk.strip()] = rval.strip() or None

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "16")
    token = os.environ.get("HF_TOKEN") or None

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        sys.stderr.write(f"ERROR huggingface_hub is not available in this container: {e}\n")
        return 1

    for idx, key in enumerate(keys, 1):
        item = CATALOG[key]
        rev = rev_overrides.get(key, item["revision"])
        if not args.force:
            ok, rel, _ = check_folder_complete(sdir, key, verify_sha256=False)
            if ok:
                print(f"[{idx}/{len(keys)}] SKIP {key}: already complete at source/{rel}", flush=True)
                continue

        gb = item["bytes"] / 1e9
        rev_s = f" (revision {rev[:12]})" if rev else ""
        print(f"[{idx}/{len(keys)}] PULL {key} ({gb:.2f} GB) from {item['repo']}{rev_s} -> source/{item['target']}", flush=True)
        t0 = time.time()

        if item["mode"] == "direct":
            dst = os.path.join(sdir, item["target"])
            os.makedirs(dst, exist_ok=True)
            snapshot_download(
                repo_id=item["repo"],
                revision=rev,
                local_dir=dst,
                token=token,
                max_workers=args.max_workers,
            )
            do_sha = (not args.skip_sha256) and (item["bytes"] <= 50_000_000_000 or args.verify_sha256)
            ok, _, why = check_folder_complete(sdir, key, verify_sha256=do_sha)
            if not ok:
                sys.stderr.write(f"ERROR verification failed for {key}: {why}\n")
                return 1
            cache_sub = os.path.join(dst, ".cache")
            if os.path.isdir(cache_sub):
                shutil.rmtree(cache_sub, ignore_errors=True)
        else:
            subdir = item["subdir"]
            stage_dir = os.path.join(sdir, f".hf-stage-{key}")
            os.makedirs(stage_dir, exist_ok=True)
            snapshot_download(
                repo_id=item["repo"],
                revision=rev,
                local_dir=stage_dir,
                token=token,
                max_workers=args.max_workers,
                allow_patterns=[f"{subdir}/*", "SHA256SUMS", "LICENSE", "README.md"],
            )
            staged_sub = os.path.join(stage_dir, subdir)
            if not os.path.isdir(staged_sub):
                sys.stderr.write(f"ERROR downloaded repository {item['repo']} has no {subdir}/ folder\n")
                return 1
            sha_file = os.path.join(stage_dir, "SHA256SUMS")
            do_sha = (not args.skip_sha256) and (item["bytes"] <= 50_000_000_000 or args.verify_sha256)
            # Temporarily verify inside stage_dir before atomic move into source_dir
            ok, _, why = check_folder_complete(stage_dir, key, verify_sha256=do_sha, sha256sums_path=sha_file)
            if not ok:
                sys.stderr.write(f"ERROR verification failed for {key}: {why}\n")
                return 1
            dst = os.path.join(sdir, item["target"])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                hold = os.path.join(sdir, f".replaced-{key}-{int(time.time())}")
                os.replace(dst, hold)
                shutil.rmtree(hold, ignore_errors=True)
            os.replace(staged_sub, dst)
            shutil.rmtree(stage_dir, ignore_errors=True)

        dt = max(0.001, time.time() - t0)
        print(f"[{idx}/{len(keys)}] DONE {key}: source/{item['target']} verified ({gb:.2f} GB in {dt:.1f} s)", flush=True)

    return 0


def main():
    ap = argparse.ArgumentParser(description="K3.1 Hugging Face weight downloader for designated storage nodes")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("list", help="list profiles and Hugging Face repositories")
    p_ls.add_argument("--json", action="store_true")

    p_rs = sub.add_parser("resolve", help="resolve weight keys for a profile or explicit list")
    p_rs.add_argument("--profile", default="")
    p_rs.add_argument("--weights", default="")
    p_rs.add_argument("--no-ne-exl3", action="store_true")
    p_rs.add_argument("--no-dspark", action="store_true")

    p_pr = sub.add_parser("probe", help="probe local source/ directory completeness and free disk space")
    p_pr.add_argument("--source-dir", required=True)
    p_pr.add_argument("--json", action="store_true")

    p_pl = sub.add_parser("pull", help="download and verify assigned weight keys into --source-dir")
    p_pl.add_argument("--source-dir", required=True)
    p_pl.add_argument("--keys", required=True, help="comma-separated weight keys to pull onto this node")
    p_pl.add_argument("--force", action="store_true", help="re-download even if already verified")
    p_pl.add_argument("--verify-sha256", action="store_true", help="force full SHA-256 readback even on >50 GB sets")
    p_pl.add_argument("--skip-sha256", action="store_true", help="skip SHA-256 readback (size and file list still checked)")
    p_pl.add_argument("--max-workers", type=int, default=4)
    p_pl.add_argument("--revision", action="append", default=[], help="override revision as KEY=REV")

    a = ap.parse_args()
    if a.cmd == "list":
        sys.exit(cmd_list(a))
    if a.cmd == "resolve":
        sys.exit(cmd_resolve(a))
    if a.cmd == "probe":
        sys.exit(cmd_probe(a))
    if a.cmd == "pull":
        sys.exit(cmd_pull(a))


if __name__ == "__main__":
    main()
