#!/usr/bin/env python3
"""vision_pack.py: extract Kimi-K3.1-Pro MoonViT + PatchMergerV2 BF16 weights into a single vision.safetensors.

Usage:
  python3 tools/weights/vision_pack.py pack --src /path/to/Kimi-K3.1-Pro --out /path/to/weights/parts/vision/vision.safetensors
  python3 tools/weights/vision_pack.py check /path/to/weights/parts/vision/vision.safetensors
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import time

EXPECTED_SHAPES = {
    "mm_projector.post_norm.weight": [7168],
    "mm_projector.proj.0.weight": [4096, 4096],
    "mm_projector.proj.2.weight": [7168, 4096],
    "vision_tower.encoder.final_layernorm.weight": [1024],
    "vision_tower.patch_embed.pos_emb.weight": [64, 64, 1024],
    "vision_tower.patch_embed.proj.weight": [1024, 3, 14, 14],
}
for _i in range(27):
    EXPECTED_SHAPES[f"vision_tower.encoder.blocks.{_i}.norm0.weight"] = [1024]
    EXPECTED_SHAPES[f"vision_tower.encoder.blocks.{_i}.wqkv.weight"] = [4608, 1024]
    EXPECTED_SHAPES[f"vision_tower.encoder.blocks.{_i}.wo.weight"] = [1024, 1536]
    EXPECTED_SHAPES[f"vision_tower.encoder.blocks.{_i}.norm1.weight"] = [1024]
    EXPECTED_SHAPES[f"vision_tower.encoder.blocks.{_i}.mlp.fc0.weight"] = [4096, 1024]
    EXPECTED_SHAPES[f"vision_tower.encoder.blocks.{_i}.mlp.fc1.weight"] = [1024, 4096]


def read_st_header(path):
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        hlen = struct.unpack("<Q", raw_len)[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def cmd_pack(args):
    t0 = time.time()
    idx_path = os.path.join(args.src, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        raise FileNotFoundError(f"missing {idx_path}")
    wmap = json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]

    missing = [k for k in sorted(EXPECTED_SHAPES) if k not in wmap]
    if missing:
        raise ValueError(f"missing {len(missing)} vision tensors in index: {missing[:5]}")

    extra = [
        k for k in wmap
        if (k.startswith("vision_tower.") or k.startswith("mm_projector.")) and k not in EXPECTED_SHAPES
    ]
    if extra:
        raise ValueError(f"unexpected vision tensors in index: {extra[:5]}")

    shard_headers = {}
    entries = []
    offset = 0
    for name in sorted(EXPECTED_SHAPES):
        shard_rel = wmap[name]
        shard_path = os.path.join(args.src, shard_rel)
        if shard_path not in shard_headers:
            shard_headers[shard_path] = read_st_header(shard_path)
        hdr, data_base = shard_headers[shard_path]
        meta = hdr[name]
        if meta["dtype"] != "BF16":
            raise ValueError(f"{name}: expected BF16, got {meta['dtype']}")
        if list(meta["shape"]) != EXPECTED_SHAPES[name]:
            raise ValueError(f"{name}: expected shape {EXPECTED_SHAPES[name]}, got {meta['shape']}")
        b0, b1 = meta["data_offsets"]
        nbytes = b1 - b0
        exp_bytes = 2
        for d in EXPECTED_SHAPES[name]:
            exp_bytes *= d
        if nbytes != exp_bytes:
            raise ValueError(f"{name}: expected {exp_bytes} bytes, got {nbytes}")
        pad = (64 - (offset % 64)) % 64
        offset += pad
        entries.append((name, EXPECTED_SHAPES[name], shard_path, data_base + b0, nbytes, pad, offset, offset + nbytes))
        offset += nbytes

    out_hdr = {"__metadata__": {"format": "k31-vision-bf16", "model": "Kimi-K3.1-Pro", "tensors": "168"}}
    for name, shape, _, _, _, _, out_b0, out_b1 in entries:
        out_hdr[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [out_b0, out_b1]}

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr_pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    hdr_bytes += b" " * hdr_pad

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_out = args.out + ".tmp"
    h = hashlib.sha256()

    prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
    with open(tmp_out, "wb") as out_f:
        out_f.write(prefix)
        h.update(prefix)
        open_shards = {}
        try:
            for _, _, shard_path, src_off, nbytes, pad, _, _ in entries:
                if pad:
                    z = b"\x00" * pad
                    out_f.write(z)
                    h.update(z)
                sf = open_shards.get(shard_path)
                if sf is None:
                    sf = open(shard_path, "rb")
                    open_shards[shard_path] = sf
                sf.seek(src_off)
                rem = nbytes
                while rem > 0:
                    chunk = sf.read(min(rem, 8 << 20))
                    if not chunk:
                        raise IOError(f"unexpected EOF in {shard_path}")
                    out_f.write(chunk)
                    h.update(chunk)
                    rem -= len(chunk)
        finally:
            for sf in open_shards.values():
                sf.close()

    os.replace(tmp_out, args.out)
    total_bytes = os.path.getsize(args.out)
    sha = h.hexdigest()
    meta_out = args.out + ".json"
    with open(meta_out, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "format": "k31-vision-bf16",
                "tensors": len(entries),
                "bytes": total_bytes,
                "sha256": sha,
                "created_unix": int(time.time()),
            },
            mf,
            indent=2,
        )
    print(f"VISION_PACK_OK tensors={len(entries)} bytes={total_bytes} sha256={sha} elapsed={time.time() - t0:.2f}s")
    return 0


def cmd_check(args):
    if not os.path.isfile(args.path):
        print(f"FAILED missing {args.path}", file=sys.stderr)
        return 1
    hdr, data_base = read_st_header(args.path)
    fsize = os.path.getsize(args.path)
    for name, exp_shape in sorted(EXPECTED_SHAPES.items()):
        meta = hdr.get(name)
        if not meta or meta.get("dtype") != "BF16" or list(meta.get("shape", [])) != exp_shape:
            print(f"FAILED tensor mismatch on {name}: {meta}", file=sys.stderr)
            return 1
        b0, b1 = meta["data_offsets"]
        if b0 < 0 or b1 > fsize - data_base:
            print(f"FAILED out-of-bounds offset on {name}: {b0}..{b1}", file=sys.stderr)
            return 1
    print(f"VISION_CHECK_OK tensors={len(EXPECTED_SHAPES)} bytes={fsize}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_pack = sub.add_parser("pack")
    p_pack.add_argument("--src", required=True)
    p_pack.add_argument("--out", required=True)
    p_chk = sub.add_parser("check")
    p_chk.add_argument("path")
    args = ap.parse_args()
    if args.cmd == "pack":
        sys.exit(cmd_pack(args))
    sys.exit(cmd_check(args))


if __name__ == "__main__":
    main()
