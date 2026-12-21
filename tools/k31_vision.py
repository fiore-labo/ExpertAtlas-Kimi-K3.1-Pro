#!/usr/bin/env python3
"""k31_vision.py: Kimi-K3.1-Pro MoonViT image preprocessor & KVS1 wire packer for k31_openai.py.

Matches official KimiK3Processor + KimiK3VisionProcessor + media_utils byte-for-byte:
  1. Preserves ORIGINAL image (width, height) in `<|media_begin|>image {w}x{h}<|media_content|><|media_pad|><|media_end|>`.
  2. navit_resize_image: patch_size=14, merge_kernel_size=2 (factor 28), in_patch_limit=65536, patch_limit_on_one_side=512.
  3. PIL BICUBIC resize -> after_resize chessboard alpha compositing (square_size=8, white=255, gray=180) ->
     uint8 right/bottom zero-padding -> float32 normalize ((x/255 - 0.5)/0.5, so padded pixels = -1.0) ->
     navit_patchify [P, 3, 14, 14] -> IEEE-754 RNE BF16.
  4. Expands `<|media_pad|>` (163605) to N_vis deterministic negative SHA-256 synthetic token IDs so host/pool.cpp
     prefix caching hits in 0 ms on multi-turn follow-ups and never collides across distinct same-resolution images.
"""
import base64
import collections
import hashlib
import io
import json
import math
import os
import struct
import sys
import threading
import urllib.request

import numpy as np

# Self-contained Pillow discovery (/opt/k31/bin/pylib staged by k31-install.sh)
_HERE = os.path.dirname(os.path.abspath(__file__))
_BIN_PYLIB = os.path.normpath(os.path.join(_HERE, "..", "bin", "pylib"))
if os.path.isdir(_BIN_PYLIB) and _BIN_PYLIB not in sys.path:
    sys.path.insert(0, _BIN_PYLIB)

try:
    from PIL import Image
    PIL_AVAILABLE = True
    PIL_ERR = ""
except Exception as _e:
    Image = None
    PIL_AVAILABLE = False
    PIL_ERR = str(_e)

KVS1_MAGIC = 0x3153564B  # "KVS1"
KVS1_HDR = struct.Struct("<IHHii")       # 16 bytes: magic, version, n_images, total_patches, total_vis_toks
KVS1_IMG = struct.Struct("<Qii4h")       # 24 bytes: sha64, tok_pos0, n_vis_toks, t, h, w, rsv
IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
MAX_IMAGES_PER_REQ = 64
MAX_IMAGE_BYTES = 32 * 1024 * 1024

DEFAULT_MEDIA_CFG = {
    "in_patch_limit": 65536,
    "patch_limit_on_one_side": 512,
    "patch_size": 14,
    "merge_kernel_size": 2,
    "fixed_output_tokens": None,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "transparent_bg_fill_stage": "after_resize",
    "transparent_bg_config": {
        "pattern": "chessboard",
        "chessboard_square_size": 8,
        "chessboard_square_on_top_left": True,
        "chessboard_white_value": 255,
        "chessboard_gray_value": 180,
    },
}

_CACHE_LOCK = threading.Lock()
_PREPROC_CACHE = collections.OrderedDict()  # sha256_hex -> PreprocessedImage
_PREPROC_CACHE_MAX = 32
_CHESS_CACHE = {}


class PreprocessedImage:
    __slots__ = ("sha64", "orig_w", "orig_h", "grid_t", "grid_h", "grid_w",
                 "n_patches", "n_vis_toks", "prompt_str", "neg_ids", "patches_bf16_bytes")

    def __init__(self, sha64, orig_w, orig_h, grid_h, grid_w, neg_ids, patches_bf16_bytes):
        self.sha64 = sha64
        self.orig_w = orig_w
        self.orig_h = orig_h
        self.grid_t = 1
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_patches = grid_h * grid_w
        self.n_vis_toks = (grid_h // 2) * (grid_w // 2)
        self.prompt_str = f"<|media_begin|>image {orig_w}x{orig_h}<|media_content|><|media_pad|><|media_end|>"
        self.neg_ids = neg_ids
        self.patches_bf16_bytes = patches_bf16_bytes


def load_media_config(model_dir):
    cfg = dict(DEFAULT_MEDIA_CFG)
    p = os.path.join(model_dir, "preprocessor_config.json")
    if os.path.isfile(p):
        try:
            raw = json.load(open(p, "r", encoding="utf-8"))
            mc = raw.get("media_proc_cfg")
            if isinstance(mc, dict):
                cfg.update(mc)
        except Exception:
            pass
    return cfg


def _f32_to_bf16_bytes(arr_f32):
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    bf16 = ((u32 + bias) >> np.uint32(16)).astype("<u2")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    if np.any(is_nan):
        bf16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2"), bf16)
    return bf16.tobytes()


def _make_negative_ids(sha64, n_vis_toks):
    idx = np.arange(n_vis_toks, dtype=np.uint64) ^ np.uint64(sha64)
    idx = (idx + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    idx = ((idx ^ (idx >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    idx = ((idx ^ (idx >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    idx = idx ^ (idx >> np.uint64(31))
    return (-1 - (idx & np.uint64(0x3FFFFFFF)).astype(np.int64)).tolist()


def _chessboard_bg(height, width, sq_size, top_left_white, white_val, gray_val):
    key = (height, width, sq_size, top_left_white, white_val, gray_val)
    bg = _CHESS_CACHE.get(key)
    if bg is not None:
        return bg
    ys = (np.arange(height, dtype=np.int32)[:, None] // sq_size)
    xs = (np.arange(width, dtype=np.int32)[None, :] // sq_size)
    target_mod = 1 if top_left_white else 0
    plane = np.where(((ys + xs) & 1) == target_mod, np.uint8(gray_val), np.uint8(white_val))
    bg = np.repeat(plane[:, :, None], 3, axis=2)
    if len(_CHESS_CACHE) < 64:
        _CHESS_CACHE[key] = bg
    return bg


def _fill_transparent_bg(image, bg_cfg):
    if not bg_cfg:
        return image.convert("RGB")
    if image.mode == "RGB":
        return image
    has_alpha = ("A" in image.getbands()) or ("transparency" in image.info)
    if not has_alpha:
        return image.convert("RGB")
    rgba = np.asarray(image.convert("RGBA"))
    h, w = rgba.shape[:2]
    pat = bg_cfg.get("pattern", "chessboard")
    if pat == "white":
        bg = np.full((h, w, 3), 255, dtype=np.uint8)
    elif pat == "black":
        bg = np.zeros((h, w, 3), dtype=np.uint8)
    elif pat == "gray":
        bg = np.full((h, w, 3), 128, dtype=np.uint8)
    else:
        bg = _chessboard_bg(
            h, w,
            int(bg_cfg.get("chessboard_square_size", 8)),
            bool(bg_cfg.get("chessboard_square_on_top_left", True)),
            int(bg_cfg.get("chessboard_white_value", 255)),
            int(bg_cfg.get("chessboard_gray_value", 180)),
        )
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    comp = (alpha * rgb + (1.0 - alpha) * bg.astype(np.float32)).astype(np.uint8)
    return Image.fromarray(comp)


def navit_resize_config(width, height, cfg):
    patch_size = int(cfg["patch_size"])
    merge_k = int(cfg["merge_kernel_size"])
    in_limit = int(cfg["in_patch_limit"])
    side_limit = int(cfg["patch_limit_on_one_side"])

    s1 = math.sqrt(in_limit / (max(1.0, width // patch_size) * max(1.0, height // patch_size)))
    s2 = (side_limit * patch_size) / float(width)
    s3 = (side_limit * patch_size) / float(height)
    scale = min(1.0, s1, s2, s3)

    new_w = min(max(1, int(width * scale)), side_limit * patch_size)
    new_h = min(max(1, int(height * scale)), side_limit * patch_size)
    factor = merge_k * patch_size
    pad_h = (factor - (new_h % factor)) % factor
    pad_w = (factor - (new_w % factor)) % factor
    return new_w, new_h, pad_w, pad_h


def _decode_image_bytes(spec):
    """Extract raw image bytes from OpenAI / Anthropic image content spec."""
    url = None
    if isinstance(spec, str):
        url = spec
    elif isinstance(spec, dict):
        if "url" in spec:
            url = spec["url"]
        elif "data" in spec and spec.get("type") == "base64":
            raw_b64 = spec["data"]
            return base64.b64decode(raw_b64)
        elif "b64_json" in spec:
            return base64.b64decode(spec["b64_json"])
    if not isinstance(url, str) or not url:
        raise ValueError("image_url is missing a valid 'url' string")

    if url.startswith("data:"):
        comma = url.find(",")
        if comma < 0:
            raise ValueError("malformed data: image URL")
        meta = url[:comma].lower()
        payload = url[comma + 1:]
        if ";base64" in meta:
            raw = base64.b64decode(payload)
        else:
            raw = urllib.request.unquote_to_bytes(payload)
    elif url.startswith(("http://", "https://")):
        if os.environ.get("K31_VISION_ALLOW_HTTP", "0") != "1":
            raise ValueError("remote HTTP(S) image URLs are disabled (use data:image/...;base64,... or set K31_VISION_ALLOW_HTTP=1)")
        req = urllib.request.Request(url, headers={"User-Agent": "k31-vision/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read(MAX_IMAGE_BYTES + 1)
    else:
        # Raw base64 fallback
        try:
            raw = base64.b64decode(url, validate=True)
        except Exception:
            raise ValueError("unsupported image URL scheme (expected data:image/...;base64,...)")

    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"image payload size ({len(raw)} bytes) exceeds {MAX_IMAGE_BYTES} bytes limit")
    return raw


def preprocess_image_bytes(raw_bytes, media_cfg=None):
    if not PIL_AVAILABLE:
        raise ValueError(f"Pillow (PIL) is unavailable for image decoding: {PIL_ERR}")
    cfg = media_cfg or DEFAULT_MEDIA_CFG
    digest = hashlib.sha256(raw_bytes).digest()
    sha_hex = digest.hex()
    with _CACHE_LOCK:
        hit = _PREPROC_CACHE.get(sha_hex)
        if hit is not None:
            _PREPROC_CACHE.move_to_end(sha_hex)
            return hit

    sha64 = struct.unpack("<Q", digest[:8])[0] or 1
    bg_cfg = cfg.get("transparent_bg_config")
    fill_stage = cfg.get("transparent_bg_fill_stage", "after_resize")

    img = Image.open(io.BytesIO(raw_bytes))
    img.load()
    if fill_stage == "before_resize":
        img = _fill_transparent_bg(img, bg_cfg)

    orig_w, orig_h = img.size
    if orig_w < 1 or orig_h < 1:
        raise ValueError(f"invalid image dimensions {orig_w}x{orig_h}")

    new_w, new_h, pad_w, pad_h = navit_resize_config(orig_w, orig_h, cfg)
    img_resized = img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
    if fill_stage == "after_resize":
        img_resized = _fill_transparent_bg(img_resized, bg_cfg)
    else:
        img_resized = img_resized.convert("RGB")

    arr_u8 = np.asarray(img_resized, dtype=np.uint8)
    if pad_h > 0 or pad_w > 0:
        arr_u8 = np.pad(arr_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)

    mean = np.asarray(cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
    std_inv = np.float32(1.0) / np.asarray(cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)
    norm = (arr_u8.astype(np.float32) / np.float32(255.0) - mean) * std_inv

    ps = int(cfg["patch_size"])
    H, W, C = norm.shape
    assert C == 3 and (H % ps) == 0 and (W % ps) == 0
    grid_h, grid_w = H // ps, W // ps
    # navit_patchify: (1, grid_h, ps, grid_w, ps, 3) -> transpose(0,1,3,5,2,4) -> (grid_h*grid_w, 3, ps, ps)
    patches = norm.reshape(1, grid_h, ps, grid_w, ps, 3).transpose(0, 1, 3, 5, 2, 4).reshape(-1, 3, ps, ps)
    patches_bf16 = _f32_to_bf16_bytes(patches)
    n_vis_toks = (grid_h // 2) * (grid_w // 2)
    neg_ids = _make_negative_ids(sha64, n_vis_toks)

    item = PreprocessedImage(sha64, orig_w, orig_h, grid_h, grid_w, neg_ids, patches_bf16)
    with _CACHE_LOCK:
        _PREPROC_CACHE[sha_hex] = item
        while len(_PREPROC_CACHE) > _PREPROC_CACHE_MAX:
            _PREPROC_CACHE.popitem(last=False)
    return item


def prepare_multimodal_messages(messages, media_cfg=None):
    """Scan OpenAI messages for image parts; returns (normalized_messages, list[PreprocessedImage]).
    For pure-text requests, returns (messages, []) with zero allocations or behavior change."""
    has_mm = False
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"):
                    has_mm = True
                    break
        if has_mm:
            break
    if not has_mm:
        return messages, []

    norm_msgs = []
    vis_items = []
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("content"), list):
            norm_msgs.append(m)
            continue
        new_parts = []
        for part in m["content"]:
            if not isinstance(part, dict):
                raise ValueError("message content list elements must be objects")
            ptype = part.get("type")
            if ptype in ("image_url", "image", "input_image"):
                if len(vis_items) >= MAX_IMAGES_PER_REQ:
                    raise ValueError(f"at most {MAX_IMAGES_PER_REQ} images per request are supported")
                spec = part.get("image_url") if ptype in ("image_url", "input_image") and "image_url" in part else (
                    part.get("image") if "image" in part else part.get("source")
                )
                raw = _decode_image_bytes(spec)
                item = preprocess_image_bytes(raw, media_cfg)
                vis_items.append(item)
                # encoding_k3._render_content_segments recognizes part["type"] in ["image", "image_url"]
                new_parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}})
            elif ptype in ("text", "input_text"):
                new_parts.append({"type": "text", "text": str(part.get("text", ""))})
            else:
                raise ValueError(f"unsupported content part type: {ptype!r}")
        nm = dict(m)
        nm["content"] = new_parts
        norm_msgs.append(nm)
    return norm_msgs, vis_items


def expand_media_pad_ids(ids, vis_items, media_pad_id=163605):
    """Replace each single <|media_pad|> token (163605) emitted by apply_chat_template with item.neg_ids."""
    if not vis_items:
        return ids
    out = []
    vi = 0
    for tid in ids:
        if tid == media_pad_id:
            if vi >= len(vis_items):
                raise ValueError("more <|media_pad|> tokens in prompt than attached images")
            out.extend(vis_items[vi].neg_ids)
            vi += 1
        else:
            out.append(tid)
    if vi != len(vis_items):
        raise ValueError(f"image placeholder mismatch: expanded {vi} of {len(vis_items)} images")
    return out


def pack_kvs1_blob(ids, vis_items):
    """Locate each image's negative synthetic token span in ids (after ByteResume) and build the KVS1 binary payload."""
    if not vis_items:
        return b""
    img_hdrs = []
    patch_blobs = []
    total_patches = 0
    total_vis_toks = 0
    search_from = 0
    n_ids = len(ids)

    for item in vis_items:
        first_neg = item.neg_ids[0]
        ntok = item.n_vis_toks
        pos0 = -1
        for p in range(search_from, n_ids - ntok + 1):
            if ids[p] == first_neg and ids[p:p + ntok] == item.neg_ids:
                pos0 = p
                break
        if pos0 < 0 or pos0 + ntok >= n_ids:
            raise ValueError("internal error: visual token span not found after prompt assembly")
        search_from = pos0 + ntok
        img_hdrs.append(KVS1_IMG.pack(
            item.sha64,
            pos0,
            ntok,
            item.grid_t,
            item.grid_h,
            item.grid_w,
            0,
        ))
        patch_blobs.append(item.patches_bf16_bytes)
        total_patches += item.n_patches
        total_vis_toks += ntok

    hdr = KVS1_HDR.pack(KVS1_MAGIC, 1, len(vis_items), total_patches, total_vis_toks)
    return hdr + b"".join(img_hdrs) + b"".join(patch_blobs)
