#!/usr/bin/env python3
"""k31_launcher.py: the K3.1 endpoint's launcher, as
Expert Atlas GLM-5.3's tf_launcher.py. One process on the head node (topology.yaml's head), port 8141
(the front's + 10):
  - GET /panel: the panel page (k31_panel.html beside this file), the same address while the engine runs or not
  - /v1/launch/status, start, stop, restart, settings, nodes, check: answered here
  - every other path (the OpenAI routes, /health, the panel's /v1/experts/*, /v1/launch/allocs ...): passed to the front at
    127.0.0.1:FRONT_PORT, streamed; 503 {"error": {"message": "the engine is not running"}} while it is down
Starts and stops through k31ctl.sh (beside this file) with <DATA>/conf/k31.conf (bash KEY=value), which the settings
screen reads and writes (a copy aside before every save). The thinking settings are the front's (<panel dir>/thinking.json,
POST /v1/thinking while it runs). Background: the front's /health every second, the nodes (k31ctl.sh nodes) every 5 s.
No key (as Expert Atlas): the LAN only.
The package: this file is /opt/k31/tools/k31_launcher.py in the image k31:<release>, run as the container k31-launcher on the
head (k31-install.sh makes it: --restart unless-stopped, the host network and pid namespace, the fleet's root at /w read
only with conf/ launcher/ panel/ dumps/ logs/ writable, /run/k31, the launcher's own ssh key in conf/ssh). The paths:
  DATA  (K31_DATA, default ~/expertatlas/kimi31)  this process's view of the fleet's root: /w in the container
  conf  DATA/conf/k31.conf (the settings, CONF_SCHEMA 2) and DATA/conf/topology.yaml (the fleet: nodes, addresses,
        the head, the RDMA devices; k31-install.sh writes it), DATA/releases/<release>.json (a release and where it is)
  the fleet's root on every node (HOST_ROOT): topology.yaml's host_root (ssh commands and docker's bind sources)
By hand (development, from a source tree): K31_DATA=~/expertatlas/kimi31 python3 tools/k31_launcher.py --port 8149
Its record: /run/k31/launcher.log (RAM), DATA/logs/launcher.log with LOG_MODE=disk (log_follow).
Standard library and PyYAML (both in the image and on DGX OS)."""
import argparse, base64, fcntl, gzip, hashlib, http.client, json, os, queue, random, re, shlex, shutil, signal, struct, subprocess, sys, tempfile, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HOME = os.path.expanduser("~")
TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
import k31_ring_topo
PHASES = ["check", "caches", "pendant", "engine", "drafter", "front", "smoke"]
# the paths, from constants only: DATA (above), the package's root (bin/, tools/, VERSION,
# MANIFEST.json: /opt/k31 in the image; a source tree's root by hand), the schema of the conf this code reads
DATA = os.environ.get("K31_DATA") or os.path.join(HOME, "expertatlas", "kimi31")
APP = os.path.dirname(TOOLS)
# 3: WEIGHT_SET (an older release must not start with it silently); k31-install.sh build
# reads the next line as it is (no comment on it)
CONF_SCHEMA = 7
# 7: LEARN (the learning data the front begins with:
# <panel dir>/usage/<name>.json, one or none; default seed-ops8, the presets'). 6 -> 7 sets CONF_SCHEMA only
# 6: PLACEMENT (a placement of the experts: which go to the
# Pendants, against the experts part's map; empty = the part's map). 5 -> 6 sets CONF_SCHEMA only
# 5: EXPERTS_MIX (a mixed set of the experts' bits: the EXL3-3 part
# EXPERTS with a chosen set of experts in MXFP4 from a second part; empty = off). 4 -> 5 sets CONF_SCHEMA only
# 4: the weight parts. EXPERTS / HEAD / DSPARK (1 / 0)
# choose them (the launch screen); WEIGHT_SET, WEIGHT_ENV, TP_NODES, PENDANT_LINKS, PEX_MAP and PEX_DIR are gone: the TP
# nodes are topology.yaml's, the Pendants and the engine's weight switches come from the chosen parts (layout_of)


def app_version():
    try:
        return open(os.path.join(APP, "VERSION")).read().strip() or "dev"
    except OSError:
        return "dev"


def app_series():
    try:
        return (json.load(open(os.path.join(APP, "MANIFEST.json"))).get("series") or "").strip()
    except (OSError, ValueError):
        return "R2"
VERSION = app_version()
SERIES = app_series()


def data_path(d):
    """a container path under /w (the fleet's root) as this process sees it"""
    return os.path.join(DATA, d[len("/w/"):]) if d.startswith("/w/") else d


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------- the settings table
# key: (default, rule, when, group, label, help). when: start (the next start), live (the front's thinking settings:
# at once while it runs, kept for the next start), launcher (this process's next start), readonly
INT = lambda lo, hi, step=1: {"type": "int", "min": lo, "max": hi, "step": step}
TEXT = lambda pat, mx=400: {"type": "text", "pattern": pat, "max": mx}
ENUM = lambda *o: {"type": "enum", "options": list(o)}
BOOL = {"type": "bool"}
PATH = TEXT(r"^(/[A-Za-z0-9._/-]*)?$", 200)
WORDS = TEXT(r"^[A-Za-z0-9._=:,/+ -]*$", 600)
G_MODEL, G_KV, G_SIZE, G_FOLD, G_CLOSE, G_MULTI, G_SPEC, G_GPU, G_P12, G_TP4, G_NODES, G_W, G_MEM, G_SRV, G_LOG = (
    "モデルとエンジン", "KV と context length", "思考と答えの大きさ", "中間整理", "思考完了時整理", "同時推論", "投機デコード",
    "GPU 制御オフロード", "12bit 可逆圧縮 (BF16 Lossless)", "2パス高精度推論・NVMe階層 (TP4)", "ノードと並列", "ウェイトの読み方", "メモリ", "サーバー", "ログ")
G_SPEC = "Speculative decoding (DSpark)"      # this group's names in English
G_DUMP = "ダンプ"
# the weight cycle's ms for 1..8 rows by configuration (the experts part's format and Pendant count, the non-experts), measured on the
# maker's fleet (lab 20261130-dspcost: mbcheck s1..s8 after 16K tokens, the endpoint's settings); DSP_COST "" = this
# one. A configuration not measured takes the one of its Pendant count, else the 12-node one. DSP_DRAFT_AUTO: DSpark's
# ms for one draft (generate --dspark, its "draft X ms a step")
DSP_COST_AUTO = {
    ("exl3-3", 4, "exl3-5"): "60.9,72.3,85.5,95.6,108.4,119.4,128.4,131.1",      # 12 nodes (generate, adaptive <= 7: 4-10 % faster than the table of before)
    ("exl3-3+mix", 4, "exl3-5"): "59.7,70.7,82.7,91.4,99.8,108.0,114.3,121.7",
    ("exl3-3+arq", 4, "exl3-5"): "63.0,76.2,89.2,100.1,108.3,116.7,123.9,132.0",
    ("exl3-3", 4, "bf16"): "88.5,98.5,109.4,119.7,127.7,135.5,144.8,148.4",
    ("mxfp4", 8, "bf16"): "91.0,101.9,111.0,120.3,130.3,138.9,147.8,155.1",      # 16 nodes, a new install's default
    ("mxfp4", 8, "exl3-5"): "65.9,77.8,88.5,97.8,107.4,116.0,124.8,131.9",
    ("s8-234", 0, "exl3-5"): "37.8,44.2,51.0,57.5,63.9,70.2,76.5,82.8",          # 8 nodes TP8 Slice-8 2/3/4-bit ARQ
    ("s8-234-tp4", 0, "exl3-5"): "85.0,98.0,111.0,124.0,137.0,150.0,163.0,176.0", # 4 nodes TP4 Slice-8 2/3/4-bit ARQ + NVMe tier
    ("s8-1234-tp4", 0, "exl3-5"): "52.0,58.0,64.0,70.0,76.0,82.0,88.0,94.0",      # 4 nodes TP4 Slice-8 1/2/3/4-bit ARQ (100% VRAM resident)
}
DSP_COST_FALLBACK = "101.3,109.4,117.6,125.6,132.5,139.6,148.3,158.3"      # the table of before 11-30
DSP_DRAFT_AUTO = "7.6"
SETTINGS = {
    "NAME": ("kimi-k3.1-pro", TEXT(r"^[A-Za-z0-9._-]{1,64}$"), "start", G_MODEL, "モデル名", ["/v1/models と応答に出す名前。"]),
    "MODEL": ("/w/model", PATH, "readonly", G_MODEL, "tokenizer と設定", ["フロントが読む tokenizer と chat template の場所（コンテナの中のパス。部品 base の model/）。"]),
    # the engine, the Pendant daemon, the front, the panel, this launcher and k31ctl.sh are one
    # release: the image k31:<RELEASE> (was IMAGE + ENGINE_BIN + PEXD_BIN + ENGINE_TREE + FRONT_TREE: CONF_SCHEMA 1)
    # the names on the screens say Version, not 版
    "RELEASE": ("", TEXT(r"^([0-9]{8}-[0-9a-f]{8})?$"), "start", G_MODEL, "Version",
                ["次の起動に使うプログラムの Version（イメージ k31:<この値>）。全部の台に配って照合したもの（k31-install.sh push）。ウェイトは含まない。"]),
    "DEV_STAGE": ("", TEXT(r"^[A-Za-z0-9._-]{0,64}$"), "start", G_MODEL, "開発 Version",
                  ["空でなければ、各台の <root>/dev/<この名前>/（bin/ と tools/）を Version の中身の代わりに使う（k31-install.sh dev）。"]),
    "CONF_SCHEMA": (CONF_SCHEMA, INT(1, 99), "readonly", G_MODEL, "設定の形の Version", []),
    "CONTEXT_LENGTH": (1048576, INT(16384, 1048576, 16384), "start", G_KV, "max model len",
                       ["1 つの要求（prompt と応答の合計）の上限。16,384 の倍数。フロントの --context。モデルの上限は 1,048,576。"]),
    "KV_SIZE": (0, INT(0, 4194304, 16384), "start", G_KV, "KV サイズ",
                ["pool の KV が持てる位置の合計（全部の会話で分け合う）。16,384 の倍数。エンジンの --cmax。max model len 以上。",
                 "自動: 構成に合わせる（TP4 DCP4: 606,208、TP8 EXL3 5bit: 1,310,720、BF16: 1,048,576）。",
                 "1 ランクの KV は KV サイズ ÷ DCP × 30.8 KB（DCP2 で 1,310,720: 20.2 GB）。"]),
    "DCP": ("4", ENUM("1", "2", "4", "8"), "start", G_KV, "KV の分担 (DCP)", ["KV を何台で分けて持つか。大きいほど 1 台の KV は小さく、長い文脈が入る。"]),
    "POOL": (1, BOOL, "start", G_KV, "pool cache", ["会話の KV と状態を残し、次のターンで続きから計算する。同時推論に要る。"]),
    # the conversations whose state is kept; the engine gets twice as many saved states (K31_POOL_SNAPS: S0 and the end S2
    # of each, host/serve.cpp). Was POOL_SNAPS (the states themselves); a conf with it is read as half (conf_read)
    "POOL_SESSIONS": (8, INT(1, 32), "start", G_KV, "キャッシュ可能セッション",
                      ["続きから計算できるように状態を残せる会話の数（実行中の会話も含む、既定 8）。1 会話に状態 2 つ（約 122 MB/ランク）。エンジンにはこの 2 倍を渡す（K31_POOL_SNAPS）。"]),
    "MAX_TOKENS": (196608, INT(1024, 1048576), "start", G_SIZE, "max_tokens の既定", ["要求が max_tokens を指定しないときの 1 回の応答の上限。"]),
    "THINKING_SHARE": (60, INT(0, 100), "live", G_SIZE, "思考の上限", ["max_tokens のうち思考に使える割合。0 か 100 で上限なし。推論画面の [ REASONING CONTROL ] と同じ値。"]),
    "THINKING_AT_BUDGET": (1, BOOL, "live", G_SIZE, "上限の手前で整理", ["思考の上限の少し手前で一度、思考を整理させて続ける。"]),
    "THINKING_MARGIN": (10, INT(0, 50), "live", G_SIZE, "整理する手前の幅", ["上限の何 % 手前で整理するか（10 = 上限の 90 %）。"]),
    "THINKING_FOLD": ("off", ENUM("off", "checkpoint", "branch", "recent"), "live", G_FOLD, "中間整理", ["off: しない。checkpoint: 思考の中で整理。branch: 応答の横で要約（K3.1 ではこちらが短くなる）。recent: 古い部分を捨てる。"]),
    "THINKING_FOLD_SHARE": (100, INT(0, 100), "live", G_FOLD, "整理する間隔", ["max_tokens の何 % ごとに整理するか（最低 1,024 トークン）。100: 上限まで整理しない。"]),
    "THINKING_FOLD_MAX": (0, INT(0, 1000), "live", G_SIZE, "整理の回数の上限", ["1 回の応答で中間整理する回数の上限。0 = 上限なし。"]),
    "THINKING_FOLD_AT_CLOSE_SHARE": (0, BOOL, "live", G_CLOSE, "思考完了時整理", ["思考の上限まで考えたとき、答えの前に思考を整理させる。推論画面の [ REASONING CONTROL ] と同じ値。"]),
    "LANES": (2, INT(1, 8), "start", G_MULTI, "同時推論", ["同時に動かす要求の数（レーン）。pool cache が要る。"]),      # was 4
    "DECODE_SHARE": (30, INT(0, 100, 5), "start", G_MULTI, "GPU の配分（起動時）", ["長い prompt と decode が重なる間の decode の割合。推論画面でも動作中に変えられる。"]),
    "SHORT_PROMPT": (8192, INT(0, 1048576), "start", G_MULTI, "優先 prompt（起動時）", ["新しく計算する分がこの token 数以下の prompt を先に一度に計算する。0 = なし。"]),
    "SHORT_PREEMPT": (1, BOOL, "start", G_MULTI, "実行中の prefill も追い越す（起動時）", ["優先 prompt が、実行中の長い prefill を塊の切れ目で追い越す。"]),
    # English names; a weight cycle = one pass of the whole model (92
    # layers) that checks the rows of a step (the current token and the drafts) at once
    "DSPARK": (1, BOOL, "start", G_SPEC, "DSpark", ["下書きモデル（DSpark）を使う。部品 dspark が要る。",
                                                       "DSpark が次の数トークンを予想し（下書き）、本体が 1 ウェイトサイクルでまとめて確かめる。当たった分だけ一度に進む。出力の中身は変わらない。"]),
    "SPEC_TREE": ("auto", ENUM("auto", "config", "on", "off"), "now", G_SPEC, "Tree verification (SpecTree)",
                  ["DSpark の複数候補枝（最大 4 枝）を木構造マスクでまとめて検証するか。稼働中もそのまま切り替わる。",
                   "自動判別: 構成・温度に加えて推論の中身（思考タグ・予測確信度・採択トークン数）からステップごとに自動でオン/オフを切り替える。構成連動: 2bit 構成または temperature > 0 でオン、3/4bit 貪欲デコードでオフ。"]),
    "SPEC": (12, INT(1, 16), "start", G_SPEC, "Max tokens per weight cycle", ["1 ウェイトサイクル（モデル全体を 1 回通す計算）で本体が確かめるトークンの上限: 今のトークン 1 + 下書き・SpecTree 分岐・Copy 検証で最大 11（既定 12）。"]),
    "DSP_ADAPT": (1, BOOL, "start", G_SPEC, "Adaptive draft length", ["オン: DSpark の確信度と下の 2 つの時間から、サイクルごとに下書きの数を決める（外れそうなら短く）。オフ: 毎回上限まで。速さだけが変わる。"]),
    "COPY_DRAFT": (1, BOOL, "start", G_SPEC, "Copy draft & Copy-SpecTree",
                   ["オン（既定）: プロンプトや既生成文脈に同じトークン列が出現したとき、DSpark を動かさず最大 15 トークン（複数候補時は Copy-SpecTree 分岐木）を 0 ms で提案する。コーディングや定型出力が速くなる。オフ: DSpark のみ。"]),
    "DSP_COST": ("", TEXT(r"^[0-9.,]{0,200}$"), "start", G_SPEC, "Weight cycle time table (ms)", ["確かめる行が 1〜8 のときの 1 ウェイトサイクルの時間（ms、8 つ）。Adaptive draft length の判断だけに使う。",
                                                                                                  "空: 構成ごとに測った表（expert の部品・混成・non-expert から決まる。2026-11-30 測定、混成は 2026-12-04）。"]),
    "DSP_DRAFT_MS": (DSP_DRAFT_AUTO, TEXT(r"^[0-9.]{1,8}$"), "start", G_SPEC, "Draft time (ms)", ["DSpark が 1 回下書きする時間（ms。7 トークンを一度に出す）。Adaptive draft length の判断だけに使う。2026-11-30 測定。"]),
    "GPU_SAMP": (1, BOOL, "start", G_GPU, "GPU ネイティブ Sampling・qlog 転送省略",
                 ["temperature > 0 の確率計算・上位候補抽出・投機検証前処理をすべて GPU カーネルで完結させ、DSpark の不要な qlog ホスト転送を省く（K31_GPU_SAMP）。"]),
    "DSP_COMMIT_GRAPH": (1, BOOL, "start", G_GPU, "DSpark KV コミット CUDA Graph",
                         ["各ステップ末尾の DSpark 8層 KV リング更新（約 48 カーネル起動）を採択長ごとの単一 CUDA Graph 起動に圧縮する（K31_DSP_COMMIT_GRAPH）。"]),
    "FUSE_SYNC": (1, BOOL, "start", G_GPU, "Forward〜AllGather 単一 Sync 融合",
                  ["Forward 実行中に候補抽出・RoCE AllGather・結果 D2H を同一ストリームへ直列投入し、ステップあたりの CPU 同期待ちを 1 回に統合する（K31_FUSE_SYNC）。"]),
    "SV_BURST": (4, INT(1, 16), "start", G_GPU, "1パス自律ロックステップ・バースト数",
                 ["単一レーン 1パス推論時に、管理 LAN の毎ステップ制御通信を省いて全ランク自律ロックステップで連続実行するステップ数（1〜16、既定 4、1 で毎ステップ通信）（K31_SV_BURST）。"]),
    "DSP_P12": (1, BOOL, "start", G_P12, "DSpark draft モデル 12bit 可逆圧縮",
                ["DSpark（下書きモデル・Markov Head）の BF16 重みを 0 ULP ビット完全一致のまま 12bit 可逆形式（P12）で保持する（約 116 MB/ランク節約・DRAM 読込 25 % 削減。外れ値の多い列は自動除外）（K31_DSP_P12）。"]),
    "REM_P12": (1, BOOL, "start", G_P12, "DSA Indexer wq_b 12bit 可逆直接ロード",
                ["長文脈 DSA Indexer の大型 BF16 射影 wq_b [4096, 1536]×24層を重複 BF16 なしで直接 12bit 可逆形式（P12）へロードし、常駐 VRAM と Decode 毎ステップの DRAM 読込を約 74.5 MB/ランク削減する（TP4・TP8・TP8+Pendant 共通）（K31_REM_P12）。"]),
    "MLAT_12": ("off", ENUM("off", "auto", "on"), "start", G_P12, "MLA 潜在 KV キャッシュ 12bit 可逆圧縮 (MLAT12)",
                ["MLA 潜在 KV キャッシュ（576 BF16 = 1,152 B/行）を固定ストライド 896 B/行（-22.2 %）に 0 ULP 可逆圧縮し、ハードウェア TMA + ワープ内展開で参照する（K31_MLAT_12）。",
                 "off（既定）: 通常文脈（TP4 600K・TP8 1M 等）は Prefill/Decode 速度を優先してオフ。auto: 超長文脈（TP8 1,310,720 token 以上・TP4 DCP4 819,200 token 以上）で自動オン。on: 常時オン。"]),
    "ROCE_P12": (1, BOOL, "start", G_P12, "TP8 Switch RoCE 集団通信 12bit 可逆圧縮 (ROCE12)",
                 ["TP8 / TP8+Pendant の非同期 Prefill 集団通信（AS_X 入力 Broadcast・AS_R Attention/Shared ReduceScatter・AS_M Routed MoE ReduceScatter）を 512 B → 416 B（-18.75 %）へ 0 ULP 可逆圧縮して RDMA 転送量を削減する（K31_ROCE_P12）。"]),
    "TP4_2PASS": (0, BOOL, "start", G_TP4, "2パス高精度推論（起動時の既定）",
                  ["TP4（1/2/3/4bit 構成）の起動時の精度モード。オン: 1パス目の 1bit/2bit 下書きから使用 expert と迷い度を判定して 3/4bit へ一時昇格し、自己 SpecTree で 2パス目を高速検証する。稼働中も [ LAUNCH ] の「推論精度モード」からすぐにオン/オフできる（K31_TP4_2PASS）。"]),
    "TP4_2PASS_K": (16, INT(4, 128), "start", G_TP4, "2パス推論のチャンク長 (K)",
                    ["1パス目でまとめて下書きしてから 3/4bit 昇格・2パス検証を行うトークン数（4〜128、既定 16）（K31_TP4_2PASS_K）。"]),
    "TP4_2PASS_OVERLAP": (1, BOOL, "start", G_TP4, "2パス非同期 NVMe 先読みオーバーラップ",
                          ["1パス目の層実行中（xl_log 監視）・サブステップ中・Prefill 直後・2パス検証裏の 4 段階で SSD O_DIRECT 先読みを重ね、昇格待ち時間を圧縮する（K31_TP4_2PASS_OVERLAP）。"]),
    "S8_KL_CAP": (0, INT(0, 896), "start", G_TP4, "TP4 Prefill 昇格上限 (KL CAP)",
                  ["TP4 Prefill 時に 1 層あたり NVMe から高ビット昇格する expert 数の基準上限（層の総 KL 感度に比例配分）。自動 = 既定値（64）。32〜64 で Prefill 速度と精度のバランスを調整できる（K31_S8_KL_CAP）。"]),
    "RANK_PORT": (29700, INT(1024, 65535), "start", G_NODES, "待受ポート", []),
    # "now": in k31.conf for the next start, and while the
    # endpoint runs moved at once (k31ctl.sh cores: every node's threads re-pinned, the containers' cpusets changed)
    "ENGINE_CORES": ("a725", ENUM("a725", "os"), "now", G_NODES, "CPU", ["エンジンと Pendant のスレッドを置く CPU コア。A725 は A725 だけ（熱が少ない）、A725/X925 は全部のコア（通信のスレッドは X925）。",
                                                                           "起動したまま切り替わる（1 秒かからない）。"]),
    "MMAX": (3968, INT(512, 7936, 64), "start", G_NODES, "prefill の 1 回の行", ["prefill の塊の行数（エンジンと Pendant）。"]),
    # the weights the start reads are parts (tools/weights/k31_weights.py makes them into
    # weights/parts/ of every node; weights/catalog/ on the head): the experts part (its format and its map: which Pendants)
    # and base always, ne5 / head6 / dspark as chosen; the launch screen chooses them
    "EXPERTS": ("", TEXT(r"^([A-Za-z0-9._-]{1,64})?$"), "start", G_W, "expert",
                ["ロードする切り分け済み expert 部品名（experts-s8-tp4、experts-s8-tp8、experts-exl3-3-<id> など）。",
                 "既定は空（未選択・そのままでは起動不可）で、起動画面 [ LAUNCH ] で構成を選ぶと自動設定されます。Pendant の台数と接続先ノードは部品のマップで決まります。"]),
    # a mixed set: weights/mixes/<name>.json + <name>.u8 on the head (k31_mix.py
    # makes them; the start copies the u8 to every node's log directory): which experts are read in MXFP4 from the set's
    # second part, the rest in EXL3-3 from EXPERTS (the set's base)
    "TP_WORLD": ("auto", ENUM("auto", "4", "8"), "start", G_NODES, "TPノード数",
                 ["起動に使う TP ノード数（4: 先頭 4 台 TP4 単体 Slice-8、8: 8 台 TP8）。auto: topology.yaml と EXPERTS 設定から自動判定。"]),
    "TOPOLOGY": ("auto", ENUM("auto", "full", "ring4"), "start", G_NODES, "TP 配線トポロジー",
                 ["TP ノード間の ConnectX-7 配線方式。auto: 4 台時はスイッチ（full）かスイッチなし直結リング（ring4）かを LLDP と /24 サブネットから自動判定（8 台以上は full）。full: 200GbE スイッチ接続。ring4: 4 台スイッチなし直結リング（port 0 → 次ノード port 1 交差配線、4 半分 200Gb/s × 2 方向）。"]),
    "PENDANTS": ("auto", TEXT(r"^(auto|none|[0-9, ]{0,80})$"), "start", G_NODES, "Pendantノード",
                 ["起動に使う Pendant ノード ID（カンマ区切り）。none: 0 台（4 台 TP4 単体 / 8 台 TP8 単体）。auto: 現在の EXPERTS 設定から自動判定。"]),
    "SOURCE_NODES": ("auto", TEXT(r"^(auto|[0-9, ]{0,80})$"), "start", G_W, "ウェイト保存ノード",
                     ["切り分け前のベースウェイト（source/）を置くノード ID（カンマか空白で並べる。head ノードを含めて指定可能）。",
                      "既定は auto: topology.yaml の source_nodes（未指定時は head ノードのみ）を使います。"]),
    "EXPERT_FMT": ("auto", ENUM("auto", "exl3-3+mxfp4", "exl3-3", "mxfp4", "exl3-3+arq", "exl3-2+arq", "exl3-2", "exl3-1+2+arq"), "start", G_W, "expert ウェイト形式",
                   ["使うノード構成に対してロードする expert の量子化構成（exl3-1+2+arq / exl3-2+arq / exl3-2 / exl3-3+mxfp4 / exl3-3 / mxfp4 / exl3-3+arq）。",
                    "既定は auto: いまの EXPERTS / EXPERTS_MIX / EXPERTS_ARQ の設定から自動判定します。"]),
    "EXPERTS_MIX": ("", TEXT(r"^([A-Za-z0-9._-]{1,64})?$"), "start", G_W, "expert の混成",
                    ["TP8+Pendant の EXL3-3 + MXFP4 混成時に使う 4bit 初期割り当てセット名（選んだ expert を MXFP4 4bit、残りを EXL3 3bit でロード。例: 同梱プリセット mix-17192-3805ab5f）。",
                     "既定は空（混成なし）。TP4 / TP8 単体では空のまま使い、12 台混成を選ぶと [ LAUNCH ] が自動でセットを設定します。"]),
    "EXPERTS_ARQ": ("", TEXT(r"^([A-Za-z0-9._-]{1,64})?$"), "start", G_W, "expert の ARQ",
                    ["12 台 EXL3-3 + ARQ 構成専用の動的 4bit キャッシュ部品名（EXL3-3 と同じマップの experts-arq-<aid>）。EXPERTS_MIX とは排他。",
                     "既定は空（不使用）。TP4 / TP8 単体の Slice-8 ARQ 構成は s8_cache/ を直接読むため、空のまま動作します。"]),
    # a placement: weights/placements/<name>.json + .map (k31_place.py) or panel/placements/ (the panel's expert移動 · 保存); the
    # start copies the slices of the moved experts to the nodes first when they are not there (k31_weights.py place build)
    "PLACEMENT": ("", TEXT(r"^([A-Za-z0-9._-]{1,64})?$"), "start", G_W, "expert の配置",
                  ["Pendant 構成でどの expert を Pendant 側に置くかのカスタム配置名（例: 同梱プリセット place-p4-25、またはパネルの expert移動・保存で作成）。",
                   "既定は空: 切り分け部品の元マップの配置をそのまま使います。"]),
    # the learning data: <panel dir>/usage/<name>.json (the panel's 学習データ保存, the presets' seed-ops8); the ring's order
    # and expert最適化 read it plus the run's counts. Nothing is saved at a stop any more
    "LEARN": ("", TEXT(r"^([A-Za-z0-9._-]{1,64})?$"), "start", G_W, "使用頻度データ",
              ["起動時に読み込む過去の expert 使用回数データ（パネル [ BITS ] の「使用頻度データ保存」で作成したもの、または同梱 seed-ops8）。円の並び順と expert最適化 はこれに今回の回数を足して使います（停止時に自動保存はしません）。",
               "既定は空: 過去データは読み込まず、今回の起動中の回数だけを使います。"]),
    "NON_EXPERT": ("bf16", ENUM("bf16", "exl3-5"), "start", G_W, "non-expert",
                   ["Attention・KDA・共有 expert などの非 expert 層の精度。BF16 は元の重み（12bit 可逆保持で約 14 GB/台、16 台構成向け）、EXL3 5bit は量子化重み（約 3.9 GB/台、空きメモリが約 10 GB/台増え・decode 約 2 割高速）。",
                    "単体の初期値は BF16 ですが、[ LAUNCH ] で TP4・TP8・TP8+Pendant 4 台構成を選ぶと EXL3 5bit に自動設定されます。"]),
    "HEAD": ("bf16", ENUM("bf16", "exl3-6"), "start", G_W, "head",
             ["出力層（head）のウェイト精度。BF16 は部品 base 内（約 5.2 GB/台）、EXL3 6bit は部品 head6（約 1.9 GB/台）。",
              "単体の初期値は BF16（TP8+Pendant 構成で使用）で、[ LAUNCH ] で TP4・TP8 単体構成を選ぶと空きメモリを確保するため EXL3 6bit に自動設定されます。"]),
    "VISION": ("auto", ENUM("auto", "on", "off"), "start", G_MODEL, "Vision (MoonViT)",
               ["画像入力（MoonViT + PatchMergerV2 BF16, 853 MiB）の有効化。auto: weights/parts/vision/vision.safetensors があれば自動有効化。off: 無効（追加メモリ 0 MB）。"]),
    "EXTRA_ENV": ("K31_MOE_PLANE8=0 K31_PF_BF16=1 K31_XLIVE=1 K31_DSP_LOG=0", WORDS, "start", G_MODEL, "そのほかの環境変数",
                  ["エンジンに渡す K31_*（K31_MOE_PLANE16=0 は Pendant では使えない）。ウェイトの読み方のキー（K31_NE、K31_HEAD、K31_XMX、K31_X3、K31_PEX など）は部品から決まる: ここに書くと上書きになり、起動画面に「ウェイトの上書きあり（保証しない）」と出る。"]),
    "MEM_STOP_GB": (2, INT(2, 16), "start", G_MEM, "メモリ残量がこれを下回ったらエンジン停止", ["起動中も動作中も、どれかの台の MemAvailable がこれを下回ったら全部止める（2 GB 以上）。"]),
    "DROP_CACHES": (1, BOOL, "start", G_MEM, "起動前にキャッシュを捨てる", ["16 台の page cache を起動の前に捨てる。"]),
    "READY_TIMEOUT": (900, INT(120, 7200), "start", G_MEM, "起動の待ち時間", ["エンジンの準備ができるまで待つ秒数。"]),
    "FRONT_PORT": (8131, INT(1024, 65535), "start", G_SRV, "API のポート", ["フロント（OpenAI 互換）のポート。"]),
    "ENGINE_PORT": (8132, INT(1024, 65535), "start", G_SRV, "エンジンのポート", ["フロントがランク 0 に話すポート（127.0.0.1）。"]),
    "LAUNCHER_PORT": (8141, INT(1024, 65535), "launcher", G_SRV, "パネルのポート", ["このランチャーのポート。ランチャーを起動し直すと効く。"]),
    "PANEL_DIR": ("/w/panel", PATH, "readonly", G_SRV, "パネルの保存先", ["パネルの設定・保存した割り当て・思考の設定（コンテナの中のパス）。"]),
    "SWAP": (1, BOOL, "start", G_SRV, "稼働中の入れ替え", ["パネルの expert移動 で、稼働中に expert を TP と Pendant の間で入れ替える。"]),
    "LIVE_MIX": (1, BOOL, "start", G_W, "3/4bit ライブ入れ替え",
                 ["既定はオン: 推論を一切止めずに裏スレッドで実使用頻度・KL 感度（Soft-Pin）に応じて高ビット枠と低ビット枠の expert をリアルタイムに入れ替えます。",
                  "オフ: 起動時の初期割り当てに固定します。"]),
    "PROMO_TP4_X2": (0, INT(0, 66976), "start", G_W, "TP4 2bit 昇格枠",
                     ["TP4（1/2/3/4bit 構成）で起動時に常時 2bit へ昇格して保持する expert 枠数。",
                      "既定は「自動」: 起動完了時の空きメモリが約 3 GB になる枠数を構成から自動計算します（606K KV 時は 2,850 枠・約 2.94 GB/台）。「指定」に切り替えると任意の枠数に固定できます。"]),
    "PROMO_TP4_ARQ": (0, INT(0, 32000), "start", G_W, "TP4 3/4bit 昇格枠",
                      ["TP4（1/2/3/4bit・2/3/4bit 構成）で起動時に常時 3/4bit (ARQ) へ昇格して保持する expert 枠数。",
                       "既定は「自動」: 起動完了時の空きメモリが約 3 GB になる枠数を構成から自動計算します（1/2/3/4bit・606K KV 時は 810 枠・約 1.23 GB/台）。「指定」に切り替えると任意の枠数に固定できます。"]),
    "PROMO_TP8_ARQ": (0, INT(0, 64000), "start", G_W, "TP8 3/4bit 昇格枠",
                      ["TP8 単体（2/3/4bit・3/4bit ARQ 構成）で起動時に常時 3/4bit (ARQ) へ昇格して保持する expert 枠数。",
                       "既定は「自動」: 起動完了時の空きメモリが約 3 GB になる枠数を構成から自動計算します（1.18M KV 時は 5,610 枠・約 4.22 GB/台）。「指定」に切り替えると任意の枠数に固定できます。"]),
    "PROMO_MIX_TP": (0, INT(0, 82432), "start", G_W, "TP 4bit (MXFP4) 昇格枠",
                     ["TP8+Pendant（EXL3-3 + MXFP4 混成）で起動時に TP 8 台側へ 4bit (MXFP4) で常駐させる合計 expert 枠数。",
                      "既定は「自動」: 起動完了時の空きメモリが約 3 GB になる枠数を構成から自動計算します（1.05M KV 時は 18,560 枠・約 11.53 GB/台）。「指定」に切り替えると任意の枠数に固定できます。"]),
    "PROMO_MIX_PEN": (0, INT(0, 32000), "start", G_W, "Pendant 4bit (MXFP4) 昇格枠（1台あたり）",
                      ["TP8+Pendant（EXL3-3 + MXFP4 混成）で起動時に Pendant 1 台あたりへ 4bit (MXFP4) で常駐させる expert 枠数。",
                       "既定は「自動」: 起動完了時の空きメモリが約 3 GB になる枠数を構成から自動計算します（Pendant 4 台時は 848 枠/台・約 4.21 GB/台、4 台計 3,392 枠）。「指定」に切り替えると任意の枠数に固定できます。"]),
    "BYTE_RESUME": ("on", ENUM("on", "log", "off"), "start", G_SRV, "byte resume", ["次のターンの prompt を、前の応答の token の切れ目に合わせてキャッシュを続ける。"]),
    "SMOKE": (1, BOOL, "start", G_SRV, "起動時推論テスト", ["起動の最後に 1 つ質問して答えを確かめる。"]),
    # the front's Clock: every node's GPU clock down (300 MHz) after IDLE_CLOCK_S seconds with nothing on the engine, up before the next
    # job; each node needs k31_clockd.py (root: k31-install.sh clockd install), a node without it is left as it is
    "IDLE_CLOCK": (1, BOOL, "start", G_SRV, "GPUアイドリング", ["オン: 推論がない時間が続いたら全台の GPU を 300 MHz に下げ、次の要求の前に戻す（パネルの [ NODE ] に月の印）。各台に k31_clockd（k31-install.sh clockd install、root）が要る。入っていない台はそのまま。",
                                                                         "オフ: クロックに触らない。"]),
    "IDLE_CLOCK_S": (30, INT(5, 3600), "start", G_SRV, "クロックを下げるまでの秒数", ["要求も入れ替えもない時間がこの秒数続いたら下げる。"]),
    "IDLE_CLOCK_PORT": (8139, INT(1024, 65535), "start", G_SRV, "クロックの常駐のポート", ["各台の k31_clockd のポート（clockd install と同じ値）。"]),
    "NVME_APST": ("extend", ENUM("extend", "off", "os"), "now", G_SRV, "稼働中の SSD 省電力 (APST)",
                  ["5秒 / 60秒（既定）: エンジンの起動時に各ノードの NVMe APST スリープ待ち時間を長くし（5 秒で PS3 / 60 秒で PS4）、LiveMix / ARQ 裏読みの復帰待ちを無くしつつ、停止時に OS 標準の省電力設定へ自動で戻す。",
                   "常時オフ (PS0): エンジンの稼働中は NVMe APST を無効化（常時 PS0）し、停止時に OS 標準の省電力設定へ戻す。",
                   "OS 標準: NVMe の省電力設定を変更しない（稼働中も変更すればすぐに切り替わる）。"]),
    # the structured output: the front's K31_STRUCTURED* (k31ctl.sh passes them); on by default
    "STRUCTURED": (1, BOOL, "start", G_SRV, "構造化出力", ["オン（既定）: response_format（json_object / json_schema）と、tool_choice の required・名前を指定した呼び出しを、その JSON の形に縛る。",
                                                          "オフ: 前と同じ（縛らない）。"]),
    "STRUCTURED_AUTO": (1, BOOL, "start", G_SRV, "構造化出力: auto のツール", ["オン（既定）: tool_choice が auto か無しのときも、ツールの呼び出しを宣言された名前・スキーマに縛る。"]),
    "STRUCTURED_DRAFTS": (1, BOOL, "start", G_SRV, "構造化出力: DSpark draft", ["縛った答えでも DSpark の下書きを使う。オフ: 答えは 1 ステップ 1 トークン（思考は下書きあり）。"]),
    "STRUCTURED_ROW2_TEXT": (0, BOOL, "start", G_SRV, "構造化出力: 呼び出しの前の文", ["response_format とツール（auto）が一緒のとき、呼び出しの前に文を置ける形にする。"]),
    "STRUCTURED_WAIT_S": (15, INT(1, 120), "start", G_SRV, "構造化出力: 待ち", ["エンジンに接続し直したあと、要求が語彙の受け渡しを待つ秒数。"]),
    # the engine ranks', the Pendant daemons', the front's
    # output: a file of each in RAM (ram: <node>:/run/k31/<start>/, no docker log) or on the disk (disk: ~/expertatlas/kimi31/logs/<start>/);
    # the launcher's own record follows at once (/run/k31/launcher.log | ~/expertatlas/kimi31/logs/launcher.log). k31ctl.sh logs reads them
    "LOG_MODE": ("ram", ENUM("ram", "disk"), "start", G_LOG, "ログの置き場",
                 ["メモリ: ストレージに書かない。各台の /run/k31/<起動の時刻>/ に置き、2 回あとの起動か OS の再起動で消える。",
                  "ディスク: 各台の ~/expertatlas/kimi31/logs/<起動の時刻>/ に書く（調査のとき）。直近 10 回の起動のぶんを残す。",
                  "エンジン・Pendant・窓口は次の起動から、ランチャー自身の記録はすぐに切り替わる。"]),
    "LOG_RAM_MB": (16, INT(1, 256), "start", G_LOG, "メモリのログの上限", ["1 つのログ（台と役割ごと）の上限 MB。超えると古い半分を捨てる。"]),
    "LOG_DISK_MB": (512, INT(16, 8192, 16), "start", G_LOG, "ディスクのログの上限", ["1 つのログ（台と役割ごと）の上限 MB。超えると古い半分を捨てる。"]),
    "FRONT_TRACE": ("/w/k31trace", PATH, "start", G_LOG, "応答の記録",
                    ["ログの置き場がディスクのときだけ、応答の token の文字を要求ごとにここへ書く（試験用）。空 = 書かない。"]),
    # read by this launcher at once (conf_read, not the running start's)
    "HANG_S": (60, INT(20, 3600), "now", G_DUMP, "ハングの判定",
               ["要求があるのに計算が進まない時間がこの秒数を超えたら、ハングの疑いとする。"]),
    "HANG_DUMP": (1, BOOL, "now", G_DUMP, "ハングの疑いでダンプ",
                  ["止めずに取れるもの（各台のログの末尾、プロセスとスレッドの状態、GPU、カーネルの記録、窓口の状態とスレッド）を ~/expertatlas/kimi31/dumps/ に保存する。新しい 20 個・合計 2 GB まで残す。"]),
    "HANG_ACTION": ("none", ENUM("none", "stop"), "now", G_DUMP, "ダンプの後", ["ハングの疑いでダンプを取った後。"]),
    # on by default: a TP rank that stalls ends the run through the engine's 30 s
    # link timeout before HANG_S, so this is the dump such a run leaves (once a run, ~200 KB)
    "DUMP_ON_EXIT": (1, BOOL, "now", G_DUMP, "異常終了でダンプ", ["稼働中にエンジン・Pendant・窓口のどれかが消えたとき。"]),
    "DUMP_ON_FAIL": (0, BOOL, "now", G_DUMP, "起動の失敗でダンプ", []),
    "DUMP_ON_MEM": (0, BOOL, "now", G_DUMP, "メモリ不足の停止でダンプ", ["空きメモリで全部止めた後に。"]),
}
RADIO = {"NON_EXPERT": {"bf16": "BF16", "exl3-5": "EXL3 5bit"}, "HEAD": {"bf16": "BF16", "exl3-6": "EXL3 6bit"},      # shown as radio buttons, with these names
         "TOPOLOGY": {"auto": "自動判別", "full": "スイッチ", "ring4": "リング (4台直結)"},
         "SPEC_TREE": {"auto": "自動判別", "config": "構成連動", "on": "オン", "off": "オフ"},
         "ENGINE_CORES": {"a725": "A725", "os": "A725/X925"},
         "NVME_APST": {"extend": "5秒 / 60秒（推奨）", "off": "常時オフ (PS0)", "os": "OS 標準"},
         "LOG_MODE": {"ram": "メモリ", "disk": "ディスク"},
         "HANG_ACTION": {"none": "何もしない", "stop": "停止"}}
# 0 = by the non-experts (k31ctl.sh resolves the same): the KV size and the saved states
AUTO = {"KV_SIZE": {"bf16": 1048576, "exl3-5": 1310720}, "POOL_SESSIONS": {"bf16": 6, "exl3-5": 8}}


def start_conf_of(sc):      # a start-conf.json written before POOL_SESSIONS: its POOL_SNAPS as conversations
    c = dict(sc["conf"]) if sc and sc.get("conf") else None
    if c is not None and "POOL_SESSIONS" not in c and isinstance(c.get("POOL_SNAPS"), int):
        c["POOL_SESSIONS"] = (c.pop("POOL_SNAPS") + 1) // 2
    return c


def _tp4_dcp_of(vals):
    try:
        d = int(str((vals or {}).get("DCP") or "4").strip())
    except Exception:
        d = 4
    if d >= 4:
        return 4
    return 2 if d == 2 else 1


def _is_tp4_conf(vals):
    if vals.get("EXPERTS") == "experts-s8-tp4" or str(vals.get("TP_WORLD") or "auto").strip() == "4":
        return True
    if str(vals.get("TP_WORLD") or "auto").strip() == "8":
        return False
    try:
        T = topo()
        return len(tp_order(T)) == 4
    except Exception:
        return False


def resolved(vals, k):
    if vals[k] == 0 and _is_tp4_conf(vals):
        if k == "POOL_SESSIONS":
            return 4
        if k == "KV_SIZE":
            d = _tp4_dcp_of(vals)
            return 606208 if d >= 4 else min(606208, 196608 * d)
    return AUTO[k].get(vals["NON_EXPERT"], AUTO[k]["bf16"]) if k in AUTO and vals[k] == 0 else vals[k]


def dsp_cost_of(vals):
    """ DSP_COST as the start passes it: the one set, else the table measured for this configuration"""
    if vals.get("DSP_COST"):
        return vals["DSP_COST"]
    x = vals.get("EXPERTS") or ""
    if x == "experts-s8-tp4" or str(vals.get("TP_WORLD") or "auto") == "4":
        if str(vals.get("EXPERT_FMT") or "") == "exl3-1+2+arq":
            return DSP_COST_AUTO["s8-1234-tp4", 0, "exl3-5"]
        return DSP_COST_AUTO["s8-234-tp4", 0, "exl3-5"]
    if x == "experts-s8-tp8":
        return DSP_COST_AUTO["s8-234", 0, "exl3-5"]
    r = part_rec(x) or {}
    fmt, npex = r.get("format") or "", int((r.get("map") or {}).get("n_pex") or 0)
    got = DSP_COST_AUTO.get((fmt + "+arq", npex, vals.get("NON_EXPERT"))) if vals.get("EXPERTS_ARQ") else None
    got = got or (DSP_COST_AUTO.get((fmt + "+mix", npex, vals.get("NON_EXPERT"))) if vals.get("EXPERTS_MIX") else None)
    got = got or DSP_COST_AUTO.get((fmt, npex, vals.get("NON_EXPERT")))
    if not got:
        got = next((v for (f, n, _), v in sorted(DSP_COST_AUTO.items()) if f == fmt and n == npex), None)
    return got or DSP_COST_AUTO.get(("exl3-3", 4, "exl3-5")) or DSP_COST_FALLBACK
GROUPS = [G_MODEL, G_KV, G_SIZE, G_FOLD, G_CLOSE, G_MULTI, G_SPEC, G_GPU, G_P12, G_TP4, G_NODES, G_W, G_MEM, G_SRV, G_LOG, G_DUMP]
GROUP_HELP = {
    G_W: ["通常は起動画面 [ LAUNCH ] で構成を選ぶと連動して自動設定される項目です。手動で個別に切り替える場合だけ変更します（各行の i で役割と既定値の動作を表示）。"],
}
# Readonly internal container paths & schema version are omitted from [ ENGINE SETTINGS ]; all user-configurable items are shown.
ES_HIDE = {
    "MODEL", "CONF_SCHEMA", "PANEL_DIR",
}
LIVE = {"THINKING_SHARE": "share", "THINKING_AT_BUDGET": "at_budget", "THINKING_MARGIN": "fold_margin", "THINKING_FOLD": "fold",
        "THINKING_FOLD_SHARE": "fold_share", "THINKING_FOLD_MAX": "fold_max", "THINKING_FOLD_AT_CLOSE_SHARE": "at_close_share"}


# ------------------------------------------------------------------------------------------------- the topology
# design v3 V16: the fleet's
# fixed facts, DATA/conf/topology.yaml (k31-install.sh writes the first one from the nodes it probes):
#   schema: 1
#   user: <the ssh user on every node>      host_root: <the fleet's root on every node>      tz: Asia/Tokyo
#   head: <id>        (TP rank 0, the front, this launcher, the release registry)
#   nccl: {hca: rocep1s0f1, socket_ifname: enp1s0f1np1}         (the TP network NCCL uses)
#   pendant_link: {devs: [rocep1s0f0, roceP2p1s0f0], ifnames: [enp1s0f0np0, enP2p1s0f0np0]}   (a Pendant cable's halves)
#   registry_port: 5000
#   nodes:
#     - {id: 0, name: node-0, addr: 10.0.0.10, tp: {addr: 10.0.1.10, gid: 3}, link: {addr: 10.2.0.1}}
#     - {id: 8, name: node-8, addr: 10.0.0.18, link: {addr: 10.2.0.2, peer: 0}}
# addr: the management address (ssh); tp: a node that can hold a TP rank (its NCCL address and RoCE v2 GID index); link:
# its Pendant cable (a Pendant node: its address there, which TP node is on the other end). TP8 / Pendant8 stay fixed
TOPO = {"key": None, "t": None, "err": None}
_IP = re.compile(r"^(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$")
_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def topo_path():
    return os.path.join(DATA, "conf", "topology.yaml")


def topo_check(t):
    """the normalized topology of a parsed topology.yaml, or ValueError(why)"""
    if not isinstance(t, dict) or t.get("schema") != 1:
        raise ValueError("schema: 1 が要る")
    out = {"schema": 1}
    for k, pat in (("user", r"^[a-z_][a-z0-9_-]{0,31}$"), ("host_root", r"^/[A-Za-z0-9._/-]{1,200}$"), ("tz", r"^[A-Za-z0-9_+/-]{1,64}$")):
        v = str(t.get(k, "Asia/Tokyo" if k == "tz" else ""))
        if not re.fullmatch(pat, v):
            raise ValueError(f"{k}: {v!r}")
        out[k] = v.rstrip("/") if k == "host_root" else v
    tmode = str(t.get("topology", "auto")).strip().lower()
    if tmode == "ring":
        tmode = "ring4"
    if tmode not in ("auto", "full", "ring4"):
        raise ValueError(f"topology: {tmode!r} (auto / full / ring4)")
    out["topology"] = tmode
    nc = t.get("nccl")
    if nc is None and tmode in ("auto", "ring4"):
        nc = {"hca": "rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1", "socket_ifname": "auto"}
    nc = nc or {}
    if not (isinstance(nc, dict) and re.fullmatch(r"^[A-Za-z0-9_,]{1,120}$", str(nc.get("hca", ""))) and _NAME.fullmatch(str(nc.get("socket_ifname", "")))):
        raise ValueError("nccl: {hca, socket_ifname}")
    out["nccl"] = {"hca": str(nc["hca"]), "socket_ifname": str(nc["socket_ifname"])}
    pl = t.get("pendant_link") or {"devs": ["rocep1s0f0", "roceP2p1s0f0"], "ifnames": ["enp1s0f0np0", "enP2p1s0f0np0"]}
    devs, ifs = pl.get("devs"), pl.get("ifnames")
    if not (isinstance(devs, list) and isinstance(ifs, list) and devs and len(devs) == len(ifs) and all(_NAME.fullmatch(str(x)) for x in devs + ifs)):
        raise ValueError("pendant_link: {devs: [...], ifnames: [...]} (同じ数)")
    out["link"] = {"devs": [str(x) for x in devs], "ifnames": [str(x) for x in ifs]}
    pl2 = t.get("pendant_link2") or {"devs": ["rocep1s0f1", "roceP2p1s0f1"], "ifnames": ["enp1s0f1np1", "enP2p1s0f1np1"]}
    devs2, ifs2 = pl2.get("devs"), pl2.get("ifnames")
    if not (isinstance(devs2, list) and isinstance(ifs2, list) and devs2 and len(devs2) == len(ifs2) and all(_NAME.fullmatch(str(x)) for x in devs2 + ifs2)):
        raise ValueError("pendant_link2: {devs: [...], ifnames: [...]} (同じ数)")
    out["link2"] = {"devs": [str(x) for x in devs2], "ifnames": [str(x) for x in ifs2]}
    rp = t.get("registry_port", 5000)
    if not isinstance(rp, int) or not 1024 <= rp <= 65535:
        raise ValueError(f"registry_port: {rp!r}")
    out["registry_port"] = rp
    nodes = {}
    for x in t.get("nodes") or []:
        if not isinstance(x, dict) or not isinstance(x.get("id"), int) or not 0 <= x["id"] <= 999 or x["id"] in nodes:
            raise ValueError(f"nodes: id {x.get('id') if isinstance(x, dict) else x!r}")
        n = x["id"]
        name, addr = str(x.get("name", f"node-{n}")), str(x.get("addr", ""))
        if not _NAME.fullmatch(name) or not _IP.fullmatch(addr):
            raise ValueError(f"nodes: id {n} の name / addr")
        tp = x.get("tp")
        if tp is True or (isinstance(tp, dict) and not tp.get("addr") and tp.get("gid") is None):
            tp_norm = {"addr": "", "gid": -1, "ring": True}
        elif tp is not None:
            if not (isinstance(tp, dict) and _IP.fullmatch(str(tp.get("addr", ""))) and isinstance(tp.get("gid"), int) and -1 <= tp["gid"] <= 255):
                raise ValueError(f"nodes: id {n} の tp: {{addr, gid}} または tp: true")
            tp_norm = {"addr": str(tp["addr"]), "gid": int(tp["gid"])}
        else:
            tp_norm = None
        ln = x.get("link")
        if ln is not None and not (isinstance(ln, dict) and _IP.fullmatch(str(ln.get("addr", ""))) and isinstance(ln.get("peer", -1), int)):
            raise ValueError(f"nodes: id {n} の link: {{addr, peer}}")
        ln2 = x.get("link2")
        if ln2 is not None and not (isinstance(ln2, dict) and _IP.fullmatch(str(ln2.get("addr", ""))) and isinstance(ln2.get("peer"), int)):
            raise ValueError(f"nodes: id {n} の link2: {{addr, peer}}")
        nodes[n] = {"id": n, "name": name, "addr": addr, "tp": tp_norm,
                    "link": dict(ln) if ln else None, "link2": dict(ln2) if ln2 else None}
    if not nodes:
        raise ValueError("nodes が空")
    seen = {}
    used_peers = {}
    for n, x in nodes.items():      # one machine one id: two ids on one address would be counted as two nodes
        if x["addr"] in seen:
            raise ValueError(f"nodes: id {seen[x['addr']]} と {n} が同じ addr {x['addr']}")
        seen[x["addr"]] = n
        peer = (x["link"] or {}).get("peer")
        if peer is not None:
            if not (peer in nodes and nodes[peer]["tp"]):
                raise ValueError(f"nodes: id {n} の link.peer {peer} は TP の台の id")
            if peer in used_peers:
                raise ValueError(f"nodes: TP id {peer} に複数の Pendant ケーブル（id {used_peers[peer]} と {n}）")
            used_peers[peer] = n
        if x["link2"] is not None:
            peer2 = x["link2"].get("peer")
            if x["tp"] or peer is None:
                raise ValueError(f"nodes: id {n} の link2 は link.peer を持つ Pendant 台のみ設定可能")
            if not (peer2 in nodes and nodes[peer2]["tp"]) or peer2 == peer:
                raise ValueError(f"nodes: id {n} の link2.peer {peer2} は link.peer と異なる TP の台の id")
            if peer2 in used_peers:
                raise ValueError(f"nodes: TP id {peer2} に複数の Pendant ケーブル（id {used_peers[peer2]} と {n}）")
            used_peers[peer2] = n
    h = t.get("head")
    if h not in nodes or not nodes[h]["tp"]:
        raise ValueError(f"head: {h!r} は nodes の TP の台の id")
    out["head"], out["nodes"] = h, nodes
    # (optional) the roles a new conf starts with (k31-install.sh init): TP_NODES and PENDANT_LINKS of this fleet
    ro = t.get("roles") or {}
    if not isinstance(ro, dict) or not all(isinstance(ro.get(k, ""), str) for k in ("tp_nodes", "pendant_links")):
        raise ValueError("roles: {tp_nodes: \"4 5 ...\", pendant_links: \"0:11:14 ...\"}")
    out["roles"] = {k: " ".join(str(ro.get(k, "")).split()) for k in ("tp_nodes", "pendant_links")}
    sn_raw = t.get("source_nodes")
    if sn_raw is None and isinstance(ro, dict):
        sn_raw = ro.get("source_nodes")
    if sn_raw is None or sn_raw == "":
        sn_ids = [out["head"]]
    elif isinstance(sn_raw, list):
        sn_ids = []
        for x in sn_raw:
            if not isinstance(x, int) or isinstance(x, bool) or x not in out["nodes"]:
                raise ValueError(f"source_nodes: unknown node id {x!r}")
            if x not in sn_ids:
                sn_ids.append(x)
    elif isinstance(sn_raw, (str, int)) and not isinstance(sn_raw, bool):
        sn_ids = []
        for x in re.findall(r"[0-9]+", str(sn_raw)):
            xi = int(x)
            if xi not in out["nodes"]:
                raise ValueError(f"source_nodes: unknown node id {xi}")
            if xi not in sn_ids:
                sn_ids.append(xi)
    else:
        raise ValueError("source_nodes: list or string of node ids")
    out["source_nodes"] = sn_ids or [out["head"]]
    return out


def topo():
    """the topology (read again when the file changes), or ValueError(why)"""
    p = topo_path()
    try:
        st = os.stat(p)
        key = (st.st_mtime_ns, st.st_size)
    except OSError as e:
        raise ValueError(f"{p}: {e.strerror}")
    if TOPO["key"] != key:
        try:
            import yaml
            t, err = topo_check(yaml.safe_load(open(p))), None
        except ValueError as e:
            t, err = None, str(e)
        except Exception as e:      # (yaml's own errors, an unreadable file)
            t, err = None, f"読めない ({str(e).splitlines()[0][:160] if str(e) else type(e).__name__})"
        TOPO.update(key=key, t=t, err=err)
    if TOPO["err"]:
        raise ValueError(TOPO["err"])
    return TOPO["t"]


def node_name(n):
    try:
        return topo()["nodes"][n]["name"]
    except (ValueError, KeyError):
        return f"node-{n}"


# a release (k31-install.sh): DATA/releases/<release>.json {version, image, layers_sha256, manifest_sha256, conf_schema,
# created, nodes: {"<id>": {state: ok | missing | mismatch, unix}}}
def release_read(ver):
    try:
        r = json.load(open(os.path.join(DATA, "releases", ver + ".json")))
        return r if isinstance(r, dict) else None
    except (OSError, ValueError):
        return None


def check_value(key, v):
    """(value as it is stored, None) or (None, why)"""
    rule = SETTINGS[key][1]
    t = rule["type"]
    if t == "int" or t == "bool":
        try:
            x = int(str(v).strip())
        except ValueError:
            return None, "整数で"
        if t == "bool":
            return (x, None) if x in (0, 1) else (None, "0 か 1")
        if not rule["min"] <= x <= rule["max"]:
            return None, f"{rule['min']:,}〜{rule['max']:,}"
        if (x - rule["min"]) % rule.get("step", 1) and x != rule["max"]:
            return None, f"{rule['step']:,} 刻み"
        return x, None
    s = str(v)
    if t == "enum":
        return (s, None) if s in rule["options"] else (None, " / ".join(rule["options"]))
    if len(s) > rule["max"] or not re.fullmatch(rule["pattern"], s):      # the whole text, no trailing line break
        return None, "使えない文字か長すぎる"
    if rule is WORDS:
        s = " ".join(s.split())
    return s, None


W_DIR = os.path.join(DATA, "weights")
PARTS_CACHE = {}
SET_KEYS = ("EXPERTS", "EXPERTS_MIX", "EXPERTS_ARQ", "PLACEMENT", "NON_EXPERT", "HEAD", "DSPARK",
            "PROMO_TP4_X2", "PROMO_TP4_ARQ", "PROMO_TP8_ARQ", "PROMO_MIX_TP", "PROMO_MIX_PEN")      # what a saved set holds (the launch screen's choices)
SET_DEF = {"EXPERTS_MIX": "", "EXPERTS_ARQ": "", "PLACEMENT": "",
           "PROMO_TP4_X2": 0, "PROMO_TP4_ARQ": 0, "PROMO_TP8_ARQ": 0, "PROMO_MIX_TP": 0, "PROMO_MIX_PEN": 0}      # a set saved before the key: no mix/arq; default promo slots
MIX_DIR = os.path.join(W_DIR, "mixes")
# the sets the panel chose by the counts
# (the front's POST /v1/experts/mixsel writes them to <panel dir>/mixes/, the default panel dir DATA/panel) are sets too
MIX_DIRS = (MIX_DIR, os.path.join(DATA, "panel", "mixes"))
MIX_CACHE = {}


def mix_rec(name):
    """ a mixed set: weights/mixes/<name>.json with its u8's checks (size, values, the
    sha256 the json names; read again when either file changes) as rec["_bad"] (why it cannot be used, else ""), or None"""
    if not name or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
        return None
    for d in MIX_DIRS:      # the weights tool's first, then the panel's
        pj, pu = os.path.join(d, f"{name}.json"), os.path.join(d, f"{name}.u8")
        try:
            sj, su = os.stat(pj), os.stat(pu)
            break
        except OSError:
            continue
    else:
        return None
    k, c = (sj.st_mtime_ns, sj.st_size, su.st_mtime_ns, su.st_size), MIX_CACHE.get(pj)
    if not c or c[0] != k:
        try:
            r = json.load(open(pj))
            b = open(pu, "rb").read()
        except (OSError, ValueError):
            return None
        bad = ""
        if r.get("kind") != "mix" or r.get("name") != name:
            bad = f"{name}.json は混成のセットでない"
        elif len(b) != 93 * 896 or any(v > 1 for v in b) or any(b[:896]):
            bad = f"{name}.u8 の形が違う（93 × 896、0 / 1、層 0 は 0）"
        elif hashlib.sha256(b).hexdigest() != r.get("sha256"):
            bad = f"{name}.u8 の中身が記録（sha256）と違う"
        r = dict(r, _bad=bad, _u8=pu, _n=sum(b))
        c = MIX_CACHE[pj] = (k, r)
    return c[1]


# the placements: the weights tool's (k31_place.py make) and the panel's (expert移動 · 保存)
PLACE_DIRS = (os.path.join(W_DIR, "placements"), os.path.join(DATA, "panel", "placements"))


def place_rec(name):
    """a placement: <dir>/<name>.json with its map's check (the sha256 the json names) as rec["_bad"], or None"""
    if not name or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
        return None
    for d in PLACE_DIRS:
        pj, pm = os.path.join(d, f"{name}.json"), os.path.join(d, f"{name}.map")
        if os.path.exists(pj):
            r = w_json(pj)
            if not r:
                return None
            bad = ""
            try:
                if hashlib.sha256(open(pm, "rb").read()).hexdigest() != r.get("map_sha256"):
                    bad = f"{name}.map の中身が記録と違う"
            except OSError:
                bad = f"{name}.map がない"
            if r.get("kind") != "placement" or r.get("name") != name:
                bad = f"{name}.json は配置でない"
            return dict(r, _bad=bad, _map=pm, _dir=d)
    return None


# the learning data: the panel's usage/ (DATA/panel, the
# launcher's mount of the front's PANEL_DIR); the presets put seed-ops8 there
LEARN_DIR = os.path.join(DATA, "panel", "usage")
LEARN_CACHE = {}


def learn_rec(name):
    """a learning data: {name, rows, note, kind, saved_unix, from, size} read from LEARN_DIR/<name>.json (again when it
    changes), or None (not there, or not of the k31-usage form)"""
    if not name or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
        return None
    p = os.path.join(LEARN_DIR, name + ".json")
    try:
        st = os.stat(p)
    except OSError:
        return None
    k, c = (st.st_mtime_ns, st.st_size), LEARN_CACHE.get(p)
    if not c or c[0] != k:
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            return None
        if not isinstance(d, dict) or d.get("format") != "k31-usage":
            return None
        r = {"name": name, "rows": d.get("rows") or {}, "note": str(d.get("note") or "")[:200], "kind": d.get("kind") or "run",
             "saved_unix": d.get("saved_unix") or int(st.st_mtime), "from": d.get("from") or "", "size": st.st_size}
        c = LEARN_CACHE[p] = (k, r)
    return c[1]


def learns_list():
    out = []
    for f in sorted(os.listdir(LEARN_DIR)) if os.path.isdir(LEARN_DIR) else []:
        r = learn_rec(f[:-5]) if f.endswith(".json") else None
        if r:
            out.append(r)
    return out


def placements_list():
    out, seen = [], set()
    for d in PLACE_DIRS:
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not f.endswith(".json") or f[:-5] in seen:
                continue
            r = place_rec(f[:-5])
            if r:
                seen.add(f[:-5])
                out.append({k: r.get(k) for k in ("name", "label", "note", "base", "mx", "aid", "target", "share", "unreachable", "moved", "recv_bytes",
                                                  "first", "first_share4", "made_by", "made_unix")} | {"ok": not r["_bad"], "why": r["_bad"]})
    return out


def place_why(vals):
    """ why the chosen placement cannot start with the chosen experts and mixed set / ARQ ("" = it can, or none chosen)"""
    pn, x, m, aq = vals.get("PLACEMENT") or "", vals.get("EXPERTS") or "", vals.get("EXPERTS_MIX") or "", vals.get("EXPERTS_ARQ") or ""
    mr = mix_rec(m) if m else None
    if mr and (mr.get("placement") or "") != pn:
        return f"割り当て {m} は配置 {mr.get('placement') or '（部品のマップ）'} 用（配置は {pn or '部品のマップ'}）"
    if not pn:
        return ""
    r = place_rec(pn)
    if r is None:
        return f"配置 {pn} がない"
    if r["_bad"]:
        return r["_bad"]
    if r.get("base") != x:
        return f"配置 {pn} は {r.get('base')} 用（expert の部品は {x or '未選択'}）"
    if aq and not m:
        return ""
    if not mr or mr.get("mx") != r.get("mx"):
        return f"配置 {pn} は {r.get('base')} + {r.get('mx')} の組み合わせで、その配置の割り当てと使う"
    return ""


def mixes_list():
    """ every mixed set, light, for the screens"""
    out, seen = [], set()
    for f in sorted(set(f for d in MIX_DIRS if os.path.isdir(d) for f in os.listdir(d))):
        r = mix_rec(f[:-5]) if f.endswith(".json") and f[:-5] not in seen else None
        if r:
            seen.add(f[:-5])
            out.append({"name": r["name"], "base": r.get("base"), "mx": r.get("mx"), "n_mx": r.get("n_mx"), "aid": r.get("aid"),
                        "source": r.get("source"), "usage_share": r.get("usage_share"), "made_unix": (r.get("source") or {}).get("made_unix"),
                        "note": r.get("note") or "", "saved_unix": r.get("saved_unix"),      # the panel's 保存
                        "placement": r.get("placement") or "",      # the placement it is for ("" = the parts' map)
                        "ok": not r["_bad"], "why": r["_bad"]})
    return out


def combos_list():
    """ the experts combinations
    (weights/combos/<id>.json, k31_mix.py combo): an EXL3-3 part and an MXFP4 part of one map under a name; its tables are
    the mixed sets of those two parts (mixes_list), its first one named. ok: both parts checked or buildable from source/"""
    d, out, seen_pairs = os.path.join(W_DIR, "combos"), [], set()
    inv = source_inventory()
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        r = w_json(os.path.join(d, f)) if f.endswith(".json") else None
        if not r or r.get("kind") != "combo":
            continue
        pb, pm = eff_part_rec(r.get("base", "")), eff_part_rec(r.get("mx", ""))
        ok_b, ok_m = part_ok(pb), part_ok(pm)
        bad = "" if ok_b and ok_m else "部品またはベースウェイト（source/）がそろっていない"
        auto_d = bool(ok_b and ok_m and ((pb or {}).get("state") != "verified" or (pm or {}).get("state") != "verified"))
        aid = r.get("aid")
        msrc = ((inv["maps"].get(aid) or {}).get("source") if aid else None) or r.get("map_src")
        seen_pairs.add((r.get("base"), r.get("mx")))
        out.append({k: r.get(k) for k in ("id", "label", "base", "mx", "aid", "n_pex", "first", "made_unix")}
                   | {"map_src": msrc, "ok": not bad, "why": bad, "auto_dist": auto_d})
    return out


def mix_why(vals):
    """ why the chosen mixed set cannot start with the chosen experts part ("" = it can, or none chosen)"""
    m, x = vals.get("EXPERTS_MIX") or "", vals.get("EXPERTS") or ""
    if not m:
        return ""
    if m.startswith("auto-mix-"):
        inv = source_inventory()
        xr = eff_part_rec(x, vals) or {}
        if xr and xr.get("format") != "exl3-3":
            return f"混成は EXL3-3 の部品の上だけ（{x} は {xr.get('format')}）"
        aid = (xr.get("map") or {}).get("aid") or m[len("auto-mix-"):]
        mr = eff_part_rec(f"experts-mxfp4-{aid}", vals)
        if not (part_ok(mr) or inv["orig_mx4"]):
            return "MXFP4 の元ウェイト（source/original/Kimi-K3.1-Pro/）がない"
        return ""
    r = mix_rec(m)
    if r is None:
        return f"混成のセット {m} がない"
    if r["_bad"]:
        return r["_bad"]
    if r.get("base") != x:
        return f"混成のセット {m} は {r.get('base')} 用（expert の部品は {x or '未選択'}）"
    xr, mr = eff_part_rec(x, vals) or {}, eff_part_rec(r.get("mx") or "", vals)
    if xr and xr.get("format") != "exl3-3":
        return f"混成は EXL3-3 の部品の上だけ（{x} は {xr.get('format')}）"
    if not mr:
        return f"MXFP4 の部品 {r.get('mx')}（または元ウェイト original）がない"
    if not part_ok(mr):
        return f"MXFP4 の部品 {r.get('mx')} はチェック済みでない（{mr.get('state')}）"
    if mr.get("kind") != "experts" or mr.get("format") != "mxfp4":
        return f"{r.get('mx')} は MXFP4 の expert の部品でない"
    if (mr.get("map") or {}).get("aid") != (xr.get("map") or {}).get("aid") or r.get("aid") != (xr.get("map") or {}).get("aid"):
        return f"混成のセット {m} と 2 つの部品のマップが同じでない"
    return ""


def arq_why(vals):
    """ why the chosen ARQ part cannot start with the chosen EXL3-3 experts part ("" = it can, or none chosen)"""
    aq, m, x = vals.get("EXPERTS_ARQ") or "", vals.get("EXPERTS_MIX") or "", vals.get("EXPERTS") or ""
    if not aq:
        return ""
    if m:
        return "混成（EXPERTS_MIX）と ARQ（EXPERTS_ARQ）は同時に選べない"
    xr, ar = eff_part_rec(x, vals) or {}, eff_part_rec(aq, vals)
    if xr and xr.get("format") != "exl3-3":
        return f"ARQ は EXL3-3 の部品の上だけ（{x} は {xr.get('format')}）"
    if ar is None:
        return f"ARQ の部品 {aq}（または ARQ 元ウェイト）がない"
    if not part_ok(ar):
        return f"ARQ の部品 {ar.get('name') or aq} はチェック済みでない（{ar.get('state')}）"
    if ar.get("kind") != "experts" or ar.get("format") != "arq":
        return f"{aq} は ARQ の expert の部品でない"
    if (ar.get("map") or {}).get("aid") != (xr.get("map") or {}).get("aid"):
        return f"ARQ の部品 {aq} と {x} のマップが同じでない"
    return ""


def part_rec(name):
    """ a part's catalog entry (weights/catalog/<name>.json on the head; read again when its file changes), or None"""
    if not name or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
        return None
    p = os.path.join(W_DIR, "catalog", f"{name}.json")
    try:
        st = os.stat(p)
    except OSError:
        return None
    k, c = (st.st_mtime_ns, st.st_size), PARTS_CACHE.get(p)
    if not c or c[0] != k:
        try:
            r = json.load(open(p))
        except (OSError, ValueError):
            return None
        c = PARTS_CACHE[p] = (k, r)
    return c[1]


SRC_INV_CACHE = {"key": None, "val": None}
REMOTE_SRC_CACHE = {"key": None, "t": 0.0, "val": {}}

_REMOTE_SOURCE_PROBE_PY = r"""
import hashlib, json, os, struct, sys
hr = sys.argv[1]
sroot = os.path.join(hr, "source")
mdir = os.path.join(sroot, "maps")
out = {"orig": False, "orig_mx4": False, "ne5": False, "head6": False, "dspark": False,
       "x3": 0, "x2": 0, "x1": 0, "arq": 0, "arq_k2r1": 0, "arq_k2r2": 0, "maps": {}}
def count_st(d, pfx="", ext=".safetensors"):
    try:
        return sum(1 for f in os.listdir(d) if f.startswith(pfx) and f.endswith(ext))
    except OSError:
        return 0
for sub in ("original/Kimi-K3.1-Pro", "original", "Kimi-K3.1-Pro"):
    d = os.path.join(sroot, sub)
    if os.path.isfile(os.path.join(d, "model.safetensors.index.json")) and count_st(d) >= 60:
        out["orig"] = out["orig_mx4"] = True
        break
for sub in ("ne-exl3-v3", "ne-exl3"):
    d = os.path.join(sroot, sub)
    if os.path.isfile(os.path.join(d, "ne-exl3-K5-L00.safetensors")) and count_st(d, "ne-exl3-K5-") >= 93:
        out["ne5"] = True
    if os.path.isfile(os.path.join(d, "ne-exl3-K6-head.safetensors")):
        out["head6"] = True
for sub in ("dspark/Kimi-K3.1-Pro-DSpark", "dspark"):
    d = os.path.join(sroot, sub)
    if os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "model.safetensors")):
        out["dspark"] = True
        break
for sub in ("exl3-3-v3", "exl3-3-v3/experts"):
    n = count_st(os.path.join(sroot, sub), "experts-L")
    if n > out["x3"]:
        out["x3"] = n
for sub in ("exl3-2-v3", "exl3-2-v3/experts", "exl3-2"):
    n = count_st(os.path.join(sroot, sub), "experts-L")
    if n > out["x2"]:
        out["x2"] = n
for sub in ("exl3-1-v3", "exl3-1-v3/experts", "exl3-1"):
    n = count_st(os.path.join(sroot, sub), "experts-L")
    if n > out["x1"]:
        out["x1"] = n
if os.path.isdir(sroot):
    try:
        for e in os.scandir(sroot):
            if not e.is_dir():
                continue
            n_k2r1 = count_st(e.path, "experts-k2r1-L") + count_st(e.path, "experts-r1-L")
            if e.name in ("arq-r1", "arq-k2r1", "r1", "k2r1") and count_st(e.path, "L", ".s8") >= 92:
                n_k2r1 = max(n_k2r1, 736)
            if n_k2r1 > out["arq_k2r1"]:
                out["arq_k2r1"] = n_k2r1
            n_r2 = count_st(e.path, "experts-r2-L")
            if e.name in ("arq-r2", "r2") and count_st(e.path, "L", ".s8") >= 92:
                n_r2 = max(n_r2, 736)
            if n_r2 > out["arq_k2r2"]:
                out["arq_k2r2"] = n_r2
            n_d1 = max(n_k2r1, n_r2, count_st(e.path, "experts-d1-L"), 736 if count_st(e.path, "L", ".s8") >= 92 else 0)
            if n_d1 > out["arq"]:
                out["arq"] = n_d1
    except OSError:
        pass
if os.path.isdir(mdir):
    for fn in sorted(os.listdir(mdir)):
        if not fn.endswith(".bin"):
            continue
        p = os.path.join(mdir, fn)
        try:
            b = open(p, "rb").read()
            if len(b) >= 20 and b[:8] == b"PEXMAP1\0":
                n = struct.unpack("<i", b[8:12])[0]
                if 1 <= n <= 8 and len(b) == 12 + 4 * n + 93 * 896:
                    home = list(struct.unpack(f"<{n}i", b[12:12 + 4 * n]))
                    if len(set(home)) == n and all(0 <= r < 8 for r in home):
                        ob = b[12 + 4 * n:]
                        aid = hashlib.sha256(b[8:12] + ob).hexdigest()[:8]
                        out["maps"][aid] = {"aid": aid, "sha256": hashlib.sha256(b).hexdigest(),
                                            "n_pex": n, "home": home, "source": fn[:-4], "_path": p}
        except OSError:
            pass
print("K31SRC|" + json.dumps(out))
"""


def source_nodes_of(vals=None, T=None):
    """Return ordered list of designated weight storage node IDs (head may share duties)."""
    try:
        T = T or topo()
    except Exception:
        return []
    N = T["nodes"]
    v = vals
    if v is None:
        try:
            v = conf_read()[0]
        except Exception:
            v = {}
    raw = str((v or {}).get("SOURCE_NODES") or "auto").strip()
    if raw and raw != "auto":
        ids = []
        for x in re.findall(r"[0-9]+", raw):
            nid = int(x)
            if nid in N and nid not in ids:
                ids.append(nid)
        if ids:
            return ids
    return list(T.get("source_nodes") or [T["head"]])


def _probe_remote_sources(rem_nids, T, force=False):
    if not rem_nids or not T:
        return {}
    ck = tuple(rem_nids)
    now_t = time.time()
    if not force and REMOTE_SRC_CACHE["key"] == ck and (now_t - REMOTE_SRC_CACHE["t"]) < 8.0:
        return REMOTE_SRC_CACHE["val"]
    N = T["nodes"]
    hr = T["host_root"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-n", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
    res = {}

    def one(nid):
        addr = N[nid]["addr"]
        cmd = f"python3 -B -c {shlex.quote(_REMOTE_SOURCE_PROBE_PY)} {shlex.quote(hr)}"
        try:
            r = subprocess.run(ssh_base + [addr, cmd], capture_output=True, text=True, timeout=8)
            lns = [ln for ln in (r.stdout or "").splitlines() if ln.startswith("K31SRC|")]
            if r.returncode == 0 and lns:
                res[nid] = json.loads(lns[-1].split("|", 1)[1])
        except Exception:
            pass

    ths = [threading.Thread(target=one, args=(nid,), daemon=True) for nid in rem_nids]
    for th in ths:
        th.start()
    for th in ths:
        th.join(timeout=9)
    REMOTE_SRC_CACHE.update(key=ck, t=now_t, val=res)
    return res


def _read_pexmap_hdr(path, src_name):
    """Read a PEXMAP1 binary map header + aid from source/maps/*.bin (~83 KB)."""
    try:
        b = open(path, "rb").read()
    except OSError:
        return None
    if len(b) < 20 or b[:8] != b"PEXMAP1\0":
        return None
    n = struct.unpack("<i", b[8:12])[0]
    if not (1 <= n <= 8) or len(b) != 12 + 4 * n + 93 * 896:
        return None
    home = list(struct.unpack(f"<{n}i", b[12:12 + 4 * n]))
    if len(set(home)) != n or not all(0 <= r < 8 for r in home):
        return None
    ob = b[12 + 4 * n:]
    return {"aid": hashlib.sha256(b[8:12] + ob).hexdigest()[:8], "sha256": hashlib.sha256(b).hexdigest(),
            "n_pex": n, "home": home, "source": src_name, "_path": path}


def _cnt_dir_files(d, pfx="", ext=".safetensors"):
    try:
        return sum(1 for f in os.listdir(d) if f.startswith(pfx) and f.endswith(ext))
    except OSError:
        return 0


def _head_s8_flags(s8dir):
    k2r1 = _cnt_dir_files(os.path.join(s8dir, "s0", "k2r1"), "L", ".s8") >= 92 or _cnt_dir_files(os.path.join(s8dir, "s0", "r1"), "L", ".s8") >= 92
    k2r2 = _cnt_dir_files(os.path.join(s8dir, "s0", "r2"), "L", ".s8") >= 92
    return {
        "s8_ready": os.path.isfile(os.path.join(s8dir, "ne", ".ready.tp0")),
        "s8_x3": _cnt_dir_files(os.path.join(s8dir, "s0", "x3"), "L", ".s8") >= 92,
        "s8_x2": _cnt_dir_files(os.path.join(s8dir, "s0", "x2"), "L", ".s8") >= 92,
        "s8_x1": _cnt_dir_files(os.path.join(s8dir, "s0", "x1"), "L", ".s8") >= 92,
        "s8_mx4": _cnt_dir_files(os.path.join(s8dir, "s0", "mx4"), "L", ".s8") >= 92,
        "s8_k2r1": k2r1,
        "s8_k2r2": k2r2,
        "s8_arq": bool(k2r1 or k2r2),
        "s8_ne_bf16": os.path.isfile(os.path.join(s8dir, "ne", "index.tp0.bf16.json")),
    }


def source_inventory(vals=None, force_remote=False):
    """Registered sources + fast folder-level distributed source/ scan across designated weight storage nodes
    (head & peer storage nodes; head may share duties)."""
    sroot = os.path.join(DATA, "source")
    wsdir = os.path.join(W_DIR, "sources")
    mdir = os.path.join(sroot, "maps")
    s8dir = os.path.join(DATA, "s8_cache")
    try:
        T = topo()
        N = T["nodes"]
        head_id = T["head"]
        src_nids = source_nodes_of(vals, T)
    except Exception:
        T, N, head_id, src_nids = None, {}, 0, [0]

    def mtime_of(p):
        try:
            return os.stat(p).st_mtime_ns
        except OSError:
            return 0

    rem_nids = [nid for nid in src_nids if nid != head_id]
    rem_map = _probe_remote_sources(rem_nids, T, force=force_remote) if rem_nids else {}
    key = (mtime_of(wsdir), mtime_of(sroot), mtime_of(mdir), tuple(src_nids), REMOTE_SRC_CACHE["t"] if rem_nids else 0.0)
    if not force_remote and SRC_INV_CACHE["key"] == key and SRC_INV_CACHE["val"] is not None:
        cached_inv = dict(SRC_INV_CACHE["val"])
        cached_inv.update(_head_s8_flags(s8dir))
        return cached_inv

    src_tags = ("orig", "orig_mx4", "ne5", "head6", "dspark", "x3", "x2", "x1", "arq", "arq_k2r1", "arq_k2r2", "map_p4", "map_p8")
    where = {k: [] for k in src_tags}
    nids_of = {k: [] for k in src_tags}
    node_of = {}

    def mark(tag, nid):
        nm = N[nid]["name"] if nid in N else f"node-{nid}"
        if nm not in where[tag]:
            where[tag].append(nm)
        if nid not in nids_of[tag]:
            nids_of[tag].append(nid)
        node_of.setdefault(tag, nid)

    inv = {"orig": False, "orig_mx4": False, "ne5": False, "head6": False, "dspark": False, "x3": False, "x2": False, "x1": False,
           "arq": False, "arq_k2r1": False, "arq_k2r2": False,
           **_head_s8_flags(s8dir),
           "maps": {},
           "source_nodes": [{"id": nid, "name": N[nid]["name"] if nid in N else f"node-{nid}", "is_head": nid == head_id} for nid in src_nids],
           "where": where,
           "nids_of": nids_of,
           "node_of": node_of}

    shard_tags = ("x3", "x2", "x1", "arq", "arq_k2r1", "arq_k2r2")
    shard_by_node = {k: [] for k in shard_tags}   # [(nid, count)]

    def count_local_st(d, pfx="", ext=".safetensors"):
        try:
            return sum(1 for f in os.listdir(d) if f.startswith(pfx) and f.endswith(ext))
        except OSError:
            return 0

    if head_id in src_nids:
        loc = {k: False for k in ("orig", "orig_mx4", "ne5", "head6", "dspark")}
        loc_sh = {k: 0 for k in shard_tags}
        for f in sorted(os.listdir(wsdir)) if os.path.isdir(wsdir) else []:
            j = w_json(os.path.join(wsdir, f)) if f.endswith(".json") else None
            if not j:
                continue
            p = os.path.join(sroot, j.get("path") or "")
            if not os.path.exists(p):
                continue
            if os.path.isdir(p):
                jfs = j.get("files") or []
                if not jfs or not os.path.isfile(os.path.join(p, jfs[0][0])) or not os.path.isfile(os.path.join(p, jfs[-1][0])):
                    continue
            c = j.get("content") or {}
            kd = c.get("kind")
            if kd == "checkpoint":
                if c.get("non_expert"):
                    loc["orig"] = True
                if c.get("experts_mxfp4"):
                    loc["orig_mx4"] = True
            elif kd == "exl3":
                if c.get("k5_files"):
                    loc["ne5"] = True
                if c.get("k6_head"):
                    loc["head6"] = True
            elif kd == "dspark":
                loc["dspark"] = True
            elif kd == "exl3-experts" and int(c.get("K") or 0) == 3:
                loc_sh["x3"] = max(loc_sh["x3"], 736)
            elif kd == "exl3-experts" and int(c.get("K") or 0) == 2:
                loc_sh["x2"] = max(loc_sh["x2"], 736)
            elif kd == "exl3-experts" and int(c.get("K") or 0) == 1:
                loc_sh["x1"] = max(loc_sh["x1"], 736)
            elif kd == "arq-experts":
                loc_sh["arq"] = max(loc_sh["arq"], 736)
            elif kd == "map" and not c.get("bad") and c.get("aid"):
                np_m = int(c.get("pendant") or 0)
                inv["maps"][c["aid"]] = {"aid": c["aid"], "n_pex": np_m, "home": list(c.get("home") or []),
                                         "source": j["name"], "_path": p, "_node": head_id}
                if np_m == 4:
                    mark("map_p4", head_id)
                elif np_m == 8:
                    mark("map_p8", head_id)
        for sub in ("original/Kimi-K3.1-Pro", "original", "Kimi-K3.1-Pro"):
            d = os.path.join(sroot, sub)
            if os.path.isfile(os.path.join(d, "model.safetensors.index.json")) and count_local_st(d) >= 60:
                loc["orig"] = loc["orig_mx4"] = True
                break
        for sub in ("ne-exl3-v3", "ne-exl3"):
            d = os.path.join(sroot, sub)
            if os.path.isfile(os.path.join(d, "ne-exl3-K5-L00.safetensors")) and count_local_st(d, "ne-exl3-K5-") >= 93:
                loc["ne5"] = True
            if os.path.isfile(os.path.join(d, "ne-exl3-K6-head.safetensors")):
                loc["head6"] = True
        for sub in ("dspark/Kimi-K3.1-Pro-DSpark", "dspark"):
            d = os.path.join(sroot, sub)
            if os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "model.safetensors")):
                loc["dspark"] = True
                break
        for sub in ("exl3-3-v3", "exl3-3-v3/experts"):
            loc_sh["x3"] = max(loc_sh["x3"], count_local_st(os.path.join(sroot, sub), "experts-L"))
        for sub in ("exl3-2-v3", "exl3-2-v3/experts", "exl3-2"):
            loc_sh["x2"] = max(loc_sh["x2"], count_local_st(os.path.join(sroot, sub), "experts-L"))
        for sub in ("exl3-1-v3", "exl3-1-v3/experts", "exl3-1"):
            loc_sh["x1"] = max(loc_sh["x1"], count_local_st(os.path.join(sroot, sub), "experts-L"))
        if os.path.isdir(sroot):
            try:
                for e in os.scandir(sroot):
                    if not e.is_dir():
                        continue
                    n_k2r1 = count_local_st(e.path, "experts-k2r1-L") + count_local_st(e.path, "experts-r1-L")
                    if e.name in ("arq-r1", "arq-k2r1", "r1", "k2r1") and count_local_st(e.path, "L", ".s8") >= 92:
                        n_k2r1 = max(n_k2r1, 736)
                    loc_sh["arq_k2r1"] = max(loc_sh["arq_k2r1"], n_k2r1)
                    n_r2 = count_local_st(e.path, "experts-r2-L")
                    if e.name in ("arq-r2", "r2") and count_local_st(e.path, "L", ".s8") >= 92:
                        n_r2 = max(n_r2, 736)
                    loc_sh["arq_k2r2"] = max(loc_sh["arq_k2r2"], n_r2)
                    n_d1 = max(n_k2r1, n_r2, count_local_st(e.path, "experts-d1-L"), 736 if count_local_st(e.path, "L", ".s8") >= 92 else 0)
                    loc_sh["arq"] = max(loc_sh["arq"], n_d1)
            except OSError:
                pass
        if os.path.isdir(mdir):
            for fn in sorted(os.listdir(mdir)):
                if fn.endswith(".bin"):
                    m = _read_pexmap_hdr(os.path.join(mdir, fn), fn[:-4])
                    if m:
                        if m["aid"] not in inv["maps"]:
                            inv["maps"][m["aid"]] = dict(m, _node=head_id)
                        if m["n_pex"] == 4:
                            mark("map_p4", head_id)
                        elif m["n_pex"] == 8:
                            mark("map_p8", head_id)
        for k, val_b in loc.items():
            if val_b:
                inv[k] = True
                mark(k, head_id)
        for k, cnt in loc_sh.items():
            if cnt > 0:
                shard_by_node[k].append((head_id, cnt))

    for rnid in rem_nids:
        rd = rem_map.get(rnid) or {}
        for k in ("orig", "orig_mx4", "ne5", "head6", "dspark"):
            if rd.get(k):
                inv[k] = True
                mark(k, rnid)
        for k in shard_tags:
            cnt = int(rd.get(k) or 0)
            if cnt > 0:
                shard_by_node[k].append((rnid, cnt))
        for aid, m in sorted((rd.get("maps") or {}).items()):
            if aid not in inv["maps"]:
                inv["maps"][aid] = dict(m, _node=rnid)
            if int(m.get("n_pex") or 0) == 4:
                mark("map_p4", rnid)
            elif int(m.get("n_pex") or 0) == 8:
                mark("map_p8", rnid)

    for k in shard_tags:
        pairs = shard_by_node[k]
        full_nids = [nid for nid, cnt in pairs if cnt >= 736]
        if full_nids:
            inv[k] = True
            for nid in full_nids:
                mark(k, nid)
        elif sum(cnt for _, cnt in pairs) >= 736:
            inv[k] = True
            for nid, _ in pairs:
                mark(k, nid)

    SRC_INV_CACHE["key"], SRC_INV_CACHE["val"] = key, inv
    return inv


AUTO_MAP_SCORES = {"w": None}
AUTO_MAP_CACHE = {}
K_BY_NPEX = {2: 188, 3: 276, 4: 367, 5: 435, 6: 480, 7: 448, 8: 512}


def _seed_routing_weights():
    """Load [93][896] expert routing weights from seed-ops8.json (once) for balanced arbitrary-Pendant map synthesis."""
    if AUTO_MAP_SCORES["w"] is not None:
        return AUTO_MAP_SCORES["w"]
    w = [[1.0] * 896 for _ in range(93)]
    for cand in (os.path.join(DATA, "panel", "usage", "seed-ops8.json"),
                 os.path.join(TOOLS, "weights", "presets", "panel", "usage", "seed-ops8.json")):
        if os.path.isfile(cand):
            try:
                j = json.load(open(cand))
                tot = j.get("usage", j).get("total", j.get("usage", j))
                sc = [0.0] * (92 * 896)
                for key, wt in (("decode", 0.7), ("prompt", 0.3)):
                    if tot.get(key):
                        raw = base64.b64decode(tot[key])
                        if len(raw) == 92 * 896 * 8:
                            vals = struct.unpack(f"<{92 * 896}Q", raw)
                            for idx, x in enumerate(vals):
                                if x:
                                    sc[idx] += wt * x
                for L in range(1, 93):
                    row = sc[(L - 1) * 896:L * 896]
                    s = sum(row) or 1.0
                    w[L] = [v / s for v in row]
                break
            except Exception:
                pass
    AUTO_MAP_SCORES["w"] = w
    return w


def resolve_map_for_homes(homes_set):
    """Given a set of TP home ranks (2..8), reuse an existing catalog/source map if set(home) matches,
    else deterministically synthesize a balanced PEXMAP1 in memory without writing disk junk."""
    hset = set(homes_set)
    n = len(hset)
    if not (2 <= n <= 8):
        return None
    inv = source_inventory()
    # 1) Prefer existing verified catalog map whose home set matches (preserves 957a2cfd / 58d9739e & placements!)
    cdir = os.path.join(W_DIR, "catalog")
    for f in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        r = part_rec(f[:-5]) if f.endswith(".json") else None
        m = (r or {}).get("map") or {}
        if r and r.get("kind") == "experts" and r.get("state") == "verified" and m.get("home") and set(m["home"]) == hset:
            msrc = ((inv["maps"].get(m.get("aid")) or {}).get("source")) or m.get("source") or m.get("aid")
            mpath = (inv["maps"].get(m.get("aid")) or {}).get("_path") or os.path.join(W_DIR, "parts", r["name"], "map.bin")
            return {"aid": m["aid"], "sha256": m.get("sha256"), "n_pex": n, "home": list(m["home"]),
                    "source": msrc, "_path": mpath, "is_auto": False}
    # 2) Next check registered/source maps
    for aid, m in sorted(inv["maps"].items()):
        if m.get("home") and set(m["home"]) == hset:
            return dict(m, is_auto=False)
    # 3) Synthesize deterministic balanced PEXMAP1 in memory
    homes = sorted(hset, reverse=True)
    ckey = tuple(homes)
    if ckey in AUTO_MAP_CACHE:
        return AUTO_MAP_CACHE[ckey]
    w = _seed_routing_weights()
    k = K_BY_NPEX[n]
    h_seed = int(hashlib.sha256(",".join(map(str, homes)).encode()).hexdigest()[:8], 16)
    own_bytes = bytearray([255] * (93 * 896))      # -1 in int8
    cap = (k + n - 1) // n
    for L in range(1, 93):
        wl = w[L]
        cold = sorted(range(896), key=lambda e: (wl[e], ((e * 131 + L * 17) ^ h_seed) & 0xFFFF))[:k]
        load = [0.0] * n
        cnt = [0] * n
        for e in sorted(cold, key=lambda e: -wl[e]):
            p = min((q for q in range(n) if cnt[q] < cap), key=lambda q: (load[q], (q + L + h_seed) % n))
            own_bytes[L * 896 + e] = p
            load[p] += wl[e]
            cnt[p] += 1
    ob = bytes(own_bytes)
    raw = b"PEXMAP1\0" + struct.pack("<i", n) + struct.pack(f"<{n}i", *homes) + ob
    aid = hashlib.sha256(raw[8:12] + ob).hexdigest()[:8]
    src_name = f"auto-p{n}-h{''.join(map(str, homes))}"
    rec = {"aid": aid, "sha256": hashlib.sha256(raw).hexdigest(), "n_pex": n, "home": homes,
           "source": src_name, "_raw": raw, "is_auto": True}
    AUTO_MAP_CACHE[ckey] = rec
    return rec


def _infer_tp_world_from_conf(vals, T, tp_all):
    """Derive active TP node count (4 or 8) from topology.yaml, TP_WORLD, and EXPERTS."""
    if len(tp_all) == 4:
        return 4
    tw = str(vals.get("TP_WORLD") or "auto").strip()
    if tw == "4":
        return 4
    if tw == "8":
        return 8
    if (vals.get("EXPERTS") or "") == "experts-s8-tp4":
        return 4
    return 8


def _infer_pendants_from_conf(vals, T, tp):
    """Derive selected Pendant node IDs from PENDANTS or legacy EXPERTS (0 on TP4)."""
    if _infer_tp_world_from_conf(vals, T, tp) == 4:
        return []
    N = T["nodes"]
    pen_of_tp = {tp_id: next((nid for nid, nx in N.items() if (nx.get("link") or {}).get("peer") == tp_id), None) for tp_id in tp}
    valid_pens = {pid for pid in pen_of_tp.values() if pid is not None}
    raw = str(vals.get("PENDANTS") or "auto").strip()
    if raw == "none":
        return []
    if raw and raw != "auto":
        ids = sorted({int(x) for x in re.findall(r"[0-9]+", raw) if int(x) in valid_pens})
        return ids
    x = vals.get("EXPERTS") or ""
    if x in ("experts-s8-tp8", "experts-s8-tp4"):
        return []
    xr = part_rec(x) or {}
    if not xr:
        # Check source maps matching x's aid suffix
        inv = source_inventory()
        for aid, m in inv["maps"].items():
            if x.endswith("-" + aid):
                xr = {"map": m}
                break
    m = xr.get("map") or {}
    if m.get("home"):
        return sorted({pen_of_tp[tp[r]] for r in m["home"] if 0 <= r < len(tp) and pen_of_tp.get(tp[r]) is not None})
    # Default on a fresh install: 4 Pendants matching pendant4-map [7,6,5,2] if wired, else all release-verified Pendants
    p4 = [pen_of_tp[tp[r]] for r in (7, 6, 5, 2) if r < len(tp) and pen_of_tp.get(tp[r]) is not None]
    return sorted(p4) if len(p4) == 4 else sorted(valid_pens)


def _infer_efmt_from_conf(vals):
    ef = str(vals.get("EXPERT_FMT") or "auto").strip()
    if ef and ef != "auto":
        return ef
    x = vals.get("EXPERTS") or ""
    if vals.get("EXPERTS_ARQ"):
        return "exl3-3+arq"
    if vals.get("EXPERTS_MIX"):
        return "exl3-3+mxfp4"
    if x in ("experts-s8-tp8", "experts-s8-tp4"):
        inv = source_inventory()
        if x == "experts-s8-tp4" and (inv["s8_x1"] or inv["x1"]) and (inv["s8_x2"] or inv["x2"]):
            return "exl3-1+2+arq"
        if x == "experts-s8-tp4" and (inv["s8_x2"] or inv["x2"] or not (inv["s8_x3"] or inv["x3"])):
            return "exl3-2" if ((inv["s8_x2"] or inv["x2"]) and not (inv["s8_k2r2"] or inv["arq_k2r2"])) else "exl3-2+arq"
        if (inv["s8_x2"] or inv["x2"]) and not inv["s8_x3"] and not inv["x3"]:
            return "exl3-2" if not (inv["s8_k2r2"] or inv["arq_k2r2"]) else "exl3-2+arq"
        return "exl3-3+mxfp4"
    if "-mxfp4-" in x:
        return "mxfp4"
    return "exl3-3"


def fleet_node_grid(vals):
    """Node selection view for [ LAUNCH ]: TP4/TP8 ranks paired with wired Pendant nodes, release readiness, and presets."""
    T = topo()
    N = T["nodes"]
    tp_all = tp_order(T)
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
    rec = release_read(vals.get("RELEASE") or "") or {}
    rel_nodes = rec.get("nodes") or {}
    rel_ok = {int(k) for k, v in rel_nodes.items() if str(k).isdigit() and (v or {}).get("state") == "ok"} if rel_nodes else set(N)
    sel_pens = _infer_pendants_from_conf(vals, T, tp_all)
    pairs = []
    all_pens, rel_pens = [], []
    for r, tp_id in enumerate(tp_all):
        pen_id = next((nid for nid, nx in N.items() if (nx.get("link") or {}).get("peer") == tp_id), None)
        if pen_id is not None:
            all_pens.append(pen_id)
            if pen_id in rel_ok:
                rel_pens.append(pen_id)
        tp_sel = (r < tp_w)
        sl_lbl = (f"s{2 * r}+s{2 * r + 1}" if r < 4 else "") if tp_w == 4 else f"s{r}"
        pen_obj = None
        if pen_id is not None:
            p2_id = (N[pen_id].get("link2") or {}).get("peer")
            tp2_obj = ({"id": p2_id, "name": N[p2_id]["name"], "rank": tp_all.index(p2_id)}
                       if p2_id in tp_all else None)
            pen_obj = {"id": pen_id, "name": N[pen_id]["name"], "rel_ok": pen_id in rel_ok,
                       "selected": pen_id in sel_pens, "tp2": tp2_obj}
        pairs.append({
            "rank": r,
            "tp": {"id": tp_id, "name": N[tp_id]["name"], "rel_ok": tp_id in rel_ok,
                   "selected": tp_sel, "slices": sl_lbl},
            "pendant": pen_obj,
        })
    p4_pref = [next((nid for nid, nx in N.items() if (nx.get("link") or {}).get("peer") == tp_all[r]), None) for r in (7, 6, 5, 2) if r < len(tp_all)]
    p4_pref = [p for p in p4_pref if p is not None]
    if len(p4_pref) != 4:
        p4_pref = all_pens[:4]
    has_tp8 = (len(tp_all) >= 8)
    return {
        "pairs": pairs,
        "selected_pendants": sel_pens,
        "tp_world": tp_w,
        "n_tp": tp_w,
        "max_tp": len(tp_all),
        "n_pex": len(sel_pens),
        "total_nodes": tp_w + len(sel_pens),
        "presets": {
            "tp4": [],
            "tp8": [] if has_tp8 else None,
            "pen4": sorted(p4_pref) if (has_tp8 and len(p4_pref) == 4) else None,
            "all": sorted(all_pens) if (has_tp8 and all_pens) else None,
            "all_rel_ok": True,
        },
    }


FLEET_SLICE_CACHE = {"t": 0.0, "val": None, "lock": threading.Lock()}


def _part_dir_verified(name):
    r = part_rec(name)
    pd = os.path.join(W_DIR, "parts", name)
    if not (r and r.get("state") == "verified" and os.path.isdir(pd)):
        return False
    if name == "base":
        return os.path.isdir(os.path.join(pd, "model"))
    if name == "dspark":
        return os.path.isfile(os.path.join(pd, "dspark", "model.safetensors"))
    if name in ("ne5", "head6", "vision"):
        try:
            return any(f.endswith((".safetensors", ".json")) for f in os.listdir(pd))
        except OSError:
            return False
    if name.startswith("experts-"):
        try:
            ents = os.listdir(pd)
        except OSError:
            return False
        if not any(f.startswith("index.tp") and f.endswith(".json") for f in ents):
            return False
        for e in ents:
            ed = os.path.join(pd, e)
            if e.startswith("experts") and os.path.isdir(ed):
                try:
                    if sum(1 for x in os.listdir(ed) if x.startswith("L")) >= 92:
                        return True
                except OSError:
                    pass
        return False
    return True


def _fleet_probes_for_menu(T, tp_all):
    """Return per-node sliced weight probes across TP + Pendant nodes (12 s TTL while stopped; 0 ms reuse of SYSMAP_CACHE)."""
    if not T or not tp_all:
        return None
    now_m = time.monotonic()
    sv = SYSMAP_CACHE.get("val")
    if isinstance(sv, dict) and (now_m - float(SYSMAP_CACHE.get("t") or 0.0)) <= 15.0 and all(n in sv for n in tp_all):
        return sv
    if L.state not in ("stopped", "failed"):
        return sv if isinstance(sv, dict) else FLEET_SLICE_CACHE.get("val")
    with FLEET_SLICE_CACHE["lock"]:
        fv = FLEET_SLICE_CACHE.get("val")
        if isinstance(fv, dict) and (now_m - float(FLEET_SLICE_CACHE.get("t") or 0.0)) <= 12.0 and all(n in fv for n in tp_all):
            return fv
    N = T["nodes"]
    hr = T["host_root"]
    wired_pens = [nid for nid in sorted(N) if nid not in tp_all and (N[nid].get("link") or {}).get("peer") in tp_all]
    probe_nids = list(tp_all) + wired_pens
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
    payload = json.dumps({"hr": hr})

    def _one(nid):
        try:
            r = subprocess.run(
                ssh_base + [N[nid]["addr"], f"python3 -B -c {shlex.quote(_SYSMAP_PROBE_PY)}"],
                input=payload, capture_output=True, text=True, timeout=8,
            )
            for ln in (r.stdout or "").splitlines():
                if ln.startswith("K31SM|"):
                    return json.loads(ln[6:])
        except Exception:
            pass
        return None

    got = dict(zip(probe_nids, par(_one, probe_nids)))
    with FLEET_SLICE_CACHE["lock"]:
        FLEET_SLICE_CACHE["t"], FLEET_SLICE_CACHE["val"] = time.monotonic(), got
    return got


def _s8_fleet_tag_ok(fp, tp_nids, tp_w_n, tag, fallback):
    if not isinstance(fp, dict) or not tp_nids:
        return bool(fallback)
    for rk, nid in enumerate(tp_nids):
        prb = fp.get(nid)
        if not prb:
            return False
        sls = [2 * rk, 2 * rk + 1] if tp_w_n == 4 else [rk]
        s8_d = prb.get("s8") or {}
        s8_sl = s8_d.get("slices") or {}
        if tag == "ne":
            if not all(sl in (s8_d.get("ne_ready") or []) for sl in sls):
                return False
        elif tag == "dspark":
            simp = set((prb.get("parts") or {}).get("simple") or [])
            has_ds = ("dspark" in simp) or any(x.get("key") == "dspark" and x.get("state") == "ok" for x in (prb.get("source_items") or []))
            if not has_ds:
                return False
        elif tag == "arq234":
            for sl in sls:
                gd = s8_sl.get(str(sl)) or {}
                if max(int(gd.get("k2r1") or 0), int(gd.get("r1") or 0)) < 92 or int(gd.get("r2") or 0) < 92:
                    return False
        else:
            for sl in sls:
                if int((s8_sl.get(str(sl)) or {}).get(tag) or 0) < 92:
                    return False
    return True


def _part_fleet_ok(fp, T, tp_all, pen_nids, part_name):
    if not _part_dir_verified(part_name):
        return False
    if not isinstance(fp, dict) or not tp_all:
        return True
    if not part_name.startswith("experts-"):
        return all(bool(fp.get(nid)) and part_name in ((fp[nid].get("parts") or {}).get("simple") or []) for nid in tp_all)
    for nid in tp_all:
        prb = fp.get(nid)
        ed = ((prb or {}).get("parts") or {}).get("experts", {}).get(part_name) or {}
        if not (ed.get("tp_done") and int(ed.get("tp_layers") or 0) >= 92):
            return False
    slot_map = {}
    if T and pen_nids:
        N = T["nodes"]
        hs = {tp_all.index((N[pid]["link"] or {})["peer"]) for pid in pen_nids if pid in N and (N[pid].get("link") or {}).get("peer") in tp_all}
        m_res = resolve_map_for_homes(hs) if len(hs) >= 2 else None
        for sl_i, hrk in enumerate((m_res or {}).get("home") or []):
            if 0 <= hrk < len(tp_all):
                t_id = tp_all[hrk]
                p_id = next((pid for pid in pen_nids if (N[pid].get("link") or {}).get("peer") == t_id), None)
                if p_id is not None:
                    slot_map[p_id] = sl_i
    for pid in (pen_nids or []):
        prb = fp.get(pid)
        px = ((((prb or {}).get("parts") or {}).get("experts", {}).get(part_name)) or {}).get("pex") or {}
        got_l = int(px.get(str(slot_map[pid])) or 0) if pid in slot_map else max((int(v) for v in px.values()), default=0)
        if got_l < 92:
            return False
    return True


def _base_weight_item(path, role, has_src, has_sliced, holders=None):
    st = "both" if (has_src and has_sliced) else ("source" if has_src else ("sliced" if has_sliced else "missing"))
    return {"path": path, "role": role, "has_source": bool(has_src), "has_sliced": bool(has_sliced), "state": st,
            "holders": list(holders or []) if has_src else []}


def _pack_profile_opt(pid, label, tp_world, pendants, efmt, topo_ok, topo_why, items, custom=False):
    if items and all(x["has_sliced"] for x in items):
        wst = "sliced"
    elif items and all(x["has_source"] or x["has_sliced"] for x in items):
        wst = "source"
    else:
        wst = "missing"
    return {
        "id": pid,
        "label": label,
        "tp_world": str(tp_world),
        "pendants": pendants,
        "efmt": efmt,
        "ok": bool(topo_ok),
        "why": "" if topo_ok else topo_why,
        "w_state": wst,
        "n_total": len(items),
        "n_source": sum(1 for x in items if x["has_source"]),
        "n_sliced": sum(1 for x in items if x["has_sliced"]),
        "items": items,
        "custom": bool(custom),
    }


def _aid_for_pendants(T, tp_all, pen_ids, def_aid=""):
    if not T or len(tp_all) < 8 or len(pen_ids) < 2:
        return def_aid
    N = T["nodes"]
    hs = {tp_all.index((N[pid]["link"] or {})["peer"]) for pid in pen_ids if pid in N and (N[pid].get("link") or {}).get("peer") in tp_all}
    if len(hs) < 2:
        return def_aid
    m = resolve_map_for_homes(hs)
    return (m or {}).get("aid") or def_aid


def expert_format_options(vals=None, sel_pens=None, ng=None):
    """Recommended topology + expert weight profiles (TPn / weight-name) with source/ & sliced readiness."""
    v = vals or {}
    inv = source_inventory(v)
    wh = inv.get("where") or {}
    ne_holders = [h for h in (wh.get("ne5") or []) if h in (wh.get("head6") or [])]
    arq12_holders = list(dict.fromkeys((wh.get("arq_k2r1") or []) + (wh.get("arq_k2r2") or [])))
    try:
        T = topo()
        tp_all = tp_order(T)
    except Exception:
        T, tp_all = None, []
    if ng is None:
        try:
            ng = fleet_node_grid(v)
        except Exception:
            ng = {"max_tp": len(tp_all) or 4, "tp_world": 4, "selected_pendants": [], "n_pex": 0, "presets": {}}
    max_tp = int(ng.get("max_tp") or len(tp_all) or 4)
    pr = ng.get("presets") or {}
    pen4 = pr.get("pen4") if isinstance(pr.get("pen4"), list) and len(pr.get("pen4")) == 4 else None
    pen8 = pr.get("all") if isinstance(pr.get("all"), list) and len(pr.get("all")) >= 8 else None

    want_ne_exl3 = (v.get("NON_EXPERT", "exl3-5") == "exl3-5") or (v.get("HEAD", "exl3-6") == "exl3-6")
    want_ds = bool(int(v.get("DSPARK", 1) if v.get("DSPARK") is not None else 1))

    fp = _fleet_probes_for_menu(T, tp_all) if T and tp_all else None
    ds_head_s8 = os.path.isfile(os.path.join(W_DIR, "parts", "dspark", "dspark", "model.safetensors")) or bool(inv["dspark"])
    s8_r1_head = bool(inv["s8_k2r1"])

    tp4_ids = tp_all[:4] if len(tp_all) >= 4 else []
    tp4_ne_ok = _s8_fleet_tag_ok(fp, tp4_ids, 4, "ne", inv["s8_ready"])
    tp4_x1_ok = _s8_fleet_tag_ok(fp, tp4_ids, 4, "x1", inv["s8_x1"])
    tp4_x2_ok = _s8_fleet_tag_ok(fp, tp4_ids, 4, "x2", inv["s8_x2"])
    tp4_arq_ok = _s8_fleet_tag_ok(fp, tp4_ids, 4, "arq234", s8_r1_head and inv["s8_k2r2"])
    tp4_ds_ok = _s8_fleet_tag_ok(fp, tp4_ids, 4, "dspark", ds_head_s8)

    tp8_ids = tp_all[:8] if len(tp_all) >= 8 else []
    tp8_ne_ok = _s8_fleet_tag_ok(fp, tp8_ids, 8, "ne", inv["s8_ready"]) if tp8_ids else False
    tp8_x2_ok = _s8_fleet_tag_ok(fp, tp8_ids, 8, "x2", inv["s8_x2"]) if tp8_ids else False
    tp8_arq_ok = _s8_fleet_tag_ok(fp, tp8_ids, 8, "arq234", s8_r1_head and inv["s8_k2r2"]) if tp8_ids else False
    tp8_ds_ok = _s8_fleet_tag_ok(fp, tp8_ids, 8, "dspark", ds_head_s8) if tp8_ids else False

    base_ok = _part_fleet_ok(fp, T, tp8_ids, [], "base") if tp8_ids else _part_dir_verified("base")
    ne5_ok = (not (v.get("NON_EXPERT", "exl3-5") == "exl3-5") or (_part_fleet_ok(fp, T, tp8_ids, [], "ne5") if tp8_ids else _part_dir_verified("ne5"))) and (
        not (v.get("HEAD", "exl3-6") == "exl3-6") or (_part_fleet_ok(fp, T, tp8_ids, [], "head6") if tp8_ids else _part_dir_verified("head6")))
    ds_ok = _part_fleet_ok(fp, T, tp8_ids, [], "dspark") if tp8_ids else _part_dir_verified("dspark")
    map_p4_src = any((m or {}).get("n_pex") == 4 for m in (inv.get("maps") or {}).values())
    map_p8_src = any((m or {}).get("n_pex") == 8 for m in (inv.get("maps") or {}).values())

    # 1) TP4 / EXL3 1/2/3/4bit (ARQ)
    it_tp4 = [_base_weight_item("source/original/Kimi-K3.1-Pro/", "本体 non-expert", inv["orig"], tp4_ne_ok, wh.get("orig"))]
    if want_ne_exl3:
        it_tp4.append(_base_weight_item("source/ne-exl3-v3/", "non-expert 5bit · head 6bit", inv["ne5"] and inv["head6"], tp4_ne_ok, ne_holders))
    it_tp4.extend([
        _base_weight_item("source/exl3-1-v3/", "expert EXL3 1bit", inv["x1"], tp4_x1_ok, wh.get("x1")),
        _base_weight_item("source/exl3-2-v3/", "expert EXL3 2bit", inv["x2"], tp4_x2_ok, wh.get("x2")),
        _base_weight_item("source/arq-r1/ · arq-r2/", "expert ARQ 3/4bit 残差", inv["arq_k2r1"] and inv["arq_k2r2"], tp4_arq_ok, arq12_holders),
    ])
    if want_ds:
        it_tp4.append(_base_weight_item("source/dspark/Kimi-K3.1-Pro-DSpark/", "DSpark", inv["dspark"], tp4_ds_ok, wh.get("dspark")))

    # 2) TP8 / EXL3 2/3/4bit (ARQ)
    it_tp8 = [_base_weight_item("source/original/Kimi-K3.1-Pro/", "本体 non-expert", inv["orig"], tp8_ne_ok, wh.get("orig"))]
    if want_ne_exl3:
        it_tp8.append(_base_weight_item("source/ne-exl3-v3/", "non-expert 5bit · head 6bit", inv["ne5"] and inv["head6"], tp8_ne_ok, ne_holders))
    it_tp8.extend([
        _base_weight_item("source/exl3-2-v3/", "expert EXL3 2bit", inv["x2"], tp8_x2_ok, wh.get("x2")),
        _base_weight_item("source/arq-r2/", "expert ARQ 3/4bit 残差", inv["arq_k2r2"], tp8_arq_ok, wh.get("arq_k2r2")),
    ])
    if want_ds:
        it_tp8.append(_base_weight_item("source/dspark/Kimi-K3.1-Pro-DSpark/", "DSpark", inv["dspark"], tp8_ds_ok, wh.get("dspark")))

    # 2b) TP8 / EXL3 2bit (standalone without ARQ residuals)
    it_tp8_x2 = [_base_weight_item("source/original/Kimi-K3.1-Pro/", "本体 non-expert", inv["orig"], tp8_ne_ok, wh.get("orig"))]
    if want_ne_exl3:
        it_tp8_x2.append(_base_weight_item("source/ne-exl3-v3/", "non-expert 5bit · head 6bit", inv["ne5"] and inv["head6"], tp8_ne_ok, ne_holders))
    it_tp8_x2.append(_base_weight_item("source/exl3-2-v3/", "expert EXL3 2bit", inv["x2"], tp8_x2_ok, wh.get("x2")))
    if want_ds:
        it_tp8_x2.append(_base_weight_item("source/dspark/Kimi-K3.1-Pro-DSpark/", "DSpark", inv["dspark"], tp8_ds_ok, wh.get("dspark")))

    # 3) TP8/PEN4 / EXL3 3bit + MXFP4
    aid4 = _aid_for_pendants(T, tp_all, pen4 or [], "957a2cfd")
    x3_p4_ok = bool(aid4 and _part_fleet_ok(fp, T, tp8_ids, pen4 or [], f"experts-exl3-3-{aid4}"))
    mx4_p4_ok = bool(aid4 and _part_fleet_ok(fp, T, tp8_ids, pen4 or [], f"experts-mxfp4-{aid4}"))
    it_p4 = [_base_weight_item("source/original/Kimi-K3.1-Pro/", "本体 + expert MXFP4", inv["orig"] and inv["orig_mx4"], base_ok and mx4_p4_ok, wh.get("orig"))]
    if want_ne_exl3:
        it_p4.append(_base_weight_item("source/ne-exl3-v3/", "non-expert 5bit · head 6bit", inv["ne5"] and inv["head6"], ne5_ok, ne_holders))
    it_p4.extend([
        _base_weight_item("source/exl3-3-v3/", "expert EXL3 3bit", inv["x3"], x3_p4_ok, wh.get("x3")),
        _base_weight_item("source/maps/pendant4-map.bin", "Pendant 4 マップ", map_p4_src, x3_p4_ok, wh.get("map_p4")),
    ])
    if want_ds:
        it_p4.append(_base_weight_item("source/dspark/Kimi-K3.1-Pro-DSpark/", "DSpark", inv["dspark"], ds_ok, wh.get("dspark")))

    opts = [
        _pack_profile_opt("tp4", "TP4 / EXL3 1/2/3/4bit (ARQ)", 4, "none", "exl3-1+2+arq",
                          max_tp >= 4, "TP 4 台が必要", it_tp4),
        _pack_profile_opt("tp8", "TP8 / EXL3 2/3/4bit (ARQ)", 8, "none", "exl3-2+arq",
                          max_tp >= 8, "TP 8 台が必要", it_tp8),
        _pack_profile_opt("tp8-exl3-2", "TP8 / EXL3 2bit", 8, "none", "exl3-2",
                          max_tp >= 8, "TP 8 台が必要", it_tp8_x2),
        _pack_profile_opt("tp8-pen4", "TP8/PEN4 / EXL3 3bit + MXFP4", 8,
                          ",".join(map(str, pen4)) if pen4 else "none", "exl3-3+mxfp4",
                          bool(max_tp >= 8 and pen4), "TP 8 台 + Pendant 4 台が必要", it_p4),
    ]

    # 4) TP8/PEN8 / MXFP4 4bit (only when 8 Pendants = 16 nodes exist in topology.yaml)
    if max_tp >= 8 and pen8 and len(pen8) >= 8:
        p8_ids = pen8[:8]
        aid8 = _aid_for_pendants(T, tp_all, p8_ids, "58d9739e")
        mx4_p8_ok = bool(aid8 and _part_fleet_ok(fp, T, tp8_ids, p8_ids, f"experts-mxfp4-{aid8}"))
        it_p8 = [_base_weight_item("source/original/Kimi-K3.1-Pro/", "本体 + expert MXFP4 4bit", inv["orig"] and inv["orig_mx4"], base_ok and mx4_p8_ok, wh.get("orig"))]
        if want_ne_exl3:
            it_p8.append(_base_weight_item("source/ne-exl3-v3/", "non-expert 5bit · head 6bit", inv["ne5"] and inv["head6"], ne5_ok, ne_holders))
        it_p8.append(_base_weight_item("source/maps/standard-map.bin", "Pendant 8 マップ", map_p8_src, mx4_p8_ok, wh.get("map_p8")))
        if want_ds:
            it_p8.append(_base_weight_item("source/dspark/Kimi-K3.1-Pro-DSpark/", "DSpark", inv["dspark"], ds_ok, wh.get("dspark")))
        opts.append(_pack_profile_opt("tp8-pen8", "TP8/PEN8 / MXFP4 4bit", 8,
                                      ",".join(map(str, p8_ids)), "mxfp4", True, "", it_p8))
    return opts


def active_expert_profile(vals, ng, opts):
    """Match active (tp_world, pendants, efmt) to a recommended profile ID, or synthesize a custom entry."""
    tp_w = str(ng.get("tp_world") or 8)
    sel_p = list(ng.get("selected_pendants") or [])
    p_csv = ",".join(map(str, sel_p)) if sel_p else "none"
    efmt = _infer_efmt_from_conf(vals)
    for o in opts:
        if o["ok"] and o["tp_world"] == tp_w and o["efmt"] == efmt:
            if (o["pendants"] == "none" and not sel_p) or (o["pendants"] == p_csv) or (o["id"] == "tp8-pen4" and len(sel_p) == 4) or (o["id"] == "tp8-pen8" and len(sel_p) == 8):
                return o["id"], opts
    # Fallback custom view when changed via [ ENGINE SETTINGS ] or partial Pendant checkboxes
    fmt_names = {
        "exl3-3+mxfp4": "EXL3 3bit + MXFP4",
        "exl3-3": "EXL3 3bit",
        "mxfp4": "MXFP4 4bit",
        "exl3-3+arq": "EXL3 3bit + ARQ",
        "exl3-2+arq": "EXL3 2/3/4bit (ARQ)",
        "exl3-2": "EXL3 2bit",
        "exl3-1+2+arq": "EXL3 1/2/3/4bit (ARQ)",
    }
    topo_lbl = f"TP{tp_w}" + (f"/PEN{len(sel_p)}" if sel_p else "")
    lbl = f"{topo_lbl} / {fmt_names.get(efmt, efmt)}（カスタム）"
    inv = source_inventory(vals)
    wh = inv.get("where") or {}
    ne_holders = [h for h in (wh.get("ne5") or []) if h in (wh.get("head6") or [])]
    arq12_holders = list(dict.fromkeys((wh.get("arq_k2r1") or []) + (wh.get("arq_k2r2") or [])))
    try:
        T = topo()
        tp_all = tp_order(T)
    except Exception:
        T, tp_all = None, []
    want_ne_exl3 = (vals.get("NON_EXPERT", "exl3-5") == "exl3-5") or (vals.get("HEAD", "exl3-6") == "exl3-6")
    want_ds = bool(int(vals.get("DSPARK", 1) if vals.get("DSPARK") is not None else 1))
    ds_ok = _part_dir_verified("dspark")
    items = []
    if not sel_p:
        s8_ne_ok = bool(inv["s8_ready"])
        items.append(_base_weight_item("source/original/Kimi-K3.1-Pro/", "本体 non-expert", inv["orig"], s8_ne_ok, wh.get("orig")))
        if want_ne_exl3:
            items.append(_base_weight_item("source/ne-exl3-v3/", "non-expert 5bit · head 6bit", inv["ne5"] and inv["head6"], s8_ne_ok, ne_holders))
        if efmt == "exl3-1+2+arq":
            s8_r1_ok = bool(inv["s8_k2r1"] or os.path.isdir(os.path.join(DATA, "s8_cache", "s0", "r1")))
            items.extend([
                _base_weight_item("source/exl3-1-v3/", "expert EXL3 1bit", inv["x1"], inv["s8_x1"], wh.get("x1")),
                _base_weight_item("source/exl3-2-v3/", "expert EXL3 2bit", inv["x2"], inv["s8_x2"], wh.get("x2")),
                _base_weight_item("source/arq-r1/ · arq-r2/", "expert ARQ 3/4bit 残差", inv["arq_k2r1"] and inv["arq_k2r2"], s8_r1_ok and inv["s8_k2r2"], arq12_holders),
            ])
        elif efmt == "exl3-2+arq":
            items.extend([
                _base_weight_item("source/exl3-2-v3/", "expert EXL3 2bit", inv["x2"], inv["s8_x2"], wh.get("x2")),
                _base_weight_item("source/arq-r2/", "expert ARQ 3/4bit 残差", inv["arq_k2r2"], inv["s8_k2r2"], wh.get("arq_k2r2")),
            ])
        elif efmt == "exl3-2":
            items.append(_base_weight_item("source/exl3-2-v3/", "expert EXL3 2bit", inv["x2"], inv["s8_x2"], wh.get("x2")))
        elif efmt in ("exl3-3+mxfp4", "exl3-3"):
            items.append(_base_weight_item("source/exl3-3-v3/", "expert EXL3 3bit", inv["x3"], inv["s8_x3"], wh.get("x3")))
    else:
        aid = _aid_for_pendants(T, tp_all, sel_p, "")
        base_ok = _part_dir_verified("base")
        ne5_ok = (not (vals.get("NON_EXPERT", "exl3-5") == "exl3-5") or _part_dir_verified("ne5")) and (
            not (vals.get("HEAD", "exl3-6") == "exl3-6") or _part_dir_verified("head6"))
        mx_ok = bool(aid and _part_dir_verified(f"experts-mxfp4-{aid}"))
        x3_ok = bool(aid and _part_dir_verified(f"experts-exl3-3-{aid}"))
        items.append(_base_weight_item("source/original/Kimi-K3.1-Pro/", "本体" + (" + expert MXFP4" if "mxfp4" in efmt else ""),
                                       inv["orig"] and (inv["orig_mx4"] if "mxfp4" in efmt else True),
                                       base_ok and (mx_ok if "mxfp4" in efmt else True), wh.get("orig")))
        if want_ne_exl3:
            items.append(_base_weight_item("source/ne-exl3-v3/", "non-expert 5bit · head 6bit", inv["ne5"] and inv["head6"], ne5_ok, ne_holders))
        if "exl3-3" in efmt:
            items.append(_base_weight_item("source/exl3-3-v3/", "expert EXL3 3bit", inv["x3"], x3_ok, wh.get("x3")))
    if want_ds:
        items.append(_base_weight_item("source/dspark/Kimi-K3.1-Pro-DSpark/", "DSpark", inv["dspark"], ds_ok, wh.get("dspark")))
    copt = _pack_profile_opt("custom", lbl, tp_w, p_csv, efmt, True, "", items, custom=True)
    return "custom", opts + [copt]


MIX_BUDGET_BY_NPEX = {
    3: ("3.5", "2.5"),
    4: ("8.7", "3.0"),
    5: ("13.0", "8.0"),
    6: ("16.0", "15.0"),
    7: ("15.0", "22.0"),
    8: ("16.0", "24.0"),
}


def _mlat12_on(vals, kv_tok, tp4_dcp=0):
    m = str((vals or {}).get("MLAT_12") or "off").strip().lower()
    if m in ("1", "on"):
        return True
    if m in ("0", "off"):
        return False
    kv = int(kv_tok or 0)
    return kv >= 1310720 or (tp4_dcp > 0 and kv >= 204800 * tp4_dcp)


def _tp4_kv_alloc_bytes(kv_tok, dcp4, ml12, pool_on):
    d = max(1, int(dcp4 or 1))
    kv = max(0, int(kv_tok or 0))
    local_pages = (((kv + 63) // 64) + d - 1) // d if d > 1 else ((kv + 63) // 64)
    crow = (local_pages + 1) * 64 if pool_on else local_pages * 64
    mlat_row_b = 896 if ml12 else 1152
    return (
        24 * crow * mlat_row_b
        + 24 * (local_pages + (1 if pool_on else 0)) * 8448
        + (local_pages * 8 if pool_on else 0)
    )


def _active_map_counts(vals, n_pex):
    """Return (tp_owned, [p0_owned, ...]) from the active placement or experts map.bin if present, else K_BY_NPEX estimate."""
    if n_pex <= 0:
        return 92 * 896, []
    cands = []
    pl = (vals or {}).get("PLACEMENT") or ""
    if pl:
        pr = place_rec(pl)
        if pr and pr.get("_map"):
            cands.append(pr["_map"])
    ex = (vals or {}).get("EXPERTS") or ""
    if ex:
        cands.append(os.path.join(W_DIR, "parts", ex, "map.bin"))
    for p in cands:
        try:
            b = open(p, "rb").read()
            if len(b) >= 20 and b[:8] == b"PEXMAP1\0":
                npx = struct.unpack_from("<i", b, 8)[0]
                if npx == n_pex and len(b) == 12 + 4 * npx + 93 * 896:
                    own = struct.unpack_from(f"<{93 * 896}b", b, 12 + 4 * npx)[896:]
                    tp_c = sum(1 for v in own if v < 0)
                    p_cs = [sum(1 for v in own if v == i) for i in range(npx)]
                    return tp_c, p_cs
        except OSError:
            pass
    k = 94 if n_pex == 1 else K_BY_NPEX.get(n_pex, 367)
    tp_c = 92 * (896 - k)
    pe = 92 * ((k + n_pex - 1) // n_pex)
    return tp_c, [pe] * n_pex


_X2_L01_S0_XOR_CRC64 = 0xBB3BA6DFBB3BA6DF
_X2_L01_R0_BYTES = 929495952
_X2_L01_R0_SHA256 = "576787102faac397dd8733396dea06ade468dd765786b31cdd283e7b859bb28a"
_X2_SHA_CACHE = {}


def _x2_arq_compat_why(vals):
    """Verify that the EXL3-2bit base weights match fiore-lab's EXL3-2bit set when paired with ARQ R1/R2 residuals."""
    efmt = _infer_efmt_from_conf(vals)
    if efmt not in ("exl3-2+arq", "exl3-1+2+arq"):
        return ""
    env_s = str((vals or {}).get("EXTRA_ENV") or "")
    if os.environ.get("K31_ARQ_SKIP_BASE_CHECK") == "1" or "K31_ARQ_SKIP_BASE_CHECK=1" in env_s:
        return ""
    x2_s8 = os.path.join(DATA, "s8_cache", "s0", "x2", "L01.s8")
    if os.path.isfile(x2_s8):
        try:
            sz = os.path.getsize(x2_s8)
            if sz >= 4096:
                with open(x2_s8, "rb") as f:
                    f.seek(sz - 4096)
                    hdr = f.read(40)
                if len(hdr) == 40:
                    magic, _, _, _, _, xor_crc, _ = struct.unpack("<8s4I2Q", hdr)
                    if magic == b"K31S8FT\x00" and xor_crc != _X2_L01_S0_XOR_CRC64:
                        return ("ARQ 残差（R1/R2）は fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit 専用です。"
                                "s8_cache/s0/x2 の 2bit ベースが一致しないため、独自の 2bit ウェイトを使う場合は形式を「EXL3 2bit」（exl3-2）にしてください")
        except OSError:
            pass
        return ""
    for sub in ("exl3-2-v3", os.path.join("exl3-2-v3", "experts"), "exl3-2"):
        p = os.path.join(DATA, "source", sub, "experts-L01.rank0.safetensors")
        if os.path.isfile(p):
            try:
                st = os.stat(p)
                if st.st_size != _X2_L01_R0_BYTES:
                    return ("ARQ 残差（R1/R2）は fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit 専用です。"
                            "source/exl3-2-v3 の 2bit ベースが一致しないため、独自の 2bit ウェイトを使う場合は形式を「EXL3 2bit」（exl3-2）にしてください")
                ck = (p, st.st_mtime_ns, st.st_size)
                digest = _X2_SHA_CACHE.get(ck)
                if digest is None:
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        for chunk in iter(lambda: f.read(4 << 20), b""):
                            h.update(chunk)
                    digest = h.hexdigest()
                    _X2_SHA_CACHE[ck] = digest
                if digest != _X2_L01_R0_SHA256:
                    return ("ARQ 残差（R1/R2）は fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit 専用です。"
                            "source/exl3-2-v3 の 2bit ベースが一致しないため、独自の 2bit ウェイトを使う場合は形式を「EXL3 2bit」（exl3-2）にしてください")
            except OSError:
                pass
            break
    return ""


def _lanes_delta_gb(vals, tp_w):
    """Per-rank RAM delta (decimal GB) for LANES relative to the LANES=2 hardware calibration baseline.
    Accounts for per-lane state snapshots (serve.cpp L.sb/L.db) plus lazy batched-decode buffers (fwd.cpp mb_prev + graphs)."""
    pool_on = bool(int((vals or {}).get("POOL") or 0))
    lanes = max(1, int((vals or {}).get("LANES") or 2)) if pool_on else 1
    if lanes == 2:
        return 0.0
    if tp_w == 4:
        return -0.85 if lanes == 1 else (lanes - 2) * 0.49
    return -0.55 if lanes == 1 else (lanes - 2) * 0.25


def _tp8_s8_arq_budget(vals):
    """Hardware-calibrated TP8 standalone (DCP=8, 1 Slice-8/rank) permanent ARQ 3/4-bit slots & budget + Free-KV overlay capacity (GB).
    Calibrated so startup MemAvailable (with all 32 M=1..16 dense+indexer decode CUDA graphs prewarmed) is ~3.05 GiB (~3.1 GB) on Head."""
    kv_tok = int(resolved(vals, "KV_SIZE") or 0)
    pool_on = bool(int(vals.get("POOL") or 0))
    pool_s = (int(resolved(vals, "POOL_SESSIONS") or 0) if pool_on else 0)
    ds_on = bool(int(vals.get("DSPARK") or 0))
    ds_p12 = bool(int(vals.get("DSP_P12", 1)))
    ml12 = _mlat12_on(vals, kv_tok, tp4_dcp=0)
    ref_kv_b = _tp4_kv_alloc_bytes(1179648, 8, False, True)
    cur_kv_b = _tp4_kv_alloc_bytes(kv_tok, 8, ml12, pool_on)
    cur_ds_b = (980_000_000 if ds_p12 else 1_100_000_000) if ds_on else 0
    lanes_delta_b = int(round(_lanes_delta_gb(vals, 8) * 1e9))
    delta_b = (ref_kv_b - cur_kv_b) + int(round((8 - pool_s) * 122_825_000)) + (980_000_000 - cur_ds_b) - lanes_delta_b
    SLOT_B = 738_469      # (10/7) * 516,928 B average per active 3/4-bit expert at 60% R2 unit share
    def_slots = max(512, min(48000, 5610 + int(delta_b // SLOT_B)))
    raw_slots = int(vals.get("PROMO_TP8_ARQ") or 0)
    eff_slots = max(64, min(64000, raw_slots)) if raw_slots > 0 else def_slots
    arq_bytes = eff_slots * SLOT_B + 144 * 516_928
    arq_mib = int(round(arq_bytes / 1048576))
    local_pages = (((kv_tok + 63) // 64) + 7) // 8
    fkv_bytes = 24 * local_pages * 64 * (896 if ml12 else 1152) if pool_on else 0
    fkv_gb = round(fkv_bytes / 1e9, 1)
    fkv_slots = int((fkv_bytes * 7) // (10 * 516_928)) if fkv_bytes > 0 else 0
    return int(arq_mib), round(arq_bytes / 1e9, 2), fkv_gb, def_slots, eff_slots, fkv_slots


def _mix_promo_defaults(vals, n_pex):
    """Return (def_tp, def_pen, tp_owned, min_pen_owned) for TP8+Pendant EXL3-3 + MXFP4 (~3 GB free at startup)."""
    tp_owned, pen_owned_list = _active_map_counts(vals, n_pex)
    max_pen_owned = max(pen_owned_list) if pen_owned_list else 8448
    min_pen_owned = min(pen_owned_list) if pen_owned_list else 8435
    kv_tok = int(resolved(vals, "KV_SIZE") or 0)
    pool_on = bool(int(vals.get("POOL") or 0))
    pool_s = (int(resolved(vals, "POOL_SESSIONS") or 0) if pool_on else 0)
    ds_on = bool(int(vals.get("DSPARK") or 0))
    ds_p12 = bool(int(vals.get("DSP_P12", 1)))
    dcp_v = max(1, int(str(vals.get("DCP") or "4").strip() or "4"))
    ml12 = _mlat12_on(vals, kv_tok, tp4_dcp=0)
    ref_kv_b = _tp4_kv_alloc_bytes(1048576, 4, False, True)
    cur_kv_b = _tp4_kv_alloc_bytes(kv_tok, dcp_v, ml12, pool_on)
    ne_delta_b = 0 if vals.get("NON_EXPERT") == "exl3-5" else 9_800_000_000
    hd_delta_b = 0 if vals.get("HEAD") == "bf16" else -3_300_000_000
    cur_ds_b = (980_000_000 if ds_p12 else 1_100_000_000) if ds_on else 0
    tp_avail_b = (
        18560 * 621_312
        + (48668 - tp_owned) * 1_572_096
        + (ref_kv_b - cur_kv_b)
        + int(round((8 - pool_s) * 122_825_000))
        + (980_000_000 - cur_ds_b)
        - ne_delta_b
        - hd_delta_b
    )
    def_tp = max(0, min(tp_owned, int(tp_avail_b // 621_312)))
    pen_avail_b = 848 * 4_970_496 + (8448 - max_pen_owned) * 8 * 1_572_096
    def_pen = max(0, min(min_pen_owned, int(pen_avail_b // 4_970_496)))
    return def_tp, def_pen, tp_owned, min_pen_owned


def auto_int_of(vals):
    """Automatic resolved value and custom-input min for every INT setting where 0 = automatic."""
    is_tp4 = _is_tp4_conf(vals)
    kv_auto = resolved(dict(vals, KV_SIZE=0), "KV_SIZE")
    if is_tp4:
        pl4_1234 = _tp4_s8_plan(dict(vals, PROMO_TP4_X2=0, PROMO_TP4_ARQ=0, EXPERT_FMT="exl3-1+2+arq"))
        def_tp4_x2 = pl4_1234["def_x2_slots"]
        if _infer_efmt_from_conf(vals) == "exl3-2+arq":
            pl4_234 = _tp4_s8_plan(dict(vals, PROMO_TP4_ARQ=0))
            def_tp4_arq = max(256, int(round(pl4_234["def_arq_gb"] * 1e9 / 1_476_938)))
        else:
            def_tp4_arq = pl4_1234["def_arq_slots"]
    else:
        pl4_ref = _tp4_s8_plan({
            "TP_WORLD": "4", "EXPERTS": "experts-s8-tp4", "EXPERT_FMT": "exl3-1+2+arq",
            "KV_SIZE": 0, "DCP": "4", "POOL": vals.get("POOL", 1), "POOL_SESSIONS": 4,
            "DSPARK": vals.get("DSPARK", 1), "DSP_P12": vals.get("DSP_P12", 1),
            "VISION": vals.get("VISION", "auto"), "MLAT_12": vals.get("MLAT_12", "off"),
            "PROMO_TP4_X2": 0, "PROMO_TP4_ARQ": 0, "NON_EXPERT": "exl3-5",
        })
        def_tp4_x2, def_tp4_arq = pl4_ref["def_x2_slots"], pl4_ref["def_arq_slots"]
    efmt = _infer_efmt_from_conf(vals)
    if not is_tp4 and efmt == "exl3-1+2+arq":
        def_tp8_arq = 16800
    elif not is_tp4 and efmt == "exl3-3+arq":
        def_tp8_arq = 13400
    elif not is_tp4:
        def_tp8_arq = _tp8_s8_arq_budget(dict(vals, PROMO_TP8_ARQ=0))[3]
    else:
        def_tp8_arq = _tp8_s8_arq_budget({
            "TP_WORLD": "8", "EXPERTS": "experts-s8-tp8", "KV_SIZE": 1179648,
            "POOL": vals.get("POOL", 1), "POOL_SESSIONS": 8,
            "DSPARK": vals.get("DSPARK", 1), "DSP_P12": vals.get("DSP_P12", 1),
            "MLAT_12": vals.get("MLAT_12", "off"), "PROMO_TP8_ARQ": 0, "NON_EXPERT": "exl3-5",
        })[3]
    try:
        T = topo()
        tp_all = tp_order(T)
        tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
        sel_pens = _infer_pendants_from_conf(vals, T, tp_all)
    except Exception:
        tp_w, sel_pens = (4 if is_tp4 else 8), []
    has_pen = tp_w == 8 and len(sel_pens) > 0
    n_pex = len(sel_pens) if has_pen else 4
    mix_vals = vals if has_pen else dict(
        vals, TP_WORLD="8", KV_SIZE=(1048576 if is_tp4 else vals.get("KV_SIZE", 0)),
        NON_EXPERT=vals.get("NON_EXPERT", "exl3-5"), HEAD=("bf16" if is_tp4 else vals.get("HEAD", "bf16")),
        POOL_SESSIONS=8, DCP="4", PLACEMENT="", EXPERTS="",
    )
    def_mix_tp, def_mix_pen, _, _ = _mix_promo_defaults(mix_vals, n_pex)
    return {
        "KV_SIZE": {"val": kv_auto, "min": 16384, "is_tp4": is_tp4, "by_ne": AUTO["KV_SIZE"]},
        "S8_KL_CAP": {"val": 64, "min": 1},
        "PROMO_TP4_X2": {"val": def_tp4_x2, "min": 256},
        "PROMO_TP4_ARQ": {"val": def_tp4_arq, "min": 64},
        "PROMO_TP8_ARQ": {"val": def_tp8_arq, "min": 64},
        "PROMO_MIX_TP": {"val": def_mix_tp, "min": 1},
        "PROMO_MIX_PEN": {"val": def_mix_pen, "min": 1},
    }


def promo_info_of(vals):
    """Compute configuration-specific default (~3 GB free at startup) and effective promotion slot counts + UI metadata."""
    try:
        T = topo()
        tp_all = tp_order(T)
    except Exception:
        T, tp_all = None, [0, 1, 2, 3]
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all) if T else (4 if _is_tp4_conf(vals) else 8)
    sel_pens = _infer_pendants_from_conf(vals, T, tp_all) if T else []
    n_pex = len(sel_pens)
    efmt = _infer_efmt_from_conf(vals)
    fields = []
    out = {"mode": "none", "fields": fields, "tp4_x2": 0, "tp4_arq": 0, "tp8_arq": 0, "mix_tp": 0, "mix_pen": 0}
    if tp_w == 4:
        pl4 = _tp4_s8_plan(vals)
        if efmt == "exl3-1+2+arq":
            out["mode"] = "tp4_1234"
            out["tp4_x2"] = pl4["eff_x2_slots"]
            out["tp4_arq"] = pl4["eff_arq_slots"]
            fields.append({
                "key": "PROMO_TP4_X2", "label": "2bit 昇格枠",
                "raw": int(vals.get("PROMO_TP4_X2") or 0),
                "default": pl4["def_x2_slots"], "value": pl4["eff_x2_slots"],
                "min": 256, "max": 66976, "step": 64,
                "gb": round(pl4["eff_x2_slots"] * 1_032_192 / 1e9, 2), "per_node": False,
            })
            fields.append({
                "key": "PROMO_TP4_ARQ", "label": "3/4bit 昇格枠",
                "raw": int(vals.get("PROMO_TP4_ARQ") or 0),
                "default": pl4["def_arq_slots"], "value": pl4["eff_arq_slots"],
                "min": 64, "max": max(64, pl4["eff_x2_slots"]), "step": 32,
                "gb": round(pl4["arq_gb"], 2), "per_node": False,
            })
        elif efmt == "exl3-2+arq":
            out["mode"] = "tp4_234"
            def_s = max(256, int(round(pl4["def_arq_gb"] * 1e9 / 1_476_938)))
            raw_s = int(vals.get("PROMO_TP4_ARQ") or 0)
            eff_s = max(64, min(32000, raw_s)) if raw_s > 0 else def_s
            out["tp4_arq"] = eff_s
            fields.append({
                "key": "PROMO_TP4_ARQ", "label": "3/4bit 昇格枠",
                "raw": raw_s, "default": def_s, "value": eff_s,
                "min": 64, "max": 32000, "step": 64,
                "gb": round(eff_s * 1_476_938 / 1e9, 2), "per_node": False,
            })
        return out
    if n_pex == 0:
        if efmt == "exl3-2+arq":
            _, arq_gb, _, def_s, eff_s, _ = _tp8_s8_arq_budget(vals)
            out["mode"] = "tp8_234"
            out["tp8_arq"] = eff_s
            fields.append({
                "key": "PROMO_TP8_ARQ", "label": "3/4bit 昇格枠",
                "raw": int(vals.get("PROMO_TP8_ARQ") or 0),
                "default": def_s, "value": eff_s,
                "min": 256, "max": 64000, "step": 64,
                "gb": arq_gb, "per_node": False,
            })
        elif efmt == "exl3-1+2+arq":
            def_s = 16800
            raw_s = int(vals.get("PROMO_TP8_ARQ") or 0)
            eff_s = max(256, min(64000, raw_s)) if raw_s > 0 else def_s
            out["mode"] = "tp8_1234"
            out["tp8_arq"] = eff_s
            fields.append({
                "key": "PROMO_TP8_ARQ", "label": "3/4bit 昇格枠",
                "raw": raw_s, "default": def_s, "value": eff_s,
                "min": 256, "max": 64000, "step": 64,
                "gb": round(eff_s * 738_469 / 1e9, 2), "per_node": False,
            })
        return out
    if efmt == "exl3-3+mxfp4":
        def_tp, def_pen, tp_owned, min_pen_owned = _mix_promo_defaults(vals, n_pex)
        raw_tp = int(vals.get("PROMO_MIX_TP") or 0)
        raw_pen = int(vals.get("PROMO_MIX_PEN") or 0)
        eff_tp = max(0, min(tp_owned, raw_tp)) if raw_tp > 0 else def_tp
        eff_pen = max(0, min(min_pen_owned, raw_pen)) if raw_pen > 0 else def_pen
        out["mode"] = "tp8_mix"
        out["mix_tp"] = eff_tp
        out["mix_pen"] = eff_pen
        fields.append({
            "key": "PROMO_MIX_TP", "label": "TP 4bit 昇格枠",
            "raw": raw_tp, "default": def_tp, "value": eff_tp,
            "min": 0, "max": tp_owned, "step": 128,
            "gb": round(eff_tp * 621_312 / 1e9, 2), "per_node": False,
        })
        fields.append({
            "key": "PROMO_MIX_PEN", "label": "Pendant 4bit 昇格枠",
            "raw": raw_pen, "default": def_pen, "value": eff_pen,
            "min": 0, "max": min_pen_owned, "step": 16,
            "gb": round(eff_pen * 4_970_496 / 1e9, 2), "per_node": True,
        })
    elif efmt == "exl3-3+arq":
        def_s = 13400
        raw_s = int(vals.get("PROMO_TP8_ARQ") or 0)
        eff_s = max(256, min(64000, raw_s)) if raw_s > 0 else def_s
        out["mode"] = "tp8_pen_arq"
        out["tp8_arq"] = eff_s
        fields.append({
            "key": "PROMO_TP8_ARQ", "label": "3/4bit 昇格枠",
            "raw": raw_s, "default": def_s, "value": eff_s,
            "min": 256, "max": 48668, "step": 64,
            "gb": round(eff_s * 655_360 / 1e9, 2), "per_node": False,
        })
    return out


def _tp4_s8_plan(vals):
    """Hardware-calibrated 128 GB UMA memory plan for 4-node TP4 Slice-8 (--world 4, 2 Slice-8 halves per rank, DCP=1/2/4, MMAX<=2048).
    Measured on GB10 (130.60 GB device / 129.1 GB host): fixed non-expert(k5)+head(k6)+norms/embed+CUDA/NCCL+MMAX2048 scratch = 20.92 GB,
    DSpark = 1.58-1.70 GB, Vision (Rank 1) = 1.00 GB (0.00 GB steady-state with on-demand), MLA compressed KV = (30.8 / DCP) KB/tok
    ((24.7 / DCP) KB/tok with MLAT12), pool session (2 snapshots) = 245.7 MB/session, DCP>1 gathered kv_b (2 halves) + scratch = (0.151*DCP + 0.28) GB,
    TP4 CUDA Graph driver headroom ~3.5-3.8 GB MemAvailable across all 4 nodes."""
    dcp4 = _tp4_dcp_of(vals)
    kv_tok = int(resolved(vals, "KV_SIZE") or 0)
    pool_on = bool(int(vals.get("POOL") or 0))
    pool_s = (int(resolved(vals, "POOL_SESSIONS") or 0) if pool_on else 0)
    ds_on = bool(int(vals.get("DSPARK") or 0))
    ds_p12 = bool(int(vals.get("DSP_P12", 1)))
    ds_gb = (1.58 if ds_p12 else 1.70) if ds_on else 0.0
    vis_gb = 0.0 if str((vals or {}).get("VISION") or "auto").strip().lower() == "off" else 1.00
    ml12 = _mlat12_on(vals, kv_tok, tp4_dcp=dcp4)
    kv_kb = 0.0247 if ml12 else 0.0308
    dcp_extra_gb = (0.151 * dcp4 + 0.28) if dcp4 > 1 else 0.0
    efmt = _infer_efmt_from_conf(vals)
    lanes4_gb = _lanes_delta_gb(vals, 4)
    base_gb = 21.0 + ds_gb + vis_gb + kv_tok * (kv_kb / dcp4) / 1000.0 + pool_s * 0.246 + dcp_extra_gb + lanes4_gb
    rem_gb = 120.8 - base_gb
    n_ring = 24
    mx_n = 0
    arq_gb = 0.0
    x2_gb = 0.0
    x2_static_gb = 0.0
    x2_static_mb_exact = None
    x2_mb_exact = None
    arq_mb_exact = None
    pf_x2_slots = 0
    def_x2_slots = 0
    eff_x2_slots = 0
    def_arq_slots = 0
    eff_arq_slots = 0
    def_arq_gb = 0.0
    if efmt == "exl3-1+2+arq":
        n_ring = 0
        n_warm = 896
        pf_x2_slots = 64
        pf_x2_gb = 0.78         # 2 halves * 368 slots * 1,056,768 B (also backs 2-pass Cold-Tail Arena)
        # Hardware-calibrated to leave ~3.05 GiB (~3.1 GB) MemAvailable on Head after prewarming all 32 decode CUDA graphs:
        # At KV=606,208 (DCP=4, MLAT_12=off, POOL_SESSIONS=4, DSPARK=1/P12=1), 2,850 permanent 2-bit slots + 810 permanent 3/4-bit ARQ slots.
        ref_kv_b = _tp4_kv_alloc_bytes(606208, 4, False, True)
        cur_kv_b = _tp4_kv_alloc_bytes(kv_tok, dcp4, ml12, pool_on)
        ref_pool_s = 4
        delta_b = (ref_kv_b - cur_kv_b) + int(round((ref_pool_s - pool_s) * 245_700_000)) + int(round((1.58 - ds_gb) * 1e9)) - int(round(lanes4_gb * 1e9))
        if dcp4 != 4:
            delta_b += int(round(((0.151 * 4 + 0.28) - dcp_extra_gb) * 1e9))
        STATIC_DELTA_B = 1_032_192
        UNIT1_RANK_B = 1_033_856
        ARQ_SLOT_B = 1_360_337      # (25/19) * 1,033,856 B per active 3/4-bit expert at 48% R2 unit share
        MiB = 1048576
        def_x2_slots = max(256, min(66976, 2850 + int((delta_b * 0.60) // STATIC_DELTA_B)))
        def_arq_slots = max(64, min(def_x2_slots, 810 + int((delta_b * 0.40) // ARQ_SLOT_B)))
        raw_x2 = int(vals.get("PROMO_TP4_X2") or 0)
        raw_arq = int(vals.get("PROMO_TP4_ARQ") or 0)
        eff_x2_slots = max(256, min(66976, raw_x2)) if raw_x2 > 0 else def_x2_slots
        eff_arq_slots = max(64, min(eff_x2_slots, raw_arq)) if raw_arq > 0 else min(eff_x2_slots, def_arq_slots)
        x2_mb_exact = 343
        n_dy_est = max(0, ((x2_mb_exact + 560) * MiB) // 2_090_496 - 48)
        target_st_slots = max(256, eff_x2_slots - n_dy_est)
        st_mb = (target_st_slots * STATIC_DELTA_B + MiB - 1) // MiB
        while (st_mb * MiB) // STATIC_DELTA_B > target_st_slots and st_mb > 1:
            st_mb -= 1
        x2_static_mb_exact = int(st_mb)
        arq_tot_b = eff_arq_slots * ARQ_SLOT_B + 120 * UNIT1_RANK_B
        arq_mb_exact = max(64, int(round(arq_tot_b / MiB)) - 780)
        x1_base_gb = 87.57      # 92 * 896 * 2 * 539,904 B minus 1.45 GB Half-1 scale dedup
        x2_static_gb = round((eff_x2_slots * STATIC_DELTA_B) / 1e9, 2)
        x2_gb = round((64 * 3_148_800 + (16 << 20)) / 1e9, 2)
        arq_gb = round(arq_tot_b / 1e9, 2)
        def_arq_gb = round((def_arq_slots * ARQ_SLOT_B + 120 * UNIT1_RANK_B) / 1e9, 2)
        base_gb = round(base_gb - (1.00 if vis_gb > 0 else 0.0), 2)  # MoonViT is on-demand (0 MiB idle VRAM)
        ex_gb = x1_base_gb + x2_static_gb + x2_gb + arq_gb + pf_x2_gb
        note = (f"TP4 Slice-8 1/2/3/4bit（全 896 expert VRAM 完全常駐: 2bit 昇格 {eff_x2_slots:,} 枠"
                f" + 非同期並列 Prefill 2bit {pf_x2_slots}/層 + 3/4bit ARQ {eff_arq_slots:,} 枠 [約 {arq_gb:.2f} GB] · Decode NVMe 待ちゼロ · DCP{dcp4}）")
    elif efmt == "exl3-2+arq":
        tier_fix_gb = 7.24      # 24*92*2*1.057 MB dynamic ring (4.67 GB) + 2.57 GB O_DIRECT double-buffered NVMe staging
        def_arq_gb = round(max(3.60, min(7.20, max(0.0, rem_gb) * 0.076)), 2)
        raw_arq2 = int(vals.get("PROMO_TP4_ARQ") or 0)
        arq_gb = round(raw_arq2 * 1_476_938 / 1e9, 2) if raw_arq2 > 0 else def_arq_gb
        n_warm = max(96, min(864, (int(max(0.0, rem_gb - tier_fix_gb - arq_gb) / 0.1943) // 8) * 8))
        ex_gb = tier_fix_gb + arq_gb + n_warm * 0.1943
        note = (f"TP4 Slice-8 2/3/4bit（ホット {n_warm}/896 + リング {n_ring} EXL3-2 VRAM 常駐 + {896 - n_warm - n_ring} NVMe O_DIRECT"
                f" + 3/4bit ARQ バディプール 約 {arq_gb:.1f} GB · DCP{dcp4}）")
    elif efmt == "exl3-2":
        tier_fix_gb = 7.24      # 24*92*2*1.057 MB dynamic ring (4.67 GB) + 2.57 GB O_DIRECT double-buffered NVMe staging
        arq_gb = 0.0
        n_warm = max(96, min(864, (int(max(0.0, rem_gb - tier_fix_gb) / 0.1943) // 8) * 8))
        ex_gb = tier_fix_gb + n_warm * 0.1943
        note = f"TP4 Slice-8 EXL3 2bit 単体（ホット {n_warm}/896 + リング {n_ring} EXL3-2 VRAM 常駐 + {896 - n_warm - n_ring} NVMe O_DIRECT · ARQ なし · DCP{dcp4}）"
    elif efmt in ("exl3-3", "exl3-3+mxfp4"):
        tier_fix_gb = 10.20
        mx_n = 64 if efmt == "exl3-3+mxfp4" else 0
        mx_gb = mx_n * 0.4038
        n_warm = max(96, min(864 - mx_n, (int(max(0.0, rem_gb - tier_fix_gb - mx_gb) / 0.2896) // 8) * 8))
        ex_gb = tier_fix_gb + mx_gb + n_warm * 0.2896
        note = f"TP4 Slice-8 階層常駐（{n_warm + mx_n + n_ring}/896 expert VRAM 常駐 + NVMe O_DIRECT ストリーミング · DCP{dcp4}）"
    elif efmt == "mxfp4":
        n_warm = 896
        ex_gb = 361.8
        note = ""
    else:      # exl3-3+arq
        n_warm = 896
        ex_gb = 277.0
        note = ""
    return {
        "dcp": dcp4,
        "base_gb": base_gb,
        "ex_gb": ex_gb,
        "tot_gb": round(base_gb + ex_gb, 1),
        "n_warm": n_warm,
        "n_ring": n_ring,
        "mx_n": mx_n,
        "arq_gb": arq_gb,
        "arq_mb": arq_mb_exact if arq_mb_exact is not None else (int(round(arq_gb * 1e9 / 1048576)) if efmt == "exl3-1+2+arq" else int(round(arq_gb * 1000))),
        "x2_static_gb": x2_static_gb,
        "x2_static_mb": x2_static_mb_exact if x2_static_mb_exact is not None else int(round(x2_static_gb * 1e9 / 1048576)),
        "x2_gb": x2_gb,
        "x2_mb": x2_mb_exact if x2_mb_exact is not None else int(round(x2_gb * 1e9 / 1048576)),
        "pf_x2_slots": pf_x2_slots,
        "def_x2_slots": def_x2_slots,
        "eff_x2_slots": eff_x2_slots,
        "def_arq_slots": def_arq_slots,
        "eff_arq_slots": eff_arq_slots,
        "def_arq_gb": def_arq_gb,
        "note": note,
    }


def estimate_memory(vals):
    """Estimate per-node RAM footprint (decimal GB vs 128 GB DGX Spark unified memory) for the selected nodes & weights."""
    T = topo()
    tp_all = tp_order(T)
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
    sel_pens = _infer_pendants_from_conf(vals, T, tp_all)
    n_pex = len(sel_pens)
    efmt = _infer_efmt_from_conf(vals)
    if tp_w == 4:
        pl4 = _tp4_s8_plan(vals)
        tp_tot = pl4["tot_gb"]
        limit = 128.0
        fit = tp_tot <= 125.6
        est_str = f"TP4 約 {tp_tot:.1f} GB / {int(limit)} GB"
        return {"ok": fit, "tp_gb": tp_tot, "pendant_gb": None, "limit_gb": limit, "text": est_str, "note": pl4["note"]}
    ne_gb = 4.2 if vals.get("NON_EXPERT") == "exl3-5" else 14.0
    hd_gb = 1.9 if vals.get("HEAD") == "exl3-6" else 5.2
    ds_gb = (1.38 if int(vals.get("DSP_P12", 1)) else 1.5) if int(vals.get("DSPARK") or 0) else 0.0
    kv_tok = resolved(vals, "KV_SIZE")
    ml12 = _mlat12_on(vals, kv_tok)
    kv_gb = kv_tok * (12.1 if ml12 else 15.0) / 1000000.0
    sys_tp_gb = 8.92 if int(vals.get("REM_P12", 1)) else 9.0
    lanes8_gb = _lanes_delta_gb(vals, 8)
    base_tp = ne_gb + hd_gb + ds_gb + kv_gb + sys_tp_gb + lanes8_gb
    pen_gb = None
    note = ""
    if n_pex == 0:
        kv_kb_s8 = 0.0247 if ml12 else 0.0308
        if efmt == "exl3-1+2+arq":
            pr8 = promo_info_of(vals)
            dcp_s8 = 8
            pool_s8 = (int(resolved(vals, "POOL_SESSIONS") or 0) if int(vals.get("POOL") or 0) else 0)
            ds_s8 = (0.98 if int(vals.get("DSP_P12", 1)) else 1.1) if int(vals.get("DSPARK") or 0) else 0.0
            base_tp = 22.45 + ds_s8 + kv_tok * (kv_kb_s8 / dcp_s8) / 1000.0 + pool_s8 * 0.123 + lanes8_gb
            x2_gb8 = 25.8
            arq_gb8 = round(pr8["tp8_arq"] * 738_469 / 1e9, 2)
            ex_tp = 44.51 + x2_gb8 + arq_gb8
            note = f"TP8 Slice-8 1/2/3/4bit（全 expert EXL3-1 常駐 44.5 GB + 2bit 動的プール 約 {x2_gb8:.1f} GB + 3/4bit ARQ {pr8['tp8_arq']:,} 枠 [約 {arq_gb8:.1f} GB] · DCP8）"
        elif efmt == "exl3-2+arq":
            dcp_s8 = 8
            pool_s8 = (int(resolved(vals, "POOL_SESSIONS") or 0) if int(vals.get("POOL") or 0) else 0)
            ds_s8 = (0.98 if int(vals.get("DSP_P12", 1)) else 1.1) if int(vals.get("DSPARK") or 0) else 0.0
            non_arq_s8 = 110.0 + ds_s8 + kv_tok * (kv_kb_s8 / dcp_s8) / 1000.0 + pool_s8 * 0.123 + lanes8_gb
            _, arq_gb, fkv_gb, _, eff_s8_slots, fkv_slots = _tp8_s8_arq_budget(vals)
            base_tp = non_arq_s8 - 87.05
            ex_tp = 87.05 + arq_gb
            fkv_note = f" + 未使用 KV 最大 +{fkv_slots:,} 枠 [+{fkv_gb:.1f} GB]" if fkv_gb >= 0.5 else ""
            note = f"TP8 Slice-8 2/3/4bit（全 expert EXL3-2 常駐 + 3/4bit ARQ 常駐 {eff_s8_slots:,} 枠 [約 {arq_gb:.1f} GB]{fkv_note} · DCP8）"
        elif efmt == "exl3-2":
            dcp_s8 = 8
            pool_s8 = (int(resolved(vals, "POOL_SESSIONS") or 0) if int(vals.get("POOL") or 0) else 0)
            ds_s8 = (0.98 if int(vals.get("DSP_P12", 1)) else 1.1) if int(vals.get("DSPARK") or 0) else 0.0
            non_arq_s8 = 110.0 + ds_s8 + kv_tok * (kv_kb_s8 / dcp_s8) / 1000.0 + pool_s8 * 0.123 + lanes8_gb
            base_tp = non_arq_s8 - 87.05
            ex_tp = 87.05
            note = "TP8 Slice-8 EXL3 2bit 単体（全 82,432 expert EXL3-2 VRAM 完全常駐 87.1 GB · ARQ なし · DCP8）"
        elif efmt == "exl3-3":
            ex_tp = 66.0      # Slice-8 tiered (456/896 VRAM + NVMe O_DIRECT)
            note = "Slice-8 階層常駐（456/896 expert 常駐 + NVMe ストリーミング）"
        elif efmt == "exl3-3+mxfp4":
            ex_tp = 90.3      # Slice-8 tiered (120 MXFP4 + 456 EXL3-3 VRAM + NVMe O_DIRECT)
            note = "Slice-8 階層常駐（576/896 expert 常駐 + NVMe ストリーミング）"
        elif efmt == "mxfp4":
            ex_tp = 180.9
        else:      # exl3-3+arq
            ex_tp = 138.5
    else:
        k = 94 if n_pex == 1 else K_BY_NPEX.get(n_pex, 367)
        tp_exp = 896 - k
        pen_exp = (k + n_pex - 1) // n_pex
        mb = MIX_BUDGET_BY_NPEX.get(n_pex, ("8.7", "3.0"))
        if efmt == "mxfp4":
            ex_tp = tp_exp * 0.2019
            pen_gb = pen_exp * 1.615 + 14.0
        elif efmt == "exl3-3":
            ex_tp = tp_exp * 0.1448
            pen_gb = pen_exp * 1.158 + 14.0
        elif efmt == "exl3-3+arq":
            pr_pa = promo_info_of(vals)
            ex_tp = tp_exp * 0.1448 + round(pr_pa["tp8_arq"] * 655_360 / 1e9, 2)
            pen_gb = pen_exp * 1.158 + 5.0 + 14.0
        elif efmt in ("exl3-2+arq", "exl3-2", "exl3-1+2+arq"):
            ex_tp = tp_exp * 0.098 + (0.0 if efmt == "exl3-2" else 7.5)
            pen_gb = pen_exp * 0.78 + 14.0
        else:      # exl3-3+mxfp4
            pr_mx = promo_info_of(vals)
            tp_mx_gb = pr_mx["mix_tp"] * 621_312 / 1e9
            pen_mx_gb = pr_mx["mix_pen"] * 4_970_496 / 1e9
            ex_tp = tp_exp * 0.1448 + tp_mx_gb
            pen_gb = pen_exp * 1.158 + pen_mx_gb + 14.0
            note = f"4bit (MXFP4) 昇格枠: TP {pr_mx['mix_tp']:,} 枠（約 {tp_mx_gb:.1f} GB/台） + Pendant {pr_mx['mix_pen']:,} 枠/台（計 {pr_mx['mix_pen'] * n_pex:,} 枠 · 約 {pen_mx_gb:.1f} GB/台）"
            if n_pex >= 7:
                note = "15〜16 台構成では MXFP4（4bit）単体でも全 expert 4bit のままメモリ内に収まります（超長文 KV 用にメモリを空けたい場合のみ混成が有効）"
    tp_tot = round(ex_tp + base_tp, 1)
    pen_tot = round(pen_gb, 1) if pen_gb is not None else None
    limit = 128.0
    tp_cap = 127.6 if (n_pex == 0 and efmt in ("exl3-2+arq", "exl3-2", "exl3-1+2+arq")) else 126.0
    fit = tp_tot <= tp_cap and (pen_tot is None or pen_tot <= 126.0)
    est_str = f"TP 約 {tp_tot:.1f} GB" + (f" · Pendant 約 {pen_tot:.1f} GB" if pen_tot is not None else "") + f" / {int(limit)} GB"
    return {"ok": fit, "tp_gb": tp_tot, "pendant_gb": pen_tot, "limit_gb": limit, "text": est_str, "note": note}


def combo_why(vals):
    """Validate (selected nodes, selected weight format, memory fit) compatibility when Start or Pre-Check runs. '' = valid."""
    T = topo()
    tp_all = tp_order(T)
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
    sel_pens = _infer_pendants_from_conf(vals, T, tp_all)
    n_pex = len(sel_pens)
    tot = tp_w + n_pex
    efmt = _infer_efmt_from_conf(vals)
    if len(tp_all) == 4 and n_pex > 0:
        return "topology.yaml の TP ノードが 4 台（TP4）のため Pendant は使用できません（4 台 TP4 単体を選んでください）"
    if tp_w == 4:
        dcp4 = _tp4_dcp_of(vals)
        max_kv_1234 = min(1048576, 262144 * dcp4)
        max_kv_s8 = min(2097152, 524288 * dcp4)
        if efmt == "mxfp4":
            return "4 台構成（TP4）では MXFP4（4bit）単体は 128 GB メモリに収まりません（EXL3 1/2/3/4bit または 2/3/4bit を選んでください）"
        if efmt == "exl3-3+arq":
            return "4 台構成（TP4）では EXL3 3bit + ARQ は 128 GB メモリに収まりません（EXL3 1/2/3/4bit または 2/3/4bit を選んでください）"
        if efmt == "exl3-1+2+arq" and resolved(vals, "KV_SIZE") > max_kv_1234:
            return f"4 台構成（EXL3 1/2/3/4bit 全常駐・DCP{dcp4}）では 128 GB メモリに収めるため KV サイズ・max model len を {max_kv_1234:,} token 以下（または DCP4 で最大 1,048,576 token）にしてください"
        if resolved(vals, "KV_SIZE") > max_kv_s8:
            return f"4 台構成（TP4 Slice-8・DCP{dcp4}）では 128 GB メモリに収めるため KV サイズ・max model len を {max_kv_s8:,} token 以下にしてください"
        mem4 = estimate_memory(vals)
        if not mem4["ok"]:
            return f"メモリ上限（128 GB）を超過する見込みです（{mem4['text']} — KV サイズを下げるか形式を変更してください）"
        xw4 = _x2_arq_compat_why(vals)
        if xw4:
            return xw4
        return ""
    if n_pex == 1:
        return "Pendant 1 台（9 台構成）では残りの expert が TP メモリ（128 GB）に収まりません（4 台 TP4 単体・8 台 TP8 単体、または Pendant 2〜8 台を選んでください）"
    if efmt == "mxfp4" and n_pex < 7:
        return f"MXFP4（4bit）単体は 128 GB メモリ制約のため Pendant 7〜8 台（15〜16 台）が必要です（現在 {tot} 台）"
    if efmt == "exl3-3+mxfp4" and n_pex == 2:
        return "Pendant 2 台（10 台構成）では 3/4bit 混成の空きメモリが不足します（EXL3 3bit 単体を選んでください）"
    if efmt == "exl3-3" and n_pex == 2:
        if vals["NON_EXPERT"] != "exl3-5" or resolved(vals, "KV_SIZE") > 262144:
            return "Pendant 2 台（10 台構成）では 128 GB メモリに収めるため non-expert = EXL3 5bit・KV サイズ 262,144 token 以下を選んでください"
    if efmt == "exl3-3+arq" and n_pex < 3:
        return f"EXL3 3bit + ARQ は Pendant 3〜8 台（11〜16 台）が必要です（現在 {tot} 台）"
    if efmt == "exl3-1+2+arq" and n_pex != 0:
        return f"EXL3 1/2/3/4bit（ARQ Slice-8・全常駐）は 4 台 TP4 単体または 8 台 TP8 単体（Pendant 0 台）専用です（現在 {tot} 台）"
    if efmt == "exl3-2+arq" and n_pex != 0:
        return f"EXL3 2/3/4bit（ARQ Slice-8）は 4 台 TP4 単体または 8 台 TP8 単体（Pendant 0 台）専用です（現在 {tot} 台）"
    if efmt == "exl3-2" and n_pex != 0:
        return f"EXL3 2bit（Slice-8 単体）は 4 台 TP4 単体または 8 台 TP8 単体（Pendant 0 台）専用です（現在 {tot} 台）"
    if efmt == "exl3-2+arq" and n_pex == 0 and resolved(vals, "KV_SIZE") > 1310720:
        return "8 台構成（EXL3 2/3/4bit・DCP8）では 128 GB メモリに収めるため KV サイズ・max model len を 1,310,720 token 以下にしてください"
    if efmt == "exl3-2" and n_pex == 0 and resolved(vals, "KV_SIZE") > 2097152:
        return "8 台構成（EXL3 2bit 単体・DCP8）では 128 GB メモリに収めるため KV サイズ・max model len を 2,097,152 token 以下にしてください"
    mem = estimate_memory(vals)
    if not mem["ok"]:
        return f"メモリ上限（128 GB）を超過する見込みです（{mem['text']} — KV サイズを下げるかノード・形式を変更してください）"
    xw = _x2_arq_compat_why(vals)
    if xw:
        return xw
    return ""


def sync_node_weight_choice(merged, new):
    """Translate (TP_WORLD, PENDANTS, EXPERT_FMT) selection into concrete EXPERTS / EXPERTS_MIX / EXPERTS_ARQ / PLACEMENT keys,
    preserving the user's exact node & weight choices without silent overrides (checks run on Start)."""
    T = topo()
    N = T["nodes"]
    tp = tp_order(T)
    raw_ks = vals0_keys(new)
    if ("PENDANTS" in raw_ks and "TP_WORLD" not in raw_ks and len(tp) >= 8
            and str(new.get("PENDANTS") or "").strip() not in ("", "none", "auto")):
        merged["TP_WORLD"] = new["TP_WORLD"] = "8"
    tp_w = _infer_tp_world_from_conf(merged, T, tp)
    sel_pens = _infer_pendants_from_conf(merged, T, tp)
    n_pex = len(sel_pens)
    if ("TP_WORLD" in raw_ks or "PENDANTS" in raw_ks) and "EXPERT_FMT" not in raw_ks:
        if tp_w == 4:
            efmt = "exl3-1+2+arq"
        elif n_pex == 0:
            efmt = "exl3-2+arq"
        elif n_pex >= 7:
            efmt = "mxfp4"
        elif n_pex == 2:
            efmt = "exl3-3"
        else:
            efmt = "exl3-3+mxfp4"
    else:
        efmt = _infer_efmt_from_conf(merged)
    new["TP_WORLD"] = str(tp_w)
    new["PENDANTS"] = ",".join(map(str, sel_pens)) if sel_pens else "none"
    new["EXPERT_FMT"] = efmt
    merged["TP_WORLD"], merged["PENDANTS"], merged["EXPERT_FMT"] = new["TP_WORLD"], new["PENDANTS"], new["EXPERT_FMT"]
    if tp_w == 4:
        new.update(EXPERTS="experts-s8-tp4", EXPERTS_MIX="", EXPERTS_ARQ="", PLACEMENT="")
        if "CONTEXT_LENGTH" not in raw_ks and int(merged.get("KV_SIZE") or 0) == 0:
            kv4 = resolved(dict(merged, **new), "KV_SIZE")
            if int(merged.get("CONTEXT_LENGTH") or 0) > kv4:
                new["CONTEXT_LENGTH"] = kv4
    elif n_pex == 0:
        new.update(EXPERTS="experts-s8-tp8", EXPERTS_MIX="", EXPERTS_ARQ="", PLACEMENT="")
    elif n_pex == 1:
        new.update(EXPERTS="experts-invalid-p1", EXPERTS_MIX="", EXPERTS_ARQ="", PLACEMENT="")
    else:
        homes_set = {tp.index((N[pid]["link"] or {})["peer"]) for pid in sel_pens if pid in N and (N[pid].get("link") or {}).get("peer") in tp}
        m = resolve_map_for_homes(homes_set)
        aid = m["aid"]
        if efmt == "mxfp4":
            new.update(EXPERTS=f"experts-mxfp4-{aid}", EXPERTS_MIX="", EXPERTS_ARQ="", PLACEMENT="")
        elif efmt == "exl3-3":
            new.update(EXPERTS=f"experts-exl3-3-{aid}", EXPERTS_MIX="", EXPERTS_ARQ="", PLACEMENT="")
        elif efmt == "exl3-3+arq":
            base = f"experts-exl3-3-{aid}"
            cur_pl = merged.get("PLACEMENT") or ""
            pr = place_rec(cur_pl) if cur_pl else None
            pl_keep = cur_pl if (pr and not pr["_bad"] and pr.get("base") == base) else ""
            new.update(EXPERTS=base, EXPERTS_ARQ=f"experts-arq-{aid}", EXPERTS_MIX="", PLACEMENT=pl_keep)
        elif efmt in ("exl3-2+arq", "exl3-2", "exl3-1+2+arq"):
            new.update(EXPERTS=f"experts-exl3-2-{aid}", EXPERTS_ARQ=("" if efmt == "exl3-2" else f"experts-arq-{aid}"), EXPERTS_MIX="", PLACEMENT="")
        else:      # exl3-3+mxfp4
            base, mx = f"experts-exl3-3-{aid}", f"experts-mxfp4-{aid}"
            pls = [p for p in placements_list() if p.get("ok") and p.get("base") == base and p.get("mx") == mx]
            cur_pl = merged.get("PLACEMENT") or ""
            pr = next((p for p in pls if p["name"] == cur_pl), None)
            if not pr and "PLACEMENT" not in vals0_keys(new):
                pr = next((p for p in pls if p["name"] == "place-p4-25"), None)
            chosen_pl = pr["name"] if pr else ""
            mxs = [x for x in mixes_list() if x.get("ok") and x.get("base") == base and x.get("mx") == mx and (x.get("placement") or "") == chosen_pl]
            cur_mx = merged.get("EXPERTS_MIX") or ""
            chosen_mx = cur_mx if any(x["name"] == cur_mx for x in mxs) else (pr.get("first") if pr and pr.get("first") else (mxs[0]["name"] if mxs else f"auto-mix-{aid}"))
            new.update(EXPERTS=base, EXPERTS_MIX=chosen_mx, EXPERTS_ARQ="", PLACEMENT=chosen_pl)
    if tp_w == 8 and "CONTEXT_LENGTH" not in raw_ks and int(merged.get("KV_SIZE") or 0) == 0 and int(merged.get("CONTEXT_LENGTH") or 0) == 606208:
        new["CONTEXT_LENGTH"] = 1048576
    merged.update(new)


def vals0_keys(d):
    return d.get("_raw_keys") or set()


def virtual_parts(vals=None):
    """Parts buildable on demand at startup from source/ (state='source'), including arbitrary 2..8 Pendant maps & TP4/TP8 Slice-8."""
    inv = source_inventory(vals)
    out = {}
    try:
        T = topo()
        N = T["nodes"]
        tp = tp_order(T)
        if len(tp) not in (4, 8) or len(set(tp)) != len(tp) or tp[0] != T["head"] or not all(n in N and N[n]["tp"] for n in tp):
            tp = []
    except Exception:
        T, N, tp = None, {}, []
    tp_pl = {N[n]["name"]: {"role": "tp", "rank": r, "id": n} for r, n in enumerate(tp)} if tp else {}
    tp4_pl = {N[n]["name"]: {"role": "tp", "rank": r, "id": n} for r, n in enumerate(tp[:4])} if len(tp) >= 4 else {}
    if inv["orig"]:
        out["base"] = {"name": "base", "kind": "base", "format": "bf16", "state": "source", "placement": tp_pl}
    if inv["ne5"]:
        out["ne5"] = {"name": "ne5", "kind": "ne5", "format": "exl3-5", "state": "source", "placement": tp_pl}
    if inv["head6"]:
        out["head6"] = {"name": "head6", "kind": "head6", "format": "exl3-6", "state": "source", "placement": tp_pl}
    if inv["dspark"]:
        out["dspark"] = {"name": "dspark", "kind": "dspark", "format": "dspark", "state": "source", "placement": tp_pl}
    if tp:
        if len(tp) == 8:
            maps_to_expose = dict(inv["maps"])
            # Also expose the map for the currently selected PENDANTS in vals / k31.conf if it is a custom 2..8 subset
            try:
                cv = vals if vals is not None else conf_read()[0]
                sp = _infer_pendants_from_conf(cv, T, tp)
                if len(sp) >= 2:
                    hs = {tp.index((N[pid]["link"] or {})["peer"]) for pid in sp if pid in N and (N[pid].get("link") or {}).get("peer") in tp}
                    cm = resolve_map_for_homes(hs)
                    if cm and cm["aid"] not in maps_to_expose:
                        maps_to_expose[cm["aid"]] = cm
            except Exception:
                pass
            for aid, m in sorted(maps_to_expose.items()):
                pl = dict(tp_pl)
                ok_map = len(m["home"]) == m["n_pex"]
                for slot, r_idx in enumerate(m["home"]):
                    if r_idx >= len(tp):
                        ok_map = False
                        break
                    tp_id = tp[r_idx]
                    pen_id = next((nid for nid, nx in N.items() if (nx.get("link") or {}).get("peer") == tp_id), None)
                    if pen_id is None:
                        ok_map = False
                        break
                    pl[N[pen_id]["name"]] = {"role": "pendant", "slot": slot, "id": pen_id, "tp_peer": tp_id}
                if not ok_map:
                    continue
                if inv["orig_mx4"]:
                    nm = f"experts-mxfp4-{aid}"
                    out[nm] = {"name": nm, "kind": "experts", "format": "mxfp4", "state": "source", "map": m, "layers": "1-92", "placement": pl}
                if inv["x3"]:
                    nm = f"experts-exl3-3-{aid}"
                    out[nm] = {"name": nm, "kind": "experts", "format": "exl3-3", "state": "source", "map": m, "layers": "1-92", "placement": pl}
                if inv["arq"]:
                    nm = f"experts-arq-{aid}"
                    out[nm] = {"name": nm, "kind": "experts", "format": "arq", "state": "source", "map": m, "layers": "1-92", "placement": pl}
        if inv["s8_ready"] or (inv["orig"] and (inv["x3"] or inv["x2"])) or (inv["x2"] and inv["arq"]) or (inv["x1"] and inv["x2"] and inv["arq"]):
            out["experts-s8-tp4"] = {"name": "experts-s8-tp4", "kind": "experts", "format": "s8",
                                     "state": "verified" if inv["s8_ready"] else "source",
                                     "label": "TP4 Slice-8", "map": None, "layers": "1-92", "placement": tp4_pl}
            if len(tp) == 8:
                out["experts-s8-tp8"] = {"name": "experts-s8-tp8", "kind": "experts", "format": "s8",
                                         "state": "verified" if inv["s8_ready"] else "source",
                                         "label": "TP8 Slice-8", "map": None, "layers": "1-92", "placement": tp_pl}
    return out


def part_ok(r):
    return bool(r and r.get("state") in ("verified", "source"))


def eff_part_rec(name, vals=None):
    """Already-distributed verified catalog record first; otherwise buildable source/ virtual record; else raw catalog record."""
    r = part_rec(name)
    if r is not None and r.get("state") == "verified":
        return r
    vr = virtual_parts(vals).get(name)
    return vr if vr is not None else r


def parts_list():
    """every part of the catalog plus any buildable source/ virtual parts not yet distributed, light, for the screens"""
    d, out, seen = os.path.join(W_DIR, "catalog"), [], set()
    vparts = virtual_parts()
    names = sorted({f[:-5] for f in (os.listdir(d) if os.path.isdir(d) else []) if f.endswith(".json")} | set(vparts))
    for nm in names:
        r = eff_part_rec(nm)
        if r and nm not in seen:
            seen.add(nm)
            m = r.get("map") or {}
            pl = r.get("placement") or {}
            out.append({"name": r["name"], "kind": r.get("kind"), "format": r.get("format"), "state": r.get("state"),
                        "label": r.get("label") or "", "map_src": m.get("source") or "",      # the display name, the map's name
                        "n_pex": int(m.get("n_pex") or 0) if r.get("kind") == "experts" else None, "aid": m.get("aid"),
                        "home": m.get("home"), "layers": r.get("layers"), "made_unix": r.get("made_unix"),
                        "bytes": sum((v.get("bytes") or 0) for v in (r.get("nodes") or {}).values()),
                        "pendants": [n for n, v in sorted(pl.items(), key=lambda x: x[1].get("slot", 0)) if v.get("role") == "pendant"]})
    return out


def chosen_parts(vals):
    """the parts a start with these settings reads: the experts part, base, ne5 / head6 / dspark as chosen"""
    x = vals.get("EXPERTS") or ""
    if not x or x == "experts-invalid-p1":
        return []
    if x in ("experts-s8-tp8", "experts-s8-tp4"):
        return (["dspark"] if vals["DSPARK"] else [])
    ms = vals.get("EXPERTS_MIX") or ""
    if ms.startswith("auto-mix-"):
        aid = ((eff_part_rec(x, vals) or {}).get("map") or {}).get("aid") or ms[len("auto-mix-"):]
        mx_p = f"experts-mxfp4-{aid}"
    else:
        m = mix_rec(ms) if ms else None
        mx_p = m["mx"] if m and m.get("mx") else ""
    aq = vals.get("EXPERTS_ARQ") or ""
    return [x, "base"] + (["ne5"] if vals["NON_EXPERT"] == "exl3-5" else []) + (["head6"] if vals["HEAD"] == "exl3-6" else []) \
        + (["dspark"] if vals["DSPARK"] else []) + ([mx_p] if mx_p else []) + ([aq] if aq else [])


def parts_why(vals):
    """{key: why} for the chosen parts that are neither distributed (verified) nor buildable from source/"""
    x = vals.get("EXPERTS") or ""
    if not x:
        return {"EXPERTS": "使うノードとウェイト形式を選ぶ（起動画面）"}
    if x == "experts-invalid-p1":
        return {"PENDANTS": "Pendant は 0 台（8 台 TP8 単体）または 2〜8 台を選んでください（1 台では残りの expert が TP メモリ 128 GB に収まりません）"}
    e = {}
    if x in ("experts-s8-tp8", "experts-s8-tp4"):
        xr = eff_part_rec(x, vals)
        if not part_ok(xr):
            e["EXPERTS"] = "Slice-8 用のウェイト（s8_cache/ または source/）がない"
        inv = source_inventory(vals)
        efmt = _infer_efmt_from_conf(vals)
        if efmt in ("exl3-3+mxfp4", "exl3-3") and not (inv["s8_x3"] or inv["x3"]):
            e["EXPERTS"] = "EXL3 3bit のウェイト（s8_cache/s0/x3 または source/exl3-3-v3/）がない"
        if efmt == "exl3-3+mxfp4" and not (inv["s8_mx4"] or inv["orig_mx4"]):
            e["EXPERTS"] = "MXFP4 のウェイト（s8_cache/s0/mx4 または source/original/）がない"
        if efmt == "exl3-1+2+arq":
            if not (inv["s8_x1"] or inv["x1"]):
                e["EXPERTS"] = "EXL3 1bit のウェイト（s8_cache/s0/x1 または source/exl3-1-v3/）がない"
            elif not (inv["s8_x2"] or inv["x2"]):
                e["EXPERTS"] = "EXL3 2bit のウェイト（s8_cache/s0/x2 または source/exl3-2-v3/）がない"
        if efmt in ("exl3-2+arq", "exl3-2") and not (inv["s8_x2"] or inv["x2"]):
            e["EXPERTS"] = "EXL3 2bit のウェイト（s8_cache/s0/x2 または source/exl3-2-v3/）がない"
        if not (inv["s8_ready"] or (inv["orig"] and inv["ne5"] and inv["head6"])):
            e["NON_EXPERT"] = "Slice-8 non-expert/head のウェイト（s8_cache/ne または source/ne-exl3-v3 + source/original）がない"
        if vals["DSPARK"] and not (inv["dspark"] or part_ok(eff_part_rec("dspark", vals))):
            e["DSPARK"] = "DSpark のウェイト（weights/parts/dspark または source/dspark/）がない"
        if vals.get("EXPERTS_MIX") or vals.get("EXPERTS_ARQ") or vals.get("PLACEMENT"):
            e["EXPERTS"] = "TP4 / TP8 Slice-8 単体では Pendant 用の混成表・配置は選ばない"
        return e
    xr0 = eff_part_rec(x, vals) or {}
    npex0 = int((xr0.get("map") or {}).get("n_pex") or 0)
    if xr0.get("format") == "mxfp4" and 0 < npex0 < 7:
        e["EXPERTS"] = f"MXFP4 単体は Pendant 7〜8 台が必要です（現在 Pendant {npex0} 台: メモリ 128 GB 超過）"
    for key, p in (("EXPERTS", x), ("EXPERTS", "base"), ("NON_EXPERT", "ne5" if vals["NON_EXPERT"] == "exl3-5" else None),
                   ("HEAD", "head6" if vals["HEAD"] == "exl3-6" else None), ("DSPARK", "dspark" if vals["DSPARK"] else None)):
        if not p or key in e:
            continue
        r = eff_part_rec(p, vals)
        if r is None:
            e[key] = f"ウェイト {p}（または保存ノードの source/ 内の元ファイル）がない"
        elif not part_ok(r):
            e[key] = f"部品 {p} はチェック済みでない（{r.get('state')}）"
        elif p == x and r.get("kind") != "experts":
            e[key] = f"{p} は expert の部品でない"
    mw = mix_why(vals)
    if mw:
        e["EXPERTS_MIX"] = mw
    aw = arq_why(vals)
    if aw:
        e["EXPERTS_ARQ"] = aw
    pw = place_why(vals)
    if pw:
        e["PLACEMENT"] = pw
    return e


def learn_why(vals):
    """ {LEARN: why} when the learning data chosen is not there (a start is refused: the front would begin
    with none), else {} (not in parts_why: the saved sets do not hold it)"""
    if vals.get("LEARN") and not learn_rec(vals["LEARN"]):
        return {"LEARN": f"使用頻度データ {vals['LEARN']} がない（起動画面で選び直す。なしも選べる）"}
    return {}


_RING_JUDGE_CACHE = {"key": None, "ts": 0.0, "res": None}
_RING_JUDGE_LOCK = threading.Lock()


def eff_topo_want(vals=None):
    """Effective desired TP fabric topology ('auto' | 'full' | 'ring4') combining k31.conf TOPOLOGY and topology.yaml."""
    v = str((vals or {}).get("TOPOLOGY") or "auto").strip().lower()
    if v in ("full", "ring4"):
        return v
    try:
        tv = topo().get("topology") or "auto"
        if tv in ("full", "ring4"):
            return tv
    except Exception:
        pass
    try:
        T = topo()
        tp = tp_order(T)[:4]
        if len(tp) == 4 and any((T["nodes"][n]["tp"] or {}).get("ring") for n in tp):
            return "auto"
    except Exception:
        pass
    return "auto"


def judge_tp4_fabric(tp_ids, vals=None, ttl=3.0):
    """Probe and judge 4-node TP4 cabling ('full' switch vs 'ring4' switchless ring) with short TTL cache."""
    tp_ids = list(tp_ids)
    want = eff_topo_want(vals)
    if len(tp_ids) != 4:
        return {"ok": want != "ring4", "mode": "full", "verdict": "switch", "order": tp_ids,
                "why": "" if want != "ring4" else "ring4 requires 4 TP nodes",
                "hca": "", "ring_ifnames": [], "mgmt_if": {}, "fenced_nccl": {}, "facing_ip": {}, "links": []}
    # Fast path when explicitly `full` and every TP node already has a switched tp.addr
    T = topo()
    N = T["nodes"]
    if want == "full" and all((N[n].get("tp") or {}).get("addr") for n in tp_ids):
        return {"ok": True, "mode": "full", "verdict": "switch", "order": tp_ids, "why": "",
                "hca": T["nccl"]["hca"], "ring_ifnames": [], "mgmt_if": {}, "fenced_nccl": {}, "facing_ip": {}, "links": []}
    ckey = (tuple(tp_ids), want)
    now = time.monotonic()
    with _RING_JUDGE_LOCK:
        if _RING_JUDGE_CACHE["key"] == ckey and now - _RING_JUDGE_CACHE["ts"] <= ttl and _RING_JUDGE_CACHE["res"] is not None:
            return _RING_JUDGE_CACHE["res"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-n", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else None
    probes = k31_ring_topo.probe_tp4_nodes(tp_ids, N, ssh_base=ssh_base)
    res = k31_ring_topo.analyze_tp4_probes(tp_ids, N, probes, want=want)
    if res["ok"] and res["mode"] == "full" and any((N[n].get("tp") or {}).get("ring") for n in tp_ids):
        # Switched cabling detected while topology.yaml had `tp: true` without switched tp.addr
        if T["nccl"]["socket_ifname"] == "auto":
            res.update(ok=False, why="スイッチ接続と判定されましたが topology.yaml に nccl.socket_ifname / tp.addr が未設定です")
    with _RING_JUDGE_LOCK:
        _RING_JUDGE_CACHE.update(key=ckey, ts=time.monotonic(), res=res)
    return res


def tp_order(T):
    """the TP nodes in rank order: topology.yaml's roles.tp_nodes, else the head and the TP nodes in the file's order (as
    the weights tool places the ranks)"""
    N = T["nodes"]
    ro = T["roles"]["tp_nodes"]
    return [int(x) for x in ro.split()] if ro else [T["head"]] + [n for n in N if N[n]["tp"] and n != T["head"]]


def layout_of(vals):
    """ what these settings start, from topology.yaml and the chosen parts: {tp: TP nodes by
    rank, links: [(slot, tp node, pendant node)], all, parts, experts, format, aid, n_pex, env: the engine's weight
    switches}; ValueError(why) when the experts part's placement is not the topology's"""
    T = topo()
    N = T["nodes"]
    tp_all = tp_order(T)
    if len(tp_all) not in (4, 8) or len(set(tp_all)) != len(tp_all) or tp_all[0] != T["head"] or not all(n in N and N[n]["tp"] for n in tp_all):
        raise ValueError(f"topology.yaml の TP の台: {tp_all}（TP の台 4 台または 8 台、先頭は head）")
    x = vals.get("EXPERTS") or ""
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
    if x == "experts-s8-tp4" or tp_w == 4:
        tp = tp_all[:4]
        if x and x != "experts-s8-tp4":
            raise ValueError(f"TP4（4 台構成）では {x} は使えません（4 台 TP4 Slice-8 を選んでください）")
    else:
        if len(tp_all) != 8:
            raise ValueError("topology.yaml の TP が 4 台のため 4 台構成（TP4 Slice-8）を選んでください")
        tp = tp_all
    xr = eff_part_rec(x, vals) if x else None
    links, links2, n_pex, fmt, aid = [], [], 0, None, None
    if xr:
        m = xr.get("map") or {}
        fmt, n_pex, aid = xr.get("format"), int(m.get("n_pex") or 0), m.get("aid")
        if fmt != "s8":
            for name, v in (xr.get("placement") or {}).items():
                if v.get("role") == "tp" and (v["rank"] >= len(tp) or tp[v["rank"]] != v["id"]):
                    raise ValueError(f"部品 {x}: ランク {v['rank']} は {name}、topology.yaml では {N[tp[v['rank']]]['name'] if v['rank'] < len(tp) else '?'}")
                if v.get("role") == "pendant":
                    if (N.get(v["id"], {}).get("link") or {}).get("peer") != v["tp_peer"] or v["tp_peer"] != tp[(m.get("home") or [])[v["slot"]]]:
                        raise ValueError(f"部品 {x}: slot {v['slot']} の {name} のケーブルが topology.yaml と違う")
                    links.append((v["slot"], v["tp_peer"], v["id"]))
            links.sort()
            if [p for p, _, _ in links] != list(range(n_pex)):
                raise ValueError(f"部品 {x}: Pendant の slot {[p for p, _, _ in links]}（マップは {n_pex} 台）")
            prim_tps = {t for _, t, _ in links}
            used_l2 = set()
            for p_sl, t_prim, pen_id in links:
                p2_tp = (N.get(pen_id, {}).get("link2") or {}).get("peer")
                if p2_tp in tp and p2_tp != t_prim and p2_tp not in prim_tps and p2_tp not in used_l2:
                    links2.append((p_sl, p2_tp, pen_id))
                    used_l2.add(p2_tp)
    pr = promo_info_of(vals)
    if fmt == "s8":
        env = ["K31_NE=k5", "K31_HEAD=k6"]
        efmt = _infer_efmt_from_conf(vals)
        arq_mode = "cache" if vals.get("LIVE_MIX", 1) else "static"
        if len(tp) == 4:
            pl4 = _tp4_s8_plan(vals)
            dcp_env = f"K31_DCP={pl4['dcp']}"
            if efmt == "exl3-1+2+arq":
                env += [
                    dcp_env,
                    "K31_S8_BASE_BITS=1",
                    "K31_S8_MX4_PER_L=0",
                    f"K31_S8_X2_STATIC_MB={pl4['x2_static_mb']}",
                    f"K31_S8_X2_BUDGET_MB={pl4['x2_mb']}",
                    f"K31_S8_X2_PERM_SLOTS={pr['tp4_x2']}",
                    f"K31_S8_X1_PREFILL_X2={pl4['pf_x2_slots']}",
                    "K31_S8_X1_PREFILL_COV=0.95",
                    "K31_S8_X1_PREFILL_MIN_IMP=0.006",
                    "K31_S8_K2R1_CACHE_PER_L=896",
                    "K31_S8_R2_CACHE_PER_L=896",
                    "K31_ARQ_DIR=/w/s8_cache",
                    f"K31_ARQ_MODE={arq_mode}",
                    "K31_ARQ_CODEC=trellis_r2",
                    f"K31_ARQ_BUDGET_MB={pl4['arq_mb']}",
                    f"K31_ARQ_SLOTS={pr['tp4_arq']}",
                    "K31_ARQ_R2_SHARE_PCT=48",
                    "K31_ARQ_SOFTPIN_FILE=/log/softpin.bin",
                    "K31_ARQ_LIVE_FILE=/log/arq_bits.bin",
                ]
            elif efmt == "exl3-2+arq":
                env += [
                    dcp_env,
                    "K31_S8_BASE_BITS=2",
                    "K31_S8_MX4_PER_L=0",
                    f"K31_S8_WARM_PER_L={pl4['n_warm']}",
                    f"K31_S8_RING_PER_L={pl4['n_ring']}",
                    "K31_S8_K2R1_CACHE_PER_L=896",
                    "K31_S8_R2_CACHE_PER_L=896",
                    "K31_ARQ_DIR=/w/s8_cache",
                    f"K31_ARQ_MODE={arq_mode}",
                    "K31_ARQ_CODEC=trellis_r2",
                    f"K31_ARQ_BUDGET_MB={pl4['arq_mb']}",
                    f"K31_ARQ_SLOTS={pr['tp4_arq']}",
                    "K31_ARQ_R2_SHARE_PCT=60",
                    "K31_ARQ_SOFTPIN_FILE=/log/softpin.bin",
                    "K31_ARQ_LIVE_FILE=/log/arq_bits.bin",
                ]
            elif efmt == "exl3-2":
                env += [
                    dcp_env,
                    "K31_S8_BASE_BITS=2",
                    "K31_S8_MX4_PER_L=0",
                    f"K31_S8_WARM_PER_L={pl4['n_warm']}",
                    f"K31_S8_RING_PER_L={pl4['n_ring']}",
                    "K31_ARQ_LIVE_FILE=0",
                ]
            elif efmt == "exl3-3":
                env += [
                    dcp_env,
                    "K31_S8_BASE_BITS=3",
                    "K31_S8_MX4_PER_L=0",
                    f"K31_S8_WARM_PER_L={pl4['n_warm']}",
                    f"K31_S8_RING_PER_L={pl4['n_ring']}",
                ]
            else:
                env += [
                    dcp_env,
                    "K31_S8_BASE_BITS=3",
                    f"K31_S8_MX4_PER_L={pl4['mx_n']}",
                    f"K31_S8_WARM_PER_L={pl4['n_warm']}",
                    f"K31_S8_RING_PER_L={pl4['n_ring']}",
                ]
                if vals.get("LIVE_MIX", 1):
                    env += ["K31_LIVE_MIX=1", "K31_LIVE_MIX_SOFTPIN=/log/softpin.bin"]
        elif efmt == "exl3-1+2+arq":
            env += [
                "K31_DCP=8",
                "K31_S8_BASE_BITS=1",
                "K31_S8_MX4_PER_L=0",
                "K31_S8_X2_BUDGET_MB=24576",
                "K31_S8_K2R1_CACHE_PER_L=896",
                "K31_S8_R2_CACHE_PER_L=896",
                "K31_ARQ_DIR=/w/s8_cache",
                f"K31_ARQ_MODE={arq_mode}",
                "K31_ARQ_CODEC=trellis_r2",
                "K31_ARQ_BUDGET_MB=12288",
                f"K31_ARQ_SLOTS={pr['tp8_arq']}",
                "K31_ARQ_R2_SHARE_PCT=60",
                "K31_ARQ_SOFTPIN_FILE=/log/softpin.bin",
                "K31_ARQ_LIVE_FILE=/log/arq_bits.bin",
            ]
        elif efmt == "exl3-2+arq":
            arq_mb, _, _, _, eff_s8_slots, _ = _tp8_s8_arq_budget(vals)
            env += [
                "K31_DCP=8",
                "K31_S8_BASE_BITS=2",
                "K31_S8_MX4_PER_L=0",
                "K31_S8_K2R1_CACHE_PER_L=896",
                "K31_S8_R2_CACHE_PER_L=896",
                "K31_ARQ_DIR=/w/s8_cache",
                f"K31_ARQ_MODE={arq_mode}",
                "K31_ARQ_CODEC=trellis_r2",
                f"K31_ARQ_BUDGET_MB={arq_mb}",
                f"K31_ARQ_SLOTS={eff_s8_slots}",
                "K31_ARQ_R2_SHARE_PCT=60",
                "K31_ARQ_SOFTPIN_FILE=/log/softpin.bin",
                "K31_ARQ_LIVE_FILE=/log/arq_bits.bin",
            ]
        elif efmt == "exl3-2":
            env += [
                "K31_DCP=8",
                "K31_S8_BASE_BITS=2",
                "K31_S8_MX4_PER_L=0",
                "K31_ARQ_LIVE_FILE=0",
            ]
        elif efmt == "exl3-3":
            env += ["K31_S8_BASE_BITS=3", "K31_S8_MX4_PER_L=0"]
        else:
            env += ["K31_S8_BASE_BITS=3", "K31_S8_MX4_PER_L=120"]
            if vals.get("LIVE_MIX", 1):
                env += ["K31_LIVE_MIX=1", "K31_LIVE_MIX_SOFTPIN=/log/softpin.bin"]
    else:
        env = (["K31_NE=bf16", "K31_NE_P12=1"] if vals["NON_EXPERT"] == "bf16" else ["K31_NE=k5"]) + ["K31_HEAD=" + ("k6" if vals["HEAD"] == "exl3-6" else "bf16")]
        if fmt == "mxfp4":
            env.append("K31_XMX=1")
        elif fmt and fmt.startswith("exl3-"):
            env.append("K31_X3=1")
    if n_pex:
        env.append("K31_PEX_DROP=1")      # K31_PEX (the map) and K31_PEX_LINK k31ctl.sh adds
    # a mixed set: the engine reads the chosen experts in MXFP4 (K31_XMIX, the u8 the
    # start copies to every node; the Pendants read the MXFP4 part's files from a second directory, K31_PEX_DIR2)
    mix, xpart2, n_mx = "", "", 0
    if vals.get("EXPERTS_MIX"):
        mw = mix_why(vals)
        if mw:
            raise ValueError(mw)
        ms = vals["EXPERTS_MIX"]
        if ms.startswith("auto-mix-"):
            mix, xpart2 = ms, f"experts-mxfp4-{aid or ms[len('auto-mix-'):]}"
        else:
            mr = mix_rec(ms)
            mix, xpart2 = mr["name"], mr["mx"]
        n_mx = pr["mix_tp"] + n_pex * pr["mix_pen"]
        env.append("K31_XMIX=/w/mix.u8")
        if vals.get("LIVE_MIX", 1):
            env += ["K31_LIVE_MIX=1", "K31_LIVE_MIX_SOFTPIN=/log/softpin.bin"]
    arq = vals.get("EXPERTS_ARQ") or ""
    if arq:
        aw = arq_why(vals)
        if aw:
            raise ValueError(aw)
        env += ["K31_ARQ_DIR=/w/tp8", "K31_ARQ_MODE=cache", "K31_ARQ_CODEC=pair_tcq", "K31_ARQ_BUDGET_MB=8800",
                f"K31_ARQ_SLOTS={pr['tp8_arq']}",
                "K31_ARQ_SOFTPIN_FILE=/log/softpin.bin", "K31_ARQ_PROMOTE_PER_STEP=4", "K31_ARQ_ADMIT_HITS=2",
                "K31_SV_MB_BASE=63.0"]
    # a placement: k31ctl.sh puts its files on the nodes and mounts them; a table goes with its placement only
    pw = place_why(vals)
    if pw:
        raise ValueError(pw)
    place = vals.get("PLACEMENT") or ""
    return {"tp": tp, "links": links, "links2": links2, "all": sorted(set(tp) | {n for _, _, n in links}), "parts": chosen_parts(vals),
            "experts": x, "format": fmt, "aid": aid, "n_pex": n_pex, "env": " ".join(env), "mix": mix, "xpart2": xpart2, "n_mx": n_mx,
            "mix_tp_slots": pr["mix_tp"], "mix_pen_slots": pr["mix_pen"],
            "arq": arq, "place": place}


WEIGHT_KEYS = ("K31_NE", "K31_NE_P12", "K31_HEAD", "K31_X", "K31_PEX", "K31_PEX_DROP", "K31_PEX_LINK", "K31_PEX_EMU")


def weight_overrides(vals):
    """ words of EXTRA_ENV that change how the weights are read (after the generated ones:
    the last wins): allowed, shown as a warning and kept in the start's record (not guaranteed)"""
    return [w for w in vals["EXTRA_ENV"].split() if w.split("=", 1)[0] in WEIGHT_KEYS or w.startswith(("K31_XMX", "K31_X3", "K31_X4"))]


def cross(vals, start=True):
    """rules across keys (the launcher's es_cross): {key: why}. start=False (a save): not whether the chosen
    parts are there (the launch screen shows that apart: a part gone must not block changing the choice or other keys)"""
    e = {}
    if vals["LANES"] > 1 and not vals["POOL"]:
        e["LANES"] = "同時推論には pool cache が要る"
    if len({vals["FRONT_PORT"], vals["ENGINE_PORT"], vals["LAUNCHER_PORT"], vals["RANK_PORT"]}) < 4:
        e["FRONT_PORT"] = "ポートが重なっている"
    if resolved(vals, "KV_SIZE") < vals["CONTEXT_LENGTH"]:
        e["KV_SIZE"] = f"max model len（{vals['CONTEXT_LENGTH']:,}）以上に"
    lay = None
    if start:
        cw = combo_why(vals)
        if cw:
            e["EXPERTS"] = cw
        e.update(parts_why(vals))
        e.update(learn_why(vals))
    try:
        lay = layout_of(vals)
    except ValueError as ex:
        if start and "EXPERTS" not in e:
            e["EXPERTS"] = str(ex)
    t_want = eff_topo_want(vals)
    if t_want == "ring4" and lay is not None and (len(lay["tp"]) != 4 or lay["n_pex"] != 0):
        e["TOPOLOGY"] = f"リングトポロジー（ring4）は 4 台 TP4 単体（Pendant 0 台）専用です（現在 TP {len(lay['tp'])} 台・Pendant {lay['n_pex']} 台）"
    # the grammar's test switches make every constrained request fail: a development stage only
    if any(w.startswith("K31_GRAM_TEST_") for w in vals["EXTRA_ENV"].split()) and not vals.get("DEV_STAGE"):
        e["EXTRA_ENV"] = "K31_GRAM_TEST_* は試験用（開発の段 DEV_STAGE のときだけ）"
    if start and "K31_MOE_PLANE16=0" in vals["EXTRA_ENV"].split() and not (lay and lay["n_pex"] == 0):      # (standing rule) never the fp32 MoE plane on a Pendant
        e["EXTRA_ENV"] = "K31_MOE_PLANE16=0 は Pendant では使えない（fp32 の面）"
    # the release the next start uses: given out to every node of this start and checked there
    if vals["CONF_SCHEMA"] != CONF_SCHEMA:
        e["CONF_SCHEMA"] = f"設定の形が {vals['CONF_SCHEMA']}（このランチャーは {CONF_SCHEMA}。k31-install.sh migrate）"
    if not vals["RELEASE"]:
        e["RELEASE"] = "Version が決まっていない（k31-install.sh upgrade）"
    else:
        rec = release_read(vals["RELEASE"])
        if rec is None:
            e["RELEASE"] = "この Version は配っていない（k31-install.sh push）"
        elif start and lay:
            miss = [node_name(n) for n in lay["all"] if ((rec.get("nodes") or {}).get(str(n)) or {}).get("state") != "ok"]
            if miss:
                e["RELEASE"] = "照合していない台: " + ", ".join(miss)
            elif int(rec.get("conf_schema") or 0) != CONF_SCHEMA:
                e["RELEASE"] = f"この Version の設定の形は {rec.get('conf_schema')}（このランチャーは {CONF_SCHEMA}）"
    if vals["DEV_STAGE"] and not os.path.isfile(os.path.join(DATA, "dev", vals["DEV_STAGE"], "MANIFEST.json")):
        e["DEV_STAGE"] = "その開発 Version がない（k31-install.sh dev）"
    # the places the start mounts writable: the panel is /w/panel (the launcher's container mounts that one),
    # the trace a directory under /w that is there (made by k31-install.sh init), not inside conf/
    if vals["PANEL_DIR"] != "/w/panel":
        e["PANEL_DIR"] = "/w/panel だけ（ランチャーと窓口のマウント）"
    ft = vals["FRONT_TRACE"]
    if ft and (not ft.startswith("/w/") or ft.startswith("/w/conf") or ".." in ft.split("/") or not os.path.isdir(data_path(ft))):
        e["FRONT_TRACE"] = "空か、/w/ の下にあるフォルダ（conf/ 以外）"
    return e


def topology(vals):
    """(TP nodes in rank order, [(slot, tp, node)], every node) of the settings (layout_of)"""
    lay = layout_of(vals)
    return lay["tp"], lay["links"], lay["all"]


# ------------------------------------------------------------------------------------------------- the launcher
class L:
    lock = threading.Lock()
    conf = os.path.join(DATA, "conf", "k31.conf")
    state = "stopped"          # stopped | starting | running | stopping | failed
    phase = ""
    progress = {}              # phase -> {done, total, text}
    layers = {}                # phase -> per node the last layer read whole (k31ctl "LAYERS pendant ...")
    phase_t = {}               # phase -> unix of its start
    started = 0.0
    error = ""
    restart = False
    proc = None
    cancel = False
    nodes = []                 # the last node view
    nodes_t = 0.0
    health_fail = 0
    log_lines = []             # the start's lines (the last 200)
    start_conf = None          # the values the running start read
    dirpath = os.path.join(DATA, "launcher")
    icheck = {"state": "idle"}   # the inference check (正常性確認): idle | checking | done, ok, why, ms, tokens; of the start it asked
    icheck_lock = threading.Lock()
    port = 8141
    # one start at a time: its generation (an older start thread's results are
    # dropped), its thread (a stop waits for it), the settings' read-check-write under one lock, the memory watch's state
    gen = 0
    start_th = None
    settings_lock = threading.RLock()
    conf_cache = None          # (mtime_ns, size, vals, src, bad) of the conf as last read
    mem_miss = {}              # node -> polls in a row its memory was not read
    warn = ""
    run = ""                   # the start's id (k31ctl "RUN <id> ...": its log directory, its containers' k31.run)
    left = []                  # K3.1 containers seen while nothing is started: ["spark-N k31-pexd (run)", ...]
    left_err = False           # the state is failed because of them (cleared when they are gone)
    hang = None                # {state suspected | resolved, since_unix, stall_s, dump, resolved_unix}
    dump_last = None           # the last dump: {unix, trigger, why, name, error}
    exit_run = ""              # the run an abnormal exit was handled for (once a run)
    xfers = None               # live weight/image transfer telemetry for [ SYSTEM MAP ]


def set_xfer(kind, what, pct=None, text="", edges=None):
    L.xfers = {"kind": kind, "what": what, "pct": pct, "text": text, "edges": list(edges or []), "t": time.time()}


def clear_xfer():
    L.xfers = None


def conf_read(with_bad=False):
    """the conf's values (the defaults for the keys it does not set), as bash reads it; a value the rules refuse keeps
    its default here and is listed in bad (k31ctl.sh --shell-conf refuses to start then). Read again only when the file
    changed (every request the launcher passes on asks for the front's port)"""
    try:
        st = os.stat(L.conf)
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    c = L.conf_cache
    if c is not None and c[0] == key:
        vals, src, bad = dict(c[1]), dict(c[2]), dict(c[3])
        return (vals, src, bad) if with_bad else (vals, src)
    keys = [k for k, s in SETTINGS.items() if s[2] != "live"]
    vals = {k: SETTINGS[k][0] for k in keys}
    src = {k: "default" for k in keys}
    bad = {}
    if key is not None:
        script = '. "$1" >/dev/null 2>&1; ' + "; ".join(f'printf "%s\\0" "${{{k}-__unset__}}"' for k in keys + ["POOL_SNAPS"])
        try:
            out = subprocess.run(["bash", "-c", script, "bash", L.conf], capture_output=True, timeout=10, env={"PATH": "/usr/bin:/bin", "HOME": HOME}).stdout
            got = out.decode("utf-8", "replace").split("\0")
            old = got[len(keys)] if len(got) > len(keys) else "__unset__"
            if old != "__unset__" and got[keys.index("POOL_SESSIONS")] == "__unset__" and old.strip().isdigit():
                got[keys.index("POOL_SESSIONS")] = str((int(old) + 1) // 2)      # the old POOL_SNAPS: states -> conversations
            for k, v in zip(keys, got):
                if v != "__unset__":
                    if k == "POOL_SESSIONS" and v.strip() == "0":
                        continue      # legacy 0 -> use default (8)
                    x, why = check_value(k, v)
                    if x is not None:
                        vals[k], src[k] = x, "conf"
                    else:
                        bad[k] = f"{v!r}: {why}"
        except (OSError, subprocess.SubprocessError) as e:
            bad["conf"] = f"bash cannot read it ({e})"
        if src["CONF_SCHEMA"] == "default":      # a conf of before the package (IMAGE, ENGINE_BIN, ...): schema 1
            vals["CONF_SCHEMA"], src["CONF_SCHEMA"] = 1, "conf"
    if vals.get("POOL_SESSIONS") == 0:
        vals["POOL_SESSIONS"] = AUTO["POOL_SESSIONS"].get(vals.get("NON_EXPERT"), 8)
    if src["CONTEXT_LENGTH"] == "default" and _is_tp4_conf(vals):
        vals["CONTEXT_LENGTH"] = min(vals["CONTEXT_LENGTH"], resolved(vals, "KV_SIZE"))
    L.conf_cache = (key, dict(vals), dict(src), dict(bad))
    return (vals, src, bad) if with_bad else (vals, src)


def eff():
    """(B06) the values in use: the running start's while it starts, runs or stops (a saved FRONT_PORT, PANEL_DIR or
    RELEASE takes effect at the next start), else the conf's"""
    if L.start_conf and L.state in ("starting", "running", "stopping"):
        return dict(conf_read()[0], **L.start_conf)
    return conf_read()[0]


def thinking_read(vals=None):
    p = thinking_path(vals)
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def thinking_path(vals=None):
    return os.path.join(data_path((vals or eff())["PANEL_DIR"]), "thinking.json")


# the launcher's own record, its stdout and stderr with the
# tracebacks: /run/k31/launcher.log (tmpfs: nothing on the disk; a reboot clears it) or with LOG_MODE=disk
# DATA/logs/launcher.log; moved when the conf's LOG_MODE changes (log_follow: at the start, after a save, every node
# poll), its older half put aside as launcher.log.1 past LOG_RAM_MB / LOG_DISK_MB
RUN_ROOT = os.environ.get("K31_RUNK") or "/run/k31"      # (K31_RUNK: tests only)
DISK_ROOT = os.path.join(DATA, "logs")
LOGF = {"mode": None, "path": None, "lock": threading.Lock()}


def run_root():
    """/run/k31 (k31ctl.sh makes the same on every node), made with sudo -n when it is not there; None if it cannot be"""
    if not os.path.isdir(RUN_ROOT):
        try:
            subprocess.run(["sudo", "-n", "install", "-d", "-o", str(os.getuid()), "-g", str(os.getgid()), "-m", "0755", RUN_ROOT],
                           capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass
    return RUN_ROOT if os.path.isdir(RUN_ROOT) and os.access(RUN_ROOT, os.W_OK) else None


def log_cut(path, cap):
    """past cap bytes: the file as path.1, the file itself emptied (its writers append: they go on at 0)"""
    try:
        if os.path.getsize(path) > cap // 2:
            shutil.copyfile(path, path + ".1")
            os.truncate(path, 0)
    except OSError:
        pass


def log_follow():
    try:
        vals = conf_read()[0]
    except Exception:
        vals = {k: SETTINGS[k][0] for k in ("LOG_MODE", "LOG_RAM_MB", "LOG_DISK_MB")}
    mode = vals["LOG_MODE"]
    with LOGF["lock"]:
        if mode != LOGF["mode"]:
            d = DISK_ROOT if mode == "disk" else run_root()
            try:
                if d is None:
                    raise OSError(f"{RUN_ROOT} cannot be made (sudo -n)")
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, "launcher.log")
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                if LOGF["path"]:
                    log(f"log: on to {path}")
                sys.stdout.flush(); sys.stderr.flush()
                os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
                LOGF.update(mode=mode, path=path)
                log(f"log: {mode} ({path})")
            except OSError as e:
                if LOGF.get("why") != str(e):
                    log(f"log: {mode} not possible ({e}), kept {LOGF['path'] or 'as started'}")
                    LOGF["why"] = str(e)
        if LOGF["path"]:
            log_cut(LOGF["path"], (vals["LOG_DISK_MB"] if LOGF["mode"] == "disk" else vals["LOG_RAM_MB"]) << 20)


def write_atomic(path, text):
    """(B08) a temp file of its own in the same directory, then put in place"""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def conf_write(changes):
    """write the changed non-live keys into the conf (a copy aside first), read it back with bash"""
    os.makedirs(os.path.dirname(L.conf), exist_ok=True)
    lines = open(L.conf).read().split("\n") if os.path.exists(L.conf) else ["# k31.conf: the K3.1 endpoint's settings (k31_launcher.py writes it; k31ctl.sh reads it)"]
    if os.path.exists(L.conf):
        t = time.time()
        shutil.copy2(L.conf, L.conf + ".bak-" + time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f".{int(t * 1e6) % 1000000:06d}")
    for k, v in changes.items():
        line = f'{k}="{v}"'
        for i, x in enumerate(lines):
            if re.match(rf"^\s*{k}=", x):
                lines[i] = line
                break
        else:
            lines.append(line)
    text = "\n".join(lines).rstrip("\n") + "\n"
    r = subprocess.run(["bash", "-n"], input=text.encode(), capture_output=True)
    if r.returncode:
        raise ValueError("bash cannot read it: " + r.stderr.decode()[:200])
    write_atomic(L.conf, text)


def settings_view():
    vals, src = conf_read()
    th = thinking_read()
    ai = auto_int_of(vals)
    keys = []
    for k, (dflt, rule, when, grp, label, helps) in SETTINGS.items():
        if when == "live":
            v = th.get(LIVE[k], dflt)
            if k == "THINKING_FOLD_AT_CLOSE_SHARE":
                v = 1 if int(v or 0) > 0 else 0
            s = "thinking" if LIVE[k] in th else "default"
        else:
            v, s = vals[k], src[k]
        keys.append({"key": k, "value": v, "default": dflt, "set": s != "default", "from": s, "when": when, "rule": rule,
                     "group": grp, "label": label, "help": helps, **({"ui": "radio", "names": RADIO[k]} if k in RADIO else {}),
                     **({"auto": AUTO[k], "resolved": resolved(vals, k)} if k in AUTO else {}),
                     **({"auto_int": ai[k], "resolved": (ai[k]["val"] if v == 0 else v)} if k in ai else {}),
                     **({"resolved": dsp_cost_of(vals)} if k == "DSP_COST" else {}),
                     **({"es_hide": True} if k in ES_HIDE else {})})
    pending = []
    if L.state == "running" and L.start_conf:
        pending = [k for k in vals if SETTINGS[k][2] == "start" and L.start_conf.get(k) != vals[k]]
    return {"conf": L.conf, "saved_unix": int(os.path.getmtime(L.conf)) if os.path.exists(L.conf) else None, "state": L.state,
            "groups": GROUPS, "group_help": GROUP_HELP, "keys": keys, "pending": pending}


def front_port():
    return eff()["FRONT_PORT"]


def front_req(method, path, body=None, timeout=10):
    c = http.client.HTTPConnection("127.0.0.1", front_port(), timeout=timeout)
    try:
        c.request(method, path, body=json.dumps(body).encode() if body is not None else None,
                  headers={"Content-Type": "application/json"} if body is not None else {})
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"null")
    finally:
        c.close()


def settings_post(body):
    with L.settings_lock:      # (B08) one read-check-write at a time
        return _settings_post(body)


def _settings_post(body):
    vals0 = body.get("values") if isinstance(body, dict) else None
    if not isinstance(vals0, dict) or not vals0:
        return 400, {"error": {"message": "{\"values\": {KEY: value}}"}}
    errs, new, live = {}, {}, {}
    for k, v in vals0.items():
        if k not in SETTINGS:
            errs[k] = "知らないキー"; continue
        if SETTINGS[k][2] == "readonly":
            errs[k] = "変えられない"; continue
        x, why = check_value(k, v)
        if x is None:
            errs[k] = why; continue
        (live if SETTINGS[k][2] == "live" else new)[k] = x
    vals, _ = conf_read()
    merged = dict(vals, **new)
    if "TP_WORLD" in new or "PENDANTS" in new or "EXPERT_FMT" in new:
        new["_raw_keys"] = set(new)
        try:
            sync_node_weight_choice(merged, new)
        finally:
            new.pop("_raw_keys", None)
    elif any(k in new for k in ("EXPERTS", "EXPERTS_MIX", "EXPERTS_ARQ")) and "TP_WORLD" not in new and "PENDANTS" not in new and "EXPERT_FMT" not in new:
        new["TP_WORLD"] = "auto"
        new["PENDANTS"] = "auto"
        new["EXPERT_FMT"] = "auto"
        merged.update(TP_WORLD="auto", PENDANTS="auto", EXPERT_FMT="auto")
    errs.update({k: v for k, v in cross(merged, start=False).items() if k in new or k not in errs})
    if errs:
        return 400, {"error": {"message": "; ".join(f"{k}: {v}" for k, v in errs.items())}, "errors": errs}
    applied = None
    if "ENGINE_CORES" in new:      # "now": moved while it runs, refused while it starts or stops
        if L.state in ("starting", "stopping"):
            return 409, {"error": {"message": "CPU: 起動・停止の途中は変えられない"}}
        if L.state == "running" and eff()["ENGINE_CORES"] != new["ENGINE_CORES"]:
            st, j = cores_apply(new["ENGINE_CORES"])
            if st != 200:
                return st, j
            applied = ["ENGINE_CORES"]
    if "SPEC_TREE" in new:
        if L.state in ("starting", "stopping"):
            return 409, {"error": {"message": "SpecTree: 起動・停止の途中は変えられない"}}
        if L.state == "running" and eff().get("SPEC_TREE") != new["SPEC_TREE"]:
            st, j = spec_tree_apply(new["SPEC_TREE"])
            if st != 200:
                return st, j
            applied = (applied or []) + ["SPEC_TREE"]
    if "NVME_APST" in new:
        if L.state in ("starting", "stopping"):
            return 409, {"error": {"message": "SSD 省電力: 起動・停止の途中は変えられない"}}
        if L.state == "running" and eff().get("NVME_APST") != new["NVME_APST"]:
            st, j = nvme_apst_apply(new["NVME_APST"])
            if st != 200:
                return st, j
            applied = (applied or []) + ["NVME_APST"]
    if live:
        tb = {LIVE[k]: (100 if v else 0) if k == "THINKING_FOLD_AT_CLOSE_SHARE" else v for k, v in live.items()}
        if L.state == "running":
            try:
                st, j = front_req("POST", "/v1/thinking", tb)
                if st != 200:
                    return 400, {"error": {"message": "思考の設定: " + str((j or {}).get("error", {}).get("message", st))}}
                applied = (applied or []) + list(live)
            except OSError as e:
                return 503, {"error": {"message": f"思考の設定: 窓口が応答しない ({e})"}}
        else:
            # stopped: the front's file, checked by the front's own rule (B09: k31_think.check, as POST /v1/thinking), in
            # the panel directory the next start uses (a PANEL_DIR saved with it included)
            import k31_think
            nxt = dict(vals, **new)
            th, why = k31_think.validate(tb, thinking_read(nxt))
            if th is None:
                return 400, {"error": {"message": "思考の設定: " + why}}
            try:
                write_atomic(thinking_path(nxt), json.dumps(th, ensure_ascii=False, indent=1))
            except OSError as e:
                return 500, {"error": {"message": f"思考の設定を書けない: {e}"}}
            applied = applied or []
    if new:
        try:
            conf_write(new)
        except (OSError, ValueError) as e:
            return 500, {"error": {"message": f"k31.conf を書けない: {e}"}}
        DIST_CACHE["key"] = None
        SYSMAP_CACHE["key"] = None
        FLEET_SLICE_CACHE["t"] = 0.0
        if "SOURCE_NODES" in new:
            SRC_INV_CACHE["key"] = None
            REMOTE_SRC_CACHE["key"] = None
        with L.lock:
            if L.state == "failed" and not L.left and L.proc is None:
                L.state, L.phase, L.error = "stopped", "", ""
    log(f"settings: {json.dumps(vals0, ensure_ascii=False)[:300]}")
    if "LOG_MODE" in new:
        log_follow()
    out = settings_view()
    out.update(changed=sorted(new) + sorted(live), applied=applied)
    return 200, out


def cores_apply(mode):
    """ ENGINE_CORES while the endpoint runs: k31ctl.sh
    cores MODE (k31_cores_live.py on every node at once, ~0.3 s: the threads re-pinned, the containers' cpusets changed,
    as a start with MODE would place them). The running start's settings take the value (eff: the radio, the next
    restart's comparison); k31.conf is written by the caller."""
    with L.lock:
        if L.state != "running" or L.proc is not None:
            return 409, {"error": {"message": "CPU: 稼働中でない（起動・停止の途中）"}}
    lines = []
    rc = ctl(["cores", mode], on_line=lines.append, timeout=90)
    bad = [s for s in lines if s.startswith("FAILED") or (s.startswith("NODE ") and " ng " in s)]
    if rc != 0:
        log(f"cores {mode}: failed (exit {rc}): {'; '.join(bad)[:400]}")
        return 500, {"error": {"message": "CPU の切り替えに失敗: " + ("; ".join(bad) or f"k31ctl.sh exit {rc}")[:400]}, "lines": lines[-20:]}
    with L.lock:
        if L.start_conf is not None:
            L.start_conf["ENGINE_CORES"] = mode
            sc = load_json("start-conf.json") or {}
            save_json("start-conf.json", dict(sc, conf=L.start_conf))
    log(f"cores {mode}: every node moved")
    return 200, {"lines": lines[-20:]}


def spec_tree_apply(mode):
    """SPEC_TREE while the endpoint runs: POST /v1/schedule {"spec_tree": mode} to the front (instant, 0 ms)."""
    with L.lock:
        if L.state != "running" or L.proc is not None:
            return 409, {"error": {"message": "SpecTree: 稼働中でない（起動・停止の途中）"}}
    if int(eff().get("DSPARK") or 0):
        try:
            st, j = front_req("POST", "/v1/schedule", {"spec_tree": mode})
            if st != 200:
                why = (j or {}).get("why") or (j or {}).get("error") or f"HTTP {st}"
                return 500, {"error": {"message": f"SpecTree の切り替えに失敗: {why}"}}
        except OSError as e:
            return 503, {"error": {"message": f"SpecTree: 窓口が応答しない ({e})"}}
    with L.lock:
        if L.start_conf is not None:
            L.start_conf["SPEC_TREE"] = mode
            sc = load_json("start-conf.json") or {}
            save_json("start-conf.json", dict(sc, conf=L.start_conf))
    log(f"spec_tree {mode}: applied while running")
    return 200, {"spec_tree": mode}


def nvme_apst_apply(mode):
    with L.lock:
        if L.state != "running" or L.proc is not None:
            return 409, {"error": {"message": "SSD 省電力: 稼働中でない（起動・停止の途中）"}}
    ctl_mode = "restore" if mode == "os" else mode
    lines = []
    rc = ctl(["nvme", ctl_mode], on_line=lines.append, timeout=45)
    bad = [s for s in lines if s.startswith("FAILED") or (s.startswith("NODE ") and " ng " in s)]
    if rc != 0 or bad:
        return 500, {"error": {"message": "SSD 省電力の切り替えに失敗: " + ("; ".join(bad) or f"exit {rc}")[:300]}, "lines": lines[-20:]}
    with L.lock:
        if L.start_conf is not None:
            L.start_conf["NVME_APST"] = mode
            sc = load_json("start-conf.json") or {}
            save_json("start-conf.json", dict(sc, conf=L.start_conf))
    log(f"nvme_apst {mode}: applied while running")
    return 200, {"nvme_apst": mode, "lines": lines[-20:]}


# the TP nodes' free memory
# in blocks of 2 MB or more after the caches are dropped and the memory compacted (k31ctl.sh memblocks: what a start does in
# its PHASE caches). An engine started on memory without whole 2 MB blocks prefilled about 20 % slower for its whole run
# compaction cannot move what the kernel holds, a reboot of the
# node clears it. Checked while stopped and nothing runs (no K3.1 container, no weights job): once after the launcher
# starts or a stop, and again when the panel looks and the last check is 10 minutes old; a start's own measure (its NOTE
# line) is kept too. Below MEMBLK_LOW % on a TP node: a warning on [ LAUNCH ] (the start is not refused).
MEMBLK = {"t": 0, "nodes": {}, "src": "", "busy": False, "want": True}
MEMBLK_LOW = 50


def memblk_check():
    if MEMBLK["busy"] or L.state not in ("stopped", "failed") or any(x.get("containers") for x in (L.nodes or [])) or W_RUN.get("v"):
        return
    MEMBLK["busy"] = True

    def go():
        try:
            if w_running():
                return
            out = subprocess.run(["bash", os.path.join(TOOLS, "k31ctl.sh"), "-c", L.conf, "memblocks"], capture_output=True, text=True, timeout=180).stdout
            got = {p[2]: int(p[3]) for p in (x.split() for x in out.splitlines()) if len(p) == 4 and p[0] == "MEMBLK" and p[3].isdigit()}
            if got:
                MEMBLK.update(t=time.time(), nodes=got, src="check")
                log("memory blocks:", ", ".join(f"{n} {v} %" for n, v in sorted(got.items())))
        except Exception:
            traceback.print_exc()
        finally:
            MEMBLK["busy"], MEMBLK["want"] = False, False
    threading.Thread(target=go, daemon=True).start()


def memblk_take(line):
    """a start's line 'NOTE free memory in blocks of 2 MB or more: node-0 85 %, ...': the TP nodes' shares kept"""
    try:
        tp = {node_name(n) for n in layout_of(eff())["tp"]}
    except Exception:
        return
    got = {}
    for part in line.split(":", 1)[1].split(","):
        p = part.split()
        if len(p) >= 2 and p[0] in tp and p[1].isdigit():
            got[p[0]] = int(p[1])
    if got:
        MEMBLK.update(t=time.time(), nodes=got, src="start")


def memblk_view():
    low = sorted((n, v) for n, v in MEMBLK["nodes"].items() if v < MEMBLK_LOW)
    return {"at_unix": int(MEMBLK["t"]) or None, "from": MEMBLK["src"] or None, "nodes": MEMBLK["nodes"], "busy": MEMBLK["busy"], "low_pct": MEMBLK_LOW,
            "warn": ("メモリが細かく割れています（" + "、".join(f"{n} {v} %" for n, v in low) + "）。この起動は prefill が 2 割ほど遅くなる"
                     "可能性があります。その台を再起動すると直ります。") if low else ""}


# ------------------------------------------------------------------------------------------------- start / stop
def status_view(panel=False):
    L.looked = time.time()      # the panel looks: the memory check may run again (memblk_check)
    eta = None
    last = load_json("last-start.json")
    if L.state == "starting" and last and L.phase in last.get("phases", {}):
        eta = max(0, int(last.get("total", 0) - (time.time() - L.started)))
    # phase_s: the step's seconds so far; last_phases: the last start's seconds a step
    ph_s = int(time.time() - L.phase_t[L.phase]) if L.state == "starting" and L.phase in L.phase_t else None
    phases = (["check", "distribute"] + PHASES[1:]) if ("distribute" in L.phase_t or L.phase == "distribute") else PHASES
    return {"state": L.state, "phase": L.phase, "phases": phases, "progress": L.progress, "layers": L.layers, "started_unix": int(L.started) or None,
            "phase_s": ph_s, "last_phases": (last or {}).get("phases"),
            "elapsed_s": int(time.time() - L.started) if L.started and (not panel or L.state == "starting") else None,
            "eta_s": eta, "error": L.error, "warn": L.warn,
            "restart": L.restart, "last_start_s": (last or {}).get("total"), "lines": L.log_lines[-12:], "launcher_port": L.port,
            "run": L.run or None, "left": L.left, "hang": L.hang, "dump": L.dump_last, "release": release_view(),
            "weights_job": w_busy(), "memblk": memblk_view(), **(cached_weight_view() if panel else weight_view())}


def weight_view():
    """[ LAUNCH ]'s node & weight choices: node selection first, weight format second; combination & distribution checks run on Start."""
    try:
        if L.state in ("stopped", "failed"):
            w_auto(bool(w_busy()))
        c = conf_read()[0]
        lay = None
        try:
            lay = layout_of(c)
        except ValueError:
            pass
        ng = fleet_node_grid(c)
        efmt = _infer_efmt_from_conf(c)
        inv = source_inventory(c)
        ex_opts = expert_format_options(c, ng["selected_pendants"], ng=ng)
        ex_prof, ex_opts = active_expert_profile(c, ng, ex_opts)
        T = topo()
        pens_nm = [node_name(n) for _, _, n in lay["links"]] if lay and c.get("EXPERTS") else [T["nodes"][pid]["name"] for pid in ng["selected_pendants"] if pid in T["nodes"]]
        return {"parts": parts_list(), "mixes": mixes_list(), "combos": combos_list(), "placements": placements_list(),
                "node_grid": ng, "expert_formats": ex_opts, "expert_profile": ex_prof,
                "source_nodes": inv.get("source_nodes") or [],
                "promo": promo_info_of(c),
                "start_promo": promo_info_of(L.start_conf) if (L.state in ("starting", "running", "stopping") and L.start_conf) else None,
                "choice": dict({k: c[k] for k in SET_KEYS}, LEARN=c["LEARN"], SPEC_TREE=c["SPEC_TREE"],
                               KV_SIZE=c["KV_SIZE"], CONTEXT_LENGTH=c["CONTEXT_LENGTH"],
                               LANES=c["LANES"], POOL=c["POOL"], LIVE_MIX=c["LIVE_MIX"],
                               SOURCE_NODES=c["SOURCE_NODES"],
                               TP_WORLD=str(ng["tp_world"]),
                               PENDANTS=",".join(map(str, ng["selected_pendants"])) if ng["selected_pendants"] else "none",
                               EXPERT_FMT=efmt),
                "start_why": {},
                "learns": learns_list(),
                "pendants": pens_nm,
                "n_pex": ng["n_pex"], "env_warn": weight_overrides(c),
                "sets": sets_list(), "set_name": set_of(c)}
    except Exception as ex:      # the status goes on
        return {"weights_error": str(ex)[:200]}


def series_of(ver):
    if not ver:
        return None
    s = ((release_read(ver) or {}).get("series") or "").strip()
    return s or (SERIES if ver == VERSION and SERIES else None)


def release_view():
    """ the releases: this launcher's, the running start's, the next start's (the conf's), a development stage"""
    try:
        c = conf_read()[0]
    except Exception:
        c = {}
    sc = L.start_conf if L.state in ("starting", "running", "stopping") else None
    run_v = (sc or {}).get("RELEASE") or None
    nxt_v = c.get("RELEASE") or None
    return {"launcher": VERSION, "launcher_series": SERIES or None,
            "running": run_v, "running_series": series_of(run_v), "running_dev": (sc or {}).get("DEV_STAGE") or None,
            "next": nxt_v, "next_series": series_of(nxt_v), "next_dev": c.get("DEV_STAGE") or None}


# the placement the next start reads (PEX_MAP), for the panel while the
# front is down (the disc dark, then each expert lit as its weights are read): the front's own answer (k31_panel.Panel's
# /v1/experts/placement) and the Pendant node of each Pendant index (PENDANT_LINKS). Read again when the map changes
PLC = {"key": None, "body": None}


def placement_view():
    vals = eff()
    x = vals.get("EXPERTS") or ""
    xr = eff_part_rec(x, vals) if x else None
    T = topo()
    N = T["nodes"]
    tp = tp_order(T)
    sel_pens = _infer_pendants_from_conf(vals, T, tp)
    if (x and (xr or {}).get("map") is None and xr is not None) or len(sel_pens) == 0:      # Pendant 0 (including TP4/TP8 Slice-8): every expert on TP
        import k31_panel
        ef0 = _infer_efmt_from_conf(vals)
        b_fmt = "exl3-1" if ef0 == "exl3-1+2+arq" else ("exl3-2" if ef0 in ("exl3-2+arq", "exl3-2") else ("mxfp4" if ef0 == "mxfp4" else "exl3-3"))
        b_mix = "ARQ-1-2-3-4bit-Soft-Pin" if ef0 == "exl3-1+2+arq" else ("ARQ-2-3-4bit-Soft-Pin" if ef0 == "exl3-2+arq" else "")
        b = k31_panel.Panel(pex_map="", expert_format=b_fmt, mix_name=b_mix).placement()
        return (500, {"error": {"message": b["error"]}}) if b.get("error") else (200, dict(b, path="", pendant_nodes=[]))
    p = os.path.join("weights", "parts", x, "map.bin")
    host = os.path.join(W_DIR, "parts", x, "map.bin")
    if not os.path.exists(host):
        xm = (xr or {}).get("map")
        if not xm and len(sel_pens) >= 2:
            homes_set = {tp.index((N[pid]["link"] or {})["peer"]) for pid in sel_pens if pid in N and (N[pid].get("link") or {}).get("peer") in tp}
            xm = resolve_map_for_homes(homes_set)
        xm = xm or {}
        if xm.get("_path") and os.path.exists(xm["_path"]):
            host = xm["_path"]
            p = os.path.relpath(host, DATA)
        elif xm.get("_raw"):
            os.makedirs(L.dirpath, exist_ok=True)
            host = os.path.join(L.dirpath, f".preview-{xm['aid']}.map")
            if not os.path.exists(host):
                tmp = f"{host}.tmp.{os.getpid()}.{threading.get_ident()}"
                with open(tmp, "wb") as mf:
                    mf.write(xm["_raw"])
                os.replace(tmp, host)
            p = f"auto:{xm.get('source') or xm['aid']}"
    pr = place_rec(vals.get("PLACEMENT") or "") if vals.get("PLACEMENT") else None      # a placement: its map
    if pr and not pr["_bad"]:
        host, p = pr["_map"], os.path.relpath(pr["_map"], DATA)
    try:
        st = os.stat(host)
        key = (host, st.st_mtime_ns, st.st_size, os.path.getmtime(host + ".w.f32") if os.path.exists(host + ".w.f32") else 0,
               vals.get("EXPERTS_MIX") or "", (mix_rec(vals.get("EXPERTS_MIX") or "") or {}).get("sha256", ""),
               vals.get("EXPERTS_ARQ") or "")
    except OSError as e:
        return 404, {"error": {"message": f"{p}: {e.strerror}"}}
    if PLC["key"] != key:
        import k31_panel
        mr = mix_rec(vals.get("EXPERTS_MIX") or "") if vals.get("EXPERTS_MIX") else None
        aq = vals.get("EXPERTS_ARQ") or ""
        b = k31_panel.Panel(pex_map=host, expert_format=(xr or {}).get("format") or "",
                            bits_mix=mr["_u8"] if mr and not mr["_bad"] else "",
                            mix_name=("ARQ v4.0 · Soft-Pin" if aq else (mr["name"] if mr else "")),
                            placement=pr["name"] if pr and not pr["_bad"] else "").placement()
        if b.get("error"):
            return 500, {"error": {"message": b["error"]}}
        b["path"] = p
        PLC["key"], PLC["body"] = key, b
    try:
        pen = [n for _, _, n in sorted(topology(vals)[1])]
    except (KeyError, ValueError):
        pen = None
    return 200, dict(PLC["body"], pendant_nodes=pen)


def load_json(name):
    try:
        return json.load(open(os.path.join(L.dirpath, name)))
    except (OSError, ValueError):
        return None


def save_json(name, obj):
    write_atomic(os.path.join(L.dirpath, name), json.dumps(obj, ensure_ascii=False, indent=1))


def kill_group(p, sig=signal.SIGTERM):
    """the script's whole process group (its memory watch and ssh children with it)"""
    try:
        os.killpg(p.pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def ctl(cmd, on_line=None, timeout=None, own=False):
    """k31ctl.sh CMD in a process group of its own (B05): its lines to on_line; after timeout s (or once the script
    has ended and its children still hold the pipe for 10 s) the group is ended: exit 124"""
    env = dict(os.environ, K31CTL_LAUNCHER_PORT=str(L.port))
    # the nodes the running start uses: a stop and the node view (the memory
    # watch) take them with the next start's (the settings may name other Pendants by now)
    try:
        if L.start_conf:
            env["K31CTL_RUN_NODES"] = " ".join(map(str, layout_of(L.start_conf)["all"]))
    except Exception:      # (the next start's nodes still)
        pass
    args = list(cmd) if isinstance(cmd, (list, tuple)) else [cmd]      # a command with its arguments: ["cores", "os"]
    p = subprocess.Popen(["bash", os.path.join(TOOLS, "k31ctl.sh"), "-c", L.conf, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         cwd=TOOLS, text=True, bufsize=1, start_new_session=True, env=env)
    if own:
        L.proc = p
    q = queue.Queue()

    def read():
        for line in p.stdout:
            q.put(line)
        q.put(None)
    threading.Thread(target=read, daemon=True).start()
    t_end = time.time() + timeout if timeout else None
    t_gone = None
    while True:
        try:
            line = q.get(timeout=1)
        except queue.Empty:
            now = time.time()
            if p.poll() is not None:
                t_gone = t_gone or now
                if now - t_gone > 10:
                    kill_group(p, signal.SIGKILL)
                    break
            if t_end and now > t_end:
                log(f"k31ctl.sh {cmd}: no end after {timeout} s, ended")
                kill_group(p, signal.SIGTERM)
                time.sleep(5)
                kill_group(p, signal.SIGKILL)
                p.wait()
                return 124
            continue
        if line is None:
            break
        if on_line:
            on_line(line.rstrip("\n"))
    return p.wait()


def _run_w_ssh_stream(args, gen, on_line, step_idx, step_tot, run_nid=None):
    """Run a synchronous k31_weights.py job on head or a designated storage node over ssh, streaming lines & job progress to [ LAUNCH ]."""
    T = topo()
    nid = T["head"] if run_nid is None else int(run_nid)
    target_addr = T["nodes"][nid]["addr"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    cmd = w_job_cmd(args, False, local_nid=nid)
    # Use the fixed name k31-weights so w_running() / abort sees it
    cmd = re.sub(r"k31-weights-q[0-9]+", "k31-weights", cmd, count=1)
    p = subprocess.Popen(["ssh", "-n", "-F", ssh_cfg, target_addr, cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, start_new_session=True)
    L.proc = p
    q = queue.Queue()
    threading.Thread(target=lambda: ([q.put(ln) for ln in p.stdout], q.put(None)), daemon=True).start()
    jdir = os.path.join(W_DIR, "jobs")
    last_tail = ""
    try:
        tp_all_w = tp_order(T)
        vals_w = eff()
        tp_w_n = _infer_tp_world_from_conf(vals_w, T, tp_all_w)
        tp_dsts = tp_all_w[:4] if tp_w_n == 4 else tp_all_w
        pen_dsts = _infer_pendants_from_conf(vals_w, T, tp_all_w) if ("experts" in " ".join(args)) else []
        w_lbl = args[1] if len(args) > 1 else args[0]
        x_edges = ([{"from": nid, "to": d_id, "via": "roce", "what": w_lbl} for d_id in tp_dsts if d_id != nid] +
                   [{"from": nid, "to": p_id, "via": "pendant", "what": w_lbl} for p_id in pen_dsts if p_id != nid])
        set_xfer("weights_make", w_lbl, 0, f"{T['nodes'][nid]['name']} から {w_lbl} を切り出し・配信中", x_edges)
    except Exception:
        x_edges, w_lbl = [], "weights"
    while True:
        if L.cancel or gen != L.gen:
            clear_xfer()
            kill_group(p, signal.SIGTERM)
            try:
                w_ssh("docker stop --time=10 k31-weights >/dev/null 2>&1 || true", 20, nid=nid)
            except Exception:
                pass
            p.wait(timeout=15)
            return 130, "cancelled"
        try:
            ln = q.get(timeout=2)
        except queue.Empty:
            # Poll newest job json for byte-level progress
            try:
                jfs = [os.path.join(jdir, f) for f in os.listdir(jdir)
                       if f.endswith(".json") and not f.startswith("source-") and not f.endswith((".files.json", ".compare.json"))] if os.path.isdir(jdir) else []
                if jfs:
                    jf = max(jfs, key=os.path.getmtime)
                    jr = w_json(jf) or {}
                    pr = jr.get("progress") or {}
                    if jr.get("state") == "running" and pr:
                        pct = int(round(100 * float(pr.get("bytes_done") or 0) / max(1.0, float(pr.get("bytes_total") or 1))))
                        stg = pr.get("stage") or "distribute"
                        set_xfer("weights_make", w_lbl, pct, f"{T['nodes'][nid]['name']}: {stg} ({pct}%)", x_edges)
                        on_line(f"PROGRESS distribute {pct} 100 [{step_idx}/{step_tot}] {stg}")
            except Exception:
                pass
            if p.poll() is not None:
                break
            continue
        if ln is None:
            break
        s = ln.rstrip("\n")
        if s:
            last_tail = s
            on_line("NOTE weights: " + s)
    rc = p.wait()
    L.proc = None
    clear_xfer()
    return rc, last_tail


DIST_CACHE = {"key": None, "t": 0.0, "val": None, "lock": threading.Lock()}

_REMOTE_CHECK_PY = r"""
import glob, hashlib, json, os, shutil, subprocess, sys
q = json.loads(sys.stdin.read())
hr = q["hr"]
if q.get("peer_probe_only"):
    s8 = os.path.join(hr, "s8_cache")
    ne_d = os.path.join(s8, "ne")
    have_sl = {}
    for sl in range(8):
        tags = []
        if os.path.isfile(os.path.join(ne_d, f".ready.tp{sl}")):
            tags.append("ne")
        for sub in ("x1", "x2", "x3", "mx4"):
            if len(glob.glob(os.path.join(s8, f"s{sl}", sub, "L*.s8"))) >= 92:
                tags.append(sub)
        n_r2 = len(glob.glob(os.path.join(s8, f"s{sl}", "r2", "L*.s8")))
        n_k2r1 = len(glob.glob(os.path.join(s8, f"s{sl}", "k2r1", "L*.s8")))
        n_r1 = len(glob.glob(os.path.join(s8, f"s{sl}", "r1", "L*.s8")))
        if n_r2 >= 92 and n_k2r1 >= 92:
            tags.extend(["arq", "arq-234"])
        elif n_r2 >= 92 or n_k2r1 >= 92 or n_r1 >= 92:
            tags.append("arq")
        if tags:
            have_sl[str(sl)] = tags
    s8_src = []
    sroot_n = os.path.join(hr, "source")
    if os.path.isdir(sroot_n):
        for sub, tag in (("exl3-1-v3", "x1"), ("exl3-2-v3", "x2"), ("exl3-3-v3", "x3"), ("arq-k2r1", "k2r1"), ("arq-k2r2", "k2r2")):
            sd = os.path.join(sroot_n, sub)
            if os.path.isdir(sd) and glob.glob(os.path.join(sd, "*.safetensors")):
                s8_src.append(tag)
    print("K31CHK|" + json.dumps({"s8_have_slices": have_sl, "s8_src": s8_src}))
    sys.exit(0)
errs = []
down = []
for ifn in q.get("ifs") or []:
    try:
        c = open(f"/sys/class/net/{ifn}/carrier").read().strip()
    except OSError:
        c = "0"
    if c != "1":
        down.append(ifn)
if down:
    errs.append("ケーブル未リンク (" + ", ".join(down) + ")")
mem_kb = 0
try:
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            mem_kb = int(ln.split()[1])
            break
except Exception:
    pass
mem_int_gb = mem_kb // 1048576
mem_free_gb = round(mem_kb / 1048576.0, 1)
if mem_int_gb < int(q.get("mem_stop_gb") or 2):
    errs.append(f"空きメモリ不足 ({mem_int_gb} GB < {q.get('mem_stop_gb')} GB)")
w_job = False
try:
    r_ps = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=8)
    if r_ps.returncode == 0:
        names = [x.strip() for x in r_ps.stdout.splitlines() if x.strip()]
        cts = [x for x in names if x in ("k31-run", "k31-pexd", "k31-front")]
        if cts:
            errs.append("稼働中コンテナあり (" + ", ".join(cts) + ")")
        if "k31-weights" in names:
            w_job = True
except Exception:
    pass
try:
    r_gl = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=8)
    if r_gl.returncode != 0:
        errs.append("GPU 応答なし (nvidia-smi)")
    else:
        r_gp = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=8)
        gps = [x.strip() for x in (r_gp.stdout or "").splitlines() if x.strip()][:3]
        if gps:
            errs.append("GPU 使用中プロセスあり (" + "; ".join(gps) + ")")
except Exception:
    errs.append("GPU 応答なし (nvidia-smi)")
ds = q.get("dev_stage") or ""
if ds:
    dd = os.path.join(hr, "dev", ds)
    bn = "k31" if q.get("role") == "tp" else "pexd"
    if not os.path.isfile(os.path.join(dd, "MANIFEST.json")):
        errs.append(f"開発 Version {ds} が未配置")
    elif not os.access(os.path.join(dd, "bin", bn), os.X_OK):
        errs.append(f"開発 Version {ds} に bin/{bn} がありません")
img_ok = False
img_ref = q.get("image_ref") or ""
if img_ref and q.get("want_layers") and q.get("want_manifest"):
    try:
        r_im = subprocess.run(
            ["docker", "image", "inspect", "-f",
             '{{index .Config.Labels "k31.manifest_sha256"}}|{{range .RootFS.Layers}}{{.}} {{end}}', img_ref],
            capture_output=True, text=True, timeout=8)
        if r_im.returncode == 0 and "|" in r_im.stdout:
            mf, ly = r_im.stdout.split("|", 1)
            lsha = hashlib.sha256(ly.encode()).hexdigest()
            img_ok = (mf.strip() == q["want_manifest"] and lsha == q["want_layers"])
    except Exception:
        img_ok = False
have, miss = [], []
wbytes = 0
place_need = False
disk_free_bytes = 0
disk_free_gb = None
try:
    disk_free_bytes = shutil.disk_usage(hr if os.path.exists(hr) else os.path.dirname(hr)).free
    disk_free_gb = round(disk_free_bytes / 1e9, 1)
except Exception:
    pass
s8_have_sl = {}
s8_miss_sl = {}
if q.get("mode") == "s8":
    idx = int(q["idx"])
    req_slices = [int(x) for x in (q.get("slices") or [idx])]
    s8 = os.path.join(hr, "s8_cache")
    pr = os.path.join(hr, "weights", "parts")
    sroot_n = os.path.join(hr, "source")
    def dir_bytes(d):
        tot = 0
        for root, _dirs, files in os.walk(d):
            for fn in files:
                try:
                    tot += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
        return tot
    ne_d = os.path.join(s8, "ne")
    for sl in range(8):
        tags = []
        if os.path.isfile(os.path.join(ne_d, f".ready.tp{sl}")):
            tags.append("ne")
        for sub in ("x1", "x2", "x3", "mx4"):
            if len(glob.glob(os.path.join(s8, f"s{sl}", sub, "L*.s8"))) >= 92:
                tags.append(sub)
        n_r2 = len(glob.glob(os.path.join(s8, f"s{sl}", "r2", "L*.s8")))
        n_k2r1 = len(glob.glob(os.path.join(s8, f"s{sl}", "k2r1", "L*.s8")))
        n_r1 = len(glob.glob(os.path.join(s8, f"s{sl}", "r1", "L*.s8")))
        if n_r2 >= 92 and n_k2r1 >= 92:
            tags.extend(["arq", "arq-234"])
        elif n_r2 >= 92 or n_k2r1 >= 92 or n_r1 >= 92:
            tags.append("arq")
        if tags:
            s8_have_sl[str(sl)] = tags
    xb = q["xb"]
    need_bytes = 0
    ne_counted = False
    all_ne_ok, all_xb_ok, all_x2_also_ok, all_mx_ok, all_arq_ok, all_arq234 = True, True, True, True, True, True
    for sl in req_slices:
        ht = set(s8_have_sl.get(str(sl)) or [])
        ms_sl = []
        if "ne" in ht:
            if not ne_counted:
                wbytes += dir_bytes(ne_d)
                ne_counted = True
        else:
            all_ne_ok = False
            ms_sl.append("ne")
            need_bytes += 4_200_000_000
        if xb in ht:
            wbytes += dir_bytes(os.path.join(s8, f"s{sl}", xb))
        else:
            all_xb_ok = False
            ms_sl.append(xb)
            need_bytes += (45_000_000_000 if xb == "x1" else (88_000_000_000 if xb == "x2" else 128_000_000_000))
        if q.get("x2_also"):
            if "x2" in ht:
                wbytes += dir_bytes(os.path.join(s8, f"s{sl}", "x2"))
            else:
                all_x2_also_ok = False
                ms_sl.append("x2")
                need_bytes += 88_000_000_000
        if q.get("mx"):
            if "mx4" in ht:
                wbytes += dir_bytes(os.path.join(s8, f"s{sl}", "mx4"))
            else:
                all_mx_ok = False
                ms_sl.append("mx4")
                need_bytes += 178_000_000_000
        if q.get("arq"):
            want_arq_tag = "arq-234" if xb in ("x1", "x2") else "arq"
            if want_arq_tag in ht or (xb not in ("x1", "x2") and "arq" in ht):
                if "arq-234" not in ht:
                    all_arq234 = False
                for sub_a in ("r2", "k2r1", "r1"):
                    ad = os.path.join(s8, f"s{sl}", sub_a)
                    if os.path.isdir(ad):
                        wbytes += dir_bytes(ad)
            else:
                all_arq_ok = False
                all_arq234 = False
                ms_sl.append("arq")
                need_bytes += 129_000_000_000
        if ms_sl:
            s8_miss_sl[str(sl)] = ms_sl
    if all_ne_ok:
        have.append("ne")
    else:
        miss.append("ne")
    if all_xb_ok:
        have.append(xb)
    else:
        miss.append(xb)
    if q.get("x2_also"):
        (have if all_x2_also_ok else miss).append("x2")
    if q.get("mx"):
        (have if all_mx_ok else miss).append("mx4")
    if q.get("arq"):
        if all_arq_ok:
            have.append("arq-234" if all_arq234 else "arq")
        else:
            miss.append("arq")
    s8_src = []
    if os.path.isdir(sroot_n):
        for sub, tag in (("exl3-1-v3", "x1"), ("exl3-2-v3", "x2"), ("exl3-3-v3", "x3"), ("arq-k2r1", "k2r1"), ("arq-k2r2", "k2r2")):
            sd = os.path.join(sroot_n, sub)
            if os.path.isdir(sd) and glob.glob(os.path.join(sd, "*.safetensors")):
                s8_src.append(tag)
    if q.get("ds"):
        dd_p = os.path.join(pr, "dspark", "dspark")
        dd_s1 = os.path.join(sroot_n, "dspark", "Kimi-K3.1-Pro-DSpark")
        dd_s2 = os.path.join(sroot_n, "dspark")
        if os.path.isfile(os.path.join(dd_p, "model.safetensors")):
            have.append("dspark"); wbytes += dir_bytes(os.path.join(pr, "dspark"))
        elif os.path.isfile(os.path.join(dd_s1, "model.safetensors")):
            have.append("dspark"); wbytes += dir_bytes(dd_s1)
        elif os.path.isfile(os.path.join(dd_s2, "model.safetensors")):
            have.append("dspark"); wbytes += dir_bytes(dd_s2)
        else:
            miss.append("dspark")
            need_bytes += 4_500_000_000
    if need_bytes > 0 and disk_free_bytes > 0 and disk_free_bytes < (need_bytes + 15_000_000_000):
        errs.append(f"NVMe 空き容量不足 (空き {disk_free_gb:.0f} GB < 転送必要量 約 {(need_bytes + 15_000_000_000) / 1e9:.0f} GB)")
else:
    pr = os.path.join(hr, "weights", "parts")
    role = q.get("role")
    idx = int(q["idx"])
    for ps in q.get("parts") or []:
        p = ps["part"]
        fls = ps.get("files")
        pd = os.path.join(pr, p)
        if fls is not None:
            ok_p = True
            pb = 0
            for rel, sz in fls:
                try:
                    st = os.stat(os.path.join(pd, rel))
                    if st.st_size != sz:
                        ok_p = False; break
                    pb += sz
                except OSError:
                    ok_p = False; break
            if ok_p and fls:
                have.append(p); wbytes += pb
            else:
                miss.append(p)
        elif role == "pendant":
            pxd = os.path.join(pd, "pex", f"p{idx}")
            sfs = glob.glob(os.path.join(pxd, "L*.safetensors"))
            if len(sfs) >= 92:
                have.append(p)
                wbytes += sum(os.path.getsize(f) for f in sfs if os.path.exists(f))
            else:
                miss.append(p)
        else:
            ents = [e for e in os.listdir(pd) if e != "pex"] if os.path.isdir(pd) else []
            if ents:
                have.append(p)
                for root, dirs, files in os.walk(pd):
                    if "pex" in dirs:
                        dirs.remove("pex")
                    for fn in files:
                        try:
                            wbytes += os.path.getsize(os.path.join(root, fn))
                        except OSError:
                            pass
            else:
                miss.append(p)
    pl = q.get("place") or ""
    if pl:
        plf = os.path.join(hr, "weights", "placements", pl, "PLACE.json")
        if os.path.isfile(plf):
            have.append(pl)
        else:
            place_need = True
print("K31CHK|" + json.dumps({"hw_errs": errs, "free_gb": mem_free_gb, "disk_free_gb": disk_free_gb,
                              "img_ok": img_ok, "w_job": w_job,
                              "bytes": wbytes, "have": have, "missing": miss, "place_need": place_need,
                              "s8_src": s8_src if q.get("mode") == "s8" else [],
                              "s8_have_slices": s8_have_sl, "s8_miss_slices": s8_miss_sl}))
"""

SYSMAP_CACHE = {"key": None, "t": 0.0, "val": None, "lock": threading.Lock()}

_SYSMAP_PROBE_PY = r"""
import json, os, shutil, sys

q = json.loads(sys.stdin.read())
hr = q["hr"]
base_d = hr if os.path.isdir(hr) else os.path.expanduser("~")
try:
    du = shutil.disk_usage(base_d)
    disk_total_gb = round(du.total / 1e9, 1)
    disk_free_gb = round(du.free / 1e9, 1)
except OSError:
    disk_total_gb = disk_free_gb = None

mem_total_gb = mem_free_gb = None
try:
    mt = ma = 0
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemTotal:"):
            mt = int(ln.split()[1])
        elif ln.startswith("MemAvailable:"):
            ma = int(ln.split()[1])
        if mt and ma:
            break
    if mt:
        mem_total_gb = round(mt / (1024 * 1024), 1)
        mem_free_gb = round(ma / (1024 * 1024), 1)
except OSError:
    pass

pull_active = False
pull_target = ""
my_pid = str(os.getpid())
try:
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or pid == my_pid:
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read()
        except OSError:
            continue
        if not raw:
            continue
        args = [a.decode("utf-8", "replace") for a in raw.split(b"\x00") if a]
        if "-c" in args[:4]:
            continue
        is_k31_pull = any(a.endswith("/k31_hf_pull.py") or a == "k31_hf_pull.py" for a in args[:4])
        is_hf_dl = ("download" in args and any(x.endswith(("/hf", "huggingface-cli")) or x == "hf" for x in args[:3]))
        if is_k31_pull or is_hf_dl:
            pull_active = True
            for idx, a in enumerate(args):
                if a in ("--local-dir", "--dest") and idx + 1 < len(args):
                    pull_target = os.path.basename(args[idx + 1].rstrip("/"))
                    break
            break
except OSError:
    pass

def has_inc_files(d):
    for cand in (d, os.path.join(d, ".cache", "huggingface", "download")):
        if os.path.isdir(cand):
            try:
                for e in os.scandir(cand):
                    if e.name.endswith((".incomplete", ".tmp", ".part")):
                        return True
            except OSError:
                pass
    return False

def scan_flat(d, pfx="", ext=".safetensors"):
    cnt = 0
    tot_b = 0
    if not os.path.isdir(d):
        return 0, 0, False
    try:
        for e in os.scandir(d):
            if e.is_file(follow_symlinks=False):
                try:
                    tot_b += e.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
                if e.name.startswith(pfx) and e.name.endswith(ext):
                    cnt += 1
    except OSError:
        pass
    return cnt, tot_b, has_inc_files(d)

def dir_bytes_fast(d, max_depth=3):
    if not os.path.isdir(d):
        return 0
    tot = 0
    stack = [(d, 0)]
    while stack:
        cur, dep = stack.pop()
        try:
            for e in os.scandir(cur):
                if e.is_file(follow_symlinks=False):
                    try:
                        tot += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
                elif dep < max_depth and e.is_dir(follow_symlinks=False):
                    stack.append((e.path, dep + 1))
        except OSError:
            pass
    return tot

sroot = os.path.join(hr, "source")
src_items = []
source_bytes = 0
if os.path.isdir(sroot):
    source_bytes = dir_bytes_fast(sroot, 3)
    for sub in ("original/Kimi-K3.1-Pro", "original", "Kimi-K3.1-Pro"):
        d = os.path.join(sroot, sub)
        if os.path.isdir(d):
            cnt, sz, inc = scan_flat(d)
            has_idx = os.path.isfile(os.path.join(d, "model.safetensors.index.json"))
            if cnt > 0 or inc:
                full = bool(has_idx and cnt >= 60 and not inc)
                src_items.append({"key": "orig", "label": "original", "dir": f"source/{sub}/", "state": "ok" if full else "part",
                                  "count": cnt, "total": max(cnt, 60), "gb": round(sz / 1e9, 1)})
                break
    for sub in ("ne-exl3-v3", "ne-exl3"):
        d = os.path.join(sroot, sub)
        if os.path.isdir(d):
            cnt5, sz, inc = scan_flat(d, "ne-exl3-K5-")
            has_h6 = os.path.isfile(os.path.join(d, "ne-exl3-K6-head.safetensors"))
            if cnt5 > 0 or has_h6 or inc:
                full = bool(cnt5 >= 93 and has_h6 and not inc)
                src_items.append({"key": "ne5", "label": "ne-exl3", "dir": f"source/{sub}/", "state": "ok" if full else "part",
                                  "count": cnt5 + (1 if has_h6 else 0), "total": 94, "gb": round(sz / 1e9, 1)})
                break
    for key_x, lbl_x, subs in (
        ("x1", "exl3-1", ("exl3-1-v3", "exl3-1-v3/experts", "exl3-1")),
        ("x2", "exl3-2", ("exl3-2-v3", "exl3-2-v3/experts", "exl3-2")),
        ("x3", "exl3-3", ("exl3-3-v3", "exl3-3-v3/experts")),
    ):
        best_c, best_sz, best_inc, best_sub = 0, 0, False, subs[0]
        for sub in subs:
            d = os.path.join(sroot, sub)
            if os.path.isdir(d):
                c, sz, inc = scan_flat(d, "experts-L")
                if c > best_c or (inc and best_c == 0):
                    best_c, best_sz, best_inc, best_sub = c, sz, inc, sub
        if best_c > 0 or best_inc:
            src_items.append({"key": key_x, "label": lbl_x, "dir": f"source/{best_sub}/", "state": "ok" if (best_c >= 736 and not best_inc) else "part",
                              "count": best_c, "total": 736, "gb": round(best_sz / 1e9, 1)})
    best_r1, sz_r1, inc_r1, dir_r1 = 0, 0, False, "arq-k2r1"
    best_r2, sz_r2, inc_r2, dir_r2 = 0, 0, False, "arq-k2r2"
    best_d1, sz_d1, inc_d1, dir_d1 = 0, 0, False, "arq-ptcq-v4"
    try:
        for e in os.scandir(sroot):
            if not e.is_dir():
                continue
            c_k2r1, s_sub, inc_s = scan_flat(e.path, "experts-k2r1-L")
            c_r1, _, _ = scan_flat(e.path, "experts-r1-L")
            n1 = c_k2r1 + c_r1
            if e.name in ("arq-r1", "arq-k2r1", "r1", "k2r1"):
                cs8, ss8, _ = scan_flat(e.path, "L", ".s8")
                if cs8 >= 92:
                    n1, s_sub = max(n1, 736), max(s_sub, ss8)
                if inc_s:
                    inc_r1 = True
                    if best_r1 == 0:
                        dir_r1 = e.name
            if n1 > best_r1:
                best_r1, sz_r1, dir_r1 = n1, s_sub, e.name
            c_r2, s2_sub, inc2 = scan_flat(e.path, "experts-r2-L")
            if e.name in ("arq-r2", "r2"):
                cs8, ss8, _ = scan_flat(e.path, "L", ".s8")
                if cs8 >= 92:
                    c_r2, s2_sub = max(c_r2, 736), max(s2_sub, ss8)
                if inc2:
                    inc_r2 = True
                    if best_r2 == 0:
                        dir_r2 = e.name
            if c_r2 > best_r2:
                best_r2, sz_r2, dir_r2 = c_r2, s2_sub, e.name
            c_d1, sd_sub, incd = scan_flat(e.path, "experts-d1-L")
            if c_d1 > best_d1 or (incd and best_d1 == 0):
                best_d1, sz_d1, inc_d1, dir_d1 = c_d1, sd_sub, incd, e.name
    except OSError:
        pass
    if best_r1 > 0 or inc_r1:
        src_items.append({"key": "k2r1", "label": "arq-r1", "dir": f"source/{dir_r1}/", "state": "ok" if (best_r1 >= 736 and not inc_r1) else "part",
                          "count": best_r1, "total": 736, "gb": round(sz_r1 / 1e9, 1)})
    if best_r2 > 0 or inc_r2:
        src_items.append({"key": "k2r2", "label": "arq-r2", "dir": f"source/{dir_r2}/", "state": "ok" if (best_r2 >= 736 and not inc_r2) else "part",
                          "count": best_r2, "total": 736, "gb": round(sz_r2 / 1e9, 1)})
    if best_d1 > 0 and best_r1 == 0 and best_r2 == 0:
        src_items.append({"key": "arq", "label": "arq-d1", "dir": f"source/{dir_d1}/", "state": "ok" if (best_d1 >= 736 and not inc_d1) else "part",
                          "count": best_d1, "total": 736, "gb": round(sz_d1 / 1e9, 1)})
    for sub in ("dspark/Kimi-K3.1-Pro-DSpark", "dspark"):
        d = os.path.join(sroot, sub)
        if os.path.isdir(d):
            has_m = os.path.isfile(os.path.join(d, "model.safetensors"))
            has_c = os.path.isfile(os.path.join(d, "config.json"))
            _, sz, inc = scan_flat(d)
            if has_m or inc:
                src_items.append({"key": "dspark", "label": "dspark", "dir": f"source/{sub}/", "state": "ok" if (has_m and has_c and not inc) else "part",
                                  "count": 1 if has_m else 0, "total": 1, "gb": round(sz / 1e9, 1)})
                break
    md = os.path.join(sroot, "maps")
    if os.path.isdir(md):
        try:
            mfs = sorted(f[:-4] for f in os.listdir(md) if f.endswith(".bin"))
        except OSError:
            mfs = []
        if mfs:
            src_items.append({"key": "maps", "label": "maps", "dir": "source/maps/", "state": "ok", "count": len(mfs), "total": len(mfs),
                              "gb": 0.0, "names": mfs[:6]})

s8 = os.path.join(hr, "s8_cache")
s8_ne_ready = []
s8_ne_files = 0
s8_slices = {}
s8_bytes = 0
if os.path.isdir(s8):
    s8_bytes = dir_bytes_fast(s8, 2)
    ne_d = os.path.join(s8, "ne")
    if os.path.isdir(ne_d):
        for sl in range(8):
            if os.path.isfile(os.path.join(ne_d, f".ready.tp{sl}")):
                s8_ne_ready.append(sl)
        try:
            s8_ne_files = sum(1 for f in os.listdir(ne_d) if not f.startswith("."))
        except OSError:
            pass
    for sl in range(8):
        sld = os.path.join(s8, f"s{sl}")
        if not os.path.isdir(sld):
            continue
        got_sl = {}
        for sub in ("x1", "x2", "x3", "mx4", "k2r1", "r2", "r1"):
            sd = os.path.join(sld, sub)
            if os.path.isdir(sd):
                try:
                    n_s8 = sum(1 for f in os.listdir(sd) if f.startswith("L") and f.endswith(".s8"))
                except OSError:
                    n_s8 = 0
                if n_s8 > 0:
                    got_sl[sub] = n_s8
        if got_sl:
            s8_slices[str(sl)] = got_sl

pr = os.path.join(hr, "weights", "parts")
parts_simple = []
parts_experts = {}
parts_bytes = 0
if os.path.isdir(pr):
    parts_bytes = dir_bytes_fast(pr, 3)
    if os.path.isdir(os.path.join(pr, "base", "model")):
        parts_simple.append("base")
    for simp in ("ne5", "head6", "vision"):
        sd = os.path.join(pr, simp)
        if os.path.isdir(sd):
            try:
                if any(f.endswith((".safetensors", ".json")) for f in os.listdir(sd)):
                    parts_simple.append(simp)
            except OSError:
                pass
    if os.path.isfile(os.path.join(pr, "dspark", "dspark", "model.safetensors")):
        parts_simple.append("dspark")
    try:
        p_ents = sorted(os.listdir(pr))
    except OSError:
        p_ents = []
    for pn in p_ents:
        if not pn.startswith("experts-"):
            continue
        pd = os.path.join(pr, pn)
        if not os.path.isdir(pd):
            continue
        tp_layers = 0
        tp_done = False
        pex_slots = {}
        try:
            for e in os.scandir(pd):
                if e.is_file(follow_symlinks=False) and e.name.startswith("index.tp") and e.name.endswith(".json"):
                    tp_done = True
                elif e.is_dir(follow_symlinks=False) and e.name.startswith("experts"):
                    try:
                        tp_layers = max(tp_layers, sum(1 for x in os.listdir(e.path) if x.startswith("L")))
                    except OSError:
                        pass
                elif e.is_dir(follow_symlinks=False) and e.name == "pex":
                    try:
                        for pe in os.scandir(e.path):
                            if pe.is_dir(follow_symlinks=False) and pe.name.startswith("p") and pe.name[1:].isdigit():
                                lset = {fn[:3] for fn in os.listdir(pe.path) if fn.startswith("L") and fn.endswith(".safetensors")}
                                if lset:
                                    pex_slots[pe.name[1:]] = len(lset)
                    except OSError:
                        pass
        except OSError:
            pass
        if tp_layers > 0 or tp_done or pex_slots:
            parts_experts[pn] = {"tp_layers": tp_layers, "tp_done": tp_done, "pex": pex_slots}

print("K31SM|" + json.dumps({
    "disk_total_gb": disk_total_gb,
    "disk_free_gb": disk_free_gb,
    "mem_total_gb": mem_total_gb,
    "mem_free_gb": mem_free_gb,
    "pull_active": pull_active,
    "pull_target": pull_target,
    "source_gb": round(source_bytes / 1e9, 1),
    "source_items": src_items,
    "s8": {"ne_ready": s8_ne_ready, "ne_files": s8_ne_files, "slices": s8_slices, "gb": round(s8_bytes / 1e9, 1)},
    "parts": {"simple": parts_simple, "experts": parts_experts, "gb": round(parts_bytes / 1e9, 1)},
}))
"""


def sysmap_view(force=False):
    """Real-time system architecture, per-node weight inventory (`source/` + sliced cache + disk/UMA),
    and active/planned node-to-node weight transfer edges for the [ SYSTEM MAP ] (`構成`) tab."""
    vals = eff()
    try:
        T = topo()
    except ValueError as ex:
        return {"ok": False, "error": f"topology.yaml: {ex}", "nodes": [], "transfers": []}
    N = T["nodes"]
    hr = T["host_root"]
    head_id = T["head"]
    tp_all = tp_order(T)
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
    sel_pens = _infer_pendants_from_conf(vals, T, tp_all)
    efmt = _infer_efmt_from_conf(vals)
    is_s8 = (len(sel_pens) == 0)
    src_nids = source_nodes_of(vals, T)
    busy_now = bool(L.state in ("starting", "stopping") or L.xfers is not None or w_busy())
    ttl = 1.4 if busy_now else 5.0
    ckey = (tp_w, tuple(sel_pens), efmt, vals.get("NON_EXPERT"), vals.get("HEAD"), int(vals.get("DSPARK") or 0), tuple(src_nids), L.state, L.phase)

    rstate = judge_tp4_fabric(tp_all[:4], vals, ttl=30.0) if (tp_w == 4 and is_s8) else None
    fabric_mode = "ring4" if (rstate and rstate.get("mode") == "ring4" and len(tp_all) == 4) else "switch"
    tp_disp = list(rstate["order"]) if (fabric_mode == "ring4" and rstate.get("order")) else list(tp_all)
    ring_links = [{"from": lk["a"], "to": lk["b"], "pa": lk["pa"], "pb": lk["pb"]} for lk in (rstate.get("links") or [])] if fabric_mode == "ring4" else []

    wired_pens = sorted(
        [nid for nid in N if nid not in tp_all and (N[nid].get("link") or {}).get("peer") in tp_all],
        key=lambda pid: (tp_disp.index((N[pid].get("link") or {}).get("peer")), pid),
    )
    extra_storage = [nid for nid in src_nids if nid in N and nid not in tp_all and nid not in wired_pens]
    probe_nids = tp_disp + wired_pens + extra_storage

    now_m = time.monotonic()
    raw_probes = None
    with SYSMAP_CACHE["lock"]:
        if not force and SYSMAP_CACHE["key"] == ckey and (now_m - SYSMAP_CACHE["t"]) <= ttl and SYSMAP_CACHE["val"] is not None:
            raw_probes = SYSMAP_CACHE["val"]
    if raw_probes is None:
        ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
        ssh_base = ["ssh", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6"]
        payload = json.dumps({"hr": hr})

        def _probe_one(nid):
            try:
                r = subprocess.run(
                    ssh_base + [N[nid]["addr"], f"python3 -B -c {shlex.quote(_SYSMAP_PROBE_PY)}"],
                    input=payload, capture_output=True, text=True, timeout=10,
                )
                for ln in (r.stdout or "").splitlines():
                    if ln.startswith("K31SM|"):
                        return json.loads(ln[6:])
            except Exception:
                pass
            return None

        raw_probes = dict(zip(probe_nids, par(_probe_one, probe_nids)))
        with SYSMAP_CACHE["lock"]:
            SYSMAP_CACHE["key"], SYSMAP_CACHE["t"], SYSMAP_CACHE["val"] = ckey, time.monotonic(), raw_probes

    ng = fleet_node_grid(vals)
    ex_opts = expert_format_options(vals, sel_pens, ng=ng)
    ex_prof, ex_opts = active_expert_profile(vals, ng, ex_opts)
    prof_obj = next((o for o in ex_opts if o["id"] == ex_prof), None)
    prof_lbl = (prof_obj or {}).get("label") or f"TP{tp_w}" + (f"/PEN{len(sel_pens)}" if sel_pens else "")

    # Resolve Pendant slot assignment (p0..p{n_pex-1}) and active map aid
    slot_of_pen = {}
    active_aid = ""
    if not is_s8:
        active_aid = _aid_for_pendants(T, tp_all, sel_pens, "957a2cfd" if len(sel_pens) == 4 else ("58d9739e" if len(sel_pens) == 8 else ""))
        try:
            lay = layout_of(vals)
            for sl_i, _tp_i, pn_i in (lay.get("links") or []):
                slot_of_pen[pn_i] = sl_i
            xr = eff_part_rec(lay.get("experts") or "", vals) or {}
            if (xr.get("map") or {}).get("aid"):
                active_aid = xr["map"]["aid"]
        except Exception:
            pass
        if len(slot_of_pen) < len(sel_pens):
            homes_set = {tp_all.index((N[pid]["link"] or {})["peer"]) for pid in sel_pens if (N[pid].get("link") or {}).get("peer") in tp_all}
            m_res = resolve_map_for_homes(homes_set) if len(homes_set) >= 2 else None
            if m_res:
                active_aid = active_aid or m_res.get("aid") or ""
                for sl_i, hrk in enumerate(m_res.get("home") or []):
                    if 0 <= hrk < len(tp_all):
                        t_id = tp_all[hrk]
                        p_id = next((pid for pid in sel_pens if (N[pid].get("link") or {}).get("peer") == t_id), None)
                        if p_id is not None:
                            slot_of_pen[p_id] = sl_i

    want_ne5 = (vals.get("NON_EXPERT", "exl3-5") == "exl3-5")
    want_h6 = (vals.get("HEAD", "exl3-6") == "exl3-6")
    want_ds = bool(int(vals.get("DSPARK", 1) if vals.get("DSPARK") is not None else 1))
    lnodes_by_id = {int(x["node"]): x for x in (L.nodes or []) if isinstance(x, dict) and str(x.get("node", "")).isdigit()}

    pen_layers = L.layers.get("pendant") or []
    eng_layers = L.layers.get("engine") or []
    eng_prog = L.progress.get("engine") or {}

    def _s8_req_specs():
        if efmt == "exl3-1+2+arq":
            out = [("ne", "ne", "orig"), ("x1", "1bit", "x1"), ("x2", "2bit", "x2"), ("arq234", "ARQ", "k2r2")]
        elif efmt == "exl3-2+arq":
            out = [("ne", "ne", "orig"), ("x2", "2bit", "x2"), ("arq234", "ARQ", "k2r2")]
        elif efmt == "exl3-2":
            out = [("ne", "ne", "orig"), ("x2", "2bit", "x2")]
        elif efmt == "exl3-3+mxfp4":
            out = [("ne", "ne", "orig"), ("x3", "3bit", "x3"), ("mx4", "MXFP4", "orig")]
        elif efmt == "exl3-3+arq":
            out = [("ne", "ne", "orig"), ("x3", "3bit", "x3"), ("arq", "ARQ", "arq")]
        elif efmt == "mxfp4":
            out = [("ne", "ne", "orig"), ("mx4", "MXFP4", "orig")]
        else:
            out = [("ne", "ne", "orig"), ("x3", "3bit", "x3")]
        if want_ds:
            out.append(("dspark", "DSpark", "dspark"))
        return out

    # Index which nodes hold full source folders and which nodes hold full Slice-8 shards
    src_holders = {}   # src_key -> [nid, ...]
    s8_slice_holders = {}   # (sl, tag) -> [nid, ...]
    for nid in probe_nids:
        prb = raw_probes.get(nid)
        if not prb:
            continue
        for sit in (prb.get("source_items") or []):
            if sit.get("state") == "ok":
                src_holders.setdefault(sit["key"], []).append(nid)
        for sl_s, gd in ((prb.get("s8") or {}).get("slices") or {}).items():
            sl_i = int(sl_s)
            for tg in ("x1", "x2", "x3", "mx4"):
                if int(gd.get(tg) or 0) >= 92:
                    s8_slice_holders.setdefault((sl_i, tg), []).append(nid)
            if int(gd.get("k2r1") or 0) >= 92 and int(gd.get("r2") or 0) >= 92:
                s8_slice_holders.setdefault((sl_i, "arq234"), []).append(nid)
            if max(int(gd.get("r2") or 0), int(gd.get("k2r1") or 0), int(gd.get("r1") or 0)) >= 92:
                s8_slice_holders.setdefault((sl_i, "arq"), []).append(nid)
        for sl_i in ((prb.get("s8") or {}).get("ne_ready") or []):
            s8_slice_holders.setdefault((int(sl_i), "ne"), []).append(nid)

    nodes_out = []
    missing_needs = []   # [(dst_nid, role, key, label, src_key, req_slices)]

    for nid in probe_nids:
        prb = raw_probes.get(nid)
        ln = lnodes_by_id.get(nid) or {}
        if nid in tp_disp:
            role = "tp"
            rk = tp_disp.index(nid)
            sel = (rk < tp_w)
            sl_nums = ([2 * rk, 2 * rk + 1] if rk < 4 else []) if tp_w == 4 else [rk]
            sl_lbl = "+".join(f"s{x}" for x in sl_nums)
            slot = None
            l_tp = l2_tp = None
        elif nid in wired_pens:
            role = "pendant"
            rk = None
            sel = (nid in sel_pens) and not is_s8
            slot = slot_of_pen.get(nid) if sel else None
            sl_nums = []
            sl_lbl = f"p{slot}" if slot is not None else ""
            l_tp = (N[nid].get("link") or {}).get("peer")
            l2_tp = (N[nid].get("link2") or {}).get("peer")
            if l2_tp not in tp_all:
                l2_tp = None
        else:
            role = "storage"
            rk = slot = l_tp = l2_tp = None
            sel = nid in src_nids
            sl_nums = []
            sl_lbl = "storage"

        online = prb is not None
        mem_free = prb["mem_free_gb"] if (prb and prb.get("mem_free_gb") is not None) else (round(ln["mem_available"] / 1024, 1) if ln.get("mem_available") else None)
        mem_tot = prb["mem_total_gb"] if (prb and prb.get("mem_total_gb") is not None) else (round(ln["mem_total"] / 1024, 1) if ln.get("mem_total") else None)
        src_its = list((prb or {}).get("source_items") or [])
        sliced_its = []

        if prb:
            s8_d = prb.get("s8") or {}
            pt_d = prb.get("parts") or {}
            s8_sl = s8_d.get("slices") or {}
            simp_set = set(pt_d.get("simple") or [])
            exp_map = pt_d.get("experts") or {}

            if sel and role == "tp" and is_s8:
                for skey, slbl, src_k in _s8_req_specs():
                    if skey == "ne":
                        got = sum(1 for sl in sl_nums if sl in (s8_d.get("ne_ready") or []))
                        tot = max(1, len(sl_nums))
                        pct = int(round(100 * got / tot))
                        st_i = "ok" if got >= tot else ("wip" if (got > 0 or int(s8_d.get("ne_files") or 0) > 0) else "miss")
                    elif skey == "dspark":
                        has_ds = ("dspark" in simp_set) or any(x["key"] == "dspark" and x["state"] == "ok" for x in src_its)
                        pct = 100 if has_ds else 0
                        st_i = "ok" if has_ds else "miss"
                    elif skey == "arq234":
                        tot = 184 * max(1, len(sl_nums))
                        got = sum(min(92, int((s8_sl.get(str(sl)) or {}).get("k2r1") or 0)) + min(92, int((s8_sl.get(str(sl)) or {}).get("r2") or 0)) for sl in sl_nums)
                        pct = int(round(100 * got / tot))
                        st_i = "ok" if got >= tot else ("wip" if got > 0 else "miss")
                    elif skey == "arq":
                        tot = 92 * max(1, len(sl_nums))
                        got = sum(min(92, max(int((s8_sl.get(str(sl)) or {}).get("r2") or 0), int((s8_sl.get(str(sl)) or {}).get("k2r1") or 0), int((s8_sl.get(str(sl)) or {}).get("r1") or 0))) for sl in sl_nums)
                        pct = int(round(100 * got / tot))
                        st_i = "ok" if got >= tot else ("wip" if got > 0 else "miss")
                    else:
                        tot = 92 * max(1, len(sl_nums))
                        got = sum(min(92, int((s8_sl.get(str(sl)) or {}).get(skey) or 0)) for sl in sl_nums)
                        pct = int(round(100 * got / tot))
                        st_i = "ok" if got >= tot else ("wip" if got > 0 else "miss")
                    sliced_its.append({"key": skey, "label": slbl, "state": st_i, "pct": pct})
                    if st_i != "ok":
                        missing_needs.append((nid, role, skey, slbl, src_k, list(sl_nums)))
                if exp_map:
                    sliced_its.append({"key": "parts_extra", "label": "parts", "state": "extra", "pct": 100})

            elif sel and role == "tp" and not is_s8:
                b_ok = "base" in simp_set
                sliced_its.append({"key": "base", "label": "base", "state": "ok" if b_ok else "miss", "pct": 100 if b_ok else 0})
                if not b_ok:
                    missing_needs.append((nid, role, "base", "base", "orig", []))
                if want_ne5 or want_h6:
                    n_need = (1 if want_ne5 else 0) + (1 if want_h6 else 0)
                    n_got = (1 if (want_ne5 and "ne5" in simp_set) else 0) + (1 if (want_h6 and "head6" in simp_set) else 0)
                    st_ne = "ok" if n_got == n_need else ("wip" if n_got > 0 else "miss")
                    sliced_its.append({"key": "ne5", "label": "ne5+h6" if n_need == 2 else ("ne5" if want_ne5 else "head6"),
                                       "state": st_ne, "pct": int(round(100 * n_got / max(1, n_need)))})
                    if st_ne != "ok":
                        missing_needs.append((nid, role, "ne5", "ne5+h6", "ne5", []))
                ex_reqs = []
                if "exl3-3" in efmt:
                    ex_reqs.append((f"experts-exl3-3-{active_aid}", "x3", "x3"))
                if "mxfp4" in efmt:
                    ex_reqs.append((f"experts-mxfp4-{active_aid}", "mx4", "orig"))
                if "arq" in efmt:
                    arq_pn = vals.get("EXPERTS_ARQ") or f"experts-arq-{active_aid}"
                    ex_reqs.append((arq_pn, "arq", "arq"))
                for pn_e, lbl_e, src_k in ex_reqs:
                    ed = exp_map.get(pn_e) or {}
                    got_l = int(ed.get("tp_layers") or 0)
                    done_e = bool(ed.get("tp_done") and got_l >= 92)
                    pct_e = 100 if done_e else int(round(100 * min(92, got_l) / 92))
                    st_e = "ok" if done_e else ("wip" if got_l > 0 else "miss")
                    sliced_its.append({"key": lbl_e, "label": lbl_e, "state": st_e, "pct": pct_e})
                    if st_e != "ok":
                        missing_needs.append((nid, role, lbl_e, lbl_e, src_k, []))
                if want_ds:
                    d_ok = "dspark" in simp_set
                    sliced_its.append({"key": "dspark", "label": "DSpark", "state": "ok" if d_ok else "miss", "pct": 100 if d_ok else 0})
                    if not d_ok:
                        missing_needs.append((nid, role, "dspark", "DSpark", "dspark", []))
                if s8_sl or s8_d.get("ne_ready"):
                    sliced_its.append({"key": "s8_extra", "label": "s8", "state": "extra", "pct": 100})

            elif sel and role == "pendant":
                ex_reqs = []
                if "exl3-3" in efmt:
                    ex_reqs.append((f"experts-exl3-3-{active_aid}", "x3", "x3"))
                if "mxfp4" in efmt:
                    ex_reqs.append((f"experts-mxfp4-{active_aid}", "mx4", "orig"))
                if "arq" in efmt:
                    arq_pn = vals.get("EXPERTS_ARQ") or f"experts-arq-{active_aid}"
                    ex_reqs.append((arq_pn, "arq", "arq"))
                for pn_e, lbl_e, src_k in ex_reqs:
                    ed = exp_map.get(pn_e) or {}
                    px_m = ed.get("pex") or {}
                    got_l = int(px_m.get(str(slot)) or 0) if slot is not None else (max((int(v) for v in px_m.values()), default=0))
                    pct_e = int(round(100 * min(92, got_l) / 92))
                    st_e = "ok" if got_l >= 92 else ("wip" if got_l > 0 else "miss")
                    sliced_its.append({"key": f"pex_{lbl_e}", "label": f"pex:{lbl_e}", "state": st_e, "pct": pct_e})
                    if st_e != "ok":
                        missing_needs.append((nid, role, f"pex_{lbl_e}", f"pex:{lbl_e}", src_k, []))

            else:
                # Unselected node: show any cached slices/parts present on disk as "extra"
                if s8_sl:
                    for sl_k in sorted(s8_sl, key=int)[:2]:
                        sliced_its.append({"key": f"s{sl_k}", "label": f"s8:s{sl_k}", "state": "extra", "pct": 100})
                for pn_e, ed in sorted(exp_map.items())[:2]:
                    short_e = "mx4" if "mxfp4" in pn_e else ("x3" if "exl3-3" in pn_e else "arq")
                    if ed.get("pex"):
                        sliced_its.append({"key": pn_e, "label": f"pex:{short_e}", "state": "extra", "pct": 100})
                    elif ed.get("tp_done"):
                        sliced_its.append({"key": pn_e, "label": short_e, "state": "extra", "pct": 100})

        load_pct = None
        if sel and L.state == "starting":
            if role == "pendant" and L.phase in ("pendant", "engine", "drafter", "front", "smoke"):
                if L.phase == "pendant" and slot is not None and slot < len(pen_layers):
                    load_pct = min(100, int(round(100 * pen_layers[slot] / 92)))
                elif L.phase != "pendant":
                    load_pct = 100
            elif role == "tp" and L.phase in ("engine", "drafter", "front", "smoke"):
                if L.phase == "engine":
                    if rk is not None and rk < len(eng_layers):
                        load_pct = min(100, int(round(100 * eng_layers[rk] / 92)))
                    elif eng_prog.get("total"):
                        load_pct = min(100, int(round(100 * int(eng_prog.get("done") or 0) / max(1, int(eng_prog["total"])))))
                else:
                    load_pct = 100

        nodes_out.append({
            "id": nid,
            "name": N[nid]["name"],
            "addr": N[nid]["addr"],
            "role": role,
            "rank": rk,
            "slot": slot,
            "is_head": nid == head_id,
            "is_source_node": nid in src_nids,
            "selected": sel,
            "slices": sl_lbl,
            "link_tp": l_tp,
            "link2_tp": l2_tp,
            "online": online,
            "disk_free_gb": (prb or {}).get("disk_free_gb"),
            "disk_total_gb": (prb or {}).get("disk_total_gb"),
            "mem_free_gb": mem_free,
            "mem_total_gb": mem_tot,
            "source_gb": (prb or {}).get("source_gb") or 0.0,
            "s8_gb": ((prb or {}).get("s8") or {}).get("gb") or 0.0,
            "parts_gb": ((prb or {}).get("parts") or {}).get("gb") or 0.0,
            "pull_active": bool((prb or {}).get("pull_active")),
            "pull_target": (prb or {}).get("pull_target") or "",
            "load_pct": load_pct,
            "source_items": src_its,
            "sliced_items": sliced_its,
        })

    # Synthesize live transfers or planned routes + top status banner
    transfers = []
    banner = {"kind": "ready", "title": "", "detail": "", "pct": None}

    def _pick_donor(src_k, dst_nid, sl_list):
        if is_s8 and sl_list:
            for sl_i in sl_list:
                for cand in (s8_slice_holders.get((sl_i, src_k)) or []):
                    if cand != dst_nid:
                        return cand, "s8"
        holders = list(src_holders.get(src_k) or [])
        if not holders and src_k == "k2r2":
            holders = list(src_holders.get("k2r1") or src_holders.get("arq") or [])
        for cand in holders:
            if cand in src_nids:
                return cand, "source"
        return (holders[0], "source") if holders else (None, "")

    # 1) Hugging Face active download onto any storage node
    for nd in nodes_out:
        if nd["pull_active"]:
            what_dl = f"HF → {nd['pull_target']}" if nd["pull_target"] else "Hugging Face DL"
            transfers.append({"from": "hf", "to": nd["id"], "via": "wan", "what": what_dl, "pct": None, "live": True})

    # 2) Explicit L.xfers during PHASE distribute
    xf = L.xfers
    if xf and xf.get("edges"):
        for ed in xf["edges"]:
            transfers.append({"from": ed["from"], "to": ed["to"], "via": ed.get("via") or "roce",
                              "what": ed.get("what") or xf.get("what") or "", "pct": xf.get("pct"), "live": True})
        banner = {"kind": "live", "title": "ウェイト切り出し・ノード間転送中", "detail": xf.get("text") or xf.get("what") or "", "pct": xf.get("pct")}

    # 3) Standalone [ WEIGHTS ] background job (`w_busy()`)
    elif w_busy():
        jdir = os.path.join(W_DIR, "jobs")
        jr = {}
        try:
            jfs = [os.path.join(jdir, f) for f in os.listdir(jdir)
                   if f.endswith(".json") and not f.startswith("source-") and not f.endswith((".files.json", ".compare.json"))] if os.path.isdir(jdir) else []
            if jfs:
                jr = w_json(max(jfs, key=os.path.getmtime)) or {}
        except Exception:
            pass
        pr_j = jr.get("progress") or {}
        pct_j = int(round(100 * float(pr_j.get("bytes_done") or 0) / max(1.0, float(pr_j.get("bytes_total") or 1)))) if pr_j else None
        stg_j = pr_j.get("stage") or "weights"
        for nd in nodes_out:
            if nd["selected"] and nd["id"] != head_id and nd["role"] in ("tp", "pendant"):
                transfers.append({"from": head_id, "to": nd["id"], "via": "pendant" if nd["role"] == "pendant" else "roce",
                                  "what": stg_j, "pct": pct_j, "live": True})
        banner = {"kind": "live", "title": "ウェイト作成・配布ジョブ実行中", "detail": f"{stg_j}" + (f" ({pct_j}%)" if pct_j is not None else ""), "pct": pct_j}

    # 4) C++ s8_bootstrap distributed RoCE slicing during PHASE engine
    elif L.state == "starting" and L.phase == "engine" and is_s8 and missing_needs:
        seen_edges = set()
        wip_pcts = []
        active_tp_set = set(tp_disp[:tp_w])
        for dst_nid, _role, skey, slbl, src_k, _sls in missing_needs:
            if skey == "dspark":
                continue
            donors = [d for d in (src_holders.get(src_k) or []) if d in active_tp_set]
            if skey == "ne":
                for d_ne in (src_holders.get("ne5") or []):
                    if d_ne in active_tp_set and d_ne not in donors:
                        donors.append(d_ne)
            if skey == "arq234":
                for d_r1 in (src_holders.get("k2r1") or []):
                    if d_r1 in active_tp_set and d_r1 not in donors:
                        donors.append(d_r1)
            for dn in (donors or [head_id]):
                if dn != dst_nid and (dn, dst_nid) not in seen_edges:
                    seen_edges.add((dn, dst_nid))
                    nd_dst = next((x for x in nodes_out if x["id"] == dst_nid), None)
                    it_dst = next((x for x in ((nd_dst or {}).get("sliced_items") or []) if x["key"] == skey), None)
                    p_val = (it_dst or {}).get("pct")
                    if p_val is not None:
                        wip_pcts.append(p_val)
                    transfers.append({"from": dn, "to": dst_nid, "via": "roce", "what": f"s8:{slbl}", "pct": p_val, "live": True})
        avg_p = int(round(sum(wip_pcts) / len(wip_pcts))) if wip_pcts else None
        banner = {"kind": "live", "title": "200GbE RoCE 分散ウェイト切り分け中 (s8_bootstrap)",
                  "detail": f"保存ノードの source/ から全 TP{tp_w} ランクへ直接配信中" + (f" ({avg_p}%)" if avg_p is not None else ""), "pct": avg_p}

    # 5) Other starting phases (NVMe -> UMA weight loading, caches, front)
    elif L.state == "starting":
        ph_info = L.progress.get(L.phase) or {}
        p_txt = ph_info.get("text") or L.phase
        p_pct = int(round(100 * int(ph_info.get("done") or 0) / max(1, int(ph_info.get("total") or 1)))) if ph_info.get("total") else None
        if L.phase == "pendant" and pen_layers:
            p_pct = min(100, int(round(100 * sum(pen_layers) / max(1, 92 * len(pen_layers)))))
            p_txt = f"Pendant 各ノードのローカル NVMe → UMA 読み込み中 ({p_pct}%)"
        elif L.phase == "engine" and not missing_needs:
            p_txt = p_txt or "各 TP ノードのローカル NVMe → UMA 読み込み中"
        banner = {"kind": "loading", "title": f"起動中 · PHASE {L.phase or 'start'}", "detail": p_txt, "pct": p_pct}

    # 6) Running state
    elif L.state == "running":
        sel_cnt = sum(1 for x in nodes_out if x["selected"] and x["role"] in ("tp", "pendant"))
        banner = {"kind": "running", "title": f"稼働中 · {prof_lbl}",
                  "detail": f"選択 {sel_cnt} 台すべてローカル切分済ウェイトで推論稼働中", "pct": 100}

    # 7) Stopped / failed: synthesize planned transfer routes if any selected node lacks a required slice
    else:
        offline_sel = [x["name"] for x in nodes_out if x["selected"] and not x["online"]]
        if offline_sel:
            banner = {"kind": "warn", "title": f"応答しないノードがあります ({', '.join(offline_sel)})",
                      "detail": "SSH 接続とノードの稼働状態を確認してください", "pct": None}
        elif missing_needs:
            edge_what = {}
            unres = []
            for dst_nid, role, skey, slbl, src_k, sls in missing_needs:
                dn, how = _pick_donor(skey if is_s8 else src_k, dst_nid, sls)
                if dn is None and is_s8:
                    dn, how = _pick_donor(src_k, dst_nid, [])
                if dn is not None:
                    if dn != dst_nid:
                        via = "pendant" if role == "pendant" else "roce"
                        edge_what.setdefault((dn, dst_nid, via), [])
                        if slbl not in edge_what[(dn, dst_nid, via)]:
                            edge_what[(dn, dst_nid, via)].append(slbl)
                else:
                    if slbl not in unres:
                        unres.append(slbl)
            for (dn, dst_nid, via), lbls in edge_what.items():
                transfers.append({"from": dn, "to": dst_nid, "via": via, "what": "+".join(lbls[:3]), "pct": None, "live": False})
            if unres:
                banner = {"kind": "warn", "title": f"未配置のベースウェイトがあります ({', '.join(unres)})",
                          "detail": "指定された保存ノードの source/ に該当ベースウェイトが見当たりません（k31-install.sh pull-weights で取得可能）", "pct": None}
            else:
                src_nms = ", ".join(N[s]["name"] for s in src_nids if s in N)
                banner = {"kind": "planned", "title": "初回起動時に保存ノードから自動切り分け・転送予定",
                          "detail": f"保存ノード ({src_nms}) から未配置ノードへの予定転送経路を点線で表示しています", "pct": None}
        else:
            sel_cnt = sum(1 for x in nodes_out if x["selected"] and x["role"] in ("tp", "pendant"))
            banner = {"kind": "ready", "title": f"全 {sel_cnt} 台 切分済ウェイト配置完了",
                      "detail": f"{prof_lbl} — 次回起動時のノード間ウェイト転送は不要です（ローカル NVMe から即時ロード）", "pct": 100}

    if any(t.get("from") == "hf" for t in transfers) and banner["kind"] not in ("live",):
        dl_nds = ", ".join(nd["name"] for nd in nodes_out if nd["pull_active"])
        banner = {"kind": "live", "title": "Hugging Face から保存ノードへダウンロード中",
                  "detail": f"{dl_nds} の ~/expertatlas/kimi31/source/ へベースウェイトを受信中", "pct": None}

    return {
        "ok": True,
        "checked_unix": int(time.time()),
        "state": L.state,
        "phase": L.phase,
        "profile_id": ex_prof,
        "profile_label": prof_lbl,
        "efmt": efmt,
        "is_s8": is_s8,
        "fabric_mode": fabric_mode,
        "ring_links": ring_links,
        "head_id": head_id,
        "head_name": N[head_id]["name"],
        "launcher_port": L.port,
        "front_port": vals.get("FRONT_PORT", 8131),
        "source_nodes": [{"id": s, "name": N[s]["name"], "is_head": s == head_id} for s in src_nids if s in N],
        "tp_world": tp_w,
        "n_pex": len(sel_pens),
        "aid": active_aid,
        "banner": banner,
        "transfers": transfers,
        "nodes": nodes_out,
    }


def _ctl_lock_holder():
    lp = os.path.join(RUN_ROOT, "ctl.lock")
    if not os.path.exists(lp):
        return ""
    try:
        fd = os.open(lp, os.O_RDWR)
    except OSError:
        return ""
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return ""
        except BlockingIOError:
            try:
                return os.pread(fd, 160, 0).decode("utf-8", "replace").strip() or "ctl.lock"
            except OSError:
                return "ctl.lock"
    finally:
        os.close(fd)


def dist_check(vals=None, force=False, for_start=False):
    """Unified pre-launch check executed identically by:
    - The standalone Check button (`POST /v1/launch/dist-check` & `POST /v1/launch/check`, `for_start=False`)
    - `起動` (`ensure_distributed`, `for_start=True`)
    Checks:
    1) Settings (`conf_read`, `cross`, `RELEASE`, `DEV_STAGE`, ports, `KV_SIZE >= CONTEXT_LENGTH`, `LANES`/`POOL`),
       node+weight combination & 128 GB memory fit (`combo_why`, `estimate_memory`), `learn_why`, `mix_why`, `arq_why`, `place_why`.
    2) Live parallel SSH pre-flight on ONLY the selected TP + Pendant nodes (~0.5 s):
       SSH reachability, RoCE cable link carrier, `MemAvailable >= MEM_STOP_GB`, GPU health & no foreign GPU compute apps,
       no active `k31-(run|pexd|front)` containers, `DEV_STAGE` binary, Docker image `k31:<RELEASE>` layers & manifest sha256,
       and exact byte-size verification of sliced weight files.
    3) Base weight existence in `head`'s `source/` whenever any weight slice needs to be cut & transferred."""
    bad_conf = {}
    if vals is None:
        vals, _, bad_conf = conf_read(with_bad=True)
    else:
        vals = dict(vals)
    errors = [f"{k}: {v}" for k, v in bad_conf.items()]
    if not for_start and L.state not in ("stopped", "failed"):
        errors.append(f"エンジンが停止していません（{L.state}）")
    if links_bw_running():
        errors.append("接続画面で帯域の測定を実行中です")
    holder = _ctl_lock_holder()
    if holder:
        errors.append(f"別の操作が実行中です（{holder}）")
    try:
        T = topo()
    except ValueError as ex:
        msg = f"topology.yaml: {ex}"
        errors.append(msg)
        return {"ok": False, "errors": errors, "actions": [], "state": "blocked", "combo_ok": False, "combo_why": msg,
                "memory": {}, "rel_need": [], "rel_need_ids": [], "missing_parts": [], "cat_miss": [], "node_miss": [],
                "auto_mix": False, "total_nodes": 0, "ready_nodes": 0, "need_dist_nodes": 0, "blocked_nodes": 0,
                "can_auto_dist": False, "checked_unix": int(time.time()), "summary": msg, "nodes": []}
    N = T["nodes"]
    tp_all = tp_order(T)
    hr = T["host_root"]
    if len(tp_all) not in (4, 8) or len(set(tp_all)) != len(tp_all) or tp_all[0] != T["head"] or not all(n in N and N[n]["tp"] for n in tp_all):
        errors.append(f"topology.yaml の TP ノード構成が不正です: {tp_all}（先頭 head を含む 4 台または 8 台が必要）")
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
    tp = tp_all[:4] if tp_w == 4 else tp_all
    sel_pens = _infer_pendants_from_conf(vals, T, tp_all)
    efmt = _infer_efmt_from_conf(vals)
    n_pex = len(sel_pens)
    mem = estimate_memory(vals)
    cw = combo_why(vals)
    if cw:
        errors.append(cw)
    for k, v in cross(vals, start=False).items():
        if k == "KV_SIZE":
            msg = f"KV サイズ（{resolved(vals, 'KV_SIZE'):,}）を max model len（{vals['CONTEXT_LENGTH']:,}）以上にしてください"
        elif k == "LANES":
            msg = "同時推論には pool cache が必要です"
        else:
            msg = f"{k}: {v}"
        if msg not in errors:
            errors.append(msg)
    for v in learn_why(vals).values():
        if v not in errors:
            errors.append(v)
    if n_pex > 0 and "K31_MOE_PLANE16=0" in (vals.get("EXTRA_ENV") or "").split():
        errors.append("K31_MOE_PLANE16=0 は Pendant 構成では使用できません")
    rec = release_read(vals.get("RELEASE") or "")
    if vals.get("RELEASE") and rec is not None:
        if int(rec.get("conf_schema") or 0) != CONF_SCHEMA:
            errors.append(f"Version {vals['RELEASE']} の設定形式 ({rec.get('conf_schema')}) がこのランチャー ({CONF_SCHEMA}) と一致しません")
        if not rec.get("layers_sha256") or not rec.get("manifest_sha256"):
            errors.append(f"Version {vals['RELEASE']} のイメージ記録が不足しています（k31-install.sh push）")
    rec = rec or {}
    if not (vals.get("EXPERTS") or ""):
        errors.append("使うノードとウェイト形式を選択してください")
    elif vals.get("EXPERTS") in ("experts-s8-tp8", "experts-s8-tp4"):
        if vals.get("EXPERTS_MIX") or vals.get("EXPERTS_ARQ") or vals.get("PLACEMENT"):
            errors.append("TP4 / TP8 Slice-8 単体では Pendant 用の混成表・配置は選択できません")
    elif n_pex >= 2:
        for fn in (mix_why, arq_why, place_why):
            w_err = fn(vals)
            if w_err and w_err not in errors:
                errors.append(w_err)
    if n_pex == 1:
        c_why = errors[0] if errors else "Pendant 1 台（9 台構成）は起動できません"
        return {"ok": False, "errors": errors or [c_why], "actions": [], "state": "blocked", "combo_ok": False,
                "combo_why": c_why, "memory": mem, "rel_need": [], "rel_need_ids": [], "missing_parts": [],
                "cat_miss": [], "node_miss": [], "auto_mix": False, "total_nodes": len(tp) + 1, "ready_nodes": 0,
                "need_dist_nodes": 0, "blocked_nodes": 1, "can_auto_dist": False, "checked_unix": int(time.time()),
                "summary": c_why, "nodes": []}
    lay = None
    try:
        lay = layout_of(vals)
    except ValueError as ex:
        s_ex = str(ex)
        if not cw and s_ex and s_ex not in errors:
            errors.append(s_ex)
    sig = (tuple(sorted(set(tp) | set(sel_pens))), tuple(source_nodes_of(vals, T)),
           vals.get("EXPERTS"), vals.get("EXPERTS_MIX"), vals.get("EXPERTS_ARQ"),
           vals.get("PLACEMENT"), vals.get("NON_EXPERT"), vals.get("HEAD"), int(vals.get("DSPARK") or 0),
           int(vals.get("KV_SIZE") or 0), int(vals.get("CONTEXT_LENGTH") or 0), int(vals.get("LANES") or 0),
           int(vals.get("POOL") or 0), vals.get("LEARN"), vals.get("EXTRA_ENV"), vals.get("DEV_STAGE"),
           int(vals.get("MEM_STOP_GB") or 2), efmt, vals.get("RELEASE"), for_start)
    if not force and DIST_CACHE["key"] == sig and DIST_CACHE["val"] is not None and (time.time() - DIST_CACHE["t"]) < 10.0:
        return DIST_CACHE["val"]
    rel_nodes = rec.get("nodes") or {}
    rel_rec_ok = {int(k) for k, v in rel_nodes.items() if str(k).isdigit() and (v or {}).get("state") == "ok"} if rel_nodes else set(N)
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    use_ssh_cfg = os.path.isfile(ssh_cfg)

    if lay:
        tp_eff = list(lay["tp"])
        rstate_chk = judge_tp4_fabric(tp_eff, vals) if len(tp_eff) == 4 and lay["n_pex"] == 0 else None
        if rstate_chk and not rstate_chk["ok"]:
            errors.append(f"TP4 配線トポロジー: {rstate_chk['why']}")
        elif rstate_chk and rstate_chk["mode"] == "ring4":
            tp_eff = list(rstate_chk["order"])
        pen_triples = list(lay["links"])      # [(slot, tp_peer, pen_id)]
        targets = [(nid, "tp", r) for r, nid in enumerate(tp_eff)] + [(nid, "pendant", slot) for slot, _, nid in pen_triples]
        is_s8 = (lay["format"] == "s8")
        tp_parts_list = list(dict.fromkeys(lay["parts"]))
        pen_parts_list = [p for p in (lay["experts"], lay.get("xpart2") or "", lay.get("arq") or "") if p]
        pl_name = lay.get("place") or ""
    else:
        rstate_chk = None
        homes_set = {tp.index((N[pid]["link"] or {})["peer"]) for pid in sel_pens if pid in N and (N[pid].get("link") or {}).get("peer") in tp}
        m_fb = resolve_map_for_homes(homes_set) if n_pex >= 2 else None
        pen_triples = []
        if m_fb:
            for slot, r_idx in enumerate(m_fb["home"]):
                tp_id = tp[r_idx]
                pid = next((nid for nid in sel_pens if (N[nid].get("link") or {}).get("peer") == tp_id), None)
                if pid is not None:
                    pen_triples.append((slot, tp_id, pid))
        else:
            for i, pid in enumerate(sel_pens):
                pen_triples.append((i, (N.get(pid, {}).get("link") or {}).get("peer"), pid))
        targets = [(nid, "tp", r) for r, nid in enumerate(tp)] + [(pid, "pendant", slot) for slot, _, pid in pen_triples]
        is_s8 = (n_pex == 0)
        tp_parts_list = list(dict.fromkeys(chosen_parts(vals)))
        ms0 = vals.get("EXPERTS_MIX") or ""
        mx0 = f"experts-mxfp4-{(m_fb or {}).get('aid', '')}" if ms0.startswith("auto-mix-") else ((mix_rec(ms0) or {}).get("mx") if ms0 else "")
        pen_parts_list = [p for p in (vals.get("EXPERTS") or "", mx0 or "", vals.get("EXPERTS_ARQ") or "") if p and p not in ("experts-s8-tp8", "experts-s8-tp4")]
        pl_name = vals.get("PLACEMENT") or ""

    need_parts = chosen_parts(vals)
    # Check verified catalog placements against topology.yaml (matching k31_weights.py check)
    if not is_s8:
        x_home = (((eff_part_rec(vals.get("EXPERTS") or "", vals) or {}).get("map") or {}).get("home")) or []
        for p in need_parts:
            crec = part_rec(p)
            if not crec or crec.get("state") != "verified":
                continue
            for nm_p, vp in (crec.get("placement") or {}).items():
                if vp.get("role") == "tp" and (vp["rank"] >= len(tp) or tp[vp["rank"]] != vp["id"]):
                    msg = f"部品 {p}: TP rank {vp['rank']} ({nm_p}) が topology.yaml と一致しません"
                    if msg not in errors:
                        errors.append(msg)
                elif vp.get("role") == "pendant":
                    sl = vp.get("slot", 0)
                    peer = (N.get(vp["id"], {}).get("link") or {}).get("peer")
                    if sl >= len(x_home) or peer != tp[x_home[sl]]:
                        msg = f"部品 {p}: Pendant slot {sl} ({nm_p}) の配線が topology.yaml と一致しません"
                        if msg not in errors:
                            errors.append(msg)

    pen_triples2 = list(lay.get("links2") or []) if lay else [
        (sl, (N.get(pid, {}).get("link2") or {}).get("peer"), pid)
        for sl, _, pid in pen_triples if (N.get(pid, {}).get("link2") or {}).get("peer") in tp
    ]
    pen_peers = {t_id for _, t_id, _ in pen_triples if t_id is not None} | {t_id for _, t_id, _ in pen_triples2 if t_id is not None}
    pen2_nodes = {pid for _, _, pid in pen_triples2}
    img_ref = rec.get("image") or (f"k31:{vals['RELEASE']}" if vals.get("RELEASE") else "")
    want_layers = rec.get("layers_sha256") or ""
    want_manifest = rec.get("manifest_sha256") or ""
    mem_stop_gb = int(vals.get("MEM_STOP_GB") or 2)
    dev_stage = vals.get("DEV_STAGE") or ""

    def part_spec_for(nm, role, idx):
        plist = tp_parts_list if role == "tp" else pen_parts_list
        specs = []
        for p in plist:
            crec = part_rec(p)
            nd = ((crec or {}).get("nodes") or {}).get(nm) if (crec and crec.get("state") == "verified") else None
            pl_info = ((crec or {}).get("placement") or {}).get(nm) if nd else None
            role_match = bool(pl_info and pl_info.get("role") == role and (pl_info.get("rank") == idx if role == "tp" else pl_info.get("slot") == idx))
            fls = [[f[0], f[1]] for f in (nd.get("files") or [])] if (nd and role_match) else None
            specs.append({"part": p, "files": fls})
        return specs

    results = {}
    saw_w_job = []

    def probe_one(nid, role, idx):
        nm = N[nid]["name"]
        addr = N[nid]["addr"]
        if role == "tp" and rstate_chk and rstate_chk.get("mode") == "ring4":
            ifs = list(rstate_chk["ring_ifnames"])
        elif role == "tp":
            ifs = [T["nccl"]["socket_ifname"]] + (list(T["link"]["ifnames"]) if nid in pen_peers else [])
        else:
            ifs = list(T["link"]["ifnames"]) + (list(T["link2"]["ifnames"]) if nid in pen2_nodes else [])
        payload = {
            "hr": hr, "role": role, "idx": idx, "ifs": ifs,
            "mem_stop_gb": mem_stop_gb, "dev_stage": dev_stage,
            "image_ref": img_ref, "want_layers": want_layers, "want_manifest": want_manifest,
            "mode": "s8" if is_s8 else "parts",
        }
        if is_s8:
            payload.update(
                slices=[2 * idx, 2 * idx + 1] if len(tp) == 4 else [idx],
                xb="x1" if efmt == "exl3-1+2+arq" else ("x2" if efmt in ("exl3-2+arq", "exl3-2") else "x3"),
                x2_also=bool(efmt == "exl3-1+2+arq"),
                mx=bool(efmt == "exl3-3+mxfp4"),
                arq=bool(efmt in ("exl3-2+arq", "exl3-1+2+arq")),
                bf=False,
                ds=bool(vals.get("DSPARK")),
            )
        else:
            payload.update(parts=part_spec_for(nm, role, idx), place=pl_name)
        ssh_cmd = (["ssh", "-F", ssh_cfg] if use_ssh_cfg else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]) + [addr, "python3 -B -c " + shlex.quote(_REMOTE_CHECK_PY)]
        try:
            r = subprocess.run(ssh_cmd, input=json.dumps(payload), capture_output=True, text=True, timeout=15)
            lines = [ln for ln in (r.stdout or "").splitlines() if ln.startswith("K31CHK|")]
            if r.returncode == 0 and lines:
                jd = json.loads(lines[-1].split("|", 1)[1])
                hw_errs = jd.get("hw_errs") or []
                if jd.get("w_job"):
                    saw_w_job.append(nm)
                node_rel_ok = bool(nid in rel_rec_ok and jd.get("img_ok"))
                ms = jd.get("missing") or []
                hw_ok = (len(hw_errs) == 0)
                st_n = "blocked" if not hw_ok else ("need_dist" if ms else "ready")
                results[nid] = {
                    "id": nid, "name": nm, "role": role, "idx": idx,
                    "ok": hw_ok, "hw_ok": hw_ok, "rel_ok": node_rel_ok,
                    "free_gb": jd.get("free_gb"),
                    "disk_free_gb": jd.get("disk_free_gb"),
                    "state": st_n,
                    "bytes": int(jd.get("bytes") or 0),
                    "have": jd.get("have") or [],
                    "missing": ms,
                    "s8_src": jd.get("s8_src") or [],
                    "s8_have_slices": jd.get("s8_have_slices") or {},
                    "s8_miss_slices": jd.get("s8_miss_slices") or {},
                    "place_need": bool(jd.get("place_need")),
                    "why": " / ".join(hw_errs),
                }
            else:
                err_tail = ((r.stderr or r.stdout or "").strip().splitlines() or [""])[-1][:80]
                why_s = f"SSH 応答なし ({err_tail})" if err_tail else "SSH 応答なし"
                results[nid] = {"id": nid, "name": nm, "role": role, "idx": idx, "ok": False, "hw_ok": False,
                                "rel_ok": False, "free_gb": None, "state": "unreachable", "bytes": 0,
                                "have": [], "missing": [], "place_need": False, "why": why_s}
        except Exception as ex:
            results[nid] = {"id": nid, "name": nm, "role": role, "idx": idx, "ok": False, "hw_ok": False,
                            "rel_ok": False, "free_gb": None, "state": "unreachable", "bytes": 0,
                            "have": [], "missing": [], "place_need": False, "why": f"SSH タイムアウト ({str(ex)[:60]})"}

    ths = [threading.Thread(target=probe_one, args=t, daemon=True) for t in targets]
    for th in ths:
        th.start()
    for th in ths:
        th.join(timeout=17)

    if saw_w_job or W_RUN.get("v"):
        msg = "ウェイト配布ジョブが実行中です"
        if msg not in errors:
            errors.append(msg)

    nodes_out = [results[nid] for nid, _, _ in targets if nid in results]
    for nid, role, idx in targets:
        if nid not in results:
            nodes_out.append({"id": nid, "name": N[nid]["name"], "role": role, "idx": idx, "ok": False, "hw_ok": False,
                              "rel_ok": False, "free_gb": None, "state": "unreachable", "bytes": 0,
                              "have": [], "missing": [], "place_need": False, "why": "SSH タイムアウト"})

    n_tot = len(nodes_out)
    n_rdy = sum(1 for x in nodes_out if x["state"] == "ready")
    n_need = sum(1 for x in nodes_out if x["state"] == "need_dist")
    n_blk = sum(1 for x in nodes_out if not x["hw_ok"])
    for x in nodes_out:
        if not x["hw_ok"]:
            errors.append(f"{x['name']}: {x['why']}")

    cat_miss = set() if is_s8 else {p for p in need_parts if (part_rec(p) or {}).get("state") != "verified"}
    node_miss = set() if is_s8 else {p for x in nodes_out for p in (x.get("missing") or []) if p in need_parts}
    missing_parts = [p for p in need_parts if p in (cat_miss | node_miss)]
    s8_miss_items = {m for x in nodes_out for m in (x.get("missing") or [])} if is_s8 else set()
    s8_dspark_need_ids = [x["id"] for x in nodes_out if is_s8 and "dspark" in (x.get("missing") or [])]
    s8_peer_plan = []
    extra_peer_src = set()
    if is_s8 and any(x.get("s8_miss_slices") for x in nodes_out):
        peer_have = {x["id"]: dict(x.get("s8_have_slices") or {}) for x in nodes_out}
        extra_peers = [nid for nid in tp_all if nid not in peer_have]
        if extra_peers:
            p_res = {}
            def probe_peer(pnid):
                p_addr = N[pnid]["addr"]
                p_cmd = (["ssh", "-F", ssh_cfg] if use_ssh_cfg else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6"]) + [p_addr, "python3 -B -c " + shlex.quote(_REMOTE_CHECK_PY)]
                try:
                    rp = subprocess.run(p_cmd, input=json.dumps({"hr": hr, "peer_probe_only": True}), capture_output=True, text=True, timeout=10)
                    lns = [ln for ln in (rp.stdout or "").splitlines() if ln.startswith("K31CHK|")]
                    if rp.returncode == 0 and lns:
                        p_res[pnid] = json.loads(lns[-1].split("|", 1)[1])
                except Exception:
                    pass
            p_ths = [threading.Thread(target=probe_peer, args=(pnid,), daemon=True) for pnid in extra_peers]
            for th in p_ths:
                th.start()
            for th in p_ths:
                th.join(timeout=12)
            for pnid, pjd in p_res.items():
                peer_have[pnid] = dict(pjd.get("s8_have_slices") or {})
                extra_peer_src.update(pjd.get("s8_src") or [])
        want_arq_tag = "arq-234" if efmt in ("exl3-2+arq", "exl3-1+2+arq") else "arq"
        still_unmet_tags = set()
        for x in nodes_out:
            dst_nid = x["id"]
            for sl_s, mtags in sorted((x.get("s8_miss_slices") or {}).items(), key=lambda kv: int(kv[0])):
                # Check if one peer holds all missing tags for slice sl_s, or pick per-tag peer donors
                rem_tags = list(mtags)
                by_src = {}
                for tg in list(rem_tags):
                    chk_tg = want_arq_tag if tg == "arq" else tg
                    donor = next((snid for snid in tp_all if snid != dst_nid and chk_tg in (peer_have.get(snid, {}).get(sl_s) or [])), None)
                    if donor is not None:
                        by_src.setdefault(donor, []).append(tg)
                        rem_tags.remove(tg)
                for donor, dtags in by_src.items():
                    s8_peer_plan.append({"dst": dst_nid, "src": donor, "sl": int(sl_s), "tags": dtags})
                still_unmet_tags.update(rem_tags)
        if "dspark" in s8_miss_items:
            still_unmet_tags.add("dspark")
        s8_unmet_items = still_unmet_tags
    else:
        s8_unmet_items = set(s8_miss_items)
    auto_mix = (vals.get("EXPERTS_MIX") or "").startswith("auto-mix-")
    place_copy_nodes = [x["name"] for x in nodes_out if x.get("place_need")]
    rel_need = [x["name"] for x in nodes_out if x["hw_ok"] and not x.get("rel_ok")]
    rel_need_ids = [x["id"] for x in nodes_out if x["hw_ok"] and not x.get("rel_ok")]

    # Check source/ base weights ONLY for items not satisfied by peer s8_cache transfer
    src_errs = []
    if is_s8 and (s8_unmet_items or missing_parts):
        inv = source_inventory(vals, force_remote=bool(force or for_start))
        nids_of = inv.get("nids_of") or {}
        wh = inv.get("where") or {}
        tp_set = set(tp_eff) if lay else set(tp)
        active_s8_src = {t for x in nodes_out for t in (x.get("s8_src") or [])}

        def check_s8_tp_src(has_any, holder_nids, holder_names, label):
            if not has_any:
                src_errs.append(f"{label} が保存ノードにありません")
            elif not (set(holder_nids) & tp_set):
                src_errs.append(f"{label} は保存ノード ({', '.join(holder_names)}) にありますが、選択中の TP ノードに含まれていません")

        if "ne" in s8_unmet_items:
            check_s8_tp_src(inv["orig"], nids_of.get("orig") or [], wh.get("orig") or [], "source/original/Kimi-K3.1-Pro/")
            ne_both_nids = [n for n in (nids_of.get("ne5") or []) if n in (nids_of.get("head6") or [])]
            ne_both_nms = [h for h in (wh.get("ne5") or []) if h in (wh.get("head6") or [])]
            if not inv["ne5"]:
                src_errs.append("source/ne-exl3-v3/ (EXL3 5bit) が保存ノードにありません")
            elif not inv["head6"]:
                src_errs.append("source/ne-exl3-v3/ (head EXL3 6bit) が保存ノードにありません")
            else:
                check_s8_tp_src(bool(ne_both_nids), ne_both_nids, ne_both_nms, "source/ne-exl3-v3/")
        if "x3" in s8_unmet_items and "x3" not in active_s8_src:
            check_s8_tp_src(inv["x3"], nids_of.get("x3") or [], wh.get("x3") or [], "source/exl3-3-v3/ (EXL3 3bit)")
        if "x1" in s8_unmet_items and "x1" not in active_s8_src:
            check_s8_tp_src(inv["x1"], nids_of.get("x1") or [], wh.get("x1") or [], "source/exl3-1-v3/ (EXL3 1bit)")
        if "x2" in s8_unmet_items and "x2" not in active_s8_src:
            check_s8_tp_src(inv["x2"], nids_of.get("x2") or [], wh.get("x2") or [], "source/exl3-2-v3/ (EXL3 2bit)")
        if "mx4" in s8_unmet_items:
            check_s8_tp_src(inv["orig_mx4"], nids_of.get("orig_mx4") or [], wh.get("orig_mx4") or [], "source/original/Kimi-K3.1-Pro/ (MXFP4)")
        if "arq" in s8_unmet_items:
            if efmt == "exl3-1+2+arq":
                if "k2r1" not in active_s8_src:
                    check_s8_tp_src(inv["arq_k2r1"], nids_of.get("arq_k2r1") or [], wh.get("arq_k2r1") or [], "source/ 内の ARQ 残差 (arq-k2r1)")
                if "k2r2" not in active_s8_src:
                    check_s8_tp_src(inv["arq_k2r2"], nids_of.get("arq_k2r2") or [], wh.get("arq_k2r2") or [], "source/ 内の ARQ 残差 (arq-k2r2)")
            elif "k2r2" not in active_s8_src:
                check_s8_tp_src(inv["arq_k2r2"] or inv["arq"], (nids_of.get("arq_k2r2") or nids_of.get("arq") or []),
                                (wh.get("arq_k2r2") or wh.get("arq") or []), "source/ 内の ARQ 残差 (arq-k2r2)")
        if "dspark" in (s8_unmet_items | set(missing_parts)) and not (inv["dspark"] or part_ok(eff_part_rec("dspark", vals))):
            src_errs.append("source/dspark/Kimi-K3.1-Pro-DSpark/ が保存ノードにありません")
    elif not is_s8 and missing_parts:
        source_inventory(vals, force_remote=bool(force or for_start))
        vparts = virtual_parts(vals)
        for p in missing_parts:
            if p not in vparts:
                src_errs.append(f"未配置ウェイト {p} の切り出し元ファイルが保存ノードの source/ にありません")

    can_auto = (len(src_errs) == 0)
    for se in src_errs:
        if se not in errors:
            errors.append(se)

    actions = []
    if rel_need:
        actions.append(f"エンジン本体コンテナ自動転送 ({len(rel_need)} 台: {', '.join(rel_need)})")
    if s8_peer_plan:
        actions.append(f"ピア s8_cache 自動集約 ({len(s8_peer_plan)} スライス · RoCE 200GbE 高速転送)")
    if s8_dspark_need_ids:
        actions.append(f"DSpark 自動転送 ({len(s8_dspark_need_ids)} 台)")
    rem_s8_slice = sorted(s8_unmet_items - {"dspark"})
    if missing_parts or rem_s8_slice:
        w_targets = missing_parts or rem_s8_slice
        actions.append(f"ウェイト切り出し・自動転送 ({', '.join(w_targets)})")
    if auto_mix:
        actions.append("3/4bit 初期割り当て表の自動作成")
    if place_copy_nodes and pl_name:
        actions.append(f"配置 {pl_name} の自動コピー ({len(place_copy_nodes)} 台)")

    ok = (len(errors) == 0)
    rel_note = f"（エンジン本体コンテナ未転送 {len(rel_need)} 台は起動時に自動転送）" if rel_need else ""
    dist_how = "ピアの s8_cache から RoCE 高速集約" if (s8_peer_plan and not rem_s8_slice) else "起動時に切り出して自動転送"
    if n_blk > 0:
        st = "blocked"
        bad_nms = ", ".join(f"{x['name']} ({x['why']})" for x in nodes_out if not x["hw_ok"])
        summ = f"ノード異常 {n_blk} 台: {bad_nms}"
    elif not can_auto:
        st = "missing_source"
        summ = f"未配置ノード {max(n_need, 1)} 台 — {'; '.join(src_errs)}"
    elif n_rdy == n_tot and not missing_parts and not s8_miss_items and n_tot > 0:
        st = "all_ready"
        extra_notes = []
        if auto_mix:
            extra_notes.append("初回起動時に 3/4bit 割り当て表を自動作成")
        if place_copy_nodes and pl_name:
            extra_notes.append(f"配置 {pl_name} を自動コピー")
        if rel_need:
            extra_notes.append(f"エンジン本体未転送 {len(rel_need)} 台を自動転送")
        note_s = f"（{'・'.join(extra_notes)}）" if extra_notes else ("（転送なしで即起動）" if ok else "")
        summ = f"指定 {n_tot} 台すべて接続・GPU・空きメモリ・NVMe 空き容量正常、ウェイト配置済み{note_s}"
    elif n_rdy == 0:
        st = "none_ready"
        summ = f"指定 {n_tot} 台の接続・GPU・空きメモリ・NVMe 空き容量正常 — ウェイト未配置（{dist_how}）{rel_note}"
    else:
        st = "partial"
        miss_nms = ", ".join(x["name"] for x in nodes_out if x["state"] == "need_dist") or ", ".join(missing_parts)
        summ = f"指定 {n_tot} 台の接続・GPU・空きメモリ・NVMe 空き容量正常 — {n_rdy} 台配置済み・追加転送 {max(n_need, len(missing_parts))} 台（{miss_nms}: {dist_how}）{rel_note}"

    c_why_out = cw or (errors[0] if errors else "")
    out = {
        "ok": ok, "errors": errors, "actions": actions,
        "state": st, "combo_ok": not bool(cw), "combo_why": c_why_out,
        "memory": mem, "rel_need": rel_need, "rel_need_ids": rel_need_ids,
        "missing_parts": missing_parts, "cat_miss": sorted(cat_miss), "node_miss": sorted(node_miss),
        "s8_peer_plan": s8_peer_plan, "s8_dspark_need_ids": s8_dspark_need_ids,
        "auto_mix": auto_mix,
        "total_nodes": n_tot, "ready_nodes": n_rdy, "need_dist_nodes": n_need, "blocked_nodes": n_blk,
        "can_auto_dist": can_auto, "checked_unix": int(time.time()), "summary": summ, "nodes": nodes_out,
    }
    DIST_CACHE.update(key=sig, t=time.time(), val=out)
    return out


def _push_release_stream(ver, node_ids, gen, on_line):
    """Automatically push the current release Docker container image to any selected nodes missing it at startup."""
    T = topo()
    head = T["nodes"][T["head"]]["addr"]
    hr = T["host_root"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ids_s = " ".join(map(str, node_ids))
    cmd = f"{shlex.quote(hr + '/bin/k31-install.sh')} push {shlex.quote(ver)} --nodes {shlex.quote(ids_s)}"
    set_xfer("push", f"k31:{ver}", None, f"コンテナ k31:{ver} を未転送ノードへ配信中",
             [{"from": T["head"], "to": int(nid), "via": "lan", "what": "image"} for nid in node_ids if int(nid) != T["head"]])
    p = subprocess.Popen(["ssh", "-n", "-F", ssh_cfg, head, cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, start_new_session=True)
    L.proc = p
    last_ln = ""
    for ln in p.stdout:
        if L.cancel or gen != L.gen:
            clear_xfer()
            kill_group(p, signal.SIGTERM)
            p.wait(timeout=15)
            L.proc = None
            return 130, "cancelled"
        s = ln.rstrip("\n").strip()
        if s:
            last_ln = s
            on_line("NOTE push: " + s)
    rc = p.wait()
    L.proc = None
    clear_xfer()
    return rc, last_ln


_S8_RECV_PY = r"""
import glob, hmac, os, socket, subprocess, sys
hr, bind_ip, tok, sl_s, tags_s = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
sl = int(sl_s)
tags = [t for t in tags_s.split(",") if t]
s8 = os.path.join(hr, "s8_cache")
os.makedirs(s8, exist_ok=True)
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind((bind_ip, 0))
srv.listen(1)
srv.settimeout(120)
print(f"PORT {srv.getsockname()[1]}", flush=True)
conn, _ = srv.accept()
srv.close()
conn.settimeout(600)
hdr = b""
while len(hdr) < 33:
    b = conn.recv(33 - len(hdr))
    if not b:
        sys.exit(2)
    hdr += b
if not hmac.compare_digest(hdr.decode("ascii", "replace").strip(), tok):
    sys.exit(3)
tar = subprocess.Popen(["tar", "-C", s8, "-xf", "-"], stdin=subprocess.PIPE)
got = 0
try:
    while True:
        buf = conn.recv(1 << 20)
        if not buf:
            break
        tar.stdin.write(buf)
        got += len(buf)
    tar.stdin.close()
except Exception:
    try:
        tar.kill()
    except Exception:
        pass
    sys.exit(4)
finally:
    conn.close()
if tar.wait() != 0:
    sys.exit(5)
for tg in tags:
    if tg in ("x1", "x2", "x3", "mx4"):
        if len(glob.glob(os.path.join(s8, f"s{sl}", tg, "L*.s8"))) < 92:
            sys.exit(6)
    elif tg == "arq":
        n_r2 = len(glob.glob(os.path.join(s8, f"s{sl}", "r2", "L*.s8")))
        n_k2r1 = len(glob.glob(os.path.join(s8, f"s{sl}", "k2r1", "L*.s8")))
        n_r1 = len(glob.glob(os.path.join(s8, f"s{sl}", "r1", "L*.s8")))
        if max(n_r2, n_k2r1, n_r1) < 92:
            sys.exit(7)
    elif tg == "ne":
        ne_d = os.path.join(s8, "ne")
        if not glob.glob(os.path.join(ne_d, f"index.tp{sl}.*.json")):
            sys.exit(8)
        with open(os.path.join(ne_d, f".ready.tp{sl}"), "w") as f:
            f.write("ready\n")
print(f"OK {got}", flush=True)
"""

_S8_SEND_PY = r"""
import glob, os, socket, subprocess, sys
hr, dst_ip, port_s, tok, sl_s, tags_s = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
sl = int(sl_s)
tags = [t for t in tags_s.split(",") if t]
s8 = os.path.join(hr, "s8_cache")
rels = []
if "ne" in tags:
    for rel in ("ne/index.latup.json", "ne/dsa", "ne/latup-all"):
        if os.path.exists(os.path.join(s8, rel)):
            rels.append(rel)
    for pat in (f"ne/index.tp{sl}.*.json", f"ne/head-exl3-K6/*tp{sl}*", f"ne/ne-even/*tp{sl}*", f"ne/ne-exl3-K5/*tp{sl}*", f"ne/*tp{sl}*.safetensors"):
        for p in sorted(glob.glob(os.path.join(s8, pat))):
            r = os.path.relpath(p, s8)
            if r not in rels:
                rels.append(r)
for tg in tags:
    if tg in ("x1", "x2", "x3", "mx4"):
        r = f"s{sl}/{tg}"
        if os.path.isdir(os.path.join(s8, r)):
            rels.append(r)
    elif tg == "arq":
        for sub in ("k2r1", "r2", "r1"):
            r = f"s{sl}/{sub}"
            if os.path.isdir(os.path.join(s8, r)):
                rels.append(r)
if not rels:
    sys.exit(2)
tot = 0
for r in rels:
    ap = os.path.join(s8, r)
    if os.path.isfile(ap):
        tot += os.path.getsize(ap)
    else:
        for root, _ds, fs in os.walk(ap):
            for fn in fs:
                try:
                    tot += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
print(f"TOTAL {tot}", flush=True)
cli = socket.create_connection((dst_ip, int(port_s)), timeout=30)
cli.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
cli.sendall((tok + "\n").encode("ascii"))
tar = subprocess.Popen(["tar", "-C", s8, "-cf", "-", *rels], stdout=subprocess.PIPE)
sent = 0
nxt = 1 << 30
try:
    while True:
        buf = tar.stdout.read(1 << 20)
        if not buf:
            break
        cli.sendall(buf)
        sent += len(buf)
        if sent >= nxt:
            print(f"PROG {sent} {tot}", flush=True)
            nxt = sent + (2 << 30)
    cli.shutdown(socket.SHUT_WR)
finally:
    cli.close()
if tar.wait() != 0:
    sys.exit(3)
print(f"DONE {sent} {tot}", flush=True)
"""


def _sync_s8_peers_roce(plan, gen, on_line):
    """Transfer missing Slice-8 shards directly between peer TP nodes over 200 GbE RoCE (TP_ADDR) in non-overlapping NVMe waves."""
    T = topo()
    N = T["nodes"]
    hr = T["host_root"]
    vals_cur = eff()
    tp_cur = tp_order(T)[:4] if _infer_tp_world_from_conf(vals_cur, T, tp_order(T)) == 4 else []
    rstate_sync = judge_tp4_fabric(tp_cur, vals_cur) if len(tp_cur) == 4 else None
    ring_facing = (rstate_sync or {}).get("facing_ip") or {}
    is_ring4_sync = bool(rstate_sync and rstate_sync.get("mode") == "ring4")
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-n", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    rem = list(plan)
    waves = []
    while rem:
        busy = set()
        wv = []
        nxt = []
        for it in rem:
            if it["src"] not in busy and it["dst"] not in busy:
                wv.append(it)
                busy.add(it["src"])
                busy.add(it["dst"])
            else:
                nxt.append(it)
        waves.append(wv)
        rem = nxt
    n_items = len(plan)
    done_items = 0
    for wi, wv in enumerate(waves, 1):
        if L.cancel or gen != L.gen:
            return 130
        desc = ", ".join(f"{N[it['src']]['name']}→{N[it['dst']]['name']}(s{it['sl']})" for it in wv)
        base_pct = 5 + int(85 * done_items / max(1, n_items))
        wv_edges = [{"from": it["src"], "to": it["dst"], "via": "roce", "what": f"s{it['sl']}:" + "+".join(it["tags"])} for it in wv]
        set_xfer("s8_peer", f"Wave {wi}/{len(waves)}", base_pct, f"ピア s8_cache 集約 Wave {wi}/{len(waves)}: {desc}", wv_edges)
        on_line(f"PROGRESS distribute {base_pct} 100 ピア s8_cache 集約 Wave {wi}/{len(waves)}: {desc}")
        procs = []
        errs = []
        prog_bytes = {}
        tot_bytes = {}
        plock = threading.Lock()

        def run_pair(it):
            src_id, dst_id, sl = it["src"], it["dst"], it["sl"]
            tags_s = ",".join(it["tags"])
            tok = os.urandom(16).hex()
            dst_ssh_ip = N[dst_id]["addr"]
            src_ssh_ip = N[src_id]["addr"]
            if is_ring4_sync:
                dst_roce_ip = ring_facing.get(f"{src_id}->{dst_id}") or dst_ssh_ip
            else:
                dst_roce_ip = (N[dst_id].get("tp") or {}).get("addr") or dst_ssh_ip
            pr = subprocess.Popen(ssh_base + [dst_ssh_ip, f"python3 -u -B -c {shlex.quote(_S8_RECV_PY)} {shlex.quote(hr)} {shlex.quote(dst_roce_ip)} {tok} {sl} {shlex.quote(tags_s)}"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            with plock:
                procs.append(pr)
            port = None
            for ln in pr.stdout:
                s = ln.strip()
                if s.startswith("PORT "):
                    port = int(s.split()[1])
                    break
            if not port:
                rc_r = pr.wait(timeout=15)
                errs.append(f"{N[dst_id]['name']} 受信待機失敗 (exit {rc_r})")
                return
            ps = subprocess.Popen(ssh_base + [src_ssh_ip, f"python3 -u -B -c {shlex.quote(_S8_SEND_PY)} {shlex.quote(hr)} {shlex.quote(dst_roce_ip)} {port} {tok} {sl} {shlex.quote(tags_s)}"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            with plock:
                procs.append(ps)
            key = (src_id, dst_id, sl)
            for ln in ps.stdout:
                s = ln.strip()
                if s.startswith("TOTAL "):
                    with plock:
                        tot_bytes[key] = max(1, int(s.split()[1]))
                elif s.startswith("PROG ") or s.startswith("DONE "):
                    pts = s.split()
                    with plock:
                        prog_bytes[key] = int(pts[1])
                        if len(pts) > 2:
                            tot_bytes[key] = max(1, int(pts[2]))
                        sb = sum(prog_bytes.values())
                        tb = max(1, sum(tot_bytes.values()))
                        w_frac = min(1.0, sb / tb)
                        pct = min(94, 5 + int(85 * (done_items + len(wv) * w_frac) / max(1, n_items)))
                    set_xfer("s8_peer", f"Wave {wi}/{len(waves)}", pct,
                             f"ピア s8_cache 集約 Wave {wi}/{len(waves)} ({sb / 1e9:.1f}/{tb / 1e9:.1f} GB): {desc}", wv_edges)
                    on_line(f"PROGRESS distribute {pct} 100 ピア s8_cache 集約 Wave {wi}/{len(waves)} ({sb / 1e9:.1f}/{tb / 1e9:.1f} GB): {desc}")
            rc_s = ps.wait(timeout=60)
            out_r = pr.stdout.read() or ""
            rc_r = pr.wait(timeout=60)
            if rc_s != 0 or rc_r != 0 or "OK " not in out_r:
                errs.append(f"{N[src_id]['name']}→{N[dst_id]['name']} s{sl} 失敗 (send={rc_s}, recv={rc_r})")

        ths = [threading.Thread(target=run_pair, args=(it,), daemon=True) for it in wv]
        for th in ths:
            th.start()
        while any(th.is_alive() for th in ths):
            if L.cancel or gen != L.gen:
                with plock:
                    for p in procs:
                        kill_group(p, signal.SIGTERM)
                return 130
            time.sleep(0.5)
        for th in ths:
            th.join()
        if errs:
            clear_xfer()
            on_line("FAILED ピア s8_cache 転送エラー: " + "; ".join(errs))
            return 1
        done_items += len(wv)
        on_line(f"NOTE s8_peer: Wave {wi}/{len(waves)} 完了 ({desc})")
    clear_xfer()
    return 0


def _sync_s8_dspark(dst_ids, gen, on_line, vals=None):
    """Distribute unsliced DSpark directory (4.2 GB) from head or any designated storage node to Slice-8 TP nodes missing it."""
    T = topo()
    N = T["nodes"]
    hr = T["host_root"]
    head_id = T["head"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    find_cmd = (
        f"for d in {shlex.quote(hr + '/weights/parts/dspark/dspark')} "
        f"{shlex.quote(hr + '/source/dspark/Kimi-K3.1-Pro-DSpark')} "
        f"{shlex.quote(hr + '/source/dspark')}; do "
        f"[ -f \"$d/model.safetensors\" ] && {{ echo \"$d\"; exit 0; }}; done; exit 1"
    )
    src_nid, src_dir = None, ""
    cand_nids = list(dict.fromkeys([head_id] + source_nodes_of(vals, T)))
    for snid in cand_nids:
        r_src = subprocess.run(ssh_base + ["-n", N[snid]["addr"], find_cmd], capture_output=True, text=True, timeout=15)
        d_found = (r_src.stdout or "").strip()
        if r_src.returncode == 0 and d_found:
            src_nid, src_dir = snid, d_found
            break
    if src_nid is None or not src_dir:
        on_line("FAILED 保存ノード上に DSpark の元ウェイトが見つかりません")
        return 1
    src_addr = N[src_nid]["addr"]
    src_nm = N[src_nid]["name"]
    dst_dir = hr + "/weights/parts/dspark/dspark"
    for i, nid in enumerate(dst_ids, 1):
        if L.cancel or gen != L.gen:
            clear_xfer()
            return 130
        nm = N[nid]["name"]
        on_line(f"PROGRESS distribute {94 + int(5 * i / max(1, len(dst_ids)))} 100 DSpark を {src_nm} から {nm} へ転送中...")
        if nid == src_nid and src_dir == dst_dir:
            continue
        set_xfer("dspark", "DSpark", int(round(100 * (i - 0.5) / max(1, len(dst_ids)))),
                 f"DSpark を {src_nm} → {nm} へ転送中 ({i}/{len(dst_ids)})",
                 [{"from": src_nid, "to": nid, "via": "roce", "what": "DSpark (4.7 GB)"}])
        p1 = subprocess.Popen(ssh_base + ["-n", src_addr, f"tar -C {shlex.quote(src_dir)} -cf - ."], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(ssh_base + [N[nid]["addr"], f"mkdir -p {shlex.quote(dst_dir)} && tar -C {shlex.quote(dst_dir)} -xf - && test -f {shlex.quote(dst_dir + '/model.safetensors')}"],
                              stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p1.stdout.close()
        out2 = p2.communicate()[0]
        rc1 = p1.wait()
        if rc1 != 0 or p2.returncode != 0:
            clear_xfer()
            on_line(f"FAILED DSpark の {nm} への転送に失敗: {(out2 or '').strip()[:160]}")
            return 1
    clear_xfer()
    return 0


def _sync_maps_to_head(vals, T):
    """Collect any source/maps/*.bin (~83 KB each) from designated peer storage nodes onto head so all nodes share maps."""
    head_id = T["head"]
    N = T["nodes"]
    hr = T["host_root"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    head_addr = N[head_id]["addr"]
    for snid in source_nodes_of(vals, T):
        if snid == head_id:
            continue
        p1 = subprocess.Popen(ssh_base + ["-n", N[snid]["addr"], f"[ -d {shlex.quote(hr + '/source/maps')} ] && tar -C {shlex.quote(hr + '/source/maps')} -cf - . || true"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        b = p1.communicate()[0]
        p1.wait()
        if b:
            subprocess.run(ssh_base + [head_addr, f"mkdir -p {shlex.quote(hr + '/source/maps')} && tar -C {shlex.quote(hr + '/source/maps')} --keep-old-files -xf - 2>/dev/null || tar -C {shlex.quote(hr + '/source/maps')} -xf -"],
                           input=b, capture_output=True, timeout=30)


def _prepare_remote_w_node(run_nid, T, on_line):
    """Prepare a non-head storage node to run k31_weights.py --local-node <run_nid> (sync conf, panel, maps, catalog)."""
    head_id = T["head"]
    if int(run_nid) == int(head_id):
        return 0
    N = T["nodes"]
    hr = T["host_root"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    head_addr = N[head_id]["addr"]
    dst_addr = N[run_nid]["addr"]
    mk_cmd = (
        f"([ -d /run/k31 ] || sudo -n install -d -o $(id -u) -g $(id -g) -m 0755 /run/k31 2>/dev/null || true) && "
        f"mkdir -p {shlex.quote(hr + '/source/maps')} {shlex.quote(hr + '/weights/catalog')} "
        f"{shlex.quote(hr + '/weights/sources')} {shlex.quote(hr + '/weights/combos')} "
        f"{shlex.quote(hr + '/weights/mixes')} {shlex.quote(hr + '/weights/jobs')} "
        f"{shlex.quote(hr + '/conf')} {shlex.quote(hr + '/panel')}"
    )
    r0 = subprocess.run(ssh_base + ["-n", dst_addr, mk_cmd], capture_output=True, text=True, timeout=20)
    if r0.returncode != 0:
        on_line(f"FAILED 保存ノード {N[run_nid]['name']} の作業ディレクトリ準備に失敗")
        return 1
    pack_cmd = (
        f"cd {shlex.quote(hr)} && tar -cf - "
        f"conf panel "
        f"$([ -d source/maps ] && echo source/maps) "
        f"$([ -d weights/catalog ] && echo weights/catalog) "
        f"$([ -d weights/combos ] && echo weights/combos) "
        f"$([ -d weights/mixes ] && echo weights/mixes)"
    )
    p1 = subprocess.Popen(ssh_base + ["-n", head_addr, pack_cmd], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(ssh_base + [dst_addr, f"tar -C {shlex.quote(hr)} -xf -"], stdin=p1.stdout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    p1.stdout.close()
    p2.communicate()
    if p1.wait() != 0 or p2.returncode != 0:
        on_line(f"FAILED 保存ノード {N[run_nid]['name']} への設定・マップ同期に失敗")
        return 1
    rc_a, out_a = w_quick(["source", "auto"], 1800, nid=run_nid)
    if rc_a != 0:
        on_line(f"FAILED 保存ノード {N[run_nid]['name']} の source/ 登録に失敗: " + (out_a.splitlines()[-1] if out_a else f"exit {rc_a}"))
        return 1
    return 0


def _pull_remote_w_catalog(run_nid, T, on_line):
    """Pull updated weights/{catalog,combos,mixes,jobs} metadata back from a non-head storage node to head."""
    head_id = T["head"]
    if int(run_nid) == int(head_id):
        return 0
    N = T["nodes"]
    hr = T["host_root"]
    ssh_cfg = os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config"))
    ssh_base = ["ssh", "-F", ssh_cfg] if os.path.isfile(ssh_cfg) else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    pack_cmd = (
        f"cd {shlex.quote(hr)} && tar -cf - "
        f"$([ -d weights/catalog ] && echo weights/catalog) "
        f"$([ -d weights/combos ] && echo weights/combos) "
        f"$([ -d weights/mixes ] && echo weights/mixes) "
        f"$([ -d weights/jobs ] && echo weights/jobs)"
    )
    p1 = subprocess.Popen(ssh_base + ["-n", N[run_nid]["addr"], pack_cmd], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(ssh_base + [N[head_id]["addr"], f"tar -C {shlex.quote(hr)} -xf -"], stdin=p1.stdout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    p1.stdout.close()
    p2.communicate()
    if p1.wait() != 0 or p2.returncode != 0:
        on_line(f"FAILED 保存ノード {N[run_nid]['name']} から head へのカタログ同期に失敗")
        return 1
    return 0


def ensure_distributed(vals, gen, on_line):
    """Execute the exact unified pre-launch check (`dist_check`), then if `ok`, auto-push any missing engine
    container (`k31:<RELEASE>`) and slice/copy any missing weights from peer `s8_cache/` or `source/` before `k31ctl.sh up` runs."""
    on_line("PHASE check")
    on_line("PROGRESS check 1 3 起動前チェックを実行中...")
    dc = dist_check(vals, force=True, for_start=True)
    if not dc["ok"]:
        on_line("FAILED " + " / ".join(dc["errors"]))
        return 1
    T = topo()
    hr = T["host_root"]
    tp_all = tp_order(T)
    tp_w = _infer_tp_world_from_conf(vals, T, tp_all)
    tp = tp_all[:4] if tp_w == 4 else tp_all
    sel_pens = _infer_pendants_from_conf(vals, T, tp_all)
    sel_all = sorted(set(tp) | set(sel_pens))
    need = chosen_parts(vals)
    miss_rel_ids = list(dc.get("rel_need_ids") or [])
    missing = list(dc.get("missing_parts") or [])
    cat_miss = set(dc.get("cat_miss") or [])
    node_miss = set(dc.get("node_miss") or [])
    s8_peer_plan = list(dc.get("s8_peer_plan") or [])
    s8_dspark_ids = list(dc.get("s8_dspark_need_ids") or [])
    auto_mix = bool(dc.get("auto_mix"))
    if not miss_rel_ids and not missing and not auto_mix and not s8_peer_plan and not s8_dspark_ids:
        on_line(f"PROGRESS check 3 3 指定 {dc['total_nodes']} 台チェック完了・ウェイト配置済み（転送なし）")
        return 0
    on_line("PROGRESS check 3 3 チェック完了 — 未転送のノード・ウェイトを自動準備します")
    on_line("PHASE distribute")
    if miss_rel_ids:
        miss_nms = ", ".join(node_name(n) for n in miss_rel_ids)
        on_line(f"PROGRESS distribute 1 100 エンジン本体コンテナを {miss_nms} へ自動転送中...")
        rc_p, tail_p = _push_release_stream(vals["RELEASE"], miss_rel_ids, gen, on_line)
        DIST_CACHE["key"] = None
        SYSMAP_CACHE["key"] = None
        FLEET_SLICE_CACHE["t"] = 0.0
        if rc_p != 0:
            if not L.cancel:
                on_line(f"FAILED エンジン本体コンテナの転送に失敗 ({miss_nms}): {tail_p or ('exit ' + str(rc_p))}")
            return rc_p
        rec2 = release_read(vals["RELEASE"]) or {}
        still_rel = [node_name(n) for n in sel_all if ((rec2.get("nodes") or {}).get(str(n)) or {}).get("state") != "ok"]
        if still_rel:
            on_line(f"FAILED エンジン本体コンテナの照合が完了しませんでした: {', '.join(still_rel)}")
            return 1
    if s8_peer_plan:
        rc_s8 = _sync_s8_peers_roce(s8_peer_plan, gen, on_line)
        DIST_CACHE["key"] = None
        SYSMAP_CACHE["key"] = None
        FLEET_SLICE_CACHE["t"] = 0.0
        SRC_INV_CACHE["key"] = None
        if rc_s8 != 0:
            return rc_s8
    if s8_dspark_ids:
        rc_ds = _sync_s8_dspark(s8_dspark_ids, gen, on_line, vals=vals)
        DIST_CACHE["key"] = None
        SYSMAP_CACHE["key"] = None
        FLEET_SLICE_CACHE["t"] = 0.0
        if rc_ds != 0:
            return rc_ds
    if not missing and not auto_mix:
        on_line("PROGRESS distribute 100 100 完了")
        return 0
    for p in sorted(node_miss - cat_miss):
        w_quick(["verify", p, "--quick"], 180)
        PARTS_CACHE.clear()
    on_line(f"PROGRESS distribute 5 100 未配置のウェイト ({', '.join(missing or [vals.get('EXPERTS_MIX', '')])}) を切り出し・転送中...")
    _sync_maps_to_head(vals, T)
    xr0 = eff_part_rec(vals.get("EXPERTS") or "", vals) or {}
    xm0 = xr0.get("map") or {}
    if xm0.get("is_auto") and xm0.get("_raw"):
        rel_mp = f"maps/{xm0['source']}.bin"
        host_mp = os.path.join(DATA, "source", rel_mp)
        if not os.path.exists(host_mp):
            b64 = base64.b64encode(xm0["_raw"]).decode()
            rc_m = w_ssh(f"mkdir -p {shlex.quote(hr + '/source/maps')} && printf '%s' {shlex.quote(b64)} | base64 -d > {shlex.quote(hr + '/source/' + rel_mp)}", 30).returncode
            if rc_m != 0:
                on_line(f"FAILED 自動マップ {rel_mp} の書き出しに失敗")
                return 1
            SRC_INV_CACHE["key"] = None
    # Ensure head's source/ folders and maps are registered in weights/sources/
    if any(not f["source"] for f in w_scan()["folders"]) or xm0.get("is_auto"):
        on_line("PROGRESS distribute 2 100 source/ のベースウェイト・マップを登録中...")
        rc, out = w_quick(["source", "auto"], 1800)
        SRC_INV_CACHE["key"] = None
        if rc != 0:
            on_line("FAILED source/ の登録に失敗: " + (out.splitlines()[-1] if out else f"exit {rc}"))
            return 1
    inv_now = source_inventory(vals, force_remote=True)
    node_of = inv_now.get("node_of") or {}
    head_id = T["head"]
    miss_tp = [p for p in ("base", "ne5", "head6", "dspark") if p in missing]
    tp_part_tag = {"base": "orig", "ne5": "ne5", "head6": "head6", "dspark": "dspark"}
    ex_fmt_tag = {"mxfp4": "orig_mx4", "exl3-3": "x3", "arq": "arq"}
    tp_by_node = {}
    for p in miss_tp:
        sn = int(node_of.get(tp_part_tag[p], head_id))
        tp_by_node.setdefault(sn, []).append(p)
    ms = vals.get("EXPERTS_MIX") or ""
    if ms.startswith("auto-mix-"):
        aid = xm0.get("aid") or ms[len("auto-mix-"):]
        mx_part = f"experts-mxfp4-{aid}"
    else:
        mx_part = (mix_rec(ms) or {}).get("mx") if ms else ""
    ex_order = [p for p in (vals.get("EXPERTS") or "", mx_part or "", vals.get("EXPERTS_ARQ") or "") if p and p not in ("experts-s8-tp8", "experts-s8-tp4") and p in missing]
    miss_ex = list(dict.fromkeys(ex_order))
    npex0 = int(xm0.get("n_pex") or 0)
    tp_gb, pen_gb = MIX_BUDGET_BY_NPEX.get(npex0, ("8.7", "3.0"))
    cmds = []   # [(run_nid, args_list)]
    if miss_ex:
        recs = [eff_part_rec(p, vals) or {} for p in miss_ex]
        msrcs = [(r.get("map") or {}).get("source") for r in recs]
        fmts = [r.get("format") for r in recs]
        if any(not m for m in msrcs):
            on_line(f"FAILED expert マップが source/maps/ に登録されていません ({', '.join(miss_ex)})")
            return 1
        ex_nodes = [int(node_of.get(ex_fmt_tag.get(fmt, "orig"), head_id)) for fmt in fmts]
        if len(set(msrcs)) == 1 and len(set(ex_nodes)) == 1 and set(fmts) == {"exl3-3", "mxfp4"}:
            sn = ex_nodes[0]
            own_tp = tp_by_node.pop(sn, [])
            for onid, ops in tp_by_node.items():
                cmds.append((onid, ["make", ",".join(ops)]))
            cmds.append((sn, ["make", ",".join(own_tp + ["experts"]), "--map", msrcs[0], "--format", "exl3-3+mxfp4",
                              "--tp-gb", tp_gb, "--pendant-gb", pen_gb]))
        elif len(set(msrcs)) == 1 and len(set(ex_nodes)) == 1 and set(fmts) == {"exl3-3", "arq"}:
            sn = ex_nodes[0]
            own_tp = tp_by_node.pop(sn, [])
            for onid, ops in tp_by_node.items():
                cmds.append((onid, ["make", ",".join(ops)]))
            cmds.append((sn, ["make", ",".join(own_tp + ["experts"]), "--map", msrcs[0], "--format", "exl3-3+arq"]))
        elif len(miss_ex) == 1:
            sn = ex_nodes[0]
            own_tp = tp_by_node.pop(sn, [])
            for onid, ops in tp_by_node.items():
                cmds.append((onid, ["make", ",".join(ops)]))
            cmds.append((sn, ["make", ",".join(own_tp + ["experts"]), "--map", msrcs[0], "--format", fmts[0]]))
        else:
            for msrc, fmt, sn in zip(msrcs, fmts, ex_nodes):
                own_tp = tp_by_node.pop(sn, [])
                cmds.append((sn, ["make", ",".join(own_tp + ["experts"]), "--map", msrc, "--format", fmt]))
            for onid, ops in tp_by_node.items():
                cmds.append((onid, ["make", ",".join(ops)]))
    elif miss_tp:
        for onid, ops in tp_by_node.items():
            cmds.append((onid, ["make", ",".join(ops)]))
    # If EXL3-3 and MXFP4 were sliced separately (e.g. from different storage nodes) or already verified, create combo on head:
    if auto_mix and not any("--format" in c and "exl3-3+mxfp4" in c for _, c in cmds):
        aid = xm0.get("aid") or ms[len("auto-mix-"):]
        b_nm, m_nm = f"experts-exl3-3-{aid}", f"experts-mxfp4-{aid}"
        cmds.append((head_id, ["combo", "make", "--base", b_nm, "--mx", m_nm, "--label", f"Pen{npex0} EXL3-3/4",
                               "--tp-gb", tp_gb, "--pendant-gb", pen_gb]))
    prepped_nids = set()
    for idx, (run_nid, args) in enumerate(cmds, 1):
        if run_nid != head_id and run_nid not in prepped_nids:
            on_line(f"PROGRESS distribute 4 100 保存ノード {T['nodes'][run_nid]['name']} の切り出し環境を同期中...")
            if _prepare_remote_w_node(run_nid, T, on_line) != 0:
                return 1
            prepped_nids.add(run_nid)
        rc, tail = _run_w_ssh_stream(args, gen, on_line, idx, len(cmds), run_nid=run_nid)
        if rc != 0:
            if not L.cancel:
                on_line(f"FAILED 初回ウェイト分配に失敗 ({T['nodes'][run_nid]['name']}): {tail or ('exit ' + str(rc))}")
            return rc
        if run_nid != head_id:
            if _pull_remote_w_catalog(run_nid, T, on_line) != 0:
                return 1
            PARTS_CACHE.clear()
    PARTS_CACHE.clear()
    MIX_CACHE.clear()
    SRC_INV_CACHE["key"] = None
    DIST_CACHE["key"] = None
    if auto_mix:
        aid = xm0.get("aid") or ms[len("auto-mix-"):]
        b_nm, m_nm = f"experts-exl3-3-{aid}", f"experts-mxfp4-{aid}"
        cid = "combo-" + hashlib.sha256(f"{b_nm}|{m_nm}".encode()).hexdigest()[:8]
        crec = w_json(os.path.join(W_DIR, "combos", f"{cid}.json")) or {}
        real_mix = crec.get("first") or next((x["name"] for x in mixes_list() if x.get("base") == b_nm and x.get("mx") == m_nm), "")
        if not real_mix:
            on_line("FAILED 3/4bit 初期割り当てテーブルの生成を確認できませんでした")
            return 1
        vals["EXPERTS_MIX"] = real_mix
        with L.lock:
            if L.start_conf is not None:
                L.start_conf["EXPERTS_MIX"] = real_mix
        try:
            conf_write({"EXPERTS_MIX": real_mix})
        except Exception:
            pass
    still = [p for p in need if (part_rec(p) or {}).get("state") != "verified"]
    if still:
        on_line(f"FAILED 分配後も未検証の部品があります: {', '.join(still)}")
        return 1
    on_line("PROGRESS distribute 100 100 完了")
    return 0


def run_start(gen):
    vals, _ = conf_read()
    with L.lock:
        if gen != L.gen:
            return
        L.start_conf, L.progress, L.layers, L.phase_t, L.log_lines, L.error, L.warn = dict(vals), {}, {}, {}, [], "", ""
        L.started = time.time()

    def on_line(line):
        if gen != L.gen:
            return
        w = line.split(" ", 1)
        if w[0] == "RUN" and len(w) > 1:
            L.run = w[1].split()[0]
        if w[0] == "LAYERS":      # every 2 s while the Pendant read: kept for the panel, not in the start's lines
            p = line.split()
            if len(p) >= 3 and all(x.isdigit() for x in p[2:]):
                L.layers[p[1]] = [int(x) for x in p[2:]]
            return
        L.log_lines = (L.log_lines + [line])[-200:]
        if w[0] == "PHASE" and len(w) > 1:
            ph_nm = w[1].strip()
            if ph_nm == "check" and "distribute" in L.phase_t:
                return
            L.phase = ph_nm
            L.phase_t.setdefault(L.phase, time.time())
        elif w[0] == "PROGRESS":
            p = line.split(" ", 4)
            if len(p) >= 4 and p[2].isdigit() and p[3].isdigit():
                L.progress[p[1]] = {"done": int(p[2]), "total": int(p[3]), "text": p[4] if len(p) > 4 else ""}
        elif w[0] == "FAILED":
            L.error = w[1] if len(w) > 1 else "failed"
        elif line.startswith("NOTE free memory in blocks of 2 MB or more:"):      # kept for the panel (memblk)
            memblk_take(line)
        elif w[0] == "NODE" and " ng " in line:
            L.error = (L.error + "; " if L.error else "") + line[5:]
    try:
        rc = ensure_distributed(vals, gen, on_line)
        if rc == 0 and not L.cancel and gen == L.gen:
            rc = ctl("up", on_line, timeout=5 * 3600, own=True)
    except Exception as e:
        rc = 1
        if gen == L.gen:
            L.error = f"k31ctl.sh: {e}"
    with L.lock:
        if gen != L.gen:      # (B05) a newer start or stop owns the state now
            return
        L.proc = None
        try:
            if rc == 0 and not L.cancel:
                L.state, L.phase = "running", "ready"
                ph = {}
                ks = sorted(L.phase_t.items(), key=lambda x: x[1])
                for i, (p, t) in enumerate(ks):
                    ph[p] = round((ks[i + 1][1] if i + 1 < len(ks) else time.time()) - t, 1)
                save_json("last-start.json", {"unix": int(time.time()), "total": round(time.time() - L.started, 1), "phases": ph})
                try:
                    lay = layout_of(L.start_conf)
                except ValueError as ex:
                    lay = {"error": str(ex)}
                # what it started and how: the parts, nodes, switches; the NOTE lines (the memory
                # in 2 MB blocks: a slow start can be read afterwards)
                save_json("start-conf.json", {"unix": int(time.time()), "conf": L.start_conf, "run": L.run, "layout": lay,
                                              "set": set_of(L.start_conf), "env_warn": weight_overrides(L.start_conf),
                                              "notes": [x for x in L.log_lines if x.startswith("NOTE ")][-20:]})
                write_weights(L.start_conf, lay)
                log(f"started in {time.time() - L.started:.0f} s")
            else:
                L.state = "stopped" if L.cancel else "failed"
                L.error = L.error or "the start failed (k31ctl.sh exit %s)" % rc
                log("start failed:", L.error)
                if not L.cancel and conf_read()[0]["DUMP_ON_FAIL"]:      # the logs stay in RAM after the stop
                    dump_async("start", L.error[:200])
        except Exception as e:      # a record not written does not leave the state half way
            log("after the start:", e)
        finally:
            clear_xfer()
            L.cancel = False


def write_weights(c, lay):
    """<panel dir>/weights.json, the front's GET /v1/launch/weights ([ WEIGHTS ]): what this start loaded (its parts)"""
    fmt = (lay or {}).get("format") or ""
    tp_w = len((lay or {}).get("tp") or []) or 8
    is_s8 = (fmt == "s8")
    efmt = _infer_efmt_from_conf(c) if is_s8 else ""
    exp_fmt = ("EXL3-1/2/3/4 (ARQ)" if efmt == "exl3-1+2+arq"
               else ("EXL3-2/3/4 (ARQ)" if efmt == "exl3-2+arq"
                     else ("EXL3-2" if efmt == "exl3-2"
                           else ("EXL3-3+MXFP4" if efmt == "exl3-3+mxfp4"
                                 else ("EXL3-3" if efmt == "exl3-3" else fmt.upper())))))
    d = c["PANEL_DIR"]
    path = data_path(d)
    w = {"format": "k31-weights", "version": 2, "written_unix": int(time.time()), "written_by": "k31_launcher.py (the start's parts)",
         "checkpoint": "Kimi-K3.1-Pro",
         "tp_world": tp_w,
         "promo": promo_info_of(c),
         "expert": {"format": exp_fmt, "part": c.get("EXPERTS"), "map": (lay or {}).get("aid"), "pendant": (lay or {}).get("n_pex"),
                    "tp_world": tp_w,
                    **({"s8_mode": efmt, "live": bool(c.get("LIVE_MIX", 1))} if is_s8 else {}),
                    **({"mix": {"name": lay["mix"], "mx_part": lay["xpart2"], "n_mx": lay["n_mx"], "format": "MXFP4",
                                "live": bool(c.get("LIVE_MIX", 1)),
                                "source": (mix_rec(lay["mix"]) or {}).get("source")}} if (lay or {}).get("mix") else {}),
                    **({"arq": {"part": lay["arq"], "format": "ARQ"}} if (lay or {}).get("arq") else {})},
         "non_expert": {"format": "EXL3-5" if (is_s8 or c["NON_EXPERT"] == "exl3-5") else "BF16"},
         "head": {"format": "EXL3-6" if (is_s8 or c["HEAD"] == "exl3-6") else "BF16"},
         **({"drafter": {"name": "DSpark"}} if c["DSPARK"] else {})}
    try:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "weights.json.tmp"), "w") as f:
            json.dump(w, f, ensure_ascii=False, indent=1)
        os.replace(os.path.join(path, "weights.json.tmp"), os.path.join(path, "weights.json"))
    except OSError as e:
        log("weights.json:", e)


def run_stop(then_start=False, why=""):
    """stop (after the start it aborts, if any, has ended); the state from what k31ctl.sh confirmed (B04): failed when a
    node did not answer or a container is left, and then no restart. why: the memory watch's reason, kept as the error"""
    th = L.start_th
    if th is not None and th is not threading.current_thread():
        th.join(timeout=900)
    lines = []

    def on_line(line):
        L.log_lines = (L.log_lines + [line])[-200:]
        lines.append(line)
    # nothing saved before the stop (was
    # the run's expert counts to <panel dir>/usage/ at every stop: start checks and benchmarks went into the learning data)
    try:
        rc = ctl("down", on_line, timeout=300)
    except Exception as e:
        rc, lines = 1, lines + [f"FAILED stop: {e}"]
    with L.lock:
        L.start_conf = None
        L.phase = ""
        L.left, L.left_err = [], False
        fails = [x[7:] for x in lines if x.startswith("FAILED ")]
        if rc == 0:
            L.state = "failed" if why else "stopped"
            L.error = why
            MEMBLK["want"] = not then_start      # the memory check after a stop (not before a restart: its start measures)
            log("stopped" + (f" ({why})" if why else ""))
        else:
            L.state = "failed"
            L.error = "; ".join(([why] if why else []) + (fails or [f"停止を確かめられない (k31ctl.sh exit {rc})"]))
            log("stop not confirmed:", L.error)
        go = then_start and rc == 0 and not why
        if go:
            L.gen += 1
            gen = L.gen
            L.state, L.phase, L.restart = "starting", "check", True
            L.start_th = threading.current_thread()
    if go:
        run_start(gen)
    L.restart = False


def begin(kind, why=""):
    wj = w_running() if kind == "start" else None      # no start while the weights job runs (its lock
    with L.lock:                                      # would refuse it in k31ctl.sh anyway, as a failed start)
        if kind == "start":
            if L.state not in ("stopped", "failed"):
                return 409, {"error": {"message": f"not stopped ({L.state})"}}
            if wj:
                return 409, {"error": {"message": "ウェイト配布中"}}
            if links_bw_running():
                return 409, {"error": {"message": "帯域の測定中"}}
            L.gen += 1
            L.state, L.phase, L.error, L.cancel = "starting", "check", "", False
            L.left, L.left_err, L.run = [], False, ""
            L.start_th = threading.Thread(target=run_start, args=(L.gen,), daemon=True)
            L.start_th.start()
            return 200, {"state": "starting"}
        if kind == "stop":
            if L.state == "starting":      # abort a start (including PHASE distribute): its trap stops what it started, then a stop checks
                L.cancel = True
                if L.proc is not None:
                    kill_group(L.proc)
                L.state = "stopping"
                threading.Thread(target=run_stop, args=(False, why), daemon=True).start()
                return 200, {"state": "stopping"}
            if L.state not in ("running", "failed"):
                return 409, {"error": {"message": f"not running ({L.state})"}}
            L.state, L.phase = "stopping", ""
            threading.Thread(target=run_stop, args=(False, why), daemon=True).start()
            return 200, {"state": "stopping"}
        if kind == "restart":
            if L.state != "running":
                return 409, {"error": {"message": f"not running ({L.state})"}}
            L.state, L.restart = "stopping", True
            threading.Thread(target=run_stop, args=(True,), daemon=True).start()
            return 202, {"state": "stopping", "restart": True}
    return 404, {"error": {"message": "unknown"}}


# ------------------------------------------------------------------------------------------------- the inference check
# Expert Atlas's: records of random numbers, about 1,000
# tokens, one of them asked: the right answer can only come from reading this prompt; the reply must end by itself
ICHECK_ROWS, ICHECK_MAX_TOKENS, ICHECK_WAIT = 66, 1200, 600


def icheck_request(model):
    boxes = random.sample(range(100000, 1000000), ICHECK_ROWS)
    asked = random.randrange(ICHECK_ROWS)
    name = lambda i: f"{chr(65 + i % 26)}{i}"
    doc = "\n".join(f"Record {i}: warehouse {name(i)} holds {n} boxes." for i, n in enumerate(boxes))
    ask = f"{doc}\nHow many boxes does warehouse {name(asked)} hold? Answer with the number only."
    return {"model": model, "messages": [{"role": "user", "content": ask}], "max_tokens": ICHECK_MAX_TOKENS, "temperature": 0.6}, str(boxes[asked])


def run_icheck(started):
    t = time.time()
    why, prompt, reply = "", 0, 0
    try:
        body, want = icheck_request(conf_read()[0]["NAME"])
        st, j = front_req("POST", "/v1/chat/completions", body, timeout=ICHECK_WAIT)
        if st != 200:
            why = f"窓口の答え {st}"
        else:
            ch = j["choices"][0]
            text = ch["message"].get("content") or ""
            u = j.get("usage") or {}
            prompt, reply = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
            if ch.get("finish_reason") != "stop":
                why = f"答えが終わっていない ({ch.get('finish_reason')}, {reply} token)"
            elif not re.search(rf"(?<!\d){want}(?!\d)", text.replace(",", "")):
                why = f"答えが違う: {text[:80]!r}（正しくは {want}）"
    except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException) as e:
        why = f"窓口が答えない ({e})"
    ms = int((time.time() - t) * 1000)
    with L.icheck_lock:
        L.icheck = {"state": "done", "started": started, "ended_unix": int(time.time()), "ok": not why, "why": why, "ms": ms,
                    "prompt_tokens": prompt, "completion_tokens": reply}
    log(f"inference check: {'ok' if not why else 'NG: ' + why} ({prompt} + {reply} tokens, {ms / 1000:.1f} s)")


def icheck_begin():
    with L.lock:
        if L.state != "running":
            return 409, {"error": {"message": "エンジンが動いていない"}}
    with L.icheck_lock:
        if L.icheck.get("state") == "checking":
            return 409, {"error": {"message": "正常性確認を実行中"}}
        L.icheck = {"state": "checking", "started": L.started, "started_unix": int(time.time())}
    threading.Thread(target=run_icheck, args=(L.started,), daemon=True).start()
    return 202, {"state": "checking"}


def icheck_view():
    with L.icheck_lock:
        v = dict(L.icheck)
    if v.get("state") != "idle" and (v.get("started") != L.started or L.state != "running"):
        v = {"state": "idle"}      # the check of another start (or the engine stopped)
    v.pop("started", None)
    return v


# ------------------------------------------------------------------------------------------------- links (接続)
# The fleet's cables:
# a GB10 shows each CX7 port pN as two halves on two PCIe paths (rocep1s0fN / enp1s0fNnpN and roceP2p1s0fN /
# enP2p1s0fNnpN, one phys_port_name). The NET: each TP node's ports that carry an address and are not its Pendant's
# (today p1, 100 Gb/s); a Pendant link: the TP node's p0 ⇔ the Pendant node's p0 (200 Gb/s).
# Light check (any time, ~3 s): each half's carrier, speed, address, RDMA state, RoCE v2 IPv4 GID;
# ping on both halves (the NET: each node to the next in rank order; a Pendant link: the TP node to the Pendant end), and
# the node that answers at the Pendant end (its MAC against the Pendant nodes'). Bandwidth (stopped only, ~15 s): ib_write_bw on both
# halves of a cable at once, summed: the NET ring (each node to the next), then the Pendant links
LINKS = {"state": "idle"}
LINKS_LOCK = threading.Lock()
# in the package: the launcher's own key, known hosts and sockets (K31_SSH_CONFIG =
# DATA/conf/ssh/config, written by k31-install.sh), the same file k31ctl.sh uses; by hand the user's own ssh
SSH_CONFIG = os.environ.get("K31_SSH_CONFIG") or ""
SSHO = (["-n", "-F", SSH_CONFIG] if SSH_CONFIG else
        ["-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
         "-o", "ControlMaster=auto", "-o", f"ControlPath={HOME}/.ssh/k31ctl-%C", "-o", "ControlPersist=60"])
PROBE = r"""for pt in 0 1; do for h in 0 1; do
  if [ $h = 0 ]; then ifn=enp1s0f${pt}np${pt}; dev=rocep1s0f${pt}; else ifn=enP2p1s0f${pt}np${pt}; dev=roceP2p1s0f${pt}; fi
  car=$(cat /sys/class/net/$ifn/carrier 2>/dev/null || echo 0); sp=$(cat /sys/class/net/$ifn/speed 2>/dev/null || echo -1)
  addr=$(ip -4 -o addr show dev $ifn 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
  mac=$(cat /sys/class/net/$ifn/address 2>/dev/null); st=$(cat /sys/class/infiniband/$dev/ports/1/state 2>/dev/null | awk '{print $2}')
  gid=; for g in /sys/class/infiniband/$dev/ports/1/gid_attrs/types/*; do t=$(cat $g 2>/dev/null) || continue; [ "$t" = "RoCE v2" ] || continue
    i=${g##*/}; case $(cat /sys/class/infiniband/$dev/ports/1/gids/$i) in 0000:0000:0000:0000:0000:ffff:*) gid=$i; break;; esac; done
  echo "PORT $pt $h $ifn $dev $car $sp ${addr:--} ${mac:--} ${st:--} ${gid:--}"
done; done
awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{printf "MEM %.1f %.1f\n", t/1048576, a/1048576}' /proc/meminfo"""


def node_addr(n):
    return topo()["nodes"][n]["addr"]      # topology.yaml's


def ssh(n, cmd, timeout=40):
    try:
        r = subprocess.run(["ssh"] + SSHO + [node_addr(n), cmd], capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except (subprocess.TimeoutExpired, OSError):
        return ""


def par(fn, items):
    """fn on every item at once: the results in the items' order (an exception for one that failed)"""
    items = list(items)
    out, ths = [None] * len(items), []
    def one(k):
        try:
            out[k] = fn(items[k])
        except Exception as e:
            out[k] = e
    for k in range(len(items)):
        t = threading.Thread(target=one, args=(k,)); t.start(); ths.append(t)
    for t in ths:
        t.join()
    return out


def probe(n):
    ports, mem = {}, None
    for line in ssh(n, PROBE).splitlines():
        f = line.split()
        if f[:1] == ["PORT"] and len(f) == 11:
            pt, h = f"p{f[1]}", int(f[2])
            ports.setdefault(pt, [None, None])[h] = {"ifname": f[3], "dev": f[4], "carrier": f[5] == "1", "speed": int(f[6]) if f[6].lstrip("-").isdigit() else -1,
                                                       "addr": None if f[7] == "-" else f[7], "mac": None if f[8] == "-" else f[8], "rdma": f[9], "gid": None if f[10] == "-" else int(f[10])}
        elif f[:1] == ["MEM"] and len(f) == 3:
            mem = float(f[2])
    return {"ports": ports, "mem_gb": mem}


def rtt(n, addr):
    out = ssh(n, f"ping -c 3 -i 0.2 -W 1 -q {addr}", timeout=15)
    m = re.search(r"= [\d.]+/([\d.]+)/", out)
    return float(m.group(1)) if m else None


def bw_pairs(tests):
    """tests: [(server node, client node, dev_s, gid_s, dev_c, gid_c, server addr)]: ib_write_bw, all at once: GB/s a test (None: failed)"""
    procs = []
    try:
        return _bw_pairs(tests, procs)
    finally:
        for pr in procs:
            for x in pr[:2]:
                if x is not None and x.poll() is None:
                    x.kill()
                    x.wait()


def _bw_pairs(tests, procs):
    for k, (sn, cn, ds, gs, dc, gc, addr) in enumerate(tests):
        port = 18600 + k
        srv = subprocess.Popen(["ssh"] + SSHO + [node_addr(sn), f"timeout 30 ib_write_bw -d {ds} -x {gs} -p {port} -F --report_gbits -D 4 -q 2"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append([srv, None, cn, dc, gc, port, addr])
    time.sleep(2.0)
    for pr in procs:
        cn, dc, gc, port, addr = pr[2:]
        pr[1] = subprocess.Popen(["ssh"] + SSHO + [node_addr(cn), f"timeout 30 ib_write_bw -d {dc} -x {gc} -p {port} -F --report_gbits -D 4 -q 2 {addr}"],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    for srv, cli, *_ in procs:
        try:
            o = cli.communicate(timeout=40)[0]
        except subprocess.TimeoutExpired:
            cli.kill(); o = ""
        try:
            srv.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        g = None
        lines = o.splitlines()
        for i, line in enumerate(lines):
            if "BW average" in line and i + 1 < len(lines):
                f = lines[i + 1].split()
                if len(f) >= 4:
                    try:
                        g = float(f[3]) / 8
                    except ValueError:
                        pass
        out.append(g)
    return out


def links_run(bw):
    vals = eff()
    lay_lk = layout_of(vals)
    tp_nodes, plinks, nodes = lay_lk["tp"], lay_lk["links"], lay_lk["all"]      # plinks: (p, tp, node)
    plinks2 = lay_lk.get("links2") or []
    rstate_lk = judge_tp4_fabric(tp_nodes, vals) if len(tp_nodes) == 4 and not plinks else None
    is_ring4_lk = bool(rstate_lk and rstate_lk.get("mode") == "ring4")
    if is_ring4_lk and rstate_lk.get("order"):
        tp_nodes = list(rstate_lk["order"])
        nodes = list(tp_nodes)
    cabled = set() if is_ring4_lk else (
        {int(x["link"]["peer"]) for x in topo()["nodes"].values() if x.get("link") and x["link"].get("peer") is not None}
        | {int(x["link2"]["peer"]) for x in topo()["nodes"].values() if x.get("link2") and x["link2"].get("peer") is not None}
    )
    pr = dict(zip(nodes, par(probe, nodes)))
    st = lambda h: "ok" if h and h["carrier"] and h["rdma"] == "ACTIVE" else "down"
    tp = []
    for r, n in enumerate(tp_nodes):
        P = pr.get(n) if isinstance(pr.get(n), dict) else {"ports": {}, "mem_gb": None}
        answered = bool(P["ports"])      # (B28) a node that did not answer stays in the view, as unknown
        ports = []
        for pt in ("p0", "p1"):
            hs = P["ports"].get(pt) or [None, None]
            if pt == "p0" and n in cabled:
                continue      # a Pendant's cable (this start's or not)
            if not any(h and h["addr"] for h in hs):
                continue      # no address: not cabled to the NET
            ports.append({"port": pt, "speed_gbps": max((h["speed"] for h in hs if h), default=-1) // 1000,
                          "halves": [{"dev": h["dev"], "ifname": h["ifname"], "addr": h["addr"], "gid": h["gid"]} for h in hs if h],
                          "state": "ok" if all(st(h) == "ok" for h in hs if h) else "down", "rtt_ms": None, "_h": hs})
        tp.append({"node": n, "rank": r, "mem_gb": P["mem_gb"], "ports": ports, "probe": "ok" if answered else "no answer"})
    # the NET ring (switch: rank order, a port at a time; ring4: 4 direct crossed p0<->p1 links) and the Pendant links
    ring = []
    if is_ring4_lk:
        tp_by_id = {x["node"]: x for x in tp}
        for lk in (rstate_lk.get("links") or []):
            ax, bx = tp_by_id.get(lk["a"]), tp_by_id.get(lk["b"])
            if not ax or not bx:
                continue
            ca = next((c for c in ax["ports"] if c["port"] == lk["pa"]), None)
            cb = next((c for c in bx["ports"] if c["port"] == lk["pb"]), None)
            if not ca or not cb:
                continue
            ring.append({"port": lk["pa"], "from_port": lk["pa"], "to_port": lk["pb"],
                         "from": ax["node"], "to": bx["node"], "subnets": lk.get("subnets") or [],
                         "crossed": bool(lk.get("crossed", True)),
                         "state": "ok" if ca["state"] == "ok" and cb["state"] == "ok" else "down",
                         "gbs": None, "bw": None, "_a": ca, "_b": cb})
    else:
        for pt in ("p0", "p1"):
            on = [x for x in tp if any(c["port"] == pt for c in x["ports"])]
            for i, a in enumerate(on):
                b = on[(i + 1) % len(on)]
                if a is b:
                    continue
                ca, cb = (next(c for c in x["ports"] if c["port"] == pt) for x in (a, b))
                ring.append({"port": pt, "from_port": pt, "to_port": pt, "from": a["node"], "to": b["node"],
                             "state": "ok" if ca["state"] == "ok" and cb["state"] == "ok" else "down", "gbs": None, "bw": None, "_a": ca, "_b": cb})
    macs = {}
    for n in nodes:
        P = pr.get(n)
        if isinstance(P, dict):
            for hs in P["ports"].values():
                for h in hs:
                    if h and h["mac"]:
                        macs[h["mac"]] = n
    all_plinks = sorted(
        [(p, t, n, 0, "p0", "p0") for p, t, n in plinks] + [(p, t2, n, 1, "p0", "p1") for p, t2, n in plinks2],
        key=lambda x: (x[0], x[3]),
    )
    pendant = []
    for p, t, n, sub, tp_pt, pen_pt in all_plinks:
        Pt, Pn = pr.get(t) if isinstance(pr.get(t), dict) else {"ports": {}}, pr.get(n) if isinstance(pr.get(n), dict) else {"ports": {}}
        ht, hn = Pt["ports"].get(tp_pt) or [None, None], Pn["ports"].get(pen_pt) or [None, None]
        ok = all(st(h) == "ok" for h in list(ht) + list(hn))
        halves = []
        for a, b in zip(ht, hn):
            da = a["dev"] if a else "?"
            db = b["dev"] if b else "?"
            ia = a["ifname"] if a else "?"
            ib = b["ifname"] if b else "?"
            halves.append({
                "dev": da if da == db else f"{da}⇔{db}",
                "dev_tp": da, "dev_p": db,
                "ifname": ia if ia == ib else f"{ia}⇔{ib}",
                "addr_tp": a["addr"] if a else None, "addr_p": b["addr"] if b else None,
                "gid_tp": a["gid"] if a else None, "gid_p": b["gid"] if b else None,
            })
        pendant.append({"p": p, "sub": sub, "tp": t, "node": n, "mem_gb": Pn.get("mem_gb"), "answered": None,
                        "port": tp_pt, "pen_port": pen_pt,
                        "speed_gbps": max((h["speed"] for h in list(ht) + list(hn) if h), default=-1) // 1000,
                        "halves": halves,
                        "state": "ok" if ok else "down", "rtt_ms": None, "gbs": None, "bw": None})
    # ping: the NET on each half to the next node, a Pendant link from its TP node to .2 (then who answered there)
    def ping_net(x):
        c, nb = x
        rs = [rtt(c["_n"], h["addr"]) for h in nb["halves"] if h["addr"]] if nb else []
        return max(rs) if rs and all(v is not None for v in rs) else None
    for x in tp:
        for c in x["ports"]:
            c["_n"] = x["node"]
    nexts = {}
    for g in ring:
        nexts[(g["from"], g["port"])] = g["_b"]
    cs = [c for x in tp for c in x["ports"]]
    res = par(lambda c: ping_net((c, nexts.get((c["_n"], c["port"])))), cs)
    for c, v in zip(cs, res):
        c["rtt_ms"] = v if isinstance(v, float) else None
        if c["state"] == "ok" and c["rtt_ms"] is None and nexts.get((c["_n"], c["port"])) is not None and nexts[(c["_n"], c["port"])]["state"] == "ok":
            c["state"] = "down"      # up on both ends, no answer
    for g in ring:      # (B28) the ring as the pings found it
        if g["_a"]["state"] != "ok" or g["_b"]["state"] != "ok":
            g["state"] = "down"
    def ping_p(l):
        rs = [rtt(l["tp"], h["addr_p"]) for h in l["halves"] if h["addr_p"]]
        mac = ssh(l["tp"], f"ip neigh show {l['halves'][0]['addr_p']} 2>/dev/null | awk '{{print $5}}'", timeout=10).strip()
        return (max(rs) if rs and all(v is not None for v in rs) else None), macs.get(mac)
    res = par(ping_p, pendant)
    for l, v in zip(pendant, res):
        r_, who = v if isinstance(v, tuple) else (None, None)
        l["rtt_ms"], l["answered"] = r_, who
        if l["state"] == "ok" and r_ is None:
            l["state"] = "down"
    def pub(state):
        out = {"state": state, "kind": "bw" if bw else "light", "checked_unix": int(time.time()), "engine": L.state,
               "topo": "ring4" if is_ring4_lk else "full",
               "names": {str(x): node_name(x) for x in topo()["nodes"]},
               "expected": {"tp": tp_nodes, "pendant": [[p, t, n, sub] for p, t, n, sub, _, _ in all_plinks]},
               "tp": [{**x, "ports": [{k: v for k, v in c.items() if not k.startswith("_")} for c in x["ports"]]} for x in tp],
               "ring": [{k: v for k, v in g.items() if not k.startswith("_")} for g in ring], "pendant": pendant}
        with LINKS_LOCK:
            LINKS.clear(); LINKS.update(out)
        return out
    pub("running" if bw else "done")
    if bw:
        tests, where = [], []
        for g in ring:
            if g["state"] != "ok":
                continue
            for ha, hb in zip(g["_a"]["halves"], g["_b"]["halves"]):
                if ha["gid"] is not None and hb["gid"] is not None and hb["addr"]:
                    tests.append((g["to"], g["from"], hb["dev"], hb["gid"], ha["dev"], ha["gid"], hb["addr"])); where.append(g)
        got = bw_pairs(tests) if tests else []
        sums = {}
        for g, v in zip(where, got):
            sums.setdefault(id(g), []).append(v)
        for g in ring:
            vs = sums.get(id(g))
            g["gbs"] = round(sum(vs), 1) if vs and all(v is not None for v in vs) else None
            if g["state"] == "ok":
                g["bw"] = "ok" if g["gbs"] is not None else "failed"
        pub("running")
        tests, where = [], []
        for l in pendant:
            if l["state"] != "ok":
                continue
            for h in l["halves"]:
                if h["gid_tp"] is not None and h["gid_p"] is not None and h["addr_p"]:
                    tests.append((l["node"], l["tp"], h.get("dev_p") or h["dev"], h["gid_p"], h.get("dev_tp") or h["dev"], h["gid_tp"], h["addr_p"])); where.append(l)
        got = bw_pairs(tests) if tests else []
        sums = {}
        for l, v in zip(where, got):
            sums.setdefault(id(l), []).append(v)
        for l in pendant:
            vs = sums.get(id(l))
            l["gbs"] = round(sum(vs), 1) if vs and all(v is not None for v in vs) else None
            if l["state"] == "ok":
                l["bw"] = "ok" if l["gbs"] is not None else "failed"
    out = pub("done")
    save_json("links.json", out)
    log(f"links: {'bandwidth' if bw else 'light'} check done")


def links_bw_running():
    with LINKS_LOCK:
        return LINKS.get("state") == "running" and LINKS.get("kind") == "bw"


def links_begin(body):
    bw = bool(isinstance(body, dict) and body.get("bw"))
    with L.lock:      # (B14) the bandwidth run and a start exclude each other (begin("start") asks links_bw_running)
        if bw and L.state not in ("stopped", "failed"):
            return 409, {"error": {"message": "帯域はエンジンの停止中だけ測ります"}}
        with LINKS_LOCK:
            if LINKS.get("state") == "running":
                return 409, {"error": {"message": "確認を実行中"}}
            LINKS.clear(); LINKS.update(state="running", kind="bw" if bw else "light")
    def go():
        try:
            links_run(bw)
        except Exception as e:
            traceback.print_exc()
            with LINKS_LOCK:
                LINKS.clear(); LINKS.update(state="error", error=str(e)[:300])
    threading.Thread(target=go, daemon=True).start()
    return 202, {"state": "running"}


def links_view():
    with LINKS_LOCK:
        v = dict(LINKS)
    if v.get("state") == "idle":
        last = load_json("links.json")
        if last:
            v = last
    return v


# ------------------------------------------------------------------------------------------------- background
def watch():
    while True:
        try:
            ok = False
            try:
                st, j = front_req("GET", "/health", timeout=2)
                ok = st == 200
            except (OSError, ValueError):
                ok = False
            with L.lock:
                if ok:
                    L.health_fail = 0
                    if L.state in ("stopped", "failed") and L.proc is None:      # started outside the launcher (or the front restarted)
                        L.state, L.phase, L.error = "running", "ready", ""
                        L.start_conf = start_conf_of(load_json("start-conf.json"))
                        L.run = (load_json("start-conf.json") or {}).get("run") or ""
                else:
                    L.health_fail += 1
                    if L.state == "running" and L.health_fail >= 3:      # stopped outside the launcher
                        L.state, L.phase, L.error = "failed", "", "the front stopped answering /health"
                        exit_seen("the front stopped answering /health")
        except Exception:
            traceback.print_exc()
        time.sleep(1)


def clockd_sha():
    """ this release's k31_clockd.py
    (sha256, 16): a node whose copy differs runs an older one (k31-install.sh clockd install puts this one)"""
    try:
        with open(os.path.join(TOOLS, "k31_clockd.py"), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return None


CLOCKD_SHA = clockd_sha()


def poll_nodes():
    """the node view (k31ctl.sh nodes: every node at once, 8 s a node at most) every 5 s while the endpoint starts, runs
    or stops (every 30 s else), and (B01) the memory watch while it runs: a node's MemAvailable under MEM_STOP_GB
    (2 GB at least) stops everything; a node whose memory is not read for 3 polls in a row is warned of"""
    while True:
        try:
            out = subprocess.run(["bash", os.path.join(TOOLS, "k31ctl.sh"), "-c", L.conf, "nodes"], capture_output=True, text=True, timeout=40).stdout
            ns = []
            for line in out.splitlines():
                try:
                    ns.append(json.loads(line))
                except ValueError:
                    pass
            L.nodes, L.nodes_t = sorted(ns, key=lambda x: x.get("node", 0)), time.time()
            mem_watch(ns)
            left_watch(ns)
            gone_watch(ns)
        except Exception:
            traceback.print_exc()
        try:
            log_follow()
        except Exception:
            traceback.print_exc()
        try:      # the memory check while stopped: after a stop / the launcher's start, or the panel looks (10 min)
            if MEMBLK["want"] or (time.time() - getattr(L, "looked", 0) < 90 and time.time() - MEMBLK["t"] > 600):
                memblk_check()
        except Exception:
            traceback.print_exc()
        for _ in range(30):      # every 5 s while active; when stopped every 30 s, but at once when a start begins
            time.sleep(1)
            if _ >= 4 and L.state in ("starting", "running", "stopping"):
                break


# ------------------------------------------------------------------------------------------------- dumps
# design v3 V11 / V12: a hang suspected = requests in the front, none of them computing (the panel's rows, the prompt rows
# computed, the tokens: all unchanged) for HANG_S; then one dump (k31ctl.sh dump: every node; the front's state here) to
# DATA/dumps/<YYYYmmdd-HHMMSS>-<trigger>/ (made in .<name>, then renamed; 0700), nothing stopped (HANG_ACTION=stop:
# everything stopped after it). Once a stall: again only after the work moved on (a mark in the dumps directory keeps it
# across a launcher restart). The newest 20 and 2 GB kept. Other triggers by their settings: an abnormal exit (a container
# of the running start gone, or the front lost; on by default since a stalled rank ends the run in 30 s, before HANG_S),
# a failed start and the memory stop (off by default); and POST /v1/launch/dump
DUMP_ROOT = os.path.join(DATA, "dumps")
DUMP_KEEP, DUMP_BYTES = 20, 2 << 30
DUMP_LOCK = threading.Lock()


def dumps_list():
    out = []
    try:
        for n in sorted(os.listdir(DUMP_ROOT)):
            if re.fullmatch(r"\d{8}-\d{6}-[a-z]+", n):
                d = os.path.join(DUMP_ROOT, n)
                out.append((n, sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(d) for f in fs)))
    except OSError:
        pass
    return out


def dumps_prune(room):
    """the oldest dumps removed until DUMP_KEEP - 1 are left and room bytes fit under DUMP_BYTES; a .<name> left half
    made by a launcher that ended removed after an hour"""
    ds = dumps_list()
    while ds and (len(ds) > DUMP_KEEP - 1 or sum(b for _, b in ds) + room > DUMP_BYTES):
        shutil.rmtree(os.path.join(DUMP_ROOT, ds.pop(0)[0]), ignore_errors=True)
    try:
        for n in os.listdir(DUMP_ROOT):
            d = os.path.join(DUMP_ROOT, n)
            if n.startswith(".") and re.fullmatch(r"\.\d{8}-\d{6}-[a-z]+", n) and time.time() - os.path.getmtime(d) > 3600:
                shutil.rmtree(d, ignore_errors=True)
    except OSError:
        pass


def wfile(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def dump_take(trigger, why):
    """(name, None) or (None, why not)"""
    if not DUMP_LOCK.acquire(blocking=False):
        return None, "ダンプを作成中"
    t0, t_unix = time.monotonic(), time.time()
    try:
        os.makedirs(DUMP_ROOT, mode=0o700, exist_ok=True)
        dumps_prune(50 << 20)
        if shutil.disk_usage(DUMP_ROOT).free < (1 << 30):
            return None, "保存先の空きが 1 GB 未満"
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(t_unix)) + "-" + trigger
        tmp = os.path.join(DUMP_ROOT, "." + name)
        os.makedirs(tmp, mode=0o700)
        fr = {}
        for path in ("/health", "/v1/progress", "/v1/schedule"):      # the front's own view (5 s each)
            try:
                st, j = front_req("GET", path, timeout=5)
                fr[path] = {"status": st, "body": j}
            except Exception as e:
                fr[path] = {"error": str(e)[:300]}
        wfile(os.path.join(tmp, "front.json"), json.dumps(fr, ensure_ascii=False, indent=1))
        with L.lock:
            lv = {"status": status_view(), "start_conf": L.start_conf, "nodes": L.nodes, "nodes_age_s": round(time.time() - L.nodes_t, 1) if L.nodes_t else None,
                  "lines": L.log_lines[-200:]}
        wfile(os.path.join(tmp, "launcher.json"), json.dumps(lv, ensure_ascii=False, indent=1, default=str))
        lines = []
        rc = ctl(["dump", tmp], on_line=lines.append, timeout=45)
        got = {f: os.path.getsize(os.path.join(tmp, f)) for f in sorted(os.listdir(tmp))}
        sc = L.start_conf or {}
        readme = [f"# K3.1 dump {name}", "",
                  f"- when: {time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(t_unix))}",
                  f"- trigger: {trigger} ({why})", f"- run: {L.run or '-'}",
                  f"- release {sc.get('RELEASE') or '?'}" + (f" with the development stage {sc['DEV_STAGE']}" if sc.get("DEV_STAGE") else "") + f", launcher {VERSION}",
                  f"- taken in {time.monotonic() - t0:.1f} s, k31ctl.sh dump exit {rc}", "",
                  "No core and no debugger: what each node tells without stopping (k31ctl.sh dump), the front's /health, /v1/progress,",
                  "/v1/schedule (front.json), the launcher's state (launcher.json); a front that catches SIGUSR1 printed its threads",
                  "into front.log first (in the head's file).", "", "| file | bytes |", "|---|---:|"] + \
                 [f"| {f} | {b:,} |" for f, b in got.items()] + ["", "k31ctl.sh dump said:", ""] + ["    " + x for x in lines[-40:]]
        wfile(os.path.join(tmp, "README.md"), "\n".join(readme) + "\n")
        os.rename(tmp, os.path.join(DUMP_ROOT, name))
        return name, None
    except Exception as e:
        traceback.print_exc()
        return None, f"ダンプに失敗: {e}"[:300]
    finally:
        DUMP_LOCK.release()


def dump_async(trigger, why, then=None):
    def go():
        name, err = dump_take(trigger, why)
        with L.lock:
            L.dump_last = {"unix": int(time.time()), "trigger": trigger, "why": why, "name": name, "error": err}
            if trigger == "hang" and L.hang is not None:
                L.hang = dict(L.hang, dump=name, dump_error=err)
        log(f"dump {trigger}: {name or err} ({why})")
        if then:
            then()
    threading.Thread(target=go, daemon=True).start()


HW = {"sig": None, "t": 0.0, "fired": False}
HANG_MARK = os.path.join(DUMP_ROOT, ".last-hang")


def hang_tick():
    c = conf_read()[0]
    if L.state != "running" or L.proc is not None:
        HW.update(sig=None, fired=False)
        if L.hang and L.hang.get("state") == "suspected":
            L.hang = dict(L.hang, state="resolved", resolved_unix=int(time.time()))
        return
    try:
        st, j = front_req("GET", "/v1/progress", timeout=5)
    except (OSError, ValueError):
        return      # (the health watch handles a front that does not answer)
    if st != 200 or not isinstance(j, dict):
        return
    reqs = [q for q in j.get("requests") or [] if isinstance(q, dict)]
    busy = any(q.get("state") in ("waiting", "prefill", "decode") for q in reqs)
    sig = (sum(v for v in (j.get("rows") or {}).values() if isinstance(v, int)),
           sum(q.get("computed") or 0 for q in reqs), sum(q.get("tokens") or 0 for q in reqs))
    now = time.monotonic()
    if not busy or sig != HW["sig"]:
        HW.update(sig=sig, t=now, fired=False)
        if L.hang and L.hang.get("state") == "suspected":
            L.hang = dict(L.hang, state="resolved", resolved_unix=int(time.time()))
            log(f"hang: the work moved on after {L.hang.get('stall_s')} s")
        return
    stall = now - HW["t"]
    if HW["fired"]:
        if L.hang:
            L.hang["stall_s"] = int(stall)
        return
    if stall < c["HANG_S"]:
        return
    HW["fired"] = True
    mark = f"{L.run} {sig}"
    try:
        seen = open(HANG_MARK).read().strip() == mark      # (a launcher restarted while it hung: not twice)
    except OSError:
        seen = False
    L.hang = {"state": "suspected", "since_unix": int(time.time() - stall), "stall_s": int(stall), "dump": None, "seen": seen}
    log(f"hang suspected: {int(stall)} s without progress, {sum(1 for q in reqs if q.get('state') in ('waiting', 'prefill', 'decode'))} requests")
    stop = None
    if c["HANG_ACTION"] == "stop":
        stop = lambda: begin("stop", f"ハングの疑い（{int(stall)} 秒進みなし）で全部止めた")
    if c["HANG_DUMP"] and not seen:
        try:
            os.makedirs(DUMP_ROOT, mode=0o700, exist_ok=True)
            wfile(HANG_MARK, mark + "\n")
        except OSError:
            pass
        dump_async("hang", f"{int(stall)} 秒進みなし", then=stop)
    elif stop:
        stop()


def hang_watch():
    while True:
        time.sleep(5)
        try:
            hang_tick()
        except Exception:
            traceback.print_exc()


def exit_seen(why):
    """(lock held or not) an abnormal exit of the running start: a dump once a run when DUMP_ON_EXIT"""
    if L.exit_run == (L.run or "?"):
        return
    L.exit_run = L.run or "?"
    log(f"abnormal exit: {why}")
    try:
        on = conf_read()[0]["DUMP_ON_EXIT"]
    except Exception:
        on = 0
    if on:
        dump_async("exit", why[:200])
    threading.Thread(target=lambda: ctl(["nvme", "restore"], timeout=30), daemon=True).start()


def gone_watch(ns):
    """ while running: a container of the running start no longer there on a node that answers"""
    if L.state != "running" or not L.start_conf:
        return
    try:
        tp, links, _ = topology(L.start_conf)
    except (KeyError, ValueError):
        return
    want = {n: {"k31-run"} for n in tp}
    for _, _, n in links:
        want.setdefault(n, set()).add("k31-pexd")
    want.setdefault(tp[0], set()).add("k31-front")
    miss = []
    for x in ns:
        n = x.get("node")
        if n in want and "containers" in x:
            gone = want[n] - set(filter(None, x["containers"].split(",")))
            miss += [f"{node_name(n)} {c}" for c in sorted(gone)]
    if miss:
        exit_seen("gone: " + ", ".join(miss))


def ctl_busy():
    """a k31ctl.sh up / down / cores holds /run/k31/ctl.lock (this host: the launcher and k31ctl.sh run on the same one)"""
    try:
        pid = int(open(os.path.join(RUN_ROOT, "ctl.lock")).read().split()[0])
        c = open(f"/proc/{pid}/cmdline", "rb").read()
        return b"k31ctl" in c or b"k31-install" in c      # an upgrade holds it while it swaps this launcher
    except (OSError, ValueError, IndexError):
        return False


def left_watch(ns):
    """ K3.1 containers on a node while this launcher has nothing started (stopped, or failed
    and no start running): a start that ended part-way and could not stop them (its script killed outright, or the
    launcher restarted while it ran). The state becomes failed with the list, so the panel offers 停止 (k31ctl.sh refuses
    a start until they are gone); back to stopped when they are gone. A node that does not answer is not counted"""
    busy = ctl_busy()
    with L.lock:
        if busy or L.state not in ("stopped", "failed") or L.proc is not None or (L.start_th is not None and L.start_th.is_alive()):
            L.left = []      # (a start or stop of k31ctl.sh by hand holds the lock: its containers are not left over)
            return
        left = [f"{x.get('name') or node_name(x['node'])} {x['containers'].replace(',', ', ')}" + (f" ({x['runs']})" if x.get("runs") else "")
                for x in ns if x.get("containers")]
        L.left = left
        if left and (L.state == "stopped" or L.left_err or not L.error):
            L.state, L.left_err = "failed", True
            L.error = "途中で止まった起動のコンテナが残っています: " + "; ".join(left)
        elif not left and L.left_err:
            L.state, L.error, L.left_err = "stopped", "", False


def mem_watch(ns):
    if L.state != "running":      # (during a start k31ctl.sh's own watch acts)
        L.mem_miss.clear()
        L.warn = ""
        return
    lim = max(2, int(eff().get("MEM_STOP_GB", 2))) * 1024
    low = [f"{x.get('name') or node_name(x['node'])} {x['mem_available'] / 1024:.1f} GB" for x in ns if isinstance(x.get("mem_available"), int) and x["mem_available"] < lim]
    for x in ns:
        n = x.get("node")
        L.mem_miss[n] = 0 if isinstance(x.get("mem_available"), int) else L.mem_miss.get(n, 0) + 1
    miss = sorted(n for n, k in L.mem_miss.items() if k >= 3)
    L.warn = ("メモリを読めない: " + ", ".join(node_name(n) for n in miss)) if miss else ""
    if low:
        why = f"MemAvailable が {lim // 1024} GB を下回った ({', '.join(low)}): 全部止めた"
        log("memory watch:", why)
        begin("stop", why)
        if conf_read()[0]["DUMP_ON_MEM"]:      # after the stop (the standing rule first): the logs stay in RAM
            def later():
                for _ in range(120):
                    if L.state != "stopping":
                        break
                    time.sleep(1)
                dump_async("memory", why[:200])
            threading.Thread(target=later, daemon=True).start()


# ------------------------------------------------------------------------------------------------- weights
# The weights tool (tools/weights/k31_weights.py, the weights design §6): its jobs run on the
# head in the container k31-weights of the conf's release (one at a time: the fixed name, and the common lock
# /run/k31/ctl.lock the job holds, so no start while it runs and no job while a start runs); its state is the head's
# records (DATA/weights: sources/, catalog/, jobs/), read here (this container sees them read only). the
# tool makes parts and changes no setting: the launch screen chooses them (EXPERTS, NON_EXPERT, HEAD, DSPARK)
W_ROUTES = {"/v1/weights/status", "/v1/weights/nodes", "/v1/weights/plan", "/v1/weights/make", "/v1/weights/stop", "/v1/weights/label",
            "/v1/weights/combo", "/v1/weights/combo/label",
            "/v1/weights/verify", "/v1/weights/source", "/v1/weights/scan"}
W_CACHE = {"nodes": None, "t": 0.0}


def w_json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def w_job_cmd(args, detach, local_nid=None):
    """the shell command (run on head or a designated storage node over ssh) of a weights job in the release's image"""
    T = topo()
    hr = T["host_root"]
    cfg = conf_read()[0]
    rel = cfg["RELEASE"]
    dev = cfg.get("DEV_STAGE") or ""
    if not rel:
        raise ValueError("Version が決まっていない（RELEASE）")
    img = (release_read(rel) or {}).get("image") or f"k31:{rel}"
    try:
        os.makedirs(os.path.join(DATA, "panel"), exist_ok=True)      # mounted read only below: it must be there
    except OSError:
        pass
    devm = ["--mount", f"type=bind,src={hr}/dev/{dev},dst=/opt/k31,readonly"] if dev and os.path.isfile(os.path.join(DATA, "dev", dev, "MANIFEST.json")) else []
    name = "k31-weights" if detach else f"k31-weights-q{int(time.time() * 1000) % 10000000}"
    loc_args = ["--local-node", str(int(local_nid))] if (local_nid is not None and int(local_nid) != int(T["head"])) else []
    run = ["docker", "run", "--rm"] + (["-d"] if detach else []) + [
        "--name", name, "--label", "k31.role=weights", "--network", "host", "--log-driver", "none", "--memory", "96g",
        "--tmpfs", "/ram:rw,size=48g,mode=1777",      # the experts' staging (k31_weights.py: RAM)
        "-u", "$(id -u):$(id -g)", "--mount", "type=bind,src=/etc/passwd,dst=/etc/passwd,readonly",
        "--mount", "type=bind,src=/etc/group,dst=/etc/group,readonly", "--mount", "type=bind,src=/etc/localtime,dst=/etc/localtime,readonly",
        "-e", "HOME=/tmp", "-e", f"K31_RELEASE={rel}",
        "--mount", f"type=bind,src={hr}/source,dst=/d/source,readonly", "--mount", f"type=bind,src={hr}/weights,dst=/d/weights",
        "--mount", f"type=bind,src={hr}/conf,dst=/d/conf,readonly", "--mount", "type=bind,src=/run/k31,dst=/run/k31",
        "--mount", f"type=bind,src={hr}/panel,dst=/d/panel,readonly",      # the counts (usage/) and saved sets (mixes/): combinations
    ] + devm + [
        "--entrypoint", "python3", img, "-B", "/opt/k31/tools/weights/k31_weights.py", "--data", "/d"] + loc_args + list(args)
    return " ".join(x if x.startswith("$(") else shlex.quote(x) for x in run)


def w_ssh(cmd, timeout, nid=None):
    T = topo()
    target = T["nodes"][T["head"] if nid is None else int(nid)]["addr"]
    return subprocess.run(["ssh", "-n", "-F", os.environ.get("K31_SSH_CONFIG", os.path.join(DATA, "conf", "ssh", "config")), target, cmd],
                          capture_output=True, text=True, timeout=timeout)


def w_running():
    """the weights job's container on the head (its name), or None"""
    try:
        r = w_ssh("docker ps --filter name=^k31-weights$ --format '{{.Names}} {{.Status}}'", 20)
        v = r.stdout.strip() or None
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    W_RUN.update(v=v, t=time.time())
    return v


W_RUN = {"t": 0.0, "v": None, "lock": threading.Lock()}


def w_busy(max_age=5.0):
    """ w_running at most max_age seconds old, for the status view's weights_job (the panel: 起動 off,
    「ウェイト配布中」): one refresh at a time, the other requests take the last answer"""
    if time.time() - W_RUN["t"] >= max_age and W_RUN["lock"].acquire(blocking=False):
        try:
            w_running()
        finally:
            W_RUN["lock"].release()
    return W_RUN["v"]


W_AUTO = {"t": 0.0, "out": None, "busy": False}


def w_auto(running, folders=None):
    """ folders under source/ not registered yet: k31_weights.py source auto in the
    background (known sources by the package's lists: names and sizes; others once they have not changed for 5 minutes),
    at most every 20 s and not while a job runs; its last answer (mismatch / waiting) for the panel"""
    if running or W_AUTO["busy"] or time.time() - W_AUTO["t"] < 20:
        return
    if folders is None:
        folders = w_scan()["folders"]
    if not any(not f["source"] for f in folders):
        return
    W_AUTO.update(busy=True, t=time.time())

    def go():
        try:
            rc, o = w_quick(["source", "auto"], 600)
            for ln in o.splitlines()[::-1]:
                try:
                    W_AUTO["out"] = json.loads(ln)
                    break
                except ValueError:
                    continue
        finally:
            W_AUTO.update(busy=False, t=time.time())

    threading.Thread(target=go, daemon=True).start()


def w_status():
    """the weights screen: the sources, the parts (the catalog), the jobs; the parts the next start reads (k31.conf: the
    launch screen's choice; the tool never changes it)"""
    cv = conf_read()[0]
    out = {"sources": {}, "parts": {}, "jobs": {}, "choice": {k: cv[k] for k in SET_KEYS}, "used": chosen_parts(cv), "running": w_running(),
           "combos": combos_list(), "mixes": mixes_list(), "placements": placements_list()}      # the experts combinations and their tables; the placements
    out["scan"] = w_scan()["folders"]
    w_auto(out["running"], out["scan"])
    out["auto"] = dict(W_AUTO["out"] or {}, busy=W_AUTO["busy"])
    for f in sorted(os.listdir(os.path.join(W_DIR, "sources"))) if os.path.isdir(os.path.join(W_DIR, "sources")) else []:
        j = w_json(os.path.join(W_DIR, "sources", f))
        if j:
            out["sources"][j["name"]] = {"files": len(j["files"]), "bytes": j["bytes"], "list": j["list_sha256"][:16], "path": j["path"],
                                         "content": j.get("content") or {}}
    for f in sorted(os.listdir(os.path.join(W_DIR, "catalog"))) if os.path.isdir(os.path.join(W_DIR, "catalog")) else []:
        r = part_rec(f[:-5]) if f.endswith(".json") else None
        if r:
            pl = r.get("placement") or {}
            out["parts"][r["name"]] = {"kind": r.get("kind"), "format": r.get("format"), "state": r.get("state"), "map": r.get("map"),
                                       "label": r.get("label") or "",      # the display name
                                       "layers": r.get("layers"), "made_unix": r.get("made_unix"), "adopted": bool(r.get("adopted")),
                                       "nodes": {n: {"id": v["id"], "bytes": v.get("bytes"), "verify": v.get("verify"),
                                                     "role": (pl.get(n) or {}).get("role"), "rank": (pl.get(n) or {}).get("rank"),
                                                     "slot": (pl.get(n) or {}).get("slot")} for n, v in (r.get("nodes") or {}).items()}}
    out["registering"] = {}
    for f in sorted(os.listdir(os.path.join(W_DIR, "jobs"))) if os.path.isdir(os.path.join(W_DIR, "jobs")) else []:
        if f.startswith("source-") and f.endswith(".json"):      # a source being registered (sha256)
            j = w_json(os.path.join(W_DIR, "jobs", f))
            if j:
                out["registering"][j["name"]] = j
            continue
        if f.endswith(".json") and not f.endswith((".files.json", ".compare.json")):
            j = w_json(os.path.join(W_DIR, "jobs", f))
            if j and j.get("parts"):      # a make of parts (the jobs of sets of before are history)
                out["jobs"][f[:-5]] = {"name": j.get("name"), "state": j.get("state"), "trial": j.get("trial"), "units": len(j.get("units", {})),
                                       "planned_gb": j.get("planned_gb"), "parts": j.get("parts"), "set": j.get("set"),
                                       "progress": j.get("progress"), "updated_unix": j.get("updated_unix"), "why": j.get("why"),
                                       "files": {k: len(v) for k, v in j.get("files", {}).items()},
                                       "bytes": {k: sum(x[0] for x in v.values()) for k, v in j.get("files", {}).items()}}
    return out


def w_scan():
    """the folders (and map files) under DATA/source two levels down that hold weights, with their sizes, and whether a
    registered source is that path"""
    src = os.path.join(DATA, "source")
    reg = {}
    for f in os.listdir(os.path.join(W_DIR, "sources")) if os.path.isdir(os.path.join(W_DIR, "sources")) else []:
        j = w_json(os.path.join(W_DIR, "sources", f)) if f.endswith(".json") else None
        if j:
            reg[j["path"]] = j["name"]
    out = []

    def look(rel, depth):
        p = os.path.join(src, rel)
        try:
            ents = sorted(os.scandir(p), key=lambda e: e.name)
        except OSError:
            return
        files = [e for e in ents if e.is_file(follow_symlinks=True) and not e.name.startswith(".")]
        if any(e.name.endswith((".safetensors", ".index.json")) for e in files):
            out.append({"path": rel, "bytes": sum(e.stat().st_size for e in files), "files": len(files), "source": reg.get(rel)})
            return
        for e in files:
            if e.name.endswith(".bin"):
                r = os.path.join(rel, e.name) if rel else e.name
                out.append({"path": r, "bytes": e.stat().st_size, "files": 1, "source": reg.get(r)})
        if depth < 2:
            for e in ents:
                if e.is_dir(follow_symlinks=True) and not e.name.startswith("."):
                    look(os.path.join(rel, e.name) if rel else e.name, depth + 1)

    look("", 0)
    return {"folders": out}


def w_quick(args, timeout=120, nid=None):
    """a short weights command (plan, nodes, stop): (rc, stdout)"""
    r = w_ssh(w_job_cmd(args, False, local_nid=nid), timeout, nid=nid)
    return r.returncode, (r.stdout + ("\n" + r.stderr if r.returncode else "")).strip()


def weights_route(m, path, body):
    """(code, obj) of /v1/weights/*"""
    if path == "/v1/weights/status":
        return 200, w_status()
    if path == "/v1/weights/scan":      # folders under source/ that could be registered
        return 200, w_scan()
    if path == "/v1/weights/nodes":
        if W_CACHE["nodes"] is None or time.time() - W_CACHE["t"] > 30:
            rc, o = w_quick(["nodes", "--json"], 60)
            try:
                W_CACHE["nodes"], W_CACHE["t"] = json.loads(o.splitlines()[-1])["nodes"], time.time()
            except (ValueError, IndexError, KeyError):
                return 502, {"error": {"message": "nodes: " + o[-300:]}}
        return 200, {"nodes": W_CACHE["nodes"], "age_s": int(time.time() - W_CACHE["t"])}
    if m != "POST":
        return 405, {"error": {"message": "POST"}}
    ref = body.get("set") or body.get("id") or ""
    if isinstance(ref, dict):
        ref = json.dumps(ref)
    if path == "/v1/weights/plan":
        rc, o = w_quick(["plan", ref, "--json"])
        for ln in o.splitlines()[::-1]:
            try:
                return 200, json.loads(ln)
            except ValueError:
                continue
        return 502, {"error": {"message": o[-300:] or f"plan: exit {rc}"}}
    if path == "/v1/weights/stop":
        rc, o = w_quick(["stop", str(ref)])
        return (200 if rc == 0 else 409), {"ok": rc == 0, "text": o}
    if path in ("/v1/weights/combo", "/v1/weights/combo/label"):      # the experts combinations (k31_mix.py combo)
        lb = body.get("label", "")
        if not isinstance(lb, str) or not lb.strip() or len(lb.strip()) > 64 or any(ord(ch) < 32 for ch in lb):
            return 400, {"error": {"message": "名前: 1 行・64 文字まで"}}
        if path == "/v1/weights/combo/label":
            if not re.fullmatch(r"combo-[0-9a-f]{8}", str(body.get("id", ""))):
                return 400, {"error": {"message": "id"}}
            args = ["combo", "label", body["id"], lb.strip()]
        else:
            b, x = str(body.get("base", "")), str(body.get("mx", ""))
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", b) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", x):
                return 400, {"error": {"message": "base と mx: 部品の名前"}}
            args = ["combo", "make", "--base", b, "--mx", x, "--label", lb.strip()]
            if body.get("like"):
                if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", str(body["like"])):
                    return 400, {"error": {"message": "like: セットの名前"}}
                args += ["--like", str(body["like"])]
            else:
                try:
                    tp, pd = float(body.get("tp_gb", 8.7)), float(body.get("pendant_gb", 3.0))
                except (TypeError, ValueError):
                    return 400, {"error": {"message": "tp_gb / pendant_gb: GB"}}
                if not (0 < tp <= 64 and 0 <= pd <= 64):
                    return 400, {"error": {"message": "tp_gb / pendant_gb: 0〜64 GB"}}
                args += ["--tp-gb", str(tp), "--pendant-gb", str(pd)]
        if w_running():
            return 409, {"error": {"message": "ほかの作業が動いている"}}
        rc, o = w_quick(args, 300)
        last = [ln for ln in o.splitlines() if ln.strip()][-1:] or [""]
        return (200 if rc == 0 else 409), ({"ok": True, "text": last[0]} if rc == 0 else {"error": {"message": o[-300:]}})
    if path == "/v1/weights/label":      # a part's display name (the tool writes its catalog; not while a job runs)
        part, lb = body.get("part", ""), body.get("label", "")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", str(part)) or not isinstance(lb, str) or len(lb.strip()) > 64 or any(ord(ch) < 32 for ch in lb):
            return 400, {"error": {"message": "part と 名前（1 行・64 文字まで）"}}
        if w_running():
            return 409, {"error": {"message": "ほかの作業が動いている"}}
        rc, o = w_quick(["label", str(part), lb.strip()])
        return (200 if rc == 0 else 409), ({"ok": True, "part": part, "label": lb.strip()} if rc == 0 else {"error": {"message": o[-300:]}})
    # the jobs (make, verify, source add): not while the endpoint is up or another job runs
    if L.state not in ("stopped", "failed"):
        return 409, {"error": {"message": f"エンジンが止まっていない（{L.state}）"}}
    if w_running():
        return 409, {"error": {"message": "ほかの作業が動いている"}}
    if path == "/v1/weights/make":
        # the tool makes parts and changes no setting: the launch screen chooses them
        args = ["make", ref] + sum(([f"--{k}", str(body[k])] for k in ("layers", "nodes") if body.get(k)), [])
        lb = body.get("label")      # the experts part's display name
        if isinstance(lb, str) and lb.strip():
            if len(lb.strip()) > 64 or any(ord(ch) < 32 for ch in lb):
                return 400, {"error": {"message": "名前: 1 行・64 文字まで"}}
            args += ["--label", lb.strip()]
        for k in ("tp_gb", "pendant_gb"):      # EXL3-3 + MXFP4: the first table's budgets
            if body.get(k) is not None:
                try:
                    v = float(body[k])
                except (TypeError, ValueError):
                    return 400, {"error": {"message": f"{k}: GB"}}
                if not 0 <= v <= 64:
                    return 400, {"error": {"message": f"{k}: 0〜64 GB"}}
                args += ["--" + k.replace("_", "-"), str(v)]
    elif path == "/v1/weights/verify":
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", str(ref)):
            return 400, {"error": {"message": "part: 部品の名前"}}
        args = ["verify", str(ref)] + (["--quick"] if body.get("quick") else [])
    elif path == "/v1/weights/source":
        if not re.match(r"^[A-Za-z0-9._-]{1,64}$", body.get("name", "")) or not re.match(r"^[A-Za-z0-9._/-]{1,200}$", body.get("path", "")) \
                or ".." in body.get("path", "").split("/"):
            return 400, {"error": {"message": "name と path（source/ の下）"}}
        args = ["source", "add", body["name"], body["path"], "--threads", "10"]
    else:
        return 404, {"error": {"message": path}}
    r = w_ssh(w_job_cmd(args, True), 60)
    if r.returncode:
        return 502, {"error": {"message": (r.stderr or r.stdout)[-300:]}}
    return 202, {"started": args[0], "container": r.stdout.strip()[:12]}


# ------------------------------------------------------------------------------------------------- the saved sets
# a weight set is the launch screen's four choices (SET_KEYS)
# under a name: DATA/conf/sets/<name>.json (written by the launch screen only; k31.conf is written when one is chosen)
SETS_DIR = os.path.join(DATA, "conf", "sets")


def sets_list():
    out, c = [], None
    for f in sorted(os.listdir(SETS_DIR)) if os.path.isdir(SETS_DIR) else []:
        j = w_json(os.path.join(SETS_DIR, f)) if f.endswith(".json") else None
        if not j or not isinstance(j.get("values"), dict):
            continue
        c = c or conf_read()[0]
        v = {k: j["values"].get(k, SET_DEF.get(k, c[k])) for k in SET_KEYS}
        why = parts_why(dict(c, **v))
        out.append({"name": j.get("name") or f[:-5], "values": v, "note": j.get("note") or "", "made_unix": j.get("made_unix"),
                    "ok": not why, "why": "; ".join(why.values())})
    return out


def set_of(vals):
    """the name of the saved set whose four values these are (the first by name), else None"""
    for s in sets_list():
        if all(str(s["values"].get(k)) == str(vals.get(k)) for k in SET_KEYS):
            return s["name"]
    return None


def sets_post(body):
    """{op: save, name, note?, overwrite?} the conf's four choices under name; {op: apply, name} its four choices into
    k31.conf (one write, the save rules); {op: delete, name} the name only (its file to sets/.removed/)"""
    op, name = body.get("op"), str(body.get("name") or "")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
        return 400, {"error": {"message": "名前は英数字と - _ .（64 文字まで）"}}
    p = os.path.join(SETS_DIR, f"{name}.json")
    with L.settings_lock:
        if op == "save":
            if os.path.exists(p) and not body.get("overwrite"):
                return 409, {"error": {"message": f"同じ名前のセット {name} がある"}, "exists": True}
            c = conf_read()[0]
            os.makedirs(SETS_DIR, exist_ok=True)
            write_atomic(p, json.dumps({"name": name, "values": {k: c[k] for k in SET_KEYS}, "note": str(body.get("note") or "")[:200],
                                        "made_unix": int(time.time())}, ensure_ascii=False, indent=1))
            log(f"set {name} saved: {json.dumps({k: c[k] for k in SET_KEYS})}")
            return 200, {"sets": sets_list(), "set_name": set_of(conf_read()[0])}
        if op == "apply":
            j = w_json(p)
            if not j or not isinstance(j.get("values"), dict):
                return 404, {"error": {"message": f"セット {name} がない"}}
            code, b = settings_post({"values": {k: j["values"].get(k, SET_DEF.get(k)) for k in SET_KEYS if k in j["values"] or k in SET_DEF}})
            if code < 300:
                log(f"set {name} chosen for the next start")
                b = dict(b, sets=sets_list(), set_name=name)
            return code, b
        if op == "delete":
            if not os.path.exists(p):
                return 404, {"error": {"message": f"セット {name} がない"}}
            d = os.path.join(SETS_DIR, ".removed")
            os.makedirs(d, exist_ok=True)
            os.replace(p, os.path.join(d, f"{name}.{int(time.time())}.json"))
            log(f"set {name}: the name removed (the parts stay)")
            return 200, {"sets": sets_list(), "set_name": set_of(conf_read()[0])}
    return 400, {"error": {"message": "op: save | apply | delete"}}


# ------------------------------------------------------------------------------------------------- HTTP
OWN = {"/v1/launch/sets", "/v1/launch/status", "/v1/launch/start", "/v1/launch/stop", "/v1/launch/restart", "/v1/launch/settings", "/v1/launch/nodes", "/v1/launch/check",
       "/v1/launch/inference-check", "/v1/launch/links", "/v1/launch/placement", "/v1/launch/dump", "/v1/launch/dist-check", "/v1/launch/sysmap"}


PAGE = {}      # the panel page read once per change: (mtime, size) -> (bytes, gzip, tag)
PAGE_LOCK = threading.Lock()
VIEW_CACHE = {}
VIEW_LOCK = threading.Lock()
VIEW_BUILD = {weight_view: threading.Lock(), w_status: threading.Lock()}
VIEW_GENERATION = 0
GET_ETAGS = OWN - {"/v1/launch/start", "/v1/launch/stop", "/v1/launch/restart", "/v1/launch/check"}
GZIP_ENCODING = re.compile(r"gzip(?:\s*;\s*q=(?:1(?:\.0*)?|0\.\d*[1-9]\d*))?", re.I)


def file_stamp(path):
    try:
        st = os.stat(path)
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def cached_view(view, key, ttl):
    with VIEW_BUILD[view]:
        with VIEW_LOCK:
            generation = VIEW_GENERATION
            old_key, until, data = VIEW_CACHE.get(view, (None, 0, None))
            if old_key == key and time.monotonic() < until:
                return data
        data = view()
        with VIEW_LOCK:
            if generation == VIEW_GENERATION:
                VIEW_CACHE[view] = key, time.monotonic() + ttl, data
        return data


def cached_weight_view():
    # Catalog entries and remote source state can change independently of the local config.
    key = (L.state, L.started, L.conf, file_stamp(L.conf), W_RUN["v"],
           tuple(file_stamp(os.path.join(W_DIR, d)) for d in ("catalog", "sources", "jobs")))
    return cached_view(weight_view, key, 15)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "k31-launcher/1"
    timeout = 300      # a kept connection (the panel's reads now keep theirs) closed after 5 minutes without a request

    def log_message(self, fmt, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
        if self.command == "POST" and (self.route_path in OWN or self.route_path in W_ROUTES):
            global VIEW_GENERATION
            with VIEW_LOCK:
                VIEW_GENERATION += 1
                VIEW_CACHE.clear()
        conditional = self.command == "GET" and (self.route_path in GET_ETAGS or self.route_path == "/v1/weights/status")
        self._send(code, b, "application/json", etag=conditional)

    def _send(self, code, b, content_type, etag=False, compressed=None):
        vary = len(b) >= 1024
        tag = None
        cache = "private, no-cache" if etag and code == 200 else "no-store"
        if etag and code == 200:
            tag = etag if isinstance(etag, str) else 'W/"%s"' % hashlib.sha1(b).hexdigest()[:20]
            tags = self.headers.get("If-None-Match", "").split(",")
            if any(t.strip().removeprefix("W/") in ("*", tag.removeprefix("W/")) for t in tags):
                self.send_response(304)
                self.send_header("ETag", tag)
                self.send_header("Cache-Control", cache)
                if vary:
                    self.send_header("Vary", "Accept-Encoding")
                self.end_headers()
                return
        encoding = self.headers.get("Accept-Encoding", "")
        use_gzip = vary and any(GZIP_ENCODING.fullmatch(part.strip()) for part in encoding.split(","))
        if use_gzip:
            b = compressed if compressed is not None else gzip.compress(b, 1, mtime=0)
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", cache)
        if tag:
            self.send_header("ETag", tag)
        if vary:
            self.send_header("Vary", "Accept-Encoding")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length", "0") or 0)
        return self.rfile.read(n) if n > 0 else b""

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, m):
        url = urlsplit(self.path)
        path = self.route_path = url.path.rstrip("/")
        try:
            if m == "GET" and path == "/panel":
                page = os.path.join(TOOLS, "k31_panel.html")      # this launcher's release (was the front's tree)
                try:
                    with PAGE_LOCK:
                        st = os.stat(page)
                        k = (page, st.st_mtime_ns, st.st_size)
                        if PAGE.get("k") != k:
                            with open(page, "rb") as f:
                                b = f.read()
                            PAGE.update(k=k, b=b, z=gzip.compress(b, 6, mtime=0), tag='W/"%s"' % hashlib.sha1(b).hexdigest()[:20])
                        b, z, tag = PAGE["b"], PAGE["z"], PAGE["tag"]
                except OSError:
                    return self._json(404, {"error": {"message": "the panel page is not there: " + page}})
                return self._send(200, b, "text/html; charset=utf-8", etag=tag, compressed=z)
            if path in OWN:
                return self._own(m, path, parse_qs(url.query))
            if path in W_ROUTES or path.startswith("/v1/weights/jobs/"):      # the weights tool
                if path.startswith("/v1/weights/jobs/"):
                    jid = path.rsplit("/", 1)[1]
                    j = w_json(os.path.join(W_DIR, "jobs", f"{jid}.json")) if re.match(r"^[0-9a-f]{8}(-trial)?$", jid) else None
                    return self._json(200, j) if j else self._json(404, {"error": {"message": "no such job"}})
                try:
                    body = json.loads(self._body() or b"{}") if m == "POST" else {}
                except ValueError:
                    return self._json(400, {"error": {"message": "the body is not JSON"}})
                if m == "GET" and path == "/v1/weights/status":
                    return self._json(200, cached_view(w_status, (L.conf, file_stamp(L.conf)), 2))
                return self._json(*weights_route(m, path, body))
            return self._proxy(m)
        except BrokenPipeError:
            pass
        except Exception as e:
            traceback.print_exc()
            try:
                self._json(500, {"error": {"message": f"launcher: {e}"}})
            except Exception:
                pass

    def _own(self, m, path, query):
        panel = query.get("panel") == ["1"]
        if path == "/v1/launch/status":
            return self._json(200, status_view(panel=panel and m == "GET"))
        if path == "/v1/launch/sysmap":
            force = "force=1" in (urlsplit(self.path).query or "")
            return self._json(200, sysmap_view(force=force))
        if path == "/v1/launch/dist-check":
            force = "force=1" in (urlsplit(self.path).query or "")
            if m == "POST":
                try:
                    b = json.loads(self._body() or b"{}")
                    force = force or bool(isinstance(b, dict) and b.get("force"))
                except ValueError:
                    pass
            return self._json(200, dist_check(force=force))
        if path == "/v1/launch/placement":
            return self._json(*placement_view())
        if path == "/v1/launch/nodes":
            cfg = eff()
            try:      # each TP node in rank order with the Pendant node on its link
                tp, links, _ = topology(cfg)
                pairs = [[t, next((n for _, tt, n in links if tt == t), None)] for t in tp]
            except (KeyError, ValueError):
                pairs = None
            age = int((time.time() - L.nodes_t) * 1000) if L.nodes_t else None
            stamp = {"stale": age is None or age > 30000} if panel else {"age_ms": age}
            return self._json(200, {**stamp, "nodes": L.nodes, "pairs": pairs, "mem_stop_gb": cfg.get("MEM_STOP_GB"),
                                    # each node's "clockd" against this release's k31_clockd.py; on: IDLE_CLOCK
                                    "clockd": {"sha": CLOCKD_SHA, "on": str(cfg.get("IDLE_CLOCK", 1)).lower() in ("1", "true", "on", "yes")}})
        if path == "/v1/launch/settings":
            if m == "GET":
                return self._json(200, settings_view())
            try:
                body = json.loads(self._body() or b"{}")
            except ValueError:
                return self._json(400, {"error": {"message": "the body is not JSON"}})
            return self._json(*settings_post(body))
        if path == "/v1/launch/sets":
            if m == "GET":
                return self._json(200, {"sets": sets_list(), "set_name": set_of(conf_read()[0])})
            try:
                body = json.loads(self._body() or b"{}")
            except ValueError:
                return self._json(400, {"error": {"message": "the body is not JSON"}})
            return self._json(*sets_post(body if isinstance(body, dict) else {}))
        if path == "/v1/launch/links":
            if m == "GET":
                return self._json(200, links_view())
            try:
                body = json.loads(self._body() or b"{}")
            except ValueError:
                body = {}
            return self._json(*links_begin(body))
        if path == "/v1/launch/dump":      # GET: the last dump and the kept ones; POST: one now (人の操作)
            if m == "GET":
                return self._json(200, {"last": L.dump_last, "dumps": [{"name": n, "bytes": b} for n, b in dumps_list()], "dir": DUMP_ROOT})
            self._body()
            if DUMP_LOCK.locked():
                return self._json(409, {"error": {"message": "ダンプを作成中"}})
            dump_async("manual", "人の操作")
            return self._json(202, {"state": "dumping"})
        if path == "/v1/launch/inference-check":
            if m == "GET":
                return self._json(200, icheck_view())
            self._body()
            return self._json(*icheck_begin())
        if path == "/v1/launch/check" and m == "POST":
            self._body()
            if L.state not in ("stopped", "failed"):
                return self._json(409, {"error": {"message": f"not stopped ({L.state})"}})
            dc = dist_check(force=True)
            return self._json(200, dict(dc, why=" / ".join(dc.get("errors") or [])))
        if m != "POST":
            return self._json(405, {"error": {"message": "POST"}})
        self._body()
        return self._json(*begin(path.rsplit("/", 1)[1]))

    def _proxy(self, m):
        body = self._body() if m == "POST" else None
        try:
            c = http.client.HTTPConnection("127.0.0.1", front_port(), timeout=4 * 3600)
            h = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization", "accept", "x-api-key", "accept-encoding", "if-none-match")}
            c.request(m, self.path, body=body, headers=h)
            r = c.getresponse()
        except OSError:
            return self._json(503, {"error": {"message": "the engine is not running"}, "state": L.state})
        # an answer of a known length (the panel's reads) keeps the browser's connection (was
        # closed after every read: a new connection, one more round trip on the iPad's line, for each of ~11 reads a second);
        # a stream (no length: chat, SSE) closes it as before. gzip and the tags pass through (the front makes them)
        fin = r.getheader("Content-Length") is not None or r.status in (204, 304)
        self.send_response(r.status)
        for k, v in r.getheaders():
            kl = k.lower()
            if kl in ("content-type", "cache-control", "www-authenticate", "content-encoding", "etag", "vary") or kl.startswith("x-") \
                    or (kl == "content-length" and fin):
                self.send_header(k, v)
        if not fin:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        try:
            while True:
                b = r.read1(65536)
                if not b:
                    break
                self.wfile.write(b)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True      # the client went: closing the connection to the front lets it cancel the job
        except (OSError, http.client.HTTPException):
            self.close_connection = True      # the front went mid-answer: the browser sees a short body, not a kept connection
        finally:
            c.close()


def shell_conf(path):
    """ k31ctl.sh's settings: every key checked by this table's rules (the conf's own values
    too), the automatic values resolved, the node lists derived, all shell-quoted; exit 1 with the reasons else"""
    L.conf = path
    vals, _, bad = conf_read(with_bad=True)
    errs = dict(bad)
    errs.update(cross(vals))
    if errs:
        print("ERROR " + "; ".join(f"{k}: {v}" for k, v in errs.items()))
        return 1
    lay = layout_of(vals)
    # the parts this start shows each container (W_PARTS under W_PARTS_ROOT on every node it
    # uses; the experts part W_XPART, its map map.bin), the engine's weight switches (W_ENV, then EXTRA_ENV: the last
    # wins; W_WARN the weight words of EXTRA_ENV), the roles from the topology and the experts part's map
    tp_w_sh = len(lay["tp"])
    rstate_sh = None
    tp_sh = list(lay["tp"])
    all_sh = list(lay["all"])
    if tp_w_sh == 4 and lay["n_pex"] == 0:
        rstate_sh = judge_tp4_fabric(tp_sh, vals)
        if not rstate_sh["ok"]:
            print(f"ERROR TOPOLOGY: {rstate_sh['why']}")
            return 1
        if rstate_sh["mode"] == "ring4":
            tp_sh = list(rstate_sh["order"])
            all_sh = list(tp_sh)
    topo_mode_sh = rstate_sh["mode"] if rstate_sh else "full"
    efmt_sh = _infer_efmt_from_conf(vals)
    dcp_sh = str(_tp4_dcp_of(vals)) if tp_w_sh == 4 else ("8" if (tp_w_sh == 8 and lay["n_pex"] == 0 and efmt_sh in ("exl3-2+arq", "exl3-2", "exl3-1+2+arq")) else vals["DCP"])
    mmax_sh = min(int(vals["MMAX"]), 2048) if tp_w_sh == 4 else vals["MMAX"]
    out = dict(vals, DCP=dcp_sh, MMAX=mmax_sh, TOPO_MODE=topo_mode_sh,
               KV_SIZE=resolved(vals, "KV_SIZE"), POOL_SESSIONS=resolved(vals, "POOL_SESSIONS"), POOL_SNAPS=2 * resolved(vals, "POOL_SESSIONS"),
               DSP_COST=dsp_cost_of(vals),
               TP_NODES=" ".join(map(str, tp_sh)), PENDANT_LINKS=" ".join(f"{p}:{t}:{n}" for p, t, n in lay["links"]),
               PENDANT_LINKS2=" ".join(f"{p}:{t}:{n}" for p, t, n in (lay.get("links2") or [])),
               ALLN=" ".join(map(str, all_sh)), PEN_NODES=" ".join(str(n) for _, _, n in lay["links"]), N_PEX=lay["n_pex"],
               W_PARTS=" ".join(lay["parts"]), W_XPART=lay["experts"], W_PARTS_ROOT=os.path.join(topo()["host_root"], "weights", "parts"),
               W_ENV=lay["env"], W_WARN=" ".join(weight_overrides(vals)),
               W_MIX=lay["mix"], W_XPART2=lay["xpart2"], W_XFMT=lay["format"] or "", W_MIX_U8=(mix_rec(lay["mix"]) or {}).get("_u8", "") if lay["mix"] else "",
               W_MIX_SHA=(mix_rec(lay["mix"]) or {}).get("sha256", "") if lay["mix"] else "", PEX_DIR2="/w/pex2" if lay["mix"] else "",
               W_MIX_TP_SLOTS=lay.get("mix_tp_slots", 0), W_MIX_PEN_SLOTS=lay.get("mix_pen_slots", 0),
               W_ARQ=lay.get("arq") or "", PEX_ARQ_DIR="/w/pex_arq" if lay.get("arq") else "",
               PEX_ARQ_DIR3="/w/pex_arq3" if (lay.get("arq") and lay.get("place")) else "",
               W_PLACE=lay.get("place") or "", PEX_DIR3="/w/pex3" if lay.get("place") else "",
               PEX_MAP="/w/pexmap/map.bin" if lay["n_pex"] else "", PEX_DIR="/w/pex", DSPARK_PATH="/w/tp8/dspark" if vals["DSPARK"] else "",
               VISION_PATH="" if vals.get("VISION") == "off" else "/w/tp8/vision.safetensors",
               VISION_REQ="1" if vals.get("VISION") == "on" else "0",
               SOURCE_NODES_RESOLVED=" ".join(map(str, source_nodes_of(vals, topo()))))
    # the release: its image, the layers each node must hold (checked by k31ctl.sh check), a development stage
    rec = release_read(vals["RELEASE"]) or {}
    out.update(IMAGE_REF=rec.get("image") or f"k31:{vals['RELEASE']}", IMAGE_LAYERS=rec.get("layers_sha256") or "",
               IMAGE_MANIFEST=rec.get("manifest_sha256") or "")
    tshell = dict(topo_shell())
    if topo_mode_sh == "ring4" and rstate_sh:
        N_sh = topo()["nodes"]
        tshell["MASTER"] = N_sh[tp_sh[0]]["addr"]
        tshell["NCCL_HCA"] = rstate_sh["hca"]
        tshell["K31_ROCE_DEV"] = rstate_sh["hca"]
        tshell["TP_RING_IFNAMES"] = " ".join(rstate_sh["ring_ifnames"])
        for nid, mif in (rstate_sh.get("mgmt_if") or {}).items():
            if mif:
                tshell[f"MGMT_IF_{nid}"] = mif
        for nid, fp in (rstate_sh.get("fenced_nccl") or {}).items():
            if fp:
                tshell[f"FENCED_NCCL_{nid}"] = fp
        for nid, sw in (rstate_sh.get("port_swap") or {}).items():
            if sw:
                tshell[f"RING_PORT_SWAP_{nid}"] = "1"
    else:
        tshell["TP_RING_IFNAMES"] = ""
        if rstate_sh:
            for nid, mif in (rstate_sh.get("mgmt_if") or {}).items():
                if mif:
                    tshell[f"MGMT_IF_{nid}"] = mif
            for nid, fp in (rstate_sh.get("fenced_nccl") or {}).items():
                if fp:
                    tshell[f"FENCED_NCCL_{nid}"] = fp
    for k, v in list(out.items()) + list(tshell.items()):
        print(f"{k}={shlex.quote(str(v))}")
    return 0


def topo_shell():
    """ the topology for k31ctl.sh: HOST_ROOT, HEAD_NODE (the head's id; was HEAD, now a weight setting), FLEET (every id), TZ_NAME, NCCL_HCA, SOCKET_IFNAME, MASTER (the
    head's TP address or management address on ring4), LINK_DEVS (a,b), LINK_IFNAMES (a b), REGISTRY_PORT, and per node NODE_ADDR_<id>, NODE_NAME_<id>,
    GID_<id> (a TP node's), LINK_ADDR_<id> (its Pendant cable's address)"""
    T = topo()
    N = T["nodes"]
    head_tp_addr = (N[T["head"]].get("tp") or {}).get("addr") or N[T["head"]]["addr"]
    kv = [("HOST_ROOT", T["host_root"]), ("HEAD_NODE", T["head"]), ("FLEET", " ".join(str(n) for n in sorted(N))), ("TZ_NAME", T["tz"]),
          ("NCCL_HCA", T["nccl"]["hca"]), ("SOCKET_IFNAME", T["nccl"]["socket_ifname"]), ("MASTER", head_tp_addr),
          ("TOPO_YAML_MODE", T.get("topology") or "auto"),
          ("LINK_DEVS", ",".join(T["link"]["devs"])), ("LINK_IFNAMES", " ".join(T["link"]["ifnames"])),
          ("LINK2_DEVS", ",".join(T["link2"]["devs"])), ("LINK2_IFNAMES", " ".join(T["link2"]["ifnames"])),
          ("REGISTRY_PORT", T["registry_port"]),
          ("TOPO_USER", T["user"]),
          ("TOPO_SOURCE_NODES", " ".join(str(n) for n in T["source_nodes"]))]
    for n in sorted(N):
        x = N[n]
        kv += [(f"NODE_ADDR_{n}", x["addr"]), (f"NODE_NAME_{n}", x["name"])]
        if x["tp"]:
            kv += [(f"GID_{n}", x["tp"]["gid"]), (f"TP_ADDR_{n}", x["tp"]["addr"] or x["addr"])]
        if x["link"]:
            kv.append((f"LINK_ADDR_{n}", x["link"]["addr"]))
            if x["link"].get("peer") is not None:
                kv.append((f"LINK_PEER_{n}", x["link"]["peer"]))
        if x.get("link2"):
            kv.append((f"LINK2_ADDR_{n}", x["link2"]["addr"]))
            if x["link2"].get("peer") is not None:
                kv.append((f"LINK2_PEER_{n}", x["link2"]["peer"]))
    kv += [("ROLES_TP_NODES", T["roles"]["tp_nodes"]), ("ROLES_PENDANT_LINKS", T["roles"]["pendant_links"])]
    return kv


def shell_topo():
    """k31ctl.sh's fleet when the settings cannot be read (a stop, the node view, the logs, a dump): the topology alone"""
    try:
        kv = topo_shell()
    except ValueError as e:
        print(f"ERROR topology.yaml: {e}")
        return 1
    for k, v in kv:
        print(f"{k}={shlex.quote(str(v))}")
    return 0


# a conf of the first form (CONF_SCHEMA 1: IMAGE, ENGINE_BIN, PEXD_BIN, ENGINE_TREE, FRONT_TREE, MASTER, NCCL_HCA,
# SOCKET_IFNAME; the binaries and trees by name) to the package's (CONF_SCHEMA 2: RELEASE; the rest in topology.yaml)
SCHEMA1_KEYS = ("IMAGE", "ENGINE_BIN", "PEXD_BIN", "ENGINE_TREE", "FRONT_TREE", "MASTER", "NCCL_HCA", "SOCKET_IFNAME")


def conf_raw(path, keys):
    """values of keys of a conf as bash reads it, whatever the table says (a migration reads keys of before): {key: value}"""
    script = '. "$1" >/dev/null 2>&1; ' + "; ".join(f'printf "%s\\0" "${{{k}-__unset__}}"' for k in keys)
    out = subprocess.run(["bash", "-c", script, "bash", path], capture_output=True, timeout=10, env={"PATH": "/usr/bin:/bin", "HOME": HOME}).stdout
    got = out.decode("utf-8", "replace").split("\0")
    return {k: v for k, v in zip(keys, got) if v != "__unset__"}


SCHEMA3_KEYS = ("WEIGHT_SET", "WEIGHT_ENV", "PEX_MAP", "PEX_DIR", "TP_NODES", "PENDANT_LINKS", "MODEL")      # MODEL: now base/model at /w/model


def schema4_changes(path):
    """ a schema-3 conf's weight keys -> the parts' choices: WEIGHT_SET (adopted into parts by
    k31_weights.py adopt) -> EXPERTS (its experts part), WEIGHT_ENV's K31_HEAD -> HEAD (none: the engine's default, k6),
    DSPARK's path -> 1 / 0 (empty: 0) -> ({key: value}, why or None)"""
    old = conf_raw(path, list(SCHEMA3_KEYS) + ["DSPARK"])
    ch = {}
    ws = old.get("WEIGHT_SET", "")
    if ws:
        rec = w_json(os.path.join(W_DIR, "records", f"{ws}.json")) or {}
        xs = [p for p in (rec.get("adopted") or {}).get("parts", []) if p.startswith("experts-")]
        if rec.get("state") != "adopted" or not xs:
            return {}, f"the weight set {ws} is not adopted into parts yet (k31_weights.py adopt {ws} --confirm NAME first)"
        ch["EXPERTS"] = xs[0]
    else:
        ch["EXPERTS"] = ""      # the layout of before: nothing chosen (a start is refused until the launch screen chooses)
    if "WEIGHT_ENV" not in old:      # unset: the schema-3 launcher's default "K31_HEAD=bf16 K31_XMX=1 K31_PEX_DROP=1"
        ch["HEAD"] = "bf16"
    else:                            # set: as written (no K31_HEAD: the engine's default, k6)
        we = dict(w.split("=", 1) for w in old["WEIGHT_ENV"].split() if "=" in w)
        ch["HEAD"] = "bf16" if we.get("K31_HEAD", "k6") == "bf16" else "exl3-6"
    ch["DSPARK"] = "1" if old.get("DSPARK", "/w/dspark/Kimi-K3.1-Pro-DSpark") else "0"
    return ch, None


def migrate_conf(path, release):
    """the conf at path rewritten in place (a copy aside first): the schema-1 keys commented out, CONF_SCHEMA (now 3), RELEASE;
    a conf already of this schema only gets RELEASE when it has none. Prints what it did. 2 -> 3: only
    CONF_SCHEMA (WEIGHT_SET's default, empty, is the layout of before)"""
    L.conf = path
    L.conf_cache = None
    cur = conf_read()[0]
    if cur["CONF_SCHEMA"] > CONF_SCHEMA:
        print(f"ERROR the conf is of schema {cur['CONF_SCHEMA']}, newer than this release's {CONF_SCHEMA}: not changed")
        return 1
    if cur["CONF_SCHEMA"] == CONF_SCHEMA and (cur.get("RELEASE") or not release):
        print("MIGRATED " + json.dumps({"commented": {}, "set": {}, "already": CONF_SCHEMA}))
        return 0
    w4 = {}
    if cur["CONF_SCHEMA"] < 4:
        w4, why = schema4_changes(path)
        if why:
            print("ERROR " + why + ": not changed")
            return 1
    text = open(path).read()
    lines = text.split("\n")
    old = {}
    out = []
    for x in lines:
        m = re.match(r"^\s*([A-Z_0-9]+)=(.*)$", x)
        if m and m.group(1) in SCHEMA1_KEYS:
            old[m.group(1)] = m.group(2)
            out.append(f"# (schema 1, before the package) {x.strip()}")
        elif m and cur["CONF_SCHEMA"] < 4 and m.group(1) in SCHEMA3_KEYS:
            old[m.group(1)] = m.group(2)
            out.append(f"# (schema 3, before the weight parts) {x.strip()}")
        else:
            out.append(x)
    have = {re.match(r"^\s*([A-Z_0-9]+)=", x).group(1) for x in out if re.match(r"^\s*([A-Z_0-9]+)=", x)}
    changes = dict(w4, CONF_SCHEMA=str(CONF_SCHEMA))
    if release and ("RELEASE" not in have or not conf_read()[0].get("RELEASE")):
        changes["RELEASE"] = release
    t = time.time()
    shutil.copy2(path, path + ".bak-" + time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f".{int(t * 1e6) % 1000000:06d}")
    body = "\n".join(out).rstrip("\n") + "\n"
    for k, v in changes.items():
        line = f'{k}="{v}"'
        if re.search(rf"^\s*{k}=", body, re.M):
            body = re.sub(rf"^\s*{k}=.*$", line, body, count=1, flags=re.M)
        else:
            body += line + "\n"
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    if r.returncode:
        print("ERROR bash cannot read the result: " + r.stderr.decode()[:200])
        return 1
    write_atomic(path, body)
    L.conf_cache = None
    print("MIGRATED " + json.dumps({"commented": old, "set": changes}, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default=L.conf)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int)
    ap.add_argument("--shell-conf", metavar="CONF", help="print the checked settings for k31ctl.sh and exit")
    ap.add_argument("--shell-topo", action="store_true", help="print the topology for k31ctl.sh and exit")
    ap.add_argument("--migrate-conf", metavar="CONF", help="rewrite a conf to this CONF_SCHEMA (k31-install.sh) and exit")
    ap.add_argument("--release", default="", help="with --migrate-conf: the RELEASE to set when it has none")
    ap.add_argument("--check-conf", metavar="CONF", help="print the conf's errors (one line each) and exit 1 if any")
    ap.add_argument("--version", action="store_true")
    a = ap.parse_args()
    if a.version:
        print(VERSION)
        return
    if a.shell_conf:
        sys.exit(shell_conf(a.shell_conf))
    if a.shell_topo:
        sys.exit(shell_topo())
    if a.migrate_conf:
        sys.exit(migrate_conf(a.migrate_conf, a.release))
    if a.check_conf:
        L.conf = a.check_conf
        vals, _, bad = conf_read(with_bad=True)
        errs = dict(bad, **cross(vals))
        for k, v in errs.items():
            print(f"ERROR {k}: {v}")
        sys.exit(1 if errs else 0)
    L.conf = a.conf
    log_follow()
    port = L.port = a.port or conf_read()[0]["LAUNCHER_PORT"]
    srv = ThreadingHTTPServer((a.host, port), Handler)
    srv.daemon_threads = True
    L.start_conf = start_conf_of(load_json("start-conf.json"))
    L.run = (load_json("start-conf.json") or {}).get("run") or ""
    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=poll_nodes, daemon=True).start()
    threading.Thread(target=hang_watch, daemon=True).start()
    log(f"k31 launcher {VERSION} on {a.host}:{port}, conf {L.conf}, data {DATA}, front 127.0.0.1:{front_port()} (no key: the LAN only)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
