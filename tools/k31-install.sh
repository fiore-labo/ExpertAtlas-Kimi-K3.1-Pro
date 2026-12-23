#!/bin/bash
# k31-install.sh
# the K3.1 package on a DGX Spark fleet, run on the head node (topology.yaml's head) as the fleet's user.
# It lives in every release (/opt/k31/tools/k31-install.sh) and is copied to <root>/bin/ by init and every upgrade.
#
#   k31-install.sh [-r ROOT] COMMAND ...          ROOT: the fleet's root on this node (default: the root whose bin/ this is, else ~/expertatlas/kimi31)
#
#   stage NAME --tools DIR --k31 [HOST:]FILE --pexd [HOST:]FILE [--llg [HOST:]FILE]
#                      a release's contents in ROOT/stage/NAME (bin/k31, bin/pexd, tools/: the launcher, k31ctl.sh, the
#                      front, the panel, this script ...)
#   build NAME         the image k31:<YYYYMMDD>-<8 hex of the contents and the runtime> from ROOT/stage/NAME over the runtime
#                      k31-runtime:r3 (made first if it is not here: runtime_dockerfile, from NVIDIA's CUDA base image,
#                      NVIDIA's and Ubuntu's packages and PyPI), with /opt/k31/VERSION and MANIFEST.json; its record
#                      ROOT/releases/<release>.json. The same contents built again: the release that has them
#   assemble FILE      k31:<release> on this head from a package's k31-<release>.files.tar.zst (Fiore-lab's files
#                      only): each file checked against its MANIFEST.json, the runtime built here, the image and its record
#                      made. k31-bootstrap.sh runs it before init; for a new release, then upgrade RELEASE
#   push RELEASE [--via registry|save] [--nodes "IDS"]
#                      the release to every node of the topology: the head's registry (127.0.0.1:<registry_port>, the
#                      container k31-registry) pulled by each node over its own ssh tunnel; a node it fails on,
#                      or --via save: docker save | ssh docker load. Then verify
#   verify [RELEASE]   every node: k31:<release> with the release's layers and manifest; the record updated (exit 1: not all)
#   upgrade RELEASE [--restart]
#                      the release becomes the next start's (the conf's RELEASE) and the launcher's: the container
#                      k31-launcher replaced by the release's while the engine keeps running (the new launcher takes it
#                      over); a step that fails puts the conf and the launcher of before back. --restart: then the
#                      endpoint restarted with it and the inference check must pass. A release newer than this script's
#                      own is upgraded to by that release's k31-install.sh. init and upgrade also put the release's presets
#                      (tools/weights/presets/: the 3/4-bit experts combination of pendant4-map, its tables and placement)
#                      under ROOT where there are none
#   rollback [--restart]   upgrade to the release that ran before the current one (ROOT/releases/history)
#   status             the launcher, the releases (where each is), the conf's release, the registry, the history
#   launcher start|stop|restart [RELEASE]   the launcher container alone (default: the conf's RELEASE)
#   dev NAME --tools DIR --k31 [HOST:]FILE --pexd [HOST:]FILE [--llg [HOST:]FILE]
#                      a development stage on every node (ROOT/dev/NAME: bin/, tools/, MANIFEST.json); the settings'
#                      DEV_STAGE=NAME puts it over /opt/k31 at the next start (the release's image under it)
#   export RELEASE DIR the package for another fleet: DIR/k31-<release>.files.tar.zst (/opt/k31 of the image: Fiore-lab's
#                      files and bin/libllguidance.so (MIT, THIRD_PARTY_NOTICES.md); the receiver builds the runtime: assemble), k31-bootstrap.sh,
#                      k31-install.sh, topology.example.yaml, README.md / README.ja.md / README.zh-CN.md,
#                      K31_GUIDE_ja.md / _en.md / _zh-CN.md, K31_WEIGHTS_FORMAT_ja.md / _en.md / _zh-CN.md
# standard-map.bin, pendant4-map.bin, LICENSE, NOTICE,
#                      THIRD_PARTY_NOTICES.md, MANIFEST.json, SHA256SUMS
#   export-weights DIR [--sources "NAME ..."]   the extra weights (default ne-exl3-v3 and standard-map, as
#                      registered under source/) in DIR/k31-weights-extra-<date>/ with the model's LICENSE, README.md,
#                      SHA256SUMS: for another fleet's <root>/source/
#   prune [--keep N]   on every node the k31:<release> images nobody needs (not running, not the conf's, not the
#                      launcher's, not the one that ran before, not the newest N, default 3) untagged
#   init --release RELEASE [--topology FILE] [--head ID] [--source-nodes "ID,..."]
#                      the first install on a fleet (or this fleet taken over from the host launcher): the nodes checked,
#                      /run/k31 at boot (tmpfiles.d), ROOT's directories created on every node (and <root>/source/maps on
#                      each designated storage node), the launcher's own ssh key (authorized on every node, the known hosts
#                      from this user's), the conf moved to ROOT/conf and migrated, the registry, ROOT/bin, the release
#                      given out, the launcher started
#   pull-weights (--list | --profile tp4|tp8|tp8-exl3-2|tp8-pen4|tp8-pen8 | --weights KEY,...) [--head ID] [--source-nodes "ID,..."]
#                [--on KEY=NODE_ID ...] [--no-ne-exl3] [--no-dspark] [--force] [--verify-sha256|--skip-sha256]
#                [--hf-token-env VAR|--hf-token-stdin] [--dry-run]
#                      download and verify required base weights from Hugging Face directly onto the designated weight
#                      storage nodes (<root>/source/, head may share duties) using k31:<release>'s built-in huggingface_hub
#                      and hf-xet (no host pip/pipx needed; never auto-picks nodes when multiple storage nodes are set)
#   topology-check     the topology against the nodes: users, addresses, NCCL's device and GID, the Pendant cables (exit 1)
#   clockd install|remove|status [--up LO,HI|reset] [--down LO,HI] [--port P] [--nodes "IDS"]
# k31_clockd.py on every node (root, the systemd unit k31-clockd.service; this user's sudo
#                      without a password): the GPU clock down to --down (300,300 MHz) while the endpoint has no inference
#                      (the front asks it: the setting IDLE_CLOCK), back to --up before the next job. --up: the node's own
#                      cap (default: gpu-clock-cap.service's nvidia-smi -lgc, else reset = no lock). Only the head may ask.
#                      remove: the unit stopped (the clock up), its files to ~/trash/<date>/ of each node
#
# Nothing running is stopped but by upgrade --restart (asked for) and launcher stop|restart (the panel pauses; the
# engine keeps running). upgrade, launcher and init hold k31ctl.sh's lock (/run/k31/ctl.lock) while they swap the
# launcher: no start, stop or core change meanwhile. Deleted things go to ~/trash/<date>/ (never rm -rf). The ssh here is
# this user's own (BatchMode); the fleet: one user (topology's user), the same uid and root on every node.
set -u
ROOT=${K31_ROOT:-}
if [ -z "$ROOT" ]; then      # run as <root>/bin/k31-install.sh: that root (a root not ~/expertatlas/kimi31 needed -r every time)
  _d=$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)
  if [ "${_d##*/}" = bin ] && [ -d "${_d%/bin}/conf" ]; then ROOT=${_d%/bin}; else ROOT=$HOME/expertatlas/kimi31; fi
fi
while [ $# -gt 0 ]; do case "$1" in -r) ROOT=${2%/}; shift 2 ;; *) break ;; esac; done
CMD=${1:-}; [ $# -gt 0 ] && shift
U=$(id -u) G=$(id -g) UN=$(id -un)
SSHH="-o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=3"
RUNTIME=k31-runtime:r4
RELEASE_SERIES=R4.1
# the runtime's sources, pinned (runtime_dockerfile): NVIDIA's CUDA 13.0.1 base image (the manifest list's
# digest on Docker Hub) and the Python packages at the versions r2 ran (its dist-info); pip, setuptools and wheel are Ubuntu's
CUDA_BASE="nvidia/cuda:13.0.1-base-ubuntu24.04@sha256:f8ef28f579ea42a44b415d2c5d46f788e6a9b395c6c83f2929416e1fc192c143"
PIP_PINS_ALL="nvidia-nccl-cu13==2.30.7 transformers==5.15.1 tokenizers==0.22.2 tiktoken==0.14.0 huggingface_hub==1.28.0 hf-xet==1.8.0
 numpy==2.2.6 pillow==12.3.0 Jinja2==3.1.6 MarkupSafe==3.0.4 safetensors==0.8.0 regex==2026.7.19 requests==2.34.2 urllib3==2.8.0 idna==3.20
 certifi==2026.11.20 charset-normalizer==3.5.2 packaging==26.3 PyYAML==6.0.4 filelock==4.3.0 fsspec==2026.9.0 tqdm==4.70.1
 httpx==0.28.1 httpcore==1.0.9 h11==0.16.0 anyio==4.16.0 click==8.5.1 typer==0.29.2 rich==15.0.0 Pygments==2.21.0
 markdown-it-py==4.3.0 mdurl==0.1.2 shellingham==1.5.4 typing_extensions==4.16.0 typing-inspection==0.4.5 pydantic==2.14.4
 pydantic_core==2.50.5 annotated-types==0.8.0 annotated-doc==0.0.7"
REG_IMAGE=registry:2.8.3
TOOLS_LIST="k31_launcher.py k31_launch.py k31_ring_topo.py k31_ring_nccl_topo.py k31ctl.sh k31_openai.py k31_vision.py k31_schema.py k31_llg.py k31_gram.py k31_panel.py k31_think.py k31_cores_live.py k31_nvme_power.py k31_mix.py k31_place.py k31_clockd.py k31_panel.html k31-install.sh k31-bootstrap.sh K31_GUIDE_ja.md K31_GUIDE_en.md K31_GUIDE_zh-CN.md K31_WEIGHTS_FORMAT_ja.md K31_WEIGHTS_FORMAT_en.md K31_WEIGHTS_FORMAT_zh-CN.md README.md.in README.ja.md.in README.zh-CN.md.in topology.example.yaml LICENSE NOTICE THIRD_PARTY_NOTICES.md"
# the weights tool (tools/weights/: k31_weights.py, its receiver and the cutting tools)
WEIGHTS_LIST="k31_weights.py k31_wrecv.py k31_hf_pull.py tp8_reslice.py tp8_reslice_ne_exl3.py tp8_dsa_indexer.py tp8_latup_all.py latup_bf16.py mx4_pack.py x3_pack.py arq_pack.py vision_pack.py"
PKG_MAPS="standard-map pendant4-map"      # the maps shipped as <name>.bin with a release (export), each with its list in tools/weights/sources/
TRASH=$HOME/trash/$(TZ=Asia/Tokyo date +%F)
LOCKF=/run/k31/ctl.lock LOCK_HELD=0 INIT_TMP=
say() { echo "$*"; }
die() { echo "ERROR $*" >&2; exit 1; }
now() { date +%s; }
on_exit() {
  [ "$LOCK_HELD" = 1 ] && [ "$(cut -d' ' -f1 $LOCKF 2>/dev/null)" = $$ ] && rm -f $LOCKF
  [ -n "$INIT_TMP" ] && [ -d "$INIT_TMP" ] && mkdir -p "$TRASH" && mv "$INIT_TMP" "$TRASH/init-$(date +%H%M%S)"
  return 0
}
trap on_exit EXIT
# a release's layers as one hash: the diff IDs in order, a space after each (k31ctl.sh checks the same before a start)
LAYERS_CMD='docker image inspect -f "{{range .RootFS.Layers}}{{.}} {{end}}" "$IMG" 2>/dev/null | sha256sum | cut -c1-64'
layers_of() { IMG=$1 bash -c "$LAYERS_CMD"; }
label_of() { docker image inspect -f "{{index .Config.Labels \"$2\"}}" "$1" 2>/dev/null; }
valid_rel() { [[ "$1" =~ ^[0-9]{8}-[0-9a-f]{8}$ ]]; }
rec() { echo "$ROOT/releases/$1.json"; }
# JSON with the host's python3 (DGX OS has it; standard library only)
pyj() { python3 -c "$@"; }
jget() { pyj "import json,sys
d = json.load(sys.stdin)
for k in sys.argv[1].split('.'):
    d = (d or {}).get(k) if isinstance(d, dict) else None
print('' if d is None else (json.dumps(d) if isinstance(d, (dict, list, bool)) else d))" "$1" 2>/dev/null; }

# k31_launcher.py of an image on this node's root: the topology, the conf's checks and migration (ro; rw: conf/ writable)
kpy() {
  local img=$1; shift; local m="--mount type=bind,src=$ROOT,dst=/w,readonly"
  if [ "${1:-}" = rw ]; then shift; m="$m --mount type=bind,src=$ROOT/conf,dst=/w/conf"; fi
  docker run --rm --network none --log-driver none -u $U:$G -e K31_DATA=/w -e HOME=/tmp --read-only --tmpfs /tmp $m \
    --entrypoint '' "$img" python3 /opt/k31/tools/k31_launcher.py "$@"
}
topo_load() {      # topo_load IMG [head]: the topology's shell variables (HOST_ROOT, HEAD, FLEET, NODE_ADDR_<id> ...)
  local s
  s=$(kpy "$1" --shell-topo 2>&1) || die "topology: $(echo "$s" | tail -1)"
  eval "$s"
  HEAD=${HEAD_NODE:-${HEAD:-}}      # the head's id: HEAD_NODE from the release of the weight parts on (HEAD before)
  [ "$HOST_ROOT" = "$ROOT" ] || die "topology.yaml's host_root $HOST_ROOT is not this root $ROOT"
  [ "$TOPO_USER" = "$UN" ] || die "topology.yaml's user $TOPO_USER is not this user $UN"
  if [ "${2:-}" = head ]; then      # (this script runs the head's docker here)
    ip -4 -o addr show 2>/dev/null | grep -q " $(addr $HEAD)/" || die "this is not the head $(name $HEAD) ($(addr $HEAD)): run it there"
  fi
}
addr() { local v=NODE_ADDR_$1; echo "${!v}"; }
name() { local v=NODE_NAME_$1; echo "${!v:-node-$1}"; }
ssh_opts() {
  if [ -f "$ROOT/conf/ssh/k31_ed25519" ] && [ -f "$ROOT/conf/ssh/known_hosts" ]; then
    echo "-i $ROOT/conf/ssh/k31_ed25519 -o IdentitiesOnly=yes -o UserKnownHostsFile=$ROOT/conf/ssh/known_hosts -o StrictHostKeyChecking=yes $SSHH"
  else
    echo "$SSHH"
  fi
}
ssh_fleet() { ssh $(ssh_opts) "$@"; }
patch_topo_roles() {      # patch_topo_roles FILE [HEAD_ID] [SOURCE_NODES_SPEC]
  local tf=$1 hid=${2:-} sn=${3:-}
  [ -z "$hid" ] && [ -z "$sn" ] && return 0
  pyj "
import os, re, sys
p, hid, sn = sys.argv[1], sys.argv[2].strip(), sys.argv[3].strip()
txt = open(p, encoding='utf-8').read()
if hid:
    if not re.fullmatch(r'[0-9]+', hid):
        sys.exit(f'--head must be a node ID integer, got {hid!r}')
    if re.search(r'(?m)^(\s*head\s*:\s*)[0-9]+', txt):
        txt = re.sub(r'(?m)^(\s*head\s*:\s*)[0-9]+', lambda m: m.group(1) + hid, txt, count=1)
    else:
        txt = 'head: ' + hid + '\n' + txt
if sn:
    ids = []
    for x in re.findall(r'[0-9]+', sn):
        if int(x) not in ids:
            ids.append(int(x))
    if not ids:
        sys.exit(f'--source-nodes has no valid node IDs: {sn!r}')
    arr = '[' + ', '.join(str(x) for x in ids) + ']'
    if re.search(r'(?m)^(\s*source_nodes\s*:\s*)(\[[^\]]*\]|[^#\n]+)', txt):
        txt = re.sub(r'(?m)^(\s*source_nodes\s*:\s*)(\[[^\]]*\]|[^#\n]+)', lambda m: m.group(1) + arr, txt, count=1)
    elif re.search(r'(?m)^(\s*head\s*:.*)$', txt):
        txt = re.sub(r'(?m)^(\s*head\s*:.*)$', lambda m: m.group(1) + '\nsource_nodes: ' + arr, txt, count=1)
    else:
        txt = txt.rstrip('\n') + '\nsource_nodes: ' + arr + '\n'
tmp = p + '.tmp.' + str(os.getpid())
with open(tmp, 'w', encoding='utf-8') as f:
    f.write(txt)
os.replace(tmp, p)
" "$tf" "$hid" "$sn" || die "topology update failed"
}
set_conf_key() {      # set_conf_key KEY VAL: update ROOT/conf/k31.conf atomically and notify running launcher if up
  local k=$1 val=$2 cf="$ROOT/conf/k31.conf"
  [ -f "$cf" ] || return 0
  pyj "
import os, re, sys
p, k, v = sys.argv[1:4]
lines = open(p, encoding='utf-8').read().splitlines()
ln = f'{k}=\"{v}\"'
for i, x in enumerate(lines):
    if re.match(rf'^\s*{re.escape(k)}=', x):
        lines[i] = ln
        break
else:
    lines.append(ln)
tmp = p + '.tmp.' + str(os.getpid())
with open(tmp, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines).rstrip('\n') + '\n')
os.replace(tmp, p)
" "$cf" "$k" "$val" || return 1
  if docker inspect -f '{{.State.Running}}' k31-launcher 2>/dev/null | grep -q true; then
    api POST /v1/launch/settings "{\"values\": {\"$k\": \"$val\"}}" >/dev/null 2>&1 || true
  fi
}
conf_get() { [ -f "$ROOT/conf/k31.conf" ] && bash -c ". '$ROOT/conf/k31.conf' >/dev/null 2>&1; printf '%s' \"\${$1:-}\""; }
# the image to read the topology and the conf with: the launcher's, else the conf's release, else the newest k31:* here
tool_image() {
  local v
  v=$(docker inspect -f '{{index .Config.Labels "k31.release"}}' k31-launcher 2>/dev/null)
  [ -z "$v" ] && v=$(conf_get RELEASE)
  [ -n "$v" ] && docker image inspect "k31:$v" >/dev/null 2>&1 && { echo "k31:$v"; return; }
  v=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '^k31:[0-9]{8}-[0-9a-f]{8}$' | sort -r | head -1)
  [ -n "$v" ] && { echo "$v"; return; }
  die "no k31:<release> image on this node (k31-bootstrap.sh loads one, build makes one)"
}
lport() { jget "$1"; }
lport_of() { local p; p=$(conf_get LAUNCHER_PORT); echo "${p:-8141}"; }
api() {      # api METHOD PATH [BODY]: the launcher's answer (its port from the conf)
  if [ -n "${3:-}" ]; then curl -s -m 30 -X "$1" -H 'Content-Type: application/json' -d "$3" "http://127.0.0.1:$(lport_of)$2"
  else curl -s -m 30 -X "$1" "http://127.0.0.1:$(lport_of)$2"; fi
}
api_code() {      # api_code METHOD PATH [BODY]: "<http code> <body>"
  local out
  out=$(curl -s -m 30 -w '\n%{http_code}' -X "$1" -H 'Content-Type: application/json' ${3:+-d "$3"} "http://127.0.0.1:$(lport_of)$2")
  echo "${out##*$'\n'} ${out%$'\n'*}"
}
history_add() { mkdir -p "$ROOT/releases"; echo "$(now) $(TZ=Asia/Tokyo date '+%F %T') $1 $2" >> "$ROOT/releases/history"; }
# k31ctl.sh's lock: no start, stop or core change while the launcher is swapped.
# flock on the file (fd 8), the same as k31ctl.sh (fd 9) and tools/weights/k31_weights.py: was a pid in the file
ctl_lock() {
  [ -d /run/k31 ] && [ -w /run/k31 ] || die "/run/k31 is not writable (init: tmpfiles.d)"
  exec 8>>$LOCKF || die "the lock $LOCKF cannot be opened"
  flock -n 8 || { local h; h=$(head -c 160 $LOCKF 2>/dev/null | tr '\n' ' '); exec 8>&-; die "another k31 operation holds the lock ($h): try again when it has ended"; }
  echo "k31-install $1 pid $$ since $(date '+%F %T')" > $LOCKF
  LOCK_HELD=1
}
ctl_unlock() { [ "$LOCK_HELD" = 1 ] && { flock -u 8; exec 8>&-; }; LOCK_HELD=0; }

# ---------------------------------------------------------------- stage / build
fetch() {      # fetch [HOST:]FILE DEST: a file from this node or another (scp)
  case "$1" in *:*) scp -q $SSHH -p "$1" "$2" ;; *) cp -p "$1" "$2" ;; esac
}
do_stage() {      # do_stage DIR --tools T --k31 K --pexd P [--llg L]
  local dir=$1; shift; local tools= k31= pexd= llg= f
  while [ $# -gt 0 ]; do case "$1" in --tools) tools=$2 ;; --k31) k31=$2 ;; --pexd) pexd=$2 ;; --llg) llg=$2 ;; *) die "stage: $1?" ;; esac; shift 2; done
  [ -n "$tools" ] && [ -n "$k31" ] && [ -n "$pexd" ] || die "stage NAME --tools DIR --k31 [HOST:]FILE --pexd [HOST:]FILE [--llg [HOST:]FILE]"
  # the structured
  # output's grammar library (llguidance 1.9.1, aarch64) as bin/libllguidance.so: the engine opens it beside its binary, the
  # front at <tools>/../bin/. --llg, else ROOT/source/libllguidance.so; without it the release runs with the feature off
  [ -z "$llg" ] && [ -f "$ROOT/source/libllguidance.so" ] && llg=$ROOT/source/libllguidance.so
  [ -e "$dir" ] && { mkdir -p "$TRASH"; mv "$dir" "$TRASH/stage-$(basename "$dir")-$(date +%H%M%S)"; }
  mkdir -p "$dir/bin" "$dir/tools"
  for f in $TOOLS_LIST; do cp -p "$tools/$f" "$dir/tools/" || die "stage: $tools/$f"; done
  mkdir -p "$dir/tools/weights"
  for f in $WEIGHTS_LIST; do cp -p "$tools/weights/$f" "$dir/tools/weights/" || die "stage: $tools/weights/$f"; done
  # a tool of tools/weights/ left out of WEIGHTS_LIST is a release that fails its first make (x3_pack.py, 20261130-ea8aa47c)
  for f in "$tools"/weights/*.py; do case " $WEIGHTS_LIST " in *" $(basename "$f") "*) ;; *) die "stage: $f is not in WEIGHTS_LIST" ;; esac; done
  mkdir -p "$dir/tools/weights/sources"      # the lists of the known sources (source auto: names and sizes)
  cp -p "$tools"/weights/sources/*.json "$dir/tools/weights/sources/" || die "stage: $tools/weights/sources/"
  # the presets: the publishers' experts combination of
  # pendant4-map (EXL3-3 + MXFP4, the 3/4-bit experts), its tables, its placement and the counts they were chosen by, as
  # ROOT-relative files (init / upgrade put the ones not there yet: presets_put)
  if [ -d "$tools/weights/presets" ]; then cp -rp "$tools/weights/presets" "$dir/tools/weights/" || die "stage: $tools/weights/presets"; fi
  fetch "$k31" "$dir/bin/k31" || die "stage: $k31"
  fetch "$pexd" "$dir/bin/pexd" || die "stage: $pexd"
  if [ -n "$llg" ]; then fetch "$llg" "$dir/bin/libllguidance.so" || die "stage: $llg"; chmod 0644 "$dir/bin/libllguidance.so"
  else say "NOTE stage: no grammar library (--llg or $ROOT/source/libllguidance.so): structured output is off in this release"; fi
  local bsrc=""
  if [ -d "$tools/benchmarks" ]; then bsrc="$tools/benchmarks"
  elif [ -d "$tools/../benchmarks" ]; then bsrc="$tools/../benchmarks"; fi
  if [ -n "$bsrc" ]; then
    mkdir -p "$dir/tools/benchmarks"
    cp -p "$bsrc"/*.md "$bsrc"/*.json "$dir/tools/benchmarks/" || die "stage: $bsrc"
  fi
  chmod 0755 "$dir/bin/k31" "$dir/bin/pexd" "$dir/tools/k31ctl.sh" "$dir/tools/k31-install.sh" "$dir/tools/k31-bootstrap.sh"
  # SOURCE goes into the image's MANIFEST.json: the files' sha and the day only (no path, user or host);
  # where they came from stays in SOURCE.local here (not in the image)
  printf 'tools %s\nk31 %s\npexd %s\nllg %s\nstaged %s by %s on %s\n' "$tools" "$k31" "$pexd" "${llg:--}" "$(TZ=Asia/Tokyo date '+%F %T %Z')" "$UN" "$(hostname)" > "$dir/SOURCE.local"
  printf 'tools %s files\nk31 sha256 %s\npexd sha256 %s\nllg sha256 %s\nstaged %s\n' "$(cd "$dir" && find tools -type f | wc -l)" "$(sha256sum "$dir/bin/k31" | cut -c1-16)" \
    "$(sha256sum "$dir/bin/pexd" | cut -c1-16)" "$([ -f "$dir/bin/libllguidance.so" ] && sha256sum "$dir/bin/libllguidance.so" | cut -c1-16 || echo -)" "$(TZ=Asia/Tokyo date '+%F')" > "$dir/SOURCE"
  say "STAGED $dir: $(cd "$dir" && find bin tools -type f | wc -l) files, $(du -sh "$dir" | cut -f1)"
}
stage() { local n=${1:-}; [[ "$n" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || die "stage NAME ..."; shift; do_stage "$ROOT/stage/$n" "$@"; }
runtime_dockerfile() {      # the runtime's recipe (stdout): the same on every fleet, built where it runs
  local PIP_PINS; PIP_PINS=$(echo ${PIP_PINS_ALL})      # one line (the RUN below)
  cat <<EOF
# k31-runtime:r4: what bin/k31, bin/pexd and tools/ need at run time, built on each
# fleet's head from the publishers' own sources (the package carries none of it): NVIDIA's CUDA base image (pinned), the
# CUDA runtime and cuBLAS from NVIDIA's CUDA repository, rdma-core, ssh / curl / ping and Python 3.12 from Ubuntu, NCCL
# and the tokenizer's packages from PyPI (pinned). No compiler, no headers: the engine is built elsewhere (r2 had them:
# NVIDIA's CUDA EULA makes nvcc and the headers internal-use only). The binaries need libcudart, libcublas(Lt), libnccl,
# libibverbs (+ the mlx5 provider) and libstdc++ (readelf -d). Made again only when this recipe changes (a new r<N>)
FROM $CUDA_BASE
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \\
 && apt-get install -y --no-install-recommends --allow-downgrades --allow-change-held-packages \\
      cuda-cudart-13-0=13.0.96-1 libcublas-13-0=13.1.1.3-1 \\
      libibverbs1 ibverbs-providers libnl-3-200 libnl-route-3-200 \\
      python3 python3-pip ca-certificates openssh-client curl iputils-ping \\
 && apt-get clean && rm -rf /var/lib/apt/lists/*
RUN printf '%s\\n' $PIP_PINS > /tmp/pins.txt \\
 && pip install --no-cache-dir --break-system-packages -c /tmp/pins.txt \\
      nvidia-nccl-cu13 transformers tokenizers tiktoken huggingface_hub numpy pillow jinja2 safetensors regex \\
 && rm -rf /root/.cache /tmp/pins.txt \\
 && test -f /usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2 \\
 && python3 -c "import transformers, tiktoken, tokenizers, numpy, PIL, safetensors" && ssh -V && curl --version | head -1
ENV PATH=/usr/local/cuda/bin:\${PATH}
LABEL org.opencontainers.image.title="k31-runtime" k31.runtime="r4"
WORKDIR /w
EOF
}
runtime_build() {      # k31-runtime:r3 (runtime_dockerfile): CUDA runtime + cuBLAS, NCCL, rdma-core, python + tokenizer, ssh, curl, ping
  docker image inspect $RUNTIME >/dev/null 2>&1 && return 0
  local d; mkdir -p "$ROOT/stage" "$TRASH"; d=$(mktemp -d "$ROOT/stage/.runtime.XXXXXX")
  runtime_dockerfile > "$d/Dockerfile"
  say "the runtime $RUNTIME: building (NVIDIA's CUDA base image, NVIDIA's and Ubuntu's packages, PyPI: a few minutes)"
  # the build's own output kept (a fleet's network or a mirror is the usual failure): its last lines on failure
  # --no-cache: every layer from the sources (made once a fleet; a cache of before would hide a source that went away)
  docker build --progress=plain --no-cache -t $RUNTIME "$d" > "$d/build.log" 2>&1 || { tail -25 "$d/build.log" >&2; mv "$d" "$TRASH/"; die "the runtime did not build (its log: $TRASH/$(basename "$d")/build.log)"; }
  mv "$d" "$TRASH/"
  say "the runtime $RUNTIME: $(docker image inspect -f '{{.Size}}' $RUNTIME | awk '{printf "%.2f GB", $1/1e9}')"
}
release_dockerfile() {      # release_dockerfile VER MSHA SCHEMA (stdout): k31:VER over the runtime (build here, assemble elsewhere)
  cat <<EOF
# k31:$1 (k31-install.sh build / assemble): the K3.1 release over the runtime
FROM $RUNTIME
COPY bin /opt/k31/bin
COPY tools /opt/k31/tools
COPY VERSION MANIFEST.json /opt/k31/
ENV PYTHONDONTWRITEBYTECODE=1 K31_PACKAGE=1
LABEL org.opencontainers.image.title="k31" k31.release="$1" k31.manifest_sha256="$2" k31.conf_schema="$3" k31.runtime="$RUNTIME"
WORKDIR /w
EOF
}
build() {
  local n=${1:-} dir hash ver f old schema rtl
  [[ "$n" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || die "build NAME (a stage)"
  dir=$ROOT/stage/$n
  [ -x "$dir/bin/k31" ] && [ -x "$dir/bin/pexd" ] && [ -f "$dir/tools/k31_launcher.py" ] || die "build: $dir is not a stage (stage first)"
  for f in $TOOLS_LIST; do [ -f "$dir/tools/$f" ] || die "build: $dir/tools/$f is missing"; done
  for f in $WEIGHTS_LIST; do [ -f "$dir/tools/weights/$f" ] || die "build: $dir/tools/weights/$f is missing"; done
  schema=$(sed -n 's/^CONF_SCHEMA = \([0-9]*\)$/\1/p' "$dir/tools/k31_launcher.py")
  [ -n "$schema" ] || die "build: no CONF_SCHEMA in k31_launcher.py"
  [ "$(df -k --output=avail /var/lib/docker 2>/dev/null | tail -1 | tr -d " ")" -gt 10485760 ] 2>/dev/null || die "build: under 10 GB free for docker"
  runtime_build
  # the version's hash: each file's path, mode and sha256 (sorted) and the runtime's layers; the same
  # contents over the same runtime are the same release (its record is never written again)
  rtl=$(layers_of $RUNTIME)
  hash=$( { cd "$dir" && find bin tools -type f -printf '%p %m\n' | LC_ALL=C sort && find bin tools -type f | LC_ALL=C sort | xargs sha256sum; echo "runtime $rtl"; } | sha256sum | cut -c1-64)
  old=$(grep -l "\"content_sha256\": \"$hash\"" "$ROOT"/releases/*.json 2>/dev/null | head -1)
  if [ -n "$old" ]; then
    ver=$(basename "$old" .json)
    docker image inspect "k31:$ver" >/dev/null 2>&1 && { say "BUILT k31:$ver (the same contents, already built)"; return 0; }
    die "k31:$ver (these contents) is no longer on this node: load it back (export / docker save from a node that has it); a build again would not be the same image"
  fi
  ver=$(TZ=Asia/Tokyo date +%Y%m%d)-${hash:0:8}
  mkdir -p "$ROOT/releases"
  local head; head=$(pyj "import yaml; print(yaml.safe_load(open('$ROOT/conf/topology.yaml'))['head'])" 2>/dev/null); head=${head:-head}      # (the record's first node)
  pyj "
import hashlib, json, os, sys, time
d, ver, h, schema, rt, rtl, ser = sys.argv[1:8]
files = {}
for top in ('bin', 'tools'):
    for a, _, fs in os.walk(os.path.join(d, top)):
        for f in sorted(fs):
            p = os.path.join(a, f)
            files[os.path.relpath(p, d)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
src = open(os.path.join(d, 'SOURCE')).read().strip().splitlines() if os.path.exists(os.path.join(d, 'SOURCE')) else []
m = {'format': 'k31-release', 'version': ver, 'series': ser or None, 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'conf_schema': int(schema),
     'runtime': rt, 'runtime_layers_sha256': rtl, 'target': 'linux/arm64, NVIDIA GB10 (DGX Spark), sm_121a', 'content_sha256': h,
     'source': src, 'files': dict(sorted(files.items()))}
json.dump(m, open(os.path.join(d, 'MANIFEST.json'), 'w'), indent=1)
open(os.path.join(d, 'VERSION'), 'w').write(ver + '\n')
" "$dir" "$ver" "$hash" "$schema" "$RUNTIME" "$rtl" "${RELEASE_SERIES:-}" || die "build: MANIFEST.json"
  local msha; msha=$(sha256sum < "$dir/MANIFEST.json" | cut -c1-64)
  release_dockerfile "$ver" "$msha" "$schema" > "$dir/Dockerfile"
  printf 'Dockerfile\nSOURCE\nSOURCE.local\n' > "$dir/.dockerignore"
  docker build -q -t "k31:$ver" "$dir" >/dev/null || die "build: docker build"
  local lay; lay=$(layers_of "k31:$ver")
  pyj "
import json, os, sys, time
ver, img, lay, msha, schema, h, head = sys.argv[1:8]
m = json.load(open(sys.argv[8]))
r = {'version': ver, 'series': m.get('series'), 'image': img, 'layers_sha256': lay, 'manifest_sha256': msha, 'conf_schema': int(schema), 'content_sha256': h,
     'created': m['created'], 'source': m['source'], 'nodes': {head: {'state': 'ok', 'unix': int(time.time())}}}
out = sys.argv[9]
json.dump(r, open(out + '.new', 'w'), indent=1); os.replace(out + '.new', out)
" "$ver" "k31:$ver" "$lay" "$msha" "$schema" "$hash" "$head" "$dir/MANIFEST.json" "$(rec "$ver")" || die "build: the record"
  history_add build "$ver"
  say "BUILT k31:$ver${RELEASE_SERIES:+ ($RELEASE_SERIES)} ($(docker image inspect -f '{{.Size}}' "k31:$ver" | awk '{printf "%.2f GB", $1/1e9}'), $(pyj "import json; print(len(json.load(open('$dir/MANIFEST.json'))['files']))") files, conf schema $schema)"
}

# ---------------------------------------------------------------- registry / push / verify
rec_ok() {      # a record that reads and has its fields
  [ -f "$(rec "$1")" ] && pyj "import json,sys; r = json.load(open(sys.argv[1])); assert r['version'] == sys.argv[2] and r['layers_sha256'] and r['manifest_sha256'] and r['conf_schema']" "$(rec "$1")" "$1" 2>/dev/null
}
rec_ensure() {      # a release's record made from its image here when there is none (an image loaded from another fleet)
  local v=$1 lay msha schema m
  rec_ok "$v" && return 0
  [ -f "$(rec "$v")" ] && { mkdir -p "$TRASH"; mv "$(rec "$v")" "$TRASH/$v.json.bad-$(date +%H%M%S)"; say "NOTE the record of $v did not read: put aside"; }
  docker image inspect "k31:$v" >/dev/null 2>&1 || return 1
  lay=$(layers_of "k31:$v"); msha=$(label_of "k31:$v" k31.manifest_sha256); schema=$(label_of "k31:$v" k31.conf_schema)
  [ -n "$msha" ] && [ -n "$schema" ] || return 1
  m=$(docker run --rm --log-driver none --entrypoint '' "k31:$v" cat /opt/k31/MANIFEST.json) || return 1
  [ "$(printf '%s' "$m" | sha256sum | cut -c1-64)" = "$msha" ] || [ "$(printf '%s\n' "$m" | sha256sum | cut -c1-64)" = "$msha" ] || { say "NOTE k31:$v's MANIFEST.json is not its label's"; return 1; }
  mkdir -p "$ROOT/releases"
  printf '%s' "$m" | pyj "
import json, os, sys
m = json.load(sys.stdin)
v, lay, msha, schema, out = sys.argv[1:6]
json.dump({'version': v, 'series': m.get('series'), 'image': 'k31:' + v, 'layers_sha256': lay, 'manifest_sha256': msha, 'conf_schema': int(schema),
           'content_sha256': m.get('content_sha256'), 'created': m.get('created'), 'source': m.get('source'), 'nodes': {}}, open(out + '.new', 'w'), indent=1)
os.replace(out + '.new', out)
" "$v" "$lay" "$msha" "$schema" "$(rec "$v")" && say "  the record of $v made from its image"
}
registry_up() {      # the head's registry (127.0.0.1:<registry_port>), checked to answer there
  local rp=${REGISTRY_PORT:-5000} img
  if docker inspect k31-registry >/dev/null 2>&1; then
    [ "$(docker inspect -f '{{.State.Running}}' k31-registry)" = true ] || docker start k31-registry >/dev/null || { say "NOTE the registry does not start"; return 1; }
    docker port k31-registry 5000/tcp 2>/dev/null | grep -qx "127.0.0.1:$rp" || { say "NOTE the container k31-registry is not on 127.0.0.1:$rp (another one?): not used"; return 1; }
  else
    docker image inspect $REG_IMAGE >/dev/null 2>&1 || docker pull -q $REG_IMAGE >/dev/null || { say "NOTE the registry image $REG_IMAGE cannot be pulled"; return 1; }
    img=$(docker image inspect -f '{{index .RepoDigests 0}}' $REG_IMAGE 2>/dev/null); img=${img:-$REG_IMAGE}
    mkdir -p "$ROOT/registry"
    docker run -d --name k31-registry --restart unless-stopped -p 127.0.0.1:$rp:5000 -u $U:$G --log-driver none \
      --mount type=bind,src=$ROOT/registry,dst=/var/lib/registry -e REGISTRY_STORAGE_DELETE_ENABLED=true \
      --label k31.role=registry "$img" >/dev/null || { say "NOTE the registry did not start"; return 1; }
  fi
  for _ in $(seq 1 20); do curl -sf -m 2 http://127.0.0.1:$rp/v2/ >/dev/null && return 0; sleep 0.5; done
  say "NOTE the registry does not answer on 127.0.0.1:$rp"; return 1
}
node_check() {      # node_check N VER LAYERS MSHA: "ok" | "missing" | "mismatch <why>" (over ssh; the head locally)
  local n=$1 v=$2 lay=$3 msha=$4 out
  local cmd="IMG=k31:$v; l=\$($LAYERS_CMD); m=\$(docker image inspect -f '{{index .Config.Labels \"k31.manifest_sha256\"}}' \$IMG 2>/dev/null); \
    if ! docker image inspect \$IMG >/dev/null 2>&1; then echo missing; elif [ \"\$l\" != $lay ]; then echo 'mismatch layers'; elif [ \"\$m\" != $msha ]; then echo 'mismatch manifest'; else echo ok; fi"
  if [ "$n" = "$HEAD" ]; then out=$(bash -c "$cmd"); else out=$(timeout 30 ssh -n $SSHH "$(addr $n)" "$cmd" 2>/dev/null); fi
  echo "${out:-unknown (no answer)}"
}
rec_nodes() {      # rec_nodes VER FILE: the record's nodes from lines "<id> <state ...>" in FILE (one writer at a time)
  local p; p=$(rec "$1")
  flock "$p.lock" python3 -c "
import json, os, sys, tempfile, time
p, f = sys.argv[1:3]
r = json.load(open(p))
for line in open(f):
    n, _, st = line.strip().partition(' ')
    if n:
        r.setdefault('nodes', {})[n] = {'state': st.split()[0] if st else 'unknown', 'why': st, 'unix': int(time.time())}
fd, t = tempfile.mkstemp(dir=os.path.dirname(p), prefix='.' + os.path.basename(p) + '.')
with os.fdopen(fd, 'w') as o:
    json.dump(r, o, indent=1); o.flush(); os.fsync(o.fileno())
os.replace(t, p)
" "$p" "$2"
}
verify() {
  local v= nodes= lay msha n pids= d bad=
  while [ $# -gt 0 ]; do case "$1" in --nodes) nodes=$2; shift 2 ;; *) [ -z "$v" ] && v=$1 || die "verify [RELEASE] [--nodes IDS]"; shift ;; esac; done
  [ -z "$v" ] && v=$(conf_get RELEASE)
  valid_rel "$v" || die "verify [RELEASE] [--nodes IDS]"
  rec_ensure "$v" || die "no record of $v and no k31:$v here (build it, or load it)"
  topo_load "$(tool_image)" head
  [ -z "$nodes" ] && nodes=$FLEET
  lay=$(pyj "import json; print(json.load(open('$(rec "$v")'))['layers_sha256'])")
  msha=$(pyj "import json; print(json.load(open('$(rec "$v")'))['manifest_sha256'])")
  mkdir -p "$TRASH"; d=$(mktemp -d "$ROOT/releases/.verify.XXXXXX")
  for n in $nodes; do ( echo "$n $(node_check $n $v $lay $msha)" > "$d/$n" ) & pids="$pids $!"; done
  wait $pids
  cat "$d"/* > "$d/all"
  rec_nodes "$v" "$d/all" || { mv "$d" "$TRASH/verify-$v-$(date +%H%M%S)"; die "the record of $v was not written"; }
  for n in $nodes; do read -r _ st < "$d/$n"; printf '  %-10s %s\n' "$(name $n)" "$st"; [ "${st%% *}" = ok ] || bad="$bad $(name $n)"; done
  mv "$d" "$TRASH/verify-$v-$(date +%H%M%S)"
  [ -z "$bad" ] && { say "VERIFIED $v on $(echo $nodes | wc -w) node(s)"; return 0; }
  say "NOT VERIFIED $v:$bad"; return 1
}
push() {
  local v=${1:-} via=auto nodes= n pids= d rp port f st
  shift || true
  while [ $# -gt 0 ]; do case "$1" in --via) via=$2 ;; --nodes) nodes=$2 ;; *) die "push: $1?" ;; esac; shift 2; done
  valid_rel "$v" || die "push RELEASE [--via registry|save] [--nodes IDS]"
  docker image inspect "k31:$v" >/dev/null 2>&1 || die "k31:$v is not on this node (build it first)"
  rec_ensure "$v" || die "no record of $v"
  topo_load "k31:$v" head
  rp=$REGISTRY_PORT
  [ -z "$nodes" ] && nodes=$FLEET
  local lay msha; lay=$(layers_of "k31:$v"); msha=$(label_of "k31:$v" k31.manifest_sha256)
  mkdir -p "$TRASH"; d=$(mktemp -d "$ROOT/releases/.push.XXXXXX")
  local regok=0
  if [ "$via" != save ]; then
    if registry_up && docker tag "k31:$v" "127.0.0.1:$rp/k31:$v" && docker push -q "127.0.0.1:$rp/k31:$v" >/dev/null; then regok=1; docker rmi "127.0.0.1:$rp/k31:$v" >/dev/null 2>&1
    else say "NOTE the registry cannot take k31:$v: every node by save / load"; fi
  fi
  # the nodes 4 at a time (the TP keeps serving while the layers arrive); each by its own tunnel to the head's registry
  # (no shared ssh master: the tunnel ends with the pull), else save | load with every stage's exit checked
  local q=0
  for n in $nodes; do
    [ "$n" = "$HEAD" ] && continue
    st=$(node_check $n $v $lay $msha); [ "$st" = ok ] && { echo "$n ok (already)" > "$d/$n"; continue; }
    (
      set -o pipefail
      ok=0
      if [ $regok = 1 ]; then
        port=$((15000 + n))
        timeout 900 ssh -n $SSHH -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes -R 127.0.0.1:$port:127.0.0.1:$rp "$(addr $n)" \
          "docker pull -q 127.0.0.1:$port/k31:$v >/dev/null && docker tag 127.0.0.1:$port/k31:$v k31:$v && docker rmi 127.0.0.1:$port/k31:$v >/dev/null" 2>"$d/$n.err" && ok=1
      fi
      if [ $ok = 0 ]; then
        docker save "k31:$v" | timeout 1800 ssh $SSHH -o ControlMaster=no -o ControlPath=none "$(addr $n)" "docker load -q >/dev/null" 2>>"$d/$n.err" && ok=2
      fi
      echo "$n $([ $ok = 1 ] && echo registry || { [ $ok = 2 ] && echo save || echo "failed: $(tail -1 "$d/$n.err")"; })" > "$d/$n"
    ) & pids="$pids $!"
    q=$((q + 1)); [ $((q % 4)) = 0 ] && { wait $pids; pids=; }
  done
  [ -n "$pids" ] && wait $pids
  for f in "$d"/[0-9]*; do case $f in *.err) continue ;; esac; [ -f "$f" ] || continue; read -r n how < "$f"; printf '  %-10s %s\n' "$(name $n)" "$how"; done
  mv "$d" "$TRASH/push-$v-$(date +%H%M%S)"
  history_add push "$v"
  verify "$v" --nodes "$nodes"
}

# ---------------------------------------------------------------- the launcher's container
launcher_up() {      # launcher_up VER: the container k31-launcher of the release; 0 when it answers and has taken over
  local v=$1 p fp st dstage dm=""
  p=$(lport_of)
  dstage=$(conf_get DEV_STAGE)
  if [ -n "$dstage" ] && [ -f "$ROOT/dev/$dstage/tools/k31_launcher.py" ]; then
    dm="--mount type=bind,readonly,src=$ROOT/dev/$dstage/tools,dst=/opt/k31/tools"
  fi
  # <root> as rslave: a mount made under it on the host (an NFS source folder) and taken away again leaves
  # with it. Without it the launcher kept the NFS view of source/exl3-3-v3 it was started with (13:16), the share stopped
  # later, and the weights screen hung on it
  docker run -d --name k31-launcher --restart unless-stopped --network host --pid host --log-driver none --ulimit core=0 \
    -u $U:$G --mount type=bind,src=/etc/passwd,dst=/etc/passwd,readonly --mount type=bind,src=/etc/group,dst=/etc/group,readonly \
    -e TZ=$TZ_NAME -e K31_DATA=/w -e K31_SSH_CONFIG=/w/conf/ssh/config -e HOME=/tmp --read-only --tmpfs /tmp:rw,size=64m,mode=1777 \
    --mount type=bind,src=$ROOT,dst=/w,readonly,bind-propagation=rslave \
    --mount type=bind,src=$ROOT/conf,dst=/w/conf --mount type=bind,src=$ROOT/launcher,dst=/w/launcher \
    --mount type=bind,src=$ROOT/panel,dst=/w/panel --mount type=bind,src=$ROOT/dumps,dst=/w/dumps \
    --mount type=bind,src=$ROOT/logs,dst=/w/logs --mount type=bind,src=/run/k31,dst=/run/k31 $dm \
    --label k31.role=launcher --label k31.release=$v --entrypoint '' \
    "k31:$v" python3 /opt/k31/tools/k31_launcher.py >/dev/null || return 1
  for _ in $(seq 1 30); do st=$(api GET /v1/launch/status | lport state); [ -n "$st" ] && break; sleep 1; done
  [ -n "$st" ] || return 1
  # a front that answers is a running engine: the launcher has taken it over once it says running
  # (its health watch, every second); until then a start would be refused against the containers
  fp=$(conf_get FRONT_PORT); fp=${fp:-8131}
  if curl -sf -m 3 "http://127.0.0.1:$fp/health" >/dev/null; then
    for _ in $(seq 1 20); do [ "$(api GET /v1/launch/status | lport state)" = running ] && break; sleep 1; done
    [ "$(api GET /v1/launch/status | lport state)" = running ] || return 1
  fi
  return 0
}
launcher_run() {      # launcher_run VER: the old launcher container stopped, the release's started; on failure the old one back
  local v=$1 old= p
  docker image inspect "k31:$v" >/dev/null 2>&1 || die "k31:$v is not on this node"
  topo_load "k31:$v" head
  for d in conf launcher panel dumps logs; do [ -d "$ROOT/$d" ] || die "$ROOT/$d is missing (init)"; done
  [ -d /run/k31 ] && [ -w /run/k31 ] || die "/run/k31 is missing or not writable (init: tmpfiles.d)"
  [ -f "$ROOT/conf/ssh/config" ] || die "$ROOT/conf/ssh/config is missing (init)"
  if docker inspect k31-launcher >/dev/null 2>&1; then
    old=$(docker inspect -f '{{index .Config.Labels "k31.release"}}' k31-launcher)
    docker stop -t 10 k31-launcher >/dev/null 2>&1; docker rm k31-launcher >/dev/null 2>&1 || die "the old launcher container cannot be removed"
  fi
  p=$(lport_of)
  if ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN; then die "port $p is held by another process: $(ss -ltnp "sport = :$p" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1) (a launcher on the host? stop it by its pid)"; fi
  if launcher_up "$v"; then say "LAUNCHER k31:$v on $p: $(api GET /v1/launch/status | lport state)"; return 0; fi
  # the new one did not answer or take over: removed, the old one started again
  docker stop -t 5 k31-launcher >/dev/null 2>&1; docker rm k31-launcher >/dev/null 2>&1
  if [ -n "$old" ] && [ "$old" != "$v" ] && docker image inspect "k31:$old" >/dev/null 2>&1; then
    launcher_up "$old" && say "NOTE the launcher of $v did not take over: the launcher of $old is back" || say "NOTE the launcher of $old did not come back either"
  fi
  return 1
}
launcher() {
  local what=${1:-} v=${2:-}
  [ -z "$v" ] && v=$(conf_get RELEASE)
  case "$what" in
    start|restart) valid_rel "$v" || die "launcher $what RELEASE"; ctl_lock launcher; launcher_run "$v" || die "the launcher of $v did not start"; ctl_unlock ;;
    stop) docker stop -t 10 k31-launcher >/dev/null && say "LAUNCHER stopped (the engine keeps running, unwatched)" ;;
    *) die "launcher start|stop|restart [RELEASE]" ;;
  esac
}

# ---------------------------------------------------------------- upgrade / rollback / status
bin_refresh() {      # ROOT/bin's scripts from the release (written aside, then put in place: this script may be running)
  local v=$1 x
  for x in k31-install.sh k31-bootstrap.sh; do
    docker run --rm --log-driver none --entrypoint '' "k31:$v" cat /opt/k31/tools/$x > "$ROOT/bin/.$x.new" && [ -s "$ROOT/bin/.$x.new" ] \
      && chmod 0755 "$ROOT/bin/.$x.new" && mv "$ROOT/bin/.$x.new" "$ROOT/bin/$x" || say "NOTE $ROOT/bin/$x not refreshed"
  done
  echo "$v" > "$ROOT/bin/k31-install.release"
  # k31-weights: the weights tool of the conf's release, in a container on this head (make / verify / source
  # in the container k31-weights: the one the launcher's [ WEIGHTS ] sees running; the common lock in /run/k31)
  cat > "$ROOT/bin/k31-weights" <<EOW
#!/bin/bash
# k31-weights (k31-install.sh init / upgrade): tools/weights/k31_weights.py of the conf's release (RELEASE) in a container on the head
R=\$(sed -n 's/^RELEASE="\\{0,1\\}\\([0-9a-f-]*\\)"\\{0,1\\}\$/\\1/p' $ROOT/conf/k31.conf | tail -1)
[ -n "\$R" ] || { echo "ERROR no RELEASE in $ROOT/conf/k31.conf" >&2; exit 1; }
N=; case "\${1:-}" in make|verify|source|adopt|remove) N="--name k31-weights" ;; esac
exec docker run --rm -i \$N --label k31.role=weights --network host --log-driver none --memory 96g --tmpfs /ram:rw,size=48g,mode=1777 -u \$(id -u):\$(id -g) \\
  --mount type=bind,src=/etc/passwd,dst=/etc/passwd,readonly --mount type=bind,src=/etc/group,dst=/etc/group,readonly \\
  --mount type=bind,src=/etc/localtime,dst=/etc/localtime,readonly -e HOME=/tmp -e K31_RELEASE=\$R \\
  --mount type=bind,src=$ROOT/source,dst=/d/source,readonly --mount type=bind,src=$ROOT/weights,dst=/d/weights \\
  --mount type=bind,src=$ROOT/conf,dst=/d/conf,readonly --mount type=bind,src=/run/k31,dst=/run/k31 \\
  --mount type=bind,src=$ROOT/panel,dst=/d/panel,readonly \\
  --entrypoint python3 k31:\$R -B /opt/k31/tools/weights/k31_weights.py --data /d "\$@"
EOW
  chmod 0755 "$ROOT/bin/k31-weights"
  mkdir -p "$ROOT/panel"      # the counts (panel/usage/) a combination's first table is chosen by: read only above
  # k31-launch: the panel's own HTTP from
  # the command line (tools/k31_launch.py), in the launcher's container as k31ctl (its release; -t on a terminal for Ctrl-C)
  printf '%s\n' '#!/bin/bash' '# k31-launch (k31-install.sh init / upgrade): tools/k31_launch.py of the running launcher (the panel'"'"'s own HTTP)' \
    'docker exec k31-launcher test -f /opt/k31/tools/k31_launch.py 2>/dev/null || { echo "ERROR k31-launch: the running launcher has no k31_launch.py (another release, or not running: ~/expertatlas/kimi31/bin/k31-install.sh status)" >&2; exit 1; }' \
    'T=; [ -t 0 ] && [ -t 1 ] && T=-t' 'exec docker exec -i $T k31-launcher python3 -B /opt/k31/tools/k31_launch.py "$@"' > "$ROOT/bin/k31-launch"
  chmod 0755 "$ROOT/bin/k31-launch"
}
presets_put() {      # presets_put VER: the release's presets (tools/weights/presets/, ROOT-relative: weights/combos,
  # mixes, placements, panel/usage) put under ROOT, each file only where there is none (existing user files are kept)
  local v=$1 t n=0 k=0 f
  t=$(mktemp -d "$ROOT/conf/.presets.XXXXXX") || { say "NOTE the presets of $v: no temporary folder"; return 0; }
  if docker run --rm --log-driver none --entrypoint '' "k31:$v" sh -c 'test -d /opt/k31/tools/weights/presets && tar -C /opt/k31/tools/weights/presets -cf - .' 2>/dev/null \
      | tar -C "$t" -xf - 2>/dev/null && [ -n "$(ls -A "$t")" ]; then
    while IFS= read -r f; do
      f=${f#./}; case "$f" in README.md|arq_scores.bin) continue ;; esac
      if [ -e "$ROOT/$f" ]; then k=$((k + 1)); else mkdir -p "$(dirname "$ROOT/$f")" && cp -p "$t/$f" "$ROOT/$f" && n=$((n + 1)); fi
    done < <(cd "$t" && find . -type f | sort)
    say "  the presets of $v: $n files put under $ROOT, $k there already (kept)"
  fi
  mkdir -p "$TRASH"; mv "$t" "$TRASH/presets-$v-$(date +%H%M%S)"
}
# (update-aware) an upgrade to a release newer than this script's own is done by that release's k31-install.sh (its
# steps are the ones that know it); a rollback to an older one by this script
self_release() { local f; f="$(dirname "$(readlink -f "$0")")/k31-install.release"; [ -f "$f" ] && cat "$f"; }
rel_created() { [ -n "${1:-}" ] && [ -f "$(rec "$1")" ] && pyj "import json; print(json.load(open('$(rec "$1")')).get('created') or '')" 2>/dev/null; }
upgrade() {
  local orig_args=("$@") v=${1:-} restart=0 nodes= st cur curl_ schema cs r run old bak=
  shift || true
  while [ $# -gt 0 ]; do case "$1" in --restart) restart=1; shift ;; --nodes) nodes=$2; shift 2 ;; *) die "upgrade RELEASE [--restart] [--nodes IDS]" ;; esac; done
  valid_rel "$v" || die "upgrade RELEASE [--restart] [--nodes IDS]"
  rec_ensure "$v" || die "no record of $v (build / push)"
  docker image inspect "k31:$v" >/dev/null 2>&1 || die "k31:$v is not on this node"
  if [ -z "${K31_NO_REEXEC:-}" ]; then
    local sr; sr=$(self_release)
    if [ "$sr" != "$v" ] && [[ "$(rel_created "$v")" > "$(rel_created "$sr")" ]]; then
      local nx="$ROOT/bin/.k31-install.$v.sh"
      docker run --rm --log-driver none --entrypoint '' "k31:$v" cat /opt/k31/tools/k31-install.sh > "$nx" && [ -s "$nx" ] && chmod 0755 "$nx" || die "the install script of $v"
      say "UPGRADE by the install script of $v (newer than this one's ${sr:-release unknown})"
      K31_NO_REEXEC=1 exec bash "$nx" -r "$ROOT" upgrade "${orig_args[@]}"
    fi
  fi
  verify "$v" ${nodes:+--nodes "$nodes"} >/dev/null || { verify "$v" ${nodes:+--nodes "$nodes"}; die "$v is not on every target node (push it)"; }
  r=$(api GET /v1/launch/status); st=$(echo "$r" | lport state)
  if docker inspect k31-launcher >/dev/null 2>&1; then
    [ -n "$st" ] || die "the launcher does not answer (k31-install.sh launcher restart, or look at /run/k31/launcher.log)"
  fi
  case "$st" in starting|stopping) die "the launcher is $st: try again when it has ended" ;; esac
  run=$(echo "$r" | lport release.running)
  ctl_lock upgrade
  cur=$(conf_get RELEASE); old=$(docker inspect -f '{{index .Config.Labels "k31.release"}}' k31-launcher 2>/dev/null)
  # the settings' form: the release's against the conf's; a newer one migrates the conf with its own code (the conf of
  # before kept aside: put back when a later step fails)
  schema=$(label_of "k31:$v" k31.conf_schema); cs=$(conf_get CONF_SCHEMA); cs=${cs:-1}
  [ -n "$schema" ] || die "k31:$v has no k31.conf_schema label"
  if [ "$schema" -lt "$cs" ]; then die "$v reads the settings' form $schema, the conf is $cs (no way back without a conf of that form)"; fi
  if [ "$schema" -gt "$cs" ]; then
    bak=$ROOT/conf/k31.conf.pre-upgrade-$v.$(date +%H%M%S); cp -p "$ROOT/conf/k31.conf" "$bak" || die "the conf cannot be kept aside"
    r=$(kpy "k31:$v" rw --migrate-conf /w/conf/k31.conf --release "$v" 2>&1) || { cp -p "$bak" "$ROOT/conf/k31.conf"; die "the conf's migration to schema $schema: $r"; }
  fi
  [ -n "$run" ] && history_add running "$run"      # (what ran before: the rollback's target)
  say "UPGRADE ${cur:-none} -> $v (launcher ${old:-none} -> $v, the engine keeps running${run:+ $run})"
  if ! launcher_run "$v"; then
    [ -n "$bak" ] && cp -p "$bak" "$ROOT/conf/k31.conf" && say "NOTE the conf of before put back"
    die "the launcher of $v did not take over"
  fi
  r=$(api_code POST /v1/launch/settings "{\"values\": {\"RELEASE\": \"$v\"}}")
  if [ "${r%% *}" != 200 ]; then
    say "NOTE RELEASE not saved (${r:0:300}): the launcher and the conf of before put back"
    [ -n "$bak" ] && cp -p "$bak" "$ROOT/conf/k31.conf"
    [ -n "$old" ] && [ "$old" != "$v" ] && launcher_run "$old" >/dev/null
    die "the upgrade to $v was undone"
  fi
  # ROOT/bin's install script follows newer releases only (a rollback keeps the newer script: it knows the older ones)
  if [[ "$(rel_created "$v")" > "$(rel_created "$(cat "$ROOT/bin/k31-install.release" 2>/dev/null)")" ]]; then bin_refresh "$v"; fi
  presets_put "$v"
  history_add upgrade "$v"
  ctl_unlock
  if [ "$(conf_get IDLE_CLOCK)" != "0" ]; then
    clockd install ${nodes:+--nodes "$nodes"} || say "NOTE clockd refresh skipped (run k31-install.sh clockd install to retry)"
  fi
  if [ $restart = 1 ]; then
    restart_wait "$v"
  else
    st=$(api GET /v1/launch/status | lport state)
    [ "$st" = running ] && [ "$run" != "$v" ] && say "NOTE the engine still runs ${run:-the release before}; $v from its next start (the panel's restart, or upgrade $v --restart)"
  fi
  say "UPGRADED $v"
}
restart_wait() {      # the endpoint restarted (or started) with the conf's release, then the inference check must pass
  local v=$1 st t0 r dev c tc
  dev=$(conf_get DEV_STAGE)
  st=$(api GET /v1/launch/status | lport state)
  if [ "$st" = running ]; then r=$(api_code POST /v1/launch/restart); else r=$(api_code POST /v1/launch/start); fi
  case "${r%% *}" in 200|202) ;; *) die "the launcher refused the (re)start: ${r:0:300}" ;; esac
  t0=$(now)
  while :; do
    sleep 10
    r=$(api GET /v1/launch/status); st=$(echo "$r" | lport state)
    say "  $(( $(now) - t0 )) s: $st $(echo "$r" | lport phase)"
    if [ "$st" = running ] && [ "$(echo "$r" | lport release.running)" = "$v" ] && [ "$(echo "$r" | lport release.running_dev)" = "$dev" ]; then break; fi
    [ "$st" = failed ] && die "the start failed: $(echo "$r" | lport error) (k31-install.sh rollback --restart puts the release of before back)"
    [ "$st" = stopped ] && [ $(( $(now) - t0 )) -gt 120 ] && die "the endpoint stopped"
    [ $(( $(now) - t0 )) -gt 2400 ] && die "not running after 40 minutes"
  done
  say "RUNNING $v${dev:+ with the development stage $dev} after $(( $(now) - t0 )) s"
  # the inference check of this start: asked (202), done after it was asked, ok
  tc=$(now); c=$(api_code POST /v1/launch/inference-check)
  [ "${c%% *}" = 202 ] || die "the inference check was not started: ${c:0:200}"
  for _ in $(seq 1 135); do
    sleep 5; r=$(api GET /v1/launch/inference-check)
    [ "$(echo "$r" | lport state)" = done ] && [ "$(echo "$r" | lport ended_unix)" -ge "$tc" ] 2>/dev/null && break
  done
  say "INFERENCE CHECK $(echo "$r" | head -c 300)"
  [ "$(echo "$r" | lport ok)" = true ] || die "the inference check did not pass on $v (k31-install.sh rollback --restart puts the release of before back)"
  history_add running "$v"
}
rollback() {
  local cur prev
  cur=$(conf_get RELEASE)
  # the last release that ran (a 'running' line: seen running at an upgrade or after a restart), not the conf's
  prev=$(awk -v c="$cur" '$4 == "running" && $5 != c {p = $5} END {print p}' "$ROOT/releases/history" 2>/dev/null)
  [ -n "$prev" ] || prev=$(awk -v c="$cur" '$4 == "upgrade" && $5 != c {p = $5} END {print p}' "$ROOT/releases/history" 2>/dev/null)
  [ -n "$prev" ] || die "no release before $cur in $ROOT/releases/history"
  say "ROLLBACK $cur -> $prev"
  K31_NO_REEXEC=1 upgrade "$prev" "$@"
}
status() {
  local img v
  img=$(tool_image); topo_load "$img"
  say "root $ROOT, head $(name $HEAD), $(echo $FLEET | wc -w) nodes, this script of $(self_release || echo '?')"
  say "launcher: $(docker inspect -f '{{.State.Status}} k31:{{index .Config.Labels "k31.release"}} since {{.State.StartedAt}}' k31-launcher 2>/dev/null || echo 'no container')"
  say "  state: $(api GET /v1/launch/status | pyj "import json,sys; d=json.load(sys.stdin); print(d.get('state'), d.get('phase'), 'run', d.get('run'), 'release', json.dumps(d.get('release')))" 2>/dev/null || echo 'no answer')"
  say "conf: RELEASE=$(conf_get RELEASE) DEV_STAGE=$(conf_get DEV_STAGE) CONF_SCHEMA=$(conf_get CONF_SCHEMA)"
  say "registry: $(docker inspect -f '{{.State.Status}}' k31-registry 2>/dev/null || echo none) $(du -sh "$ROOT/registry" 2>/dev/null | cut -f1)"
  say "releases:"
  for f in $(ls "$ROOT"/releases/*.json 2>/dev/null | sort); do
    pyj "
import json, sys
r = json.load(open(sys.argv[1])); ns = r.get('nodes') or {}; sr = r.get('series')
ok = sum(1 for x in ns.values() if x.get('state') == 'ok')
print(f\"  {(sr + ' · ') if sr else ''}{r['version']}  {(r.get('created') or '')[:19]}  on {ok} node(s) checked ok{'  ' + ', '.join(k + ':' + v.get('state', '?') for k, v in sorted(ns.items()) if v.get('state') != 'ok') if ok < len(ns) else ''}\")
" "$f"
  done
  say "history (the last 10):"; tail -10 "$ROOT/releases/history" 2>/dev/null | sed 's/^[0-9]* /  /'
}

# ---------------------------------------------------------------- dev / export / prune
dev() {
  local n=${1:-} img d pids= x bad= f
  [[ "$n" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || die "dev NAME --tools DIR --k31 [HOST:]FILE --pexd [HOST:]FILE [--llg [HOST:]FILE]"
  shift
  [ "$(conf_get DEV_STAGE)" = "$n" ] && [ "$(api GET /v1/launch/status | lport state)" != stopped ] && die "the development stage $n is in use: give it another name"
  d=$ROOT/dev/$n
  do_stage "$d" "$@"
  pyj "
import hashlib, json, os, sys, time
d, n = sys.argv[1:3]
files = {}
for top in ('bin', 'tools'):
    for a, _, fs in os.walk(os.path.join(d, top)):
        for f in sorted(fs):
            p = os.path.join(a, f); files[os.path.relpath(p, d)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
json.dump({'format': 'k31-dev', 'name': n, 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'files': files}, open(os.path.join(d, 'MANIFEST.json'), 'w'), indent=1)
open(os.path.join(d, 'VERSION'), 'w').write('dev-' + n + '\n')
" "$d" "$n" || die "dev: MANIFEST.json"
  img=$(tool_image); topo_load "$img" head
  mkdir -p "$TRASH"; f=$(mktemp -d "$ROOT/dev/.push.XXXXXX")
  for x in $FLEET; do
    [ "$x" = "$HEAD" ] && continue
    ( timeout 30 ssh -n $SSHH "$(addr $x)" "[ -e $ROOT/dev/$n ] && mkdir -p $TRASH && mv $ROOT/dev/$n $TRASH/dev-$n-\$(date +%H%M%S); mkdir -p $ROOT/dev" && \
      timeout 300 rsync -a -e "ssh $SSHH" "$d/" "$(addr $x):$ROOT/dev/$n/" 2>/dev/null && \
      [ "$(timeout 30 ssh -n $SSHH "$(addr $x)" "sha256sum < $ROOT/dev/$n/MANIFEST.json")" = "$(sha256sum < "$d/MANIFEST.json")" ] && echo ok > "$f/$x" || echo FAILED > "$f/$x" ) & pids="$pids $!"
  done
  wait $pids
  for x in $FLEET; do [ "$x" = "$HEAD" ] && continue; [ "$(cat "$f/$x" 2>/dev/null)" = ok ] || bad="$bad $(name $x)"; done
  mv "$f" "$TRASH/dev-push-$(date +%H%M%S)"
  [ -z "$bad" ] || die "the development stage $n did not reach:$bad (not to be used until it is everywhere)"
  say "DEV $n on every node: set DEV_STAGE=$n in the settings (it is used from the next start; empty it to go back to the release)"
}
export_weights() {      # export-weights DIR [--sources "NAME ..."]: the extra weights (ours) for another fleet's source/
  local out=${1:-} names="ne-exl3-v3 standard-map" d n rel need have lic
  [ -n "$out" ] || die "export-weights DIR [--sources \"NAME ...\"]"
  shift; [ "${1:-}" = --sources ] && names=${2:-}
  d=$out/k31-weights-extra-$(TZ=Asia/Tokyo date +%Y%m%d)
  [ -e "$d" ] && die "export-weights: $d is there already"
  need=0
  for n in $names; do      # the source's path under source/: its registration, else the package's list
    rel=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['path'])" "$ROOT/weights/sources/$n.json" 2>/dev/null) || rel=
    [ -n "$rel" ] && [ -e "$ROOT/source/$rel" ] || die "export-weights: the source $n is not registered here (open the panel's [ ウェイト ] once)"
    need=$((need + $(du -sbL "$ROOT/source/$rel" | cut -f1)))
  done
  mkdir -p "$out" || die "export-weights: $out"
  have=$(( $(df -B1 --output=avail "$out" | tail -1 | tr -d " ") ))
  [ "$have" -gt $((need + (need >> 4))) ] || die "export-weights: $((need >> 30)) GiB to write, $((have >> 30)) GiB free in $out"
  mkdir -p "$d"
  for n in $names; do
    rel=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['path'])" "$ROOT/weights/sources/$n.json")
    say "export-weights $n: source/$rel"
    mkdir -p "$d/$(dirname "$rel")"
    cp -rL --preserve=timestamps "$ROOT/source/$rel" "$d/$rel" || die "export-weights: copying source/$rel"
  done
  lic=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['path'])" "$ROOT/weights/sources/Kimi-K3.1-Pro.json" 2>/dev/null)
  if [ -n "$lic" ] && [ -f "$ROOT/source/$lic/LICENSE" ]; then cp -p "$ROOT/source/$lic/LICENSE" "$d/LICENSE"
  else say "NOTE no LICENSE of the model found: add the Kimi K3.1-Pro License to $d before giving it out"; fi
  cat > "$d/README.md" <<EOF
# K3.1 extra weights ($(TZ=Asia/Tokyo date +%F))

Weights made for the K3.1 package: $(for n in $names; do printf '%s ' "$n"; done)(ne-exl3-v3 is also on Hugging Face:
fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit)

| path | what |
|---|---|
| \`ne-exl3-v3/\` | the non-experts of Kimi K3.1-Pro in EXL3 5-bit (ne-exl3-K5-L00..92) and the head in 6-bit (ne-exl3-K6-head), whole matrices (calibration v3) |
| \`maps/standard-map.bin\` | the placement of the experts: 384 a layer on the TP ranks, 64 on each of the 8 Pendant nodes (PEXMAP1) |

Put them under the head's \`<root>/source/\` with these paths (\`<root>/source/ne-exl3-v3/\`, \`<root>/source/maps/standard-map.bin\`);
the panel's [ WEIGHTS ] knows them by the package's lists (names and sizes). The package's guide (K31_GUIDE_ja.md, K31_GUIDE_en.md,
K31_GUIDE_zh-CN.md) §6 says where the model and the DSpark come from.

    sha256sum -c SHA256SUMS

They are derived from Kimi K3.1-Pro and are under the Kimi K3.1-Pro License (\`LICENSE\`, Moonshot AI): keep it with them.
EOF
  say "export-weights: SHA256SUMS (reading $((need >> 30)) GiB)"
  (cd "$d" && find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum > SHA256SUMS) || die "export-weights: SHA256SUMS"
  history_add export-weights "$d"
  say "EXPORTED $d: $(du -sh "$d" | cut -f1) ($(ls "$d" | tr '\n' ' '))"
}
assemble() {      # assemble FILE: k31:<release> here from a package's k31-<release>.files.tar.zst over this fleet's runtime
  # the package carries /opt/k31 only (bin/k31, bin/pexd, bin/libllguidance.so,
  # tools/, VERSION, MANIFEST.json); the runtime under them is built here from NVIDIA's, Ubuntu's and PyPI's own sources
  # (runtime_build). Every file is checked against the release's MANIFEST.json, the image gets the release's labels and
  # its record (rec_ensure): from here on it is a release like one built here (push, verify, upgrade)
  local f=${1:-} d v msha schema rt got
  [ -f "$f" ] || die "assemble FILE (k31-<release>.files.tar.zst of the package)"
  command -v zstd >/dev/null || die "assemble: no zstd (apt install zstd)"
  mkdir -p "$ROOT/stage" "$TRASH"; d=$(mktemp -d "$ROOT/stage/.assemble.XXXXXX")
  ( set -o pipefail; zstd -dc "$f" | tar -C "$d" -xpf - ) || { mv "$d" "$TRASH/"; die "assemble: $f does not unpack"; }
  [ -f "$d/k31/VERSION" ] && [ -f "$d/k31/MANIFEST.json" ] || { mv "$d" "$TRASH/"; die "assemble: $f has no k31/VERSION and k31/MANIFEST.json"; }
  v=$(tr -d ' \n' < "$d/k31/VERSION")
  valid_rel "$v" || { mv "$d" "$TRASH/"; die "assemble: VERSION '$v' is not a release"; }
  got=$(pyj "
import hashlib, json, os, sys
d = sys.argv[1]; m = json.load(open(os.path.join(d, 'MANIFEST.json')))
if m.get('version') != sys.argv[2]: sys.exit('the manifest is of ' + str(m.get('version')))
have = set()
for top in ('bin', 'tools'):
    for a, _, fs in os.walk(os.path.join(d, top)):
        for x in fs: have.add(os.path.relpath(os.path.join(a, x), d))
want = m.get('files') or {}
bad = sorted(set(want) ^ have) + [p for p in sorted(want) if p in have and hashlib.sha256(open(os.path.join(d, p), 'rb').read()).hexdigest() != want[p]]
if bad: sys.exit('not the manifest: ' + ' '.join(bad[:8]))
print(m.get('conf_schema', ''), m.get('runtime', ''))
" "$d/k31" "$v" 2>&1) || { mv "$d" "$TRASH/"; die "assemble: $got"; }
  schema=${got%% *}; rt=${got#* }
  [ "$rt" = "$RUNTIME" ] || { mv "$d" "$TRASH/"; die "assemble: $v is made for the runtime $rt, this script builds $RUNTIME (use the package's own k31-install.sh)"; }
  msha=$(sha256sum < "$d/k31/MANIFEST.json" | cut -c1-64)
  if docker image inspect "k31:$v" >/dev/null 2>&1; then
    [ "$(label_of "k31:$v" k31.manifest_sha256)" = "$msha" ] || { mv "$d" "$TRASH/"; die "assemble: another k31:$v is here already (its manifest differs)"; }
    mv "$d" "$TRASH/"; rec_ensure "$v" || die "assemble: no record of k31:$v"
    say "ASSEMBLED k31:$v (already here)"; return 0
  fi
  [ "$(df -k --output=avail /var/lib/docker 2>/dev/null | tail -1 | tr -d " ")" -gt 10485760 ] 2>/dev/null || { mv "$d" "$TRASH/"; die "assemble: under 10 GB free for docker"; }
  runtime_build
  release_dockerfile "$v" "$msha" "$schema" > "$d/k31/Dockerfile"
  printf 'Dockerfile\n' > "$d/k31/.dockerignore"
  docker build -q -t "k31:$v" "$d/k31" >/dev/null || { mv "$d" "$TRASH/"; die "assemble: docker build"; }
  mv "$d" "$TRASH/"
  [ "$(label_of "k31:$v" k31.release)" = "$v" ] || die "assemble: k31:$v has not its label"
  rec_ensure "$v" || die "assemble: the record of $v"
  history_add assemble "$v"
  say "ASSEMBLED k31:$v ($(docker image inspect -f '{{.Size}}' "k31:$v" | awk '{printf "%.2f GB", $1/1e9}') over $RUNTIME)"
}
export_pkg() {
  local v=${1:-} out=${2:-} t x
  valid_rel "$v" && [ -n "$out" ] || die "export RELEASE DIR"
  docker image inspect "k31:$v" >/dev/null 2>&1 || die "k31:$v is not on this node"
  mkdir -p "$out" || die "export: $out"
  [ -e "$out/k31-$v.files.tar.zst" ] && die "export: $out/k31-$v.files.tar.zst is there already"
  [ "$(df -k --output=avail "$out" | tail -1 | tr -d " ")" -gt 2097152 ] 2>/dev/null || die "export: under 2 GB free in $out"
  topo_load "k31:$v"
  # /opt/k31 of the image only (bin/ with llguidance, tools/, VERSION,
  # MANIFEST.json); the receiver's head builds the runtime from the publishers' sources and assembles k31:<release>
  # (k31-bootstrap.sh, k31-install.sh assemble). No image and no registry image in the package any more
  say "export k31:$v: Fiore-lab's files (/opt/k31 | zstd)"
  t="$out/.k31-$v.files.tar.zst.part"
  ( set -o pipefail; docker run --rm --log-driver none --entrypoint '' "k31:$v" tar -C /opt --owner=0 --group=0 --numeric-owner -cf - k31 \
      | zstd -q -T0 -19 -o "$t" ) || { mkdir -p "$TRASH"; mv "$t" "$TRASH/" 2>/dev/null; die "export: the files"; }
  zstd -q -t "$t" || die "export: the files do not unpack"
  mv "$t" "$out/k31-$v.files.tar.zst"
  for x in tools/k31-bootstrap.sh tools/k31-install.sh tools/K31_GUIDE_ja.md tools/K31_GUIDE_en.md tools/K31_GUIDE_zh-CN.md tools/K31_WEIGHTS_FORMAT_ja.md tools/K31_WEIGHTS_FORMAT_en.md tools/K31_WEIGHTS_FORMAT_zh-CN.md tools/topology.example.yaml tools/LICENSE tools/NOTICE tools/THIRD_PARTY_NOTICES.md MANIFEST.json; do      # the example: made-up names and addresses, never this fleet's
    docker run --rm --log-driver none --entrypoint '' "k31:$v" cat /opt/k31/$x > "$out/$(basename $x)" && [ -s "$out/$(basename $x)" ] || die "export: $x"
  done
  chmod 0755 "$out/k31-bootstrap.sh" "$out/k31-install.sh"
  # the experts' maps (ours, 83 KB each) go with the package: the files the weights tool needs that are not on
  # Hugging Face. standard-map (Pendant 8) and pendant4-map (Pendant 4
  # ). Each is found under <root>/source/maps/ by the sha256 of the package's list (tools/weights/sources/
  # <name>.json), whatever its name here (this fleet registered the Pendant-4 map as map5.bin), and shipped as <name>.bin
  local m msha f got
  for m in $PKG_MAPS; do
    msha=$(docker run --rm --log-driver none --entrypoint '' "k31:$v" cat /opt/k31/tools/weights/sources/$m.json \
      | python3 -c "import json,sys; print(json.load(sys.stdin)['files'][0][2])") || die "export: the package's list of $m"
    got=
    for f in "$ROOT"/source/maps/*.bin; do
      [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$msha" ] && { got=$f; break; }
    done
    [ -n "$got" ] || die "export: no file under $ROOT/source/maps/ has $m's sha256 ($msha)"
    cp -pL "$got" "$out/$m.bin" || die "export: $m.bin"
  done
  # the README in three languages
  # (README.md in English, README.ja.md, README.zh-CN.md: the image's tools/README*.md.in with @VERSION@ and @RUNTIME@ filled
  # in) and the guide in three (K31_GUIDE_ja.md, the original; K31_GUIDE_en.md and K31_GUIDE_zh-CN.md, its translations;
  # copied above). The README of before (one page in English, a summary of the guide) is now K31_GUIDE_en.md in full
  local t
  for t in README.md README.ja.md README.zh-CN.md; do
    docker run --rm --log-driver none --entrypoint '' "k31:$v" cat /opt/k31/tools/$t.in | sed -e "s|@VERSION@|$v|g" -e "s|@RUNTIME@|$RUNTIME|g" > "$out/$t"
    [ -s "$out/$t" ] && ! grep -q '@VERSION@\|@RUNTIME@' "$out/$t" || die "export: $t"
  done
  (cd "$out" && sha256sum "k31-$v.files.tar.zst" k31-bootstrap.sh k31-install.sh topology.example.yaml README.md README.ja.md README.zh-CN.md \
    K31_GUIDE_ja.md K31_GUIDE_en.md K31_GUIDE_zh-CN.md K31_WEIGHTS_FORMAT_ja.md K31_WEIGHTS_FORMAT_en.md K31_WEIGHTS_FORMAT_zh-CN.md MANIFEST.json \
    $(for m in $PKG_MAPS; do echo $m.bin; done) LICENSE NOTICE THIRD_PARTY_NOTICES.md > SHA256SUMS) || die "export: SHA256SUMS"
  history_add export "$v"
  say "EXPORTED $out: $(du -sh "$out" | cut -f1) ($(ls "$out" | tr '\n' ' '))"
}
prune() {
  local keep=3 img x keepv
  [ "${1:-}" = --keep ] && keep=$2
  img=$(tool_image); topo_load "$img" head
  keepv=" $(conf_get RELEASE) $(docker inspect -f '{{index .Config.Labels "k31.release"}}' k31-launcher 2>/dev/null) "
  keepv="$keepv $(awk -v c="$(conf_get RELEASE)" '$4 == "running" && $5 != c {p = $5} END {print p}' "$ROOT/releases/history" 2>/dev/null) "
  # the newest N by the records' creation time
  keepv="$keepv $(pyj "
import glob, json, sys
rs = []
for f in glob.glob(sys.argv[1] + '/releases/*.json'):
    try: r = json.load(open(f)); rs.append((r.get('created') or '', r['version']))
    except Exception: pass
print(' '.join(v for _, v in sorted(rs, reverse=True)[:int(sys.argv[2])]))" "$ROOT" "$keep") "
  say "kept: $keepv (and every release a container uses)"
  for x in $FLEET; do
    local c="for i in \$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '^k31:[0-9]{8}-[0-9a-f]{8}\$'); do v=\${i#k31:}; case '$keepv' in *\" \$v \"*) continue ;; esac; \
      docker ps -a --format '{{.Label \"k31.release\"}}' | grep -qx \$v && continue; docker rmi \$i >/dev/null 2>&1 && echo -n \"\$v \"; done"
    if [ "$x" = "$HEAD" ]; then echo "  $(name $x): $(bash -c "$c")"; else echo "  $(name $x): $(timeout 60 ssh -n $SSHH "$(addr $x)" "$c")"; fi
  done
}

# ---------------------------------------------------------------- topology-check
topology_check() {
  local img x pids= d bad=0 is_ring=0 tp_cnt=0
  img=$(tool_image); topo_load "$img" head
  tp_cnt=$(echo ${ROLES_TP_NODES:-} | wc -w)
  if [ "${TOPO_YAML_MODE:-auto}" = ring4 ]; then
    is_ring=1
  elif [ "$tp_cnt" = 4 ] && [ "${SOCKET_IFNAME:-}" = auto ]; then
    is_ring=1
  elif [ "$tp_cnt" = 4 ]; then
    for x in $ROLES_TP_NODES; do local gx=GID_$x; [ "${!gx:-}" = "-1" ] && is_ring=1; done
  fi
  mkdir -p "$TRASH"; d=$(mktemp -d "$ROOT/conf/.tcheck.XXXXXX")
  for x in $FLEET; do
    local g=GID_$x la=LINK_ADDR_$x la2=LINK2_ADDR_$x; g=${!g:-}; la=${!la:-}; la2=${!la2:-}
    local c="h=\$(hostname); u=\$(id -un); echo -n \"\$h user \$u\"; [ \"\$u\" = $TOPO_USER ] || echo -n ' NG:user'; [ -d $HOST_ROOT ] || echo -n ' NG:no-$HOST_ROOT';"
    local ta=TP_ADDR_$x; ta=${!ta:-}
    if [ -n "$g" ] && [ "$g" != "-1" ] && [ "$is_ring" = 0 ]; then
      c="$c a=\$(ip -4 -o addr show dev $SOCKET_IFNAME 2>/dev/null | awk '{print \$4}' | cut -d/ -f1); echo -n \"; tp \$a\"; [ \"\$a\" = '$ta' ] || echo -n ' NG:tp-addr-not-$ta'; \
        t=\$(cat /sys/class/infiniband/${NCCL_HCA%%,*}/ports/1/gid_attrs/types/$g 2>/dev/null); q=\$(cat /sys/class/infiniband/${NCCL_HCA%%,*}/ports/1/gids/$g 2>/dev/null); \
        case \"\$t \$q\" in 'RoCE v2 0000:0000:0000:0000:0000:ffff:'*) echo -n \" gid $g ok\" ;; *) echo -n \" NG:gid-$g-not-RoCEv2-IPv4\" ;; esac;"
    fi
    [ -n "$la" ] && c="$c ip -4 -o addr show 2>/dev/null | grep -q ' $la/' && echo -n '; link $la' || echo -n ' NG:link-$la-not-here';"
    [ -n "$la2" ] && c="$c ip -4 -o addr show 2>/dev/null | grep -q ' $la2/' && echo -n '; link2 $la2' || echo -n ' NG:link2-$la2-not-here';"
    ( r=$(timeout 20 ssh -n $SSHH "$(addr $x)" "$c" 2>/dev/null) || r="$r NG:ssh"; echo "$(name $x) ${r:-NG:no-answer}" > "$d/$x" ) & pids="$pids $!"
  done
  wait $pids
  for x in $FLEET; do cat "$d/$x"; grep -q 'NG:' "$d/$x" && bad=1; done
  if [ "$is_ring" = 1 ] || { [ "$tp_cnt" = 4 ] && [ "${TOPO_YAML_MODE:-auto}" = auto ]; }; then
    local rmode="auto"; [ "$is_ring" = 1 ] && rmode="ring4"
    local rjson
    local r_mnt="--mount type=bind,readonly,src=$ROOT/conf,dst=/w/conf"
    [ -d /run/k31 ] && r_mnt="$r_mnt --mount type=bind,src=/run/k31,dst=/run/k31"
    rjson=$(docker run --rm --network host -u $(id -u):$(id -g) -e HOME="$HOME" -e K31_DATA=/w \
      $r_mnt --mount type=bind,readonly,src="$HOME",dst="$HOME" \
      --entrypoint python3 "$img" /opt/k31/tools/k31_ring_topo.py --topo /w/conf/topology.yaml --want "$rmode" --json 2>/dev/null) || true
    if [ -n "$rjson" ]; then
      echo "$rjson" | python3 -c '
import json, sys
r = json.load(sys.stdin)
print("tp4-fabric: verdict=%s mode=%s order=%s" % (r.get("verdict"), r.get("mode"), r.get("order")))
for p in r.get("problems") or []:
    print("  NG:" + p.get("what", "ring") + " " + p.get("msg", ""))
if r.get("mode") == "ring4":
    fn = r.get("fenced_nccl") or {}
    miss = [k for k, v in fn.items() if not v]
    if miss:
        print(f"  NOTE: fenced NCCL (~/fenced-nccl/libnccl.so.2.30.7) not found on node id(s) {miss}; recommended on Arm ring4")
    for lk in r.get("links") or []:
        print("RING_PING", lk["a"], lk["b"], lk["pa"], lk["pb"], lk["addrs_b"][0] or "-", lk["addrs_b"][1] or "-")
sys.exit(0 if r.get("ok") else 1)
' > "$d/ring.out"
      local rrc=$?
      grep -v '^RING_PING ' "$d/ring.out"
      [ $rrc = 0 ] || bad=1
      while read -r _ ra rb rpa rpb ip0 ip1; do
        for hip in "$ip0" "$ip1"; do
          [ "$hip" = "-" ] && continue
          pr=$(timeout 10 ssh -n $SSHH "$(addr $ra)" "ping -c 1 -W 1 -q $hip >/dev/null && echo ok || echo 'NG:no-answer'" 2>/dev/null)
          echo "ring-cable $(name $ra) ($rpa) -> $(name $rb) ($rpb) $hip: ${pr:-NG:ssh}"
          [ "$pr" = ok ] || bad=1
        done
      done < <(grep '^RING_PING ' "$d/ring.out")
    elif [ "$is_ring" = 1 ]; then
      echo "tp4-fabric: NG:ring-probe-failed"
      bad=1
    fi
  fi
  # each Pendant cable: its TP node pings the Pendant node's address on it (both primary link and optional link2)
  for x in $FLEET; do
    local la=LINK_ADDR_$x lp=LINK_PEER_$x; la=${!la:-}; lp=${!lp:-}
    if [ -n "$la" ] && [ -n "$lp" ]; then
      r=$(timeout 10 ssh -n $SSHH "$(addr $lp)" "ping -c 1 -W 1 -q $la >/dev/null && echo ok || echo 'NG:no-answer'" 2>/dev/null)
      echo "cable $(name $lp) -> $(name $x) $la: ${r:-NG:ssh}"; [ "$r" = ok ] || bad=1
    fi
    local la2=LINK2_ADDR_$x lp2=LINK2_PEER_$x; la2=${!la2:-}; lp2=${!lp2:-}
    if [ -n "$la2" ] && [ -n "$lp2" ]; then
      r=$(timeout 10 ssh -n $SSHH "$(addr $lp2)" "ping -c 1 -W 1 -q $la2 >/dev/null && echo ok || echo 'NG:no-answer'" 2>/dev/null)
      echo "cable2 $(name $lp2) -> $(name $x) $la2: ${r:-NG:ssh}"; [ "$r" = ok ] || bad=1
    fi
  done
  mv "$d" "$TRASH/tcheck-$(date +%H%M%S)"
  [ $bad = 0 ] && { say "TOPOLOGY OK"; return 0; }
  say "TOPOLOGY NOT OK (the NG: items)"; return 1
}

# ---------------------------------------------------------------- init
init() {
  local v= topo= head_arg= src_arg= src_csv= n pids= d x pub key bad= r p pkg_dir
  pkg_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)
  while [ $# -gt 0 ]; do
    case "$1" in
      --release) v=$2 ;;
      --topology) topo=$2 ;;
      --head) head_arg=$2 ;;
      --source-nodes) src_arg=$2 ;;
      *) die "init: $1?" ;;
    esac
    shift 2
  done
  valid_rel "$v" || die "init --release RELEASE [--topology FILE] [--head ID] [--source-nodes IDS]"
  docker image inspect "k31:$v" >/dev/null 2>&1 || die "k31:$v is not on this node (k31-bootstrap.sh loads it)"
  mkdir -p "$ROOT" || die "cannot create $ROOT"
  # a launcher on the host first: nothing is changed while it holds the port
  p=$(conf_get LAUNCHER_PORT); [ -z "$p" ] && [ -f "$ROOT/k31.conf" ] && p=$(bash -c ". '$ROOT/k31.conf' >/dev/null 2>&1; echo \${LAUNCHER_PORT:-}"); p=${p:-8141}
  if ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN && ! docker inspect k31-launcher >/dev/null 2>&1; then
    die "a launcher on the host holds $p ($(ss -ltnp "sport = :$p" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1)): stop it by its pid first (the engine keeps running)"
  fi
  # an installed conf of another release: upgrade, not init
  if [ -f "$ROOT/conf/k31.conf" ] && [ "$(conf_get CONF_SCHEMA)" -ge 2 ] 2>/dev/null && [ -n "$(conf_get RELEASE)" ] && [ "$(conf_get RELEASE)" != "$v" ]; then
    die "this root is installed with $(conf_get RELEASE): k31-install.sh upgrade $v"
  fi
  mkdir -p "$ROOT/conf/ssh" "$ROOT/launcher" "$ROOT/panel" "$ROOT/dumps" "$ROOT/logs" "$ROOT/releases" "$ROOT/dev" "$ROOT/stage" "$ROOT/registry" "$ROOT/bin" "$ROOT/k31trace" "$TRASH" \
    "$ROOT/source" "$ROOT/weights/parts" "$ROOT/weights/catalog" "$ROOT/weights/sources" "$ROOT/weights/combos" "$ROOT/weights/mixes" "$ROOT/weights/jobs" "$ROOT/s8_cache"
  chmod 700 "$ROOT/conf/ssh" "$ROOT/dumps"
  if [ -n "$topo" ]; then
    if [ -f "$ROOT/conf/topology.yaml" ] && ! cmp -s "$topo" "$ROOT/conf/topology.yaml"; then
      die "$ROOT/conf/topology.yaml is there and differs from $topo (move it aside first)"
    fi
    cp -p "$topo" "$ROOT/conf/topology.yaml"
  fi
  [ -f "$ROOT/conf/topology.yaml" ] || die "no topology: init --topology FILE (topology.example.yaml shows the form)"
  patch_topo_roles "$ROOT/conf/topology.yaml" "$head_arg" "$src_arg"
  topo_load "k31:$v" head
  local sn_list="${TOPO_SOURCE_NODES:-$HEAD}"
  src_csv=$(echo $sn_list | tr ' ' ',')
  say "INIT $ROOT with k31:$v, head $(name $HEAD) [$HEAD], storage nodes: $(for sn in $sn_list; do printf '%s[%s] ' "$(name $sn)" "$sn"; done)(total $(echo $FLEET | wc -w) nodes)"
  # 1. every node: ssh, docker with the NVIDIA toolkit, sudo -n, python3, create ROOT directories & /run/k31 at boot
  d=$(mktemp -d "$ROOT/conf/.init.XXXXXX"); INIT_TMP=$d
  local tf="d /run/k31 0755 $UN $(id -gn) -"
  for n in $FLEET; do
    local mk_src=""
    case " $sn_list " in *" $n "*) mk_src="$ROOT/source/maps" ;; esac
    ( c="w=''; command -v docker >/dev/null || w=\"\$w NG:no-docker\"; command -v nvidia-ctk >/dev/null || command -v nvidia-container-cli >/dev/null || w=\"\$w NG:no-nvidia-container-toolkit\"; \
        sudo -n true 2>/dev/null || w=\"\$w NG:no-sudo\"; command -v python3 >/dev/null || w=\"\$w NG:no-python3\"; command -v ib_write_bw >/dev/null || w=\"\$w NOTE:no-ib_write_bw\"; \
        mkdir -p '$ROOT/weights/parts' '$ROOT/s8_cache' '$ROOT/logs' '$ROOT/dev' ${mk_src:+'$mk_src'} 2>/dev/null; \
        [ -d '$ROOT' ] && [ -w '$ROOT' ] || w=\"\$w NG:no-root\"; [ \"\$(id -u)\" = $U ] || w=\"\$w NG:uid-\$(id -u)\"; \
        [ \"\$(cat /etc/tmpfiles.d/k31.conf 2>/dev/null)\" = '$tf' ] || echo '$tf' | sudo -n tee /etc/tmpfiles.d/k31.conf >/dev/null || w=\"\$w NG:no-tmpfiles\"; \
        sudo -n systemd-tmpfiles --create /etc/tmpfiles.d/k31.conf 2>/dev/null; [ -d /run/k31 ] && [ -w /run/k31 ] || w=\"\$w NG:no-run-k31\"; echo \"ok\$w\""
      if [ "$n" = "$HEAD" ]; then r=$(bash -c "$c" 2>&1); else r=$(timeout 30 ssh -n $SSHH "$(addr $n)" "$c" 2>&1) || r="NG:ssh $r"; fi
      echo "$n ${r:-NG:no-answer}" > "$d/$n" ) & pids="$pids $!"
  done
  wait $pids
  for n in $FLEET; do read -r _ r < "$d/$n"; printf '  %-10s %s\n' "$(name $n)" "$r"; case "$r" in ok*) echo "$r" | grep -q 'NG:' && bad="$bad $(name $n)" ;; *) bad="$bad $(name $n)" ;; esac; done
  [ -z "$bad" ] || die "the nodes are not ready:$bad"
  # 2. the launcher's own ssh key, authorized on every node; its known hosts are this user's (checked when this user first
  #    logged in to each node: all of them before any key is added); its config with the container's paths
  : > "$d/known_hosts"
  for n in $FLEET; do
    x=$(ssh-keygen -F "$(addr $n)" -f ~/.ssh/known_hosts 2>/dev/null | grep -v '^#')
    [ -n "$x" ] || die "$(name $n) $(addr $n) is not in ~/.ssh/known_hosts: log in to it once and check its fingerprint, then init again"
    echo "$x" >> "$d/known_hosts"
  done
  key=$ROOT/conf/ssh/k31_ed25519
  [ -f "$key" ] || ssh-keygen -q -t ed25519 -N '' -C "k31-launcher@$(hostname)" -f "$key" || die "ssh-keygen"
  chmod 600 "$key"; ssh-keygen -y -f "$key" > "$key.pub.new" && mv "$key.pub.new" "$key.pub" || die "the launcher's public key"
  pub=$(cat "$key.pub")
  pids=
  for n in $FLEET; do
    ( c="umask 077; mkdir -p ~/.ssh; f=~/.ssh/authorized_keys; if grep -qF '$pub' \$f 2>/dev/null; then echo kept; else \
          [ -f \$f ] && cp -p \$f \$f.bak-$(date +%Y%m%d)-pre-k31launcher; [ -s \$f ] && [ -n \"\$(tail -c1 \$f)\" ] && echo >> \$f; echo '$pub' >> \$f && grep -qF '$pub' \$f && echo added || echo NG; fi"
      if [ "$n" = "$HEAD" ]; then r=$(bash -c "$c"); else r=$(timeout 20 ssh -n $SSHH "$(addr $n)" "$c" 2>&1) || r="NG $r"; fi
      echo "$n $r" > "$d/$n" ) & pids="$pids $!"
  done
  wait $pids
  bad=
  for n in $FLEET; do read -r _ r < "$d/$n"; printf '  %-10s key %s\n' "$(name $n)" "$r"; case "$r" in kept|added) ;; *) bad="$bad $(name $n)" ;; esac; done
  [ -z "$bad" ] || die "the launcher's key was not authorized on:$bad"
  mv "$d/known_hosts" "$ROOT/conf/ssh/known_hosts"
  cat > "$ROOT/conf/ssh/config" <<EOF
# the launcher's ssh (k31-install.sh init): its own key and the known hosts of $UN, the container's paths (/w = $ROOT)
Host *
  User $TOPO_USER
  IdentityFile /w/conf/ssh/k31_ed25519
  IdentitiesOnly yes
  UserKnownHostsFile /w/conf/ssh/known_hosts
  StrictHostKeyChecking yes
  BatchMode yes
  ConnectTimeout 8
  ServerAliveInterval 5
  ServerAliveCountMax 3
  ControlMaster auto
  ControlPath /run/k31/ssh/%C
  ControlPersist 60
EOF
  chmod 600 "$ROOT/conf/ssh/config"
  # the key as the container uses it: every node answers with the fleet's uid
  bad=
  for n in $FLEET; do
    r=$(docker run --rm --network host --log-driver none -u $U:$G --mount type=bind,src=/etc/passwd,dst=/etc/passwd,readonly \
      --mount type=bind,src=$ROOT/conf,dst=/w/conf,readonly -e HOME=/tmp --entrypoint '' "k31:$v" \
      ssh -n -F /w/conf/ssh/config -o ControlMaster=no -o ControlPath=none "$(addr $n)" 'echo k31-ok-$(id -u)' 2>/dev/null)
    [ "$r" = "k31-ok-$U" ] || bad="$bad $(name $n)"
  done
  [ -z "$bad" ] || die "the launcher's key does not reach:$bad"
  say "  the launcher's key reaches every node"
  # 3. the conf in ROOT/conf (a host launcher's ROOT/k31.conf moved there, a link left), migrated to this release's form
  if [ ! -f "$ROOT/conf/k31.conf" ]; then
    if [ -f "$ROOT/k31.conf" ] && [ ! -L "$ROOT/k31.conf" ]; then
      mv "$ROOT/k31.conf" "$ROOT/conf/k31.conf" || die "the conf cannot be moved"
      for x in "$ROOT"/k31.conf.bak-*; do [ -f "$x" ] && mv "$x" "$ROOT/conf/"; done
      say "  the conf moved to $ROOT/conf/k31.conf"
    else
      { echo "# k31.conf: the K3.1 endpoint's settings (k31_launcher.py writes it; k31ctl.sh reads it)"
        echo "CONF_SCHEMA=\"$(label_of "k31:$v" k31.conf_schema)\""; echo "RELEASE=\"$v\""
        echo "# the weights: chosen on the launch screen (the parts the weights screen makes)"; } > "$ROOT/conf/k31.conf"
      say "  a new conf (the defaults) in $ROOT/conf/k31.conf"
    fi
  fi
  [ -e "$ROOT/k31.conf" ] || ln -s conf/k31.conf "$ROOT/k31.conf"      # (the path of before, for the host launcher of the recovery set)
  r=$(kpy "k31:$v" rw --migrate-conf /w/conf/k31.conf --release "$v" 2>&1) || die "the conf's migration: $r"
  say "  $r"
  [ -n "$src_arg" ] && set_conf_key SOURCE_NODES "$src_csv"
  # Place shipped expert maps (standard-map.bin, pendant4-map.bin) into source/maps/ on head and designated storage nodes
  local mp mfound
  mkdir -p "$ROOT/source/maps"
  for mp in $PKG_MAPS; do
    mfound=""
    for cand_m in "$PWD/$mp.bin" "$pkg_dir/$mp.bin" "$pkg_dir/../$mp.bin" "$ROOT/source/maps/$mp.bin"; do
      [ -f "$cand_m" ] && { mfound="$cand_m"; break; }
    done
    if [ -n "$mfound" ]; then
      [ "$mfound" != "$ROOT/source/maps/$mp.bin" ] && cp -p "$mfound" "$ROOT/source/maps/$mp.bin"
      for sn in $sn_list; do
        [ "$sn" = "$HEAD" ] && continue
        ssh_fleet "$(addr $sn)" "mkdir -p '$ROOT/source/maps' && cat > '$ROOT/source/maps/$mp.bin'" < "$ROOT/source/maps/$mp.bin" 2>/dev/null || true
      done
    fi
  done
  # 4. ROOT/bin: this script and the bootstrap of the release, k31ctl through the launcher's container
  bin_refresh "$v"
  presets_put "$v"
  printf '#!/bin/bash\n# k31ctl (k31-install.sh init): k31ctl.sh of the running launcher (its release, its ssh key, its lock)\nexec docker exec -i k31-launcher bash /opt/k31/tools/k31ctl.sh "$@"\n' > "$ROOT/bin/k31ctl"; chmod 0755 "$ROOT/bin/k31ctl"
  history_add init "$v"
  # 5. the release on every node, 6. the launcher (under k31ctl.sh's lock), 7. the settings checked
  if ! verify "$v" >/dev/null 2>&1; then push "$v" || die "$v did not reach every node (push $v again)"; fi
  ctl_lock init
  launcher_run "$v" || die "the launcher of $v did not start (docker logs: none; /run/k31/launcher.log)"
  ctl_unlock
  if [ "$(conf_get IDLE_CLOCK)" != "0" ]; then
    clockd install || say "NOTE clockd install skipped (run k31-install.sh clockd install to retry)"
  fi
  history_add upgrade "$v"
  r=$(kpy "k31:$v" --check-conf /w/conf/k31.conf 2>&1)
  if [ -n "$r" ]; then
    echo "$r" | sed 's/^/  /'
    die "installed. Before the first start (normal on a new install): download weights onto designated storage node(s) with '$ROOT/bin/k31-install.sh pull-weights --profile <tp4|tp8|tp8-exl3-2|tp8-pen4|tp8-pen8>' (or place under $ROOT/source/), then open http://$(addr $HEAD):$(lport_of)/panel"
  fi
  say "INITIALIZED: the panel http://$(addr $HEAD):$(lport_of)/panel; $ROOT/bin/k31-install.sh status"
}

# ---------------------------------------------------------------- pull-weights
hf_tool_mount() {
  local ds
  ds=$(conf_get DEV_STAGE)
  if [ -n "$ds" ] && [ -f "$ROOT/dev/$ds/tools/weights/k31_hf_pull.py" ]; then
    echo "--mount type=bind,readonly,src=$ROOT/dev/$ds/tools,dst=/opt/k31/tools"
  fi
}
pull_weights() {
  local do_list=0 profile= weights= head_chk= src_arg= no_ne=0 no_ds=0 force=0 v_sha=0 s_sha=0 workers=4
  local tok_env=HF_TOKEN tok_stdin=0 dry_run=0 img dm sn pids= d rc
  local on_specs=() rev_specs=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --list|-l) do_list=1; shift ;;
      --profile) profile=$2; shift 2 ;;
      --weights) weights=$2; shift 2 ;;
      --head) head_chk=$2; shift 2 ;;
      --source-nodes) src_arg=$2; shift 2 ;;
      --on) on_specs+=("$2"); shift 2 ;;
      --revision) rev_specs+=("$2"); shift 2 ;;
      --no-ne-exl3) no_ne=1; shift ;;
      --no-dspark) no_ds=1; shift ;;
      --force) force=1; shift ;;
      --verify-sha256) v_sha=1; shift ;;
      --skip-sha256) s_sha=1; shift ;;
      --max-workers) workers=$2; shift 2 ;;
      --hf-token-env) tok_env=$2; shift 2 ;;
      --hf-token-stdin) tok_stdin=1; shift ;;
      --dry-run) dry_run=1; shift ;;
      *) die "pull-weights: unknown option '$1' (see k31-install.sh help)" ;;
    esac
  done
  img=$(tool_image)
  dm=$(hf_tool_mount)
  if [ "$do_list" = 1 ]; then
    docker run --rm --network none --log-driver none -u $U:$G $dm --entrypoint python3 "$img" -B /opt/k31/tools/weights/k31_hf_pull.py list
    return $?
  fi
  [ -n "$profile" ] || [ -n "$weights" ] || die "pull-weights requires --profile <tp4|tp8|tp8-exl3-2|tp8-pen4|tp8-pen8> or --weights <key,...> (or --list)"
  [[ "$workers" =~ ^[1-9][0-9]*$ ]] || die "--max-workers must be a positive integer"
  topo_load "$img" head
  if [ -n "$head_chk" ]; then
    [ "$head_chk" = "$HEAD" ] || die "--head $head_chk does not match topology.yaml head $HEAD ($(name $HEAD))"
  fi

  # Determine explicitly designated weight storage nodes (head may share duties)
  local raw_sn="$src_arg"
  if [ -z "$raw_sn" ]; then
    local conf_sn; conf_sn=$(conf_get SOURCE_NODES)
    if [ -n "$conf_sn" ] && [ "$conf_sn" != "auto" ]; then
      raw_sn="$conf_sn"
    elif [ -n "${TOPO_SOURCE_NODES:-}" ]; then
      raw_sn="$TOPO_SOURCE_NODES"
    else
      raw_sn="$HEAD"
    fi
  fi
  local src_list=() x
  for x in $(echo "$raw_sn" | tr ',' ' '); do
    [[ "$x" =~ ^[0-9]+$ ]] || die "--source-nodes: '$x' is not a node ID integer"
    case " $FLEET " in *" $x "*) ;; *) die "--source-nodes: node ID $x is not in topology.yaml (fleet: $FLEET)" ;; esac
    case " ${src_list[*]} " in *" $x "*) ;; *) src_list+=("$x") ;; esac
  done
  [ "${#src_list[@]}" -gt 0 ] || die "no valid storage nodes specified"
  local src_csv; src_csv=$(IFS=,; echo "${src_list[*]}")

  # For Slice-8 profiles (tp4 / tp8), verify storage nodes belong to active TP ranks so s8_bootstrap sees /w/source
  if [ "$profile" = tp4 ] || [ "$profile" = tp8 ]; then
    local tp_lim=8; [ "$profile" = tp4 ] && tp_lim=4
    local active_tp; active_tp=$(echo ${ROLES_TP_NODES:-} | awk -v m=$tp_lim '{for(i=1;i<=NF&&i<=m;i++) printf "%s ", $i}')
    if [ -n "$active_tp" ]; then
      for sn in "${src_list[@]}"; do
        case " $active_tp " in
          *" $sn "*) ;;
          *) die "profile '$profile' slices weights directly on active TP nodes (${active_tp% }); storage node $(name $sn) [$sn] is outside those TP nodes" ;;
        esac
      done
    fi
  fi

  local res_args=(resolve)
  [ -n "$profile" ] && res_args+=(--profile "$profile")
  [ -n "$weights" ] && res_args+=(--weights "$weights")
  [ "$no_ne" = 1 ] && res_args+=(--no-ne-exl3)
  [ "$no_ds" = 1 ] && res_args+=(--no-dspark)
  local resolved_json
  resolved_json=$(docker run --rm --network none --log-driver none -u $U:$G $dm --entrypoint python3 "$img" -B /opt/k31/tools/weights/k31_hf_pull.py "${res_args[@]}") \
    || die "failed to resolve weight keys"

  mkdir -p "$TRASH"; d=$(mktemp -d "$ROOT/conf/.pullw.XXXXXX")
  echo "$resolved_json" > "$d/resolved.json"

  # Ensure <root>/source/maps exists on every designated storage node and probe existing folders + free NVMe bytes
  say "Probing designated storage node(s): $(for sn in "${src_list[@]}"; do printf '%s[%s]%s ' "$(name $sn)" "$sn" "$([ "$sn" = "$HEAD" ] && echo '(head)' || echo '')"; done)"
  local ds_cur; ds_cur=$(conf_get DEV_STAGE)
  pids=""
  for sn in "${src_list[@]}"; do
    (
      local p_cmd="mkdir -p '$ROOT/source/maps'; rdm=''; [ -n '$ds_cur' ] && [ -f '$ROOT/dev/$ds_cur/tools/weights/k31_hf_pull.py' ] && rdm='--mount type=bind,readonly,src=$ROOT/dev/$ds_cur/tools,dst=/opt/k31/tools'; docker run --rm --network none --log-driver none -u $U:$G --mount type=bind,src='$ROOT/source',dst=/d/source \$rdm --entrypoint python3 '$img' -B /opt/k31/tools/weights/k31_hf_pull.py probe --source-dir /d/source --json"
      if [ "$sn" = "$HEAD" ]; then
        bash -c "$p_cmd" > "$d/probe-$sn.out" 2>&1
      else
        timeout 45 ssh $(ssh_opts) -n "$(addr $sn)" "$p_cmd" > "$d/probe-$sn.out" 2>&1
      fi
      echo $? > "$d/probe-$sn.rc"
    ) & pids="$pids $!"
  done
  wait $pids
  for sn in "${src_list[@]}"; do
    rc=$(cat "$d/probe-$sn.rc" 2>/dev/null || echo 1)
    grep -q '^K31HFP|' "$d/probe-$sn.out" 2>/dev/null && [ "$rc" = 0 ] \
      || die "failed to probe storage node $(name $sn) [$sn]: $(tail -2 "$d/probe-$sn.out" 2>/dev/null | tr '\n' ' ')"
    sed -n 's/^K31HFP|//p' "$d/probe-$sn.out" | tail -1 > "$d/probe-$sn.json"
  done

  # Interactive TTY prompt ONLY when multiple storage nodes are designated and some needed weight keys lack --on
  if [ "${#src_list[@]}" -gt 1 ] && [ -t 0 ] && [ -t 1 ]; then
    local need_prompt
    need_prompt=$(pyj "
import json, sys
d, src_ids, force, on_raw = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), sys.argv[4:]
res = json.load(open(f'{d}/resolved.json'))
probes = {nid: json.load(open(f'{d}/probe-{nid}.json')) for nid in src_ids}
on_map = {}
for sp in on_raw:
    if '=' in sp:
        k, v = sp.split('=', 1)
        if v.strip().isdigit():
            on_map[k.strip()] = int(v.strip())
ask = []
for it in res['items']:
    k = it['key']
    if k in on_map or 'all' in on_map:
        continue
    if not force and any(((probes[nid].get('have') or {}).get(k) or {}).get('ok') for nid in src_ids):
        continue
    ask.append(f\"{k}|{it['bytes']}|{it['target']}\")
print('\n'.join(ask))
" "$d" "$src_csv" "$force" "${on_specs[@]}")
    if [ -n "$need_prompt" ]; then
      say ""
      say "Multiple storage nodes designated (head and storage nodes may share duties):"
      for sn in "${src_list[@]}"; do
        local fgb; fgb=$(pyj "import json,sys; print(f\"{json.load(open(sys.argv[1]))['free_bytes']/1e9:.1f}\")" "$d/probe-$sn.json")
        printf "  ID %-3s %-12s %-16s NVMe free: %s GB\n" "$sn" "$(name $sn)" "$([ "$sn" = "$HEAD" ] && echo '[head + storage]' || echo '[storage]')" "$fgb"
      done
      say ""
      local line pk pb pt pgb chosen_nid
      while IFS='|' read -r pk pb pt; do
        [ -n "$pk" ] || continue
        pgb=$(awk -v b="$pb" 'BEGIN {printf "%.2f", b/1e9}')
        while :; do
          printf "Select storage node ID for %-10s (%7s GB -> source/%s) [%s]: " "$pk" "$pgb" "$pt" "$src_csv"
          read -r chosen_nid || die "aborted"
          chosen_nid=$(echo "$chosen_nid" | tr -d ' ')
          case ",$src_csv," in
            *",$chosen_nid,"*) on_specs+=("$pk=$chosen_nid"); break ;;
            *) say "  Please enter one of the designated storage node IDs: $src_csv" ;;
          esac
        done
      done <<< "$need_prompt"
    fi
  fi

  # Build and validate the exact per-node download plan (zero silent auto-picking across multiple nodes)
  local node_names_json="{" sep=""
  for sn in "${src_list[@]}"; do
    node_names_json="${node_names_json}${sep}\"$sn\": \"$(name $sn)$([ "$sn" = "$HEAD" ] && echo ' [head]' || echo '')\""
    sep=", "
  done
  node_names_json="${node_names_json}}"

  pyj "
import json, sys
d = sys.argv[1]
src_ids = [int(x) for x in sys.argv[2].split(',')]
force = int(sys.argv[3])
names = json.loads(sys.argv[4])
on_raw = sys.argv[5:]

res = json.load(open(f'{d}/resolved.json'))
valid_keys = {it['key'] for it in res['items']}
probes = {nid: json.load(open(f'{d}/probe-{nid}.json')) for nid in src_ids}

on_map = {}
for sp in on_raw:
    if '=' not in sp:
        sys.exit(f'ERROR --on expects KEY=NODE_ID, got {sp!r}')
    k, v = sp.split('=', 1)
    k, v = k.strip(), v.strip()
    if k != 'all' and k not in valid_keys:
        sys.exit(f'ERROR --on key {k!r} is not in the selected weight list ({sorted(valid_keys)})')
    if not v.isdigit() or int(v) not in src_ids:
        sys.exit(f'ERROR --on {sp}: node ID {v!r} is not in designated --source-nodes ({src_ids})')
    on_map[k] = int(v)

plan = []
unassigned = []
need_by_node = {nid: 0 for nid in src_ids}
keys_by_node = {nid: [] for nid in src_ids}

for it in res['items']:
    k = it['key']
    explicit_nid = on_map.get(k, on_map.get('all'))
    holders = [nid for nid in src_ids if ((probes[nid].get('have') or {}).get(k) or {}).get('ok')]
    if not force and explicit_nid is None and holders:
        h0 = holders[0]
        h_rel = probes[h0]['have'][k]['path']
        plan.append({'key': k, 'action': 'skip', 'nid': h0, 'bytes': 0, 'target': h_rel, 'repo': it['repo']})
        continue
    if not force and explicit_nid is not None and explicit_nid in holders:
        h_rel = probes[explicit_nid]['have'][k]['path']
        plan.append({'key': k, 'action': 'skip', 'nid': explicit_nid, 'bytes': 0, 'target': h_rel, 'repo': it['repo']})
        continue
    if explicit_nid is not None:
        nid = explicit_nid
    elif len(src_ids) == 1:
        nid = src_ids[0]
    else:
        unassigned.append(k)
        continue
    plan.append({'key': k, 'action': 'pull', 'nid': nid, 'bytes': it['bytes'], 'target': it['target'], 'repo': it['repo']})
    need_by_node[nid] += int(it['bytes'])
    keys_by_node[nid].append(k)

if unassigned:
    sys.exit('ERROR multiple storage nodes (' + ','.join(map(str, src_ids)) + ') are designated; '
             'explicitly assign each folder with --on <key>=<node_id> for: ' + ', '.join(unassigned))

print('\nWeight placement plan:')
for row in plan:
    nm = names[str(row['nid'])]
    if row['action'] == 'skip':
        print(f\"  {row['key']:<10} {'0.00':>8} GB  -> {nm:<18} (already verified at source/{row['target']})\")
    else:
        print(f\"  {row['key']:<10} {row['bytes']/1e9:8.2f} GB  -> {nm:<18} (download {row['repo']} -> source/{row['target']})\")

print('\nStorage node disk check:')
margin = 20_000_000_000
bad_disk = []
for nid in src_ids:
    free_b = int(probes[nid]['free_bytes'])
    need_b = need_by_node[nid]
    req_b = (need_b + margin) if need_b > 0 else 0
    ok_d = free_b >= req_b
    st_s = 'OK' if ok_d else f'INSUFFICIENT (need {(req_b)/1e9:.1f} GB incl. 20 GB headroom)'
    print(f\"  {names[str(nid)]:<18} download {need_b/1e9:8.2f} GB / free {free_b/1e9:8.1f} GB  {st_s}\")
    if not ok_d:
        bad_disk.append(names[str(nid)])

if bad_disk:
    sys.exit('ERROR insufficient NVMe free space on: ' + ', '.join(bad_disk))

json.dump({'keys_by_node': {str(k): v for k, v in keys_by_node.items() if v}}, open(f'{d}/exec.json', 'w'))
" "$d" "$src_csv" "$force" "$node_names_json" "${on_specs[@]}" || { mv "$d" "$TRASH/pullw-$(date +%H%M%S)"; exit 1; }

  if [ "$dry_run" = 1 ]; then
    mv "$d" "$TRASH/pullw-dry-$(date +%H%M%S)"
    say "DRY-RUN OK (no files downloaded, no settings modified)"
    return 0
  fi

  # Persist designated storage nodes in topology.yaml and k31.conf so launcher & panel match immediately
  if [ -n "$src_arg" ]; then
    patch_topo_roles "$ROOT/conf/topology.yaml" "" "$src_csv"
  fi
  set_conf_key SOURCE_NODES "$src_csv"
  # Copy shipped & existing maps onto any designated storage node missing them
  local mp mf mb
  for mp in $PKG_MAPS; do
    for cand_m in "$PWD/$mp.bin" "$ROOT/bin/../$mp.bin"; do
      [ -f "$cand_m" ] && [ ! -f "$ROOT/source/maps/$mp.bin" ] && mkdir -p "$ROOT/source/maps" && cp -p "$cand_m" "$ROOT/source/maps/$mp.bin"
    done
  done
  for mf in "$ROOT"/source/maps/*.bin; do
    [ -f "$mf" ] || continue
    mb=$(basename "$mf")
    for sn in "${src_list[@]}"; do
      [ "$sn" = "$HEAD" ] && continue
      ssh_fleet "$(addr $sn)" "mkdir -p '$ROOT/source/maps'; [ -f '$ROOT/source/maps/$mb' ] || cat > '$ROOT/source/maps/$mb'" < "$mf" 2>/dev/null || true
    done
  done

  local active_nids
  active_nids=$(pyj "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['keys_by_node'].keys()))" "$d/exec.json")
  if [ -z "$active_nids" ]; then
    mv "$d" "$TRASH/pullw-$(date +%H%M%S)"
    say "ALL REQUIRED WEIGHTS ALREADY PRESENT on designated storage node(s) ($src_csv)"
    return 0
  fi

  # Resolve optional HF token without exposing it on any process command line
  local hf_tok=""
  if [ "$tok_stdin" = 1 ]; then
    IFS= read -r hf_tok || true
  elif [ -n "$tok_env" ]; then
    hf_tok="${!tok_env:-}"
  fi

  local pull_flags=(--max-workers "$workers")
  [ "$force" = 1 ] && pull_flags+=(--force)
  [ "$v_sha" = 1 ] && pull_flags+=(--verify-sha256)
  [ "$s_sha" = 1 ] && pull_flags+=(--skip-sha256)
  for rv in "${rev_specs[@]}"; do pull_flags+=(--revision "$rv"); done
  local pull_flags_q="" pf
  for pf in "${pull_flags[@]}"; do pull_flags_q="$pull_flags_q $(printf %q "$pf")"; done

  pids=""
  for sn in $active_nids; do
    local kcsv; kcsv=$(pyj "import json,sys; print(','.join(json.load(open(sys.argv[1]))['keys_by_node'][sys.argv[2]]))" "$d/exec.json" "$sn")
    (
      local r_script="set -e
tf=\$(mktemp /run/k31/.hftok.XXXXXX 2>/dev/null || mktemp /tmp/.hftok.XXXXXX)
chmod 600 \"\$tf\"
trap 'rm -f \"\$tf\"' EXIT
cat > \"\$tf\"
rdm=''; [ -n '$ds_cur' ] && [ -f '$ROOT/dev/$ds_cur/tools/weights/k31_hf_pull.py' ] && rdm='--mount type=bind,readonly,src=$ROOT/dev/$ds_cur/tools,dst=/opt/k31/tools'
docker rm -f k31-pull-weights >/dev/null 2>&1 || true
docker run --rm --name k31-pull-weights --label k31.role=pull-weights --network host --log-driver none -u $U:$G \\
  --env-file \"\$tf\" -e HOME=/tmp \\
  --mount type=bind,src='$ROOT/source',dst=/d/source \$rdm \\
  --entrypoint python3 '$img' -u -B /opt/k31/tools/weights/k31_hf_pull.py pull --source-dir /d/source --keys $(printf %q "$kcsv")$pull_flags_q"
      local env_payload=""
      [ -n "$hf_tok" ] && env_payload="HF_TOKEN=$hf_tok"$'\n'
      if [ "$sn" = "$HEAD" ]; then
        printf '%s' "$env_payload" | bash -c "$r_script" 2>&1 | sed -u "s/^/[$(name $sn)] /"
        echo "${PIPESTATUS[1]}" > "$d/pull-$sn.rc"
      else
        printf '%s' "$env_payload" | ssh_fleet "$(addr $sn)" "$r_script" 2>&1 | sed -u "s/^/[$(name $sn)] /"
        echo "${PIPESTATUS[1]}" > "$d/pull-$sn.rc"
      fi
    ) & pids="$pids $!"
  done
  wait $pids

  local failed_nodes=""
  for sn in $active_nids; do
    [ "$(cat "$d/pull-$sn.rc" 2>/dev/null)" = 0 ] || failed_nodes="$failed_nodes $(name $sn)"
  done
  mv "$d" "$TRASH/pullw-$(date +%H%M%S)"
  [ -z "$failed_nodes" ] || die "pull-weights failed on:$failed_nodes (re-run the same command to resume)"
  # Trigger launcher source inventory refresh
  set_conf_key SOURCE_NODES "$src_csv"
  history_add pull-weights "${profile:-$weights}@$src_csv"
  say "PULL-WEIGHTS COMPLETE on storage node(s) $src_csv — panel: http://$(addr $HEAD):$(lport_of)/panel"
}

# the idle clock's
# daemon on the nodes: k31_clockd.py from the release's image, written by a script each node runs (bash -s, its sudo -n)
clockd_node() {      # clockd_node install|remove|status UP DOWN PORT ALLOW [B64]: the script one node runs (stdout)
  local sub=$1 up=$2 down=$3 port=$4 allow=$5 b64=${6:-}
  echo 'set -u; U=/etc/systemd/system/k31-clockd.service; F=/usr/local/lib/k31/k31_clockd.py'
  echo "ask() { exec 3<>/dev/tcp/127.0.0.1/$port 2>/dev/null || { echo 'no answer'; return; }; echo \$1 >&3; timeout 5 head -c 900 <&3; exec 3>&-; }"
  case "$sub" in
    install)
      echo "up='$up'; [ -n \"\$up\" ] || up=\$(sed -n 's/^ExecStart=.*nvidia-smi -lgc \([0-9]*,[0-9]*\).*/\1/p' /etc/systemd/system/gpu-clock-cap.service 2>/dev/null | head -1); up=\${up:-reset}"
      echo "command -v python3 >/dev/null || { echo 'FAILED no python3'; exit 1; }; sudo -n true 2>/dev/null || { echo 'FAILED sudo asks for a password'; exit 1; }"
      echo "sudo -n mkdir -p /usr/local/lib/k31 && echo '$b64' | base64 -d | sudo -n tee \$F.new >/dev/null && sudo -n chmod 0644 \$F.new && sudo -n mv \$F.new \$F || { echo 'FAILED the file'; exit 1; }"
      echo "printf '%s\n' '[Unit]' 'Description=Expert Atlas K3.1: the GPU clock while the endpoint has no inference (k31_clockd.py)' \\"
      echo "  'After=nvidia-persistenced.service gpu-clock-cap.service' '' '[Service]' \\"
      echo "  \"ExecStart=/usr/bin/python3 -I \$F --port $port --allow $allow --up \$up --down $down\" \\"
      echo "  'RuntimeDirectory=k31-clockd' 'RuntimeDirectoryPreserve=yes' 'Restart=on-failure' 'RestartSec=5' 'StandardOutput=null' '' '[Install]' 'WantedBy=multi-user.target' | sudo -n tee \$U.new >/dev/null && sudo -n mv \$U.new \$U || { echo 'FAILED the unit'; exit 1; }"
      echo "sudo -n systemctl daemon-reload && sudo -n systemctl enable k31-clockd.service >/dev/null 2>&1 && sudo -n systemctl restart k31-clockd.service || { echo 'FAILED systemctl'; exit 1; }"
      echo "for i in 1 2 3 4 5 6 7 8 9 10; do r=\$(ask state); case \$r in *'\"ok\": true'*) break ;; esac; sleep 0.5; done"
      echo "echo \"ok up \$up: \$r\"" ;;
    remove)
      echo "d=\$HOME/trash/\$(date +%F)/k31-clockd; mkdir -p \$d"
      echo "sudo -n systemctl disable --now k31-clockd.service >/dev/null 2>&1; for f in \$U \$F; do [ -e \$f ] && sudo -n mv \$f \$d/; done; sudo -n chown -R \$(id -u):\$(id -g) \$d; sudo -n systemctl daemon-reload; echo \"ok removed (\$d)\"" ;;
    status)
      echo "a=\$(systemctl is-active k31-clockd.service 2>/dev/null); [ -e \$U ] || { echo 'not installed'; exit 0; }; echo \"\$a \$(ask state)\"" ;;
  esac
}
active_cluster_nodes() {
  if [ -z "${ROLES_TP_NODES:-}" ]; then echo "$FLEET"; return; fi
  local out="" n lp
  for n in $ROLES_TP_NODES; do out="$out $n"; done
  for n in $FLEET; do
    case " $out " in *" $n "*) continue ;; esac
    lp=LINK_PEER_$n; lp=${!lp:-}
    case " $ROLES_TP_NODES " in *" $lp "*) out="$out $n" ;; esac
  done
  echo "${out# }"
}
clockd() {
  local sub=${1:-status}; [ $# -gt 0 ] && shift
  local up= down=300,300 port= nodes= img n pids= d b64= rc out bad= ds
  while [ $# -gt 0 ]; do case "$1" in --up) up=$2; shift 2 ;; --down) down=$2; shift 2 ;; --port) port=$2; shift 2 ;; --nodes) nodes=$2; shift 2 ;; *) die "clockd: $1?" ;; esac; done
  case "$sub" in install|remove|status) ;; *) die "clockd install|remove|status" ;; esac
  [[ "$up" =~ ^([0-9]+,[0-9]+|reset)?$ ]] || die "--up LO,HI or reset"; [[ "$down" =~ ^[0-9]+,[0-9]+$ ]] || die "--down LO,HI"
  img=$(tool_image); topo_load "$img" head
  port=${port:-$(conf_get IDLE_CLOCK_PORT)}; port=${port:-8139}; [[ "$port" =~ ^[0-9]+$ ]] || die "--port P"
  nodes=${nodes:-$(active_cluster_nodes)}
  if [ "$sub" = install ]; then
    ds=$(conf_get DEV_STAGE)
    if [ -n "$ds" ] && [ -f "$ROOT/dev/$ds/tools/k31_clockd.py" ]; then
      b64=$(base64 -w0 < "$ROOT/dev/$ds/tools/k31_clockd.py")
    else
      b64=$(docker run --rm --network none --log-driver none --entrypoint cat "$img" /opt/k31/tools/k31_clockd.py | base64 -w0)
    fi
    [ -n "$b64" ] || die "no tools/k31_clockd.py in $img"
  fi
  d=$(mktemp -d "${TMPDIR:-/tmp}/k31clockd.XXXXXX") || die "mktemp"
  for n in $nodes; do
    ( clockd_node "$sub" "$up" "$down" "$port" "$(addr $HEAD)" "$b64" | timeout 60 ssh $SSHH "$(addr $n)" 'bash -s' > "$d/$n.out" 2>&1; echo $? > "$d/$n.rc" ) & pids="$pids $!"
  done
  [ -n "$pids" ] && wait $pids
  for n in $nodes; do
    rc=$(cat "$d/$n.rc" 2>/dev/null || echo 255); out=$(tail -1 "$d/$n.out" 2>/dev/null | cut -c1-300)
    say "  $(name $n) $out$([ "$rc" = 0 ] || echo " (exit $rc)")"
    [ "$rc" = 0 ] && [[ "$out" != FAILED* ]] || bad="$bad $(name $n)"
  done
  rm -f "$d"/*.out "$d"/*.rc; rmdir "$d"
  [ -z "$bad" ] || die "clockd $sub: not done on$bad"
  say "CLOCKD $sub: ${nodes// /, } (port $port)"
}

case "$CMD" in
  clockd) clockd "$@" ;;
  stage) stage "$@" ;;
  build) build "$@" ;;
  push) push "$@" ;;
  verify) verify "$@" ;;
  upgrade) upgrade "$@" ;;
  rollback) rollback "$@" ;;
  status) status ;;
  launcher) launcher "$@" ;;
  dev) dev "$@" ;;
  export) export_pkg "$@" ;;
  assemble) assemble "$@" ;;
  export-weights) export_weights "$@" ;;
  prune) prune "$@" ;;
  init) init "$@" ;;
  pull-weights) pull_weights "$@" ;;
  topology-check) topology_check ;;
  *) sed -n '2,/^set -u$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
