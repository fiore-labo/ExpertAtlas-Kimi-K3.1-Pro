#!/bin/bash
# k31ctl.sh: the K3.1 endpoint on the fleet, from the head node (the launcher
# k31_launcher.py runs it; by hand too):   k31ctl.sh [-c CONF] up | down | check | nodes
#   up     every node checked, the page caches dropped, the 8 Pendant (PEX) daemons, the 8 engine ranks, the HTTP front,
#          a smoke request; on any failure after the first container everything is stopped again (exit 1); a refusal
#          before that (containers already running, the pre-flight, the settings) stops nothing
#   down   every K3.1 container (front 10 s, engine ranks 30 s graceful, Pendant daemons 10 s) on every node, then checked
#          gone; exit 1 when a node does not answer or a container is left
#   check  the pre-flight alone: ssh, GPU (no compute process), memory, the cables, the release's image, the weights
#   nodes  one JSON line a node: role, memory, containers, temperature (the launcher's node view and its memory watch)
#   cores a725|os|show   the running engine's and Pendant daemons' threads moved to the A725 cores / to every
#          core (A725/X925), no restart (k31_cores_live.py on every node); show: where they are
#   logs NODE [engine|pexd|front|launcher] [BYTES]   the newest start's log of a role on a node (its older half
#          first; the last BYTES, 200 KB if not given); no role: the files there
# no docker log (--log-driver none): each
# container's output is a file, <node>:/run/k31/<start>/<role>.log in RAM (LOG_MODE=ram, the default: nothing on the disk while
# it runs; a reboot clears it) or <node>:<root>/logs/<start>/<role>.log (LOG_MODE=disk, for an investigation); cur -> the
# newest start; the last 2 starts kept in RAM, 10 on the disk; past LOG_RAM_MB / LOG_DISK_MB a log's older half goes to
# <role>.log.1 (cut by the launcher's node poll, k31ctl.sh nodes). This script's own temporary files and ssh sockets: /run/k31
# up, down and cores take
# one lock across processes (/run/k31/ctl.lock: the holder's pid; a holder gone leaves it stale, taken over); a start's
# containers carry labels k31.run=<start> k31.role=engine|pendant|front k31.rank / k31.pex k31.release (the run = the logs'
# <start>, a line "RUN <start> <log mode> <log dir>" for the launcher); a start that ends without READY after its first
# container (a failure, a TERM, set -u, an error of the script) stops everything again in its EXIT trap; nodes lists the runs
#   dump DIR   what every node
#          tells without stopping anything, DIR/<name>.txt (bounded); the launcher calls it on a hang suspected (and the
#          triggers set on), adds the front's state and keeps the dumps. No gdb. The containers run with --ulimit core=0
# The package: the engine, the Pendant daemon and the front run from the release's image k31:<RELEASE> (/opt/k31/bin/k31,
# /opt/k31/bin/pexd, /opt/k31/tools/k31_openai.py; was build/k31.<ENGINE_BIN> and the trees under ~/expertatlas/kimi31), checked on
# every node against the release's record (its layers) before the start; DEV_STAGE puts <root>/dev/<name> over /opt/k31.
# Every container: the fleet's root at /w read only (the front: panel/ writable), --read-only with a /tmp tmpfs (the front's
# HF caches in a tmpfs too): nothing of K3.1 writes to the disk while it runs
# . The fleet (the nodes, their addresses, the head, the RDMA devices and addresses, NCCL's
# HCA / GID / network, the time zone) is topology.yaml's (no fleet's own names or addresses in this file).
# The settings come from k31_launcher.py's table (the one source of the defaults, the rules and the automatic values:
# `k31_launcher.py --shell-conf CONF` prints them checked and quoted, the topology's values with them), CONF =
# <DATA>/conf/k31.conf (bash KEY=value, written by the launcher's settings screen); DATA = K31_DATA (the launcher's container:
# /w), else ~/expertatlas/kimi31. ssh: K31_SSH_CONFIG (the launcher's own key, known hosts and sockets) when given. Lines for the launcher
# on stdout: "PHASE <name>", "PROGRESS <phase> <done> <total> <text>", "NODE <n> <ok|ng> <why>", "READY <seconds>",
# "FAILED <why>", "STOPPED <what>", "NOTE <text>".
# Memory (the standing rule: everything stops when a node's MemAvailable < 2 GB): during a start this script's watch
# (every node at once, every 5 s); once it runs, the launcher's (k31ctl.sh nodes every 5 s).
set -u
TOOLS=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
DATA=${K31_DATA:-$HOME/expertatlas/kimi31}
CONF=$DATA/conf/k31.conf
[ "${1:-}" = "-c" ] && { CONF=$2; shift 2; }
CMD=${1:-}
export K31_DATA=$DATA
APP=/opt/k31                       # the package inside every container (DEV_STAGE: <root>/dev/<name> mounted over it)
RUNK=${K31_RUNK:-/run/k31}         # RAM (tmpfs), the same path on every node (K31_RUNK: tests only)
[ -d $RUNK ] || sudo -n install -d -o "$(id -u)" -g "$(id -g)" -m 0755 $RUNK 2>/dev/null
CP=$HOME/.ssh/k31ctl-%C
if [ -w $RUNK ]; then
  [ -d $RUNK/tmp ] && [ -d $RUNK/ssh ] || { mkdir -p $RUNK/tmp $RUNK/ssh && chmod 700 $RUNK/tmp $RUNK/ssh; }
  export TMPDIR=$RUNK/tmp; CP=$RUNK/ssh/%C
fi
if [ -n "${K31_SSH_CONFIG:-}" ]; then SSHO="-n -F $K31_SSH_CONFIG"      # (its ControlPath: /run/k31/ssh/%C)
else SSHO="-n -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o ControlMaster=auto -o ControlPath=$CP -o ControlPersist=60"; fi
say() { echo "$*"; }
ts() { date +%s; }
# the topology alone (a stop, the node view, the logs, a dump reach the fleet even when the settings cannot be read)
topology() {
  local s
  s=$(python3 "$TOOLS/k31_launcher.py" --shell-topo 2>&1) || { say "FAILED $(echo "$s" | tail -1)"; return 1; }
  eval "$s"
  DISKLOG=$HOST_ROOT/logs
}
settings() {      # the checked settings and the topology as shell variables (ALLN, PEN_NODES, the automatic values included)
  local s
  s=$(python3 "$TOOLS/k31_launcher.py" --shell-conf "$CONF" 2>&1) || { say "FAILED settings: $(echo "$s" | tail -1)"; return 1; }
  eval "$s"
  DISKLOG=$HOST_ROOT/logs
  export TZ=$TZ_NAME
}
addr() { local v=NODE_ADDR_$1; echo "${!v:-unknown-node-$1}"; }
name() { local v=NODE_NAME_$1; echo "${!v:-node-$1}"; }
on() { local n=$1; shift; ssh $SSHO "$(addr $n)" "$@"; }
# CMD on every node of a list at once, each bounded by T seconds: a line "<node> <rc> <its output on one line>" a node
# (rc 255: ssh failed, 124: the time ran out). Explicit pids: a bare wait would also wait for the memory watch
pall() {      # pall T "NODES" CMD
  local T=$1 nodes=$2 cmd=$3 n pids= d
  d=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || return 1
  for n in $nodes; do ( timeout "$T" ssh $SSHO "$(addr $n)" "$cmd" > "$d/$n.out" 2>/dev/null; echo $? > "$d/$n.rc" ) & pids="$pids $!"; done
  [ -n "$pids" ] && wait $pids
  for n in $nodes; do echo "$n $(cat "$d/$n.rc" 2>/dev/null || echo 255) $(tr '\n' ' ' < "$d/$n.out" 2>/dev/null)"; done
  rm -f "$d"/*.out "$d"/*.rc; rmdir "$d"
}
failed_of() { local n; awk '$2 != 0 {print $1}' | while read -r n; do printf '%s ' "$(name $n)"; done; }      # the nodes of pall's lines that failed
# every node's GPU clock up (its k31_clockd.py, where
# k31-install.sh clockd install put one; nothing elsewhere): before a start and after a stop, so that a front that ended while
# the clocks were down (killed, the host restarted) leaves no node at 300 MHz for the next program
clocks_up() {      # clocks_up "NODES"
  pall 10 "$1" "exec 3<>/dev/tcp/127.0.0.1/${IDLE_CLOCK_PORT:-8139} || exit 0; echo up >&3; timeout 5 head -c 600 <&3 >/dev/null; true" >/dev/null 2>&1
}
nvme_power() {      # nvme_power extend|off|restore|show|os "NODES" [loud]
  local mode=${1:-show} nodes=${2:-} loud=${3:-0} d n pids= rc out sample=
  [ "$mode" = os ] && [ "$loud" = 0 ] && return 0
  [ -f "$TOOLS/k31_nvme_power.py" ] && [ -n "$nodes" ] || return 0
  d=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || return 0
  for n in $nodes; do
    ( timeout 15 ssh ${SSHO#-n } "$(addr $n)" "sudo -n python3 - $mode" < "$TOOLS/k31_nvme_power.py" > "$d/$n.out" 2>&1; echo $? > "$d/$n.rc" ) & pids="$pids $!"
  done
  [ -n "$pids" ] && wait $pids
  if [ "$loud" = 1 ]; then
    for n in $nodes; do
      rc=$(cat "$d/$n.rc" 2>/dev/null || echo 255)
      out=$(tail -1 "$d/$n.out" 2>/dev/null)
      if [ "$rc" = 0 ]; then echo "NODE $n $(name $n) $out"; else echo "NODE $n $(name $n) ng ${out:-no answer} (exit $rc)"; fi
    done
  else
    for n in $nodes; do
      rc=$(cat "$d/$n.rc" 2>/dev/null || echo 255)
      [ "$rc" = 0 ] && sample=$(tail -1 "$d/$n.out" 2>/dev/null) && [ -n "$sample" ] && break
    done
    [ -n "$sample" ] && say "NOTE nvme ($mode): ${sample#ok }"
  fi
  rm -f "$d"/*.out "$d"/*.rc; rmdir "$d"
  return 0
}
# the cores of the kind on a node (tools/cores.sh, by address): "" for os
cpuset() {
  local n=$1 part cs
  case "$ENGINE_CORES" in os) return 0 ;; a725) part=0xd87 ;; x925) part=0xd85 ;; *) echo "--cpuset-cpus $ENGINE_CORES"; return 0 ;; esac
  cs=$(timeout 20 ssh $SSHO "$(addr $n)" "awk -v want=$part '/^processor/{p=\$3} /^CPU part/{if (\$4 == want) printf \"%s%s\", (k++ ? \",\" : \"\"), p}' /proc/cpuinfo")
  [ -n "$cs" ] || return 1
  echo "--cpuset-cpus $cs"
}
# a release's layers as one hash (the same formula as k31-install.sh: the image's diff IDs, in order, a space after
# each): a node holds the release when its k31:<release> has these layers (the image ID differs on containerd-store nodes)
LAYERS_CMD="docker image inspect -f '{{range .RootFS.Layers}}{{.}} {{end}}' \$IMG 2>/dev/null | sha256sum | cut -c1-64"
# ---------------------------------------------------------------- the lock
# flock on $RUNK/ctl.lock, the same lock as k31-install.sh and
# tools/weights/k31_weights.py (its job container sees /run/k31): one start, stop, core change, install step or weights
# job at a time. The lock goes with this process (and its children that keep fd 9: the memory watch closes it); no
# $RUNK: no lock and so no start (was: no lock)
LOCK=$RUNK/ctl.lock LOCKED=0
lock() {
  [ -d $RUNK ] && [ -w $RUNK ] || { say "FAILED $RUNK is missing or not writable: no lock (k31-install.sh init: tmpfiles.d)"; return 1; }
  exec 9>>$LOCK || { say "FAILED the lock $LOCK cannot be opened"; return 1; }
  if ! flock -n 9; then say "FAILED another k31 operation holds the lock ($(head -c 160 $LOCK 2>/dev/null | tr '\n' ' ')): one at a time"; exec 9>&-; return 1; fi
  echo "k31ctl $CMD pid $$ since $(date '+%F %T')" > $LOCK
  LOCKED=1
}
unlock() { [ "$LOCKED" = 1 ] && { flock -u 9; exec 9>&-; }; LOCKED=0; }
# ---------------------------------------------------------------- stop
down() {
  local nodes r what left unk busy t0 step
  if settings >/dev/null 2>&1; then nodes=$(echo $ALLN ${K31CTL_RUN_NODES:-} | tr ' ' '\n' | sort -nu | tr '\n' ' ')      # and the running start's
  else topology || return 1; nodes=$FLEET; fi      # (else every node of the topology)
  # the containers run with --init: docker's init is
  # PID 1 and passes the stop signal on, so k31 / python3 / pexd end at once (as PID 1 they ignored SIGTERM, and every stop
  # waited out the limits below, 10 + 30 s, before the kill). The limits stay for a process that does not end
  for step in "front 10 front" "run 30 engine" "pexd 10 pendant"; do
    set -- $step
    r=$(pall $(( $2 + 30 )) "$nodes" "docker stop --time=$2 k31-$1 >/dev/null 2>&1; docker rm k31-$1 >/dev/null 2>&1; true")
    unk=$(echo "$r" | failed_of)
    say "STOPPED $3${unk:+ (no answer: $unk)}"
  done
  clocks_up "$nodes"      # the front puts them up as it stops; this for one that could not
  nvme_power restore "$nodes"
  r=$(pall 20 "$nodes" "docker ps -a --format '{{.Names}}' | grep -E '^k31-(run|pexd|front)\$' | tr '\n' ','; true")
  unk=$(echo "$r" | failed_of)
  left=$(echo "$r" | awk '$2 == 0 && NF > 2 {sub(/,$/, "", $3); print $1, $3}' | while read -r n c; do printf '%s:%s ' "$(name $n)" "$c"; done)
  t0=$(ts)
  while :; do      # GB10: the memory comes back a little after the process ends
    r=$(pall 15 "$nodes" "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .; true")
    busy=$(echo "$r" | awk '$2 == 0 && $3 + 0 > 0 {print $1}' | while read -r n; do printf '%s ' "$(name $n)"; done)
    [ -z "$busy" ] && break
    [ $(( $(ts) - t0 )) -gt 60 ] && { say "NOTE GPU processes still on: $busy"; break; }
    sleep 2
  done
  if [ -n "$left$unk" ]; then say "FAILED stop not confirmed:${left:+ containers left $left}${unk:+ no answer $unk}"; return 1; fi
  say "STOPPED all"
  return 0
}
# ---------------------------------------------------------------- pre-flight
check1() {      # check1 N ROLE "IFNAMES": one node; prints NODE N ok|ng why (IFNAMES: the cables it needs linked)
  local n=$1 role=$2 need=${3:-} out ne dev=""
  # the release: k31:<RELEASE> with the release's layers; a development stage: its directory with the program
  [ -n "$DEV_STAGE" ] && dev="d=$HOST_ROOT/dev/$DEV_STAGE; [ -f \$d/MANIFEST.json ] || { echo 'ng the development stage $DEV_STAGE is missing'; exit; }; \
    case $role in tp) [ -x \$d/bin/k31 ] || { echo 'ng $DEV_STAGE has no bin/k31'; exit; } ;; pendant) [ -x \$d/bin/pexd ] || { echo 'ng $DEV_STAGE has no bin/pexd'; exit; } ;; esac;"
  out=$(timeout 40 ssh $SSHO "$(addr $n)" "set -u; for i in $need; do [ \"\$(cat /sys/class/net/\$i/carrier 2>/dev/null)\" = 1 ] || { echo \"ng the cable of \$i is not linked\"; exit; }; done; m=\$(awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo); g=\$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | head -3 | tr '\n' ';'); \
    [ \"\$m\" -ge $MEM_STOP_GB ] || { echo \"ng MemAvailable \$m GB is under $MEM_STOP_GB GB\"; exit; }; \
    nvidia-smi -L >/dev/null 2>&1 || { echo 'ng the GPU does not answer (nvidia-smi)'; exit; }; \
    [ -n \"\$g\" ] && { echo \"ng a GPU process runs: \$g\"; exit; }; \
    IMG=$IMAGE_REF; l=\$($LAYERS_CMD); [ \"\$l\" = '$IMAGE_LAYERS' ] || { docker image inspect $IMAGE_REF >/dev/null 2>&1 && echo 'ng the image $IMAGE_REF is not the release $RELEASE (other layers)' || echo 'ng the release $RELEASE is not given out here (no $IMAGE_REF: k31-install.sh push)'; exit; }; \
    [ \"\$(docker image inspect -f '{{index .Config.Labels \"k31.manifest_sha256\"}}' $IMAGE_REF 2>/dev/null)\" = '$IMAGE_MANIFEST' ] || { echo 'ng the image $IMAGE_REF is not the release $RELEASE (another manifest)'; exit; }; \
    $dev \
    echo \"ok \$m GB free\"" 2>/dev/null)
  [ -n "$out" ] || out="ng no answer over ssh ($(addr $n))"
  say "NODE $n ${out%% *} ${out#* }"
}
check() {
  local n role pids= need x d
  [ -n "$IMAGE_LAYERS" ] && [ -n "$IMAGE_MANIFEST" ] || { say "FAILED the release $RELEASE has no record (k31-install.sh push)"; return 1; }
  d=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || return 1
  for n in $ALLN; do
    role=none; case " $TP_NODES " in *" $n "*) role=tp ;; esac; case " $PEN_NODES " in *" $n "*) role=pendant ;; esac
    [ $role = none ] && continue
    # the cables it needs linked: a TP node its NET port (or all 4 CX7 halves on ring4) and, with a Pendant,
    # its Pendant cable; a Pendant node its Pendant cable (topology.yaml's pendant_link ifnames)
    need=""; [ $role = tp ] && need="${TP_RING_IFNAMES:-$SOCKET_IFNAME}"; [ $role = tp ] && [ -z "$need" ] && need=$SOCKET_IFNAME; [ $role = pendant ] && need=$LINK_IFNAMES
    if [ $role = tp ]; then
      for x in $PENDANT_LINKS ${PENDANT_LINKS2:-}; do [ "$(echo $x | cut -d: -f2)" = "$n" ] && need="$need $LINK_IFNAMES"; done
    elif [ $role = pendant ]; then
      for x in ${PENDANT_LINKS2:-}; do [ "$(echo $x | cut -d: -f3)" = "$n" ] && need="$need ${LINK2_IFNAMES:-}"; done
    fi
    check1 $n $role "$need" > "$d/$n" & pids="$pids $!"
  done
  [ -n "$pids" ] && wait $pids
  cat "$d"/* 2>/dev/null; x=$(cat "$d"/* 2>/dev/null); rm -f "$d"/*; rmdir "$d"
  [ -n "$x" ] && ! echo "$x" | grep -q " ng " || return 1
  # the weight parts: the chosen ones checked in the head's catalog, placed as topology.yaml
  # says (TP ranks, each Pendant slot on its home rank's cable), every node's files there with their sizes.
  # Slice-8 (TP8 / TP4, W_XFMT=s8): s8_bootstrap verifies/distributes Slice-8 records directly at engine startup.
  if [ "${W_XFMT:-}" = s8 ]; then
    local n_tp_w; n_tp_w=$(echo $TP_NODES | wc -w)
    local src_check_nodes="${SOURCE_NODES_RESOLVED:-$HEAD_NODE}"
    local any_s8_or_src=0 sn
    for sn in $HEAD_NODE $src_check_nodes; do
      if timeout 15 ssh $SSHO "$(addr $sn)" "[ -d '$HOST_ROOT/s8_cache/s0' ] || [ -d '$HOST_ROOT/source' ]" 2>/dev/null; then
        any_s8_or_src=1; break
      fi
    done
    if [ "$any_s8_or_src" != 1 ]; then
      say "FAILED neither $HOST_ROOT/s8_cache nor $HOST_ROOT/source is present on storage node(s) ($src_check_nodes)"; return 1
    fi
    if [ "${DSPARK:-0}" = 1 ]; then
      local any_ds=0
      for sn in $HEAD_NODE $src_check_nodes; do
        if timeout 15 ssh $SSHO "$(addr $sn)" "[ -d '$W_PARTS_ROOT/dspark' ] || [ -d '$HOST_ROOT/source/dspark' ]" 2>/dev/null; then
          any_ds=1; break
        fi
      done
      [ "$any_ds" = 1 ] || { say "FAILED dspark part missing across storage node(s) ($src_check_nodes)"; return 1; }
    fi
    echo "PARTS_OK (TP${n_tp_w} Slice-8)"
  else
    x=$(python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" check --experts "$EXPERTS" --arq "${W_ARQ:-}" --non-expert "$NON_EXPERT" \
      --head "$HEAD" --dspark "$DSPARK" 2>&1)
    echo "$x" | grep -E '^(NODE [0-9]+ ng|FAILED|PARTS_OK)'
    echo "$x" | grep -q '^PARTS_OK' || return 1
    # a mixed set: its MXFP4 part too (placed as the same map)
    if [ -n "${W_XPART2:-}" ]; then
      x=$(python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" check --experts "$W_XPART2" --non-expert "$NON_EXPERT" \
        --head "$HEAD" --dspark "$DSPARK" 2>&1)
      echo "$x" | grep -E '^(NODE [0-9]+ ng|FAILED|PARTS_OK)' | sed 's/^/MIX /'
      echo "$x" | grep -q '^PARTS_OK' || return 1
    fi
  fi
  # a placement: its files on every node (a start puts them there first when not)
  if [ "${VISION_REQ:-0}" = 1 ]; then
    local any_vis=0 sn
    for sn in $HEAD_NODE ${SOURCE_NODES_RESOLVED:-}; do
      if timeout 15 ssh $SSHO "$(addr $sn)" "[ -f '$W_PARTS_ROOT/vision/vision.safetensors' ] || [ -f '$HOST_ROOT/source/original/Kimi-K3.1-Pro/model.safetensors.index.json' ] || [ -f '$HOST_ROOT/source/original/model.safetensors.index.json' ]" 2>/dev/null; then
        any_vis=1; break
      fi
    done
    if [ "$any_vis" != 1 ]; then
      say "FAILED vision part missing ($W_PARTS_ROOT/vision/vision.safetensors and $HOST_ROOT/source/original)"; return 1
    fi
  fi
  if [ -n "${W_PLACE:-}" ]; then
    x=$(python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" place check "$W_PLACE" 2>&1 | tail -1)
    case "$x" in *'"ok": true'*) echo "PLACE $W_PLACE on every node" ;; *'"ok": false'*) echo "PLACE $W_PLACE not on every node yet: the start copies it first" ;; *) echo "FAILED the placement $W_PLACE: ${x:0:200}"; return 1 ;; esac
    if [ -n "${W_ARQ:-}" ]; then
      x=$(python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" place check "$W_PLACE" --arq --arq-part "$W_ARQ" 2>&1 | tail -1)
      case "$x" in *'"ok": true'*) echo "PLACE_ARQ $W_PLACE on every node" ;; *'"ok": false'*) echo "PLACE_ARQ $W_PLACE not on every node yet: the start copies it first" ;; *) echo "FAILED the ARQ placement $W_PLACE: ${x:0:200}"; return 1 ;; esac
    fi
  fi
  return 0
}
# ---------------------------------------------------------------- memblocks
# the launcher's check while stopped: on
# the TP nodes the caches dropped and the free memory compacted as a start's PHASE caches does, then each node's share of
# its free memory in blocks of 2 MB or more, a line "MEMBLK <id> <name> <percent>" a node (the launcher warns below 50 %)
memblocks() {
  local r n v
  if ! settings >/dev/null 2>&1; then      # no settings to read (no part chosen yet): the topology's TP nodes
    topology >/dev/null || return 1
    TP_NODES=; for n in $FLEET; do v=GID_$n; [ -n "${!v:-}" ] && TP_NODES="$TP_NODES $n"; done
  fi
  r=$(pall 60 "$TP_NODES" "sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null; \
    awk '/Normal/ {f = 0; b = 0; for (i = 5; i <= NF; i++) { s = \$i * 2 ^ (i - 5); f += s; if (i - 5 >= 9) b += s }; printf \"%d\", f ? 100 * b / f : 100; exit}' /proc/buddyinfo")
  echo "$r" | while read -r n rc v; do [ "$rc" = 0 ] && [[ "$v" =~ ^[0-9]+$ ]] && echo "MEMBLK $n $(name $n) $v"; done
  return 0
}
# ---------------------------------------------------------------- nodes (the launcher's view and memory watch, every 5 s)
nodes() {
  local r
  settings >/dev/null 2>&1 || { topology >/dev/null || return 1; ALLN=$FLEET; TP_NODES=; PEN_NODES=; LOG_RAM_MB=16; LOG_DISK_MB=512; }
  [ -n "${K31CTL_RUN_NODES:-}" ] && ALLN=$(echo $ALLN $K31CTL_RUN_NODES | tr ' ' '\n' | sort -nu | tr '\n' ' ')      # the running start's too
  # first each log of the newest start past its cap: its older half aside (copied, then emptied: the
  # program appends, it goes on at 0)
  r=$(pall 8 "$ALLN" "for f in $RUNK/cur/*.log $DISKLOG/cur/*.log; do [ -f \"\$f\" ] || continue; case \$f in $RUNK/*) h=$((LOG_RAM_MB << 19)) ;; *) h=$((LOG_DISK_MB << 19)) ;; esac; \
      [ \$(stat -c %s \"\$f\") -gt \$h ] && cp \"\$f\" \"\$f.1\" && : > \"\$f\"; done 2>/dev/null; \
      awk '/MemTotal/{t=\$2} /MemAvailable/{a=\$2} END{printf \"%d|%d|\", t/1024, a/1024}' /proc/meminfo; \
      docker ps --format '{{.Names}}' | grep -E '^k31-(run|pexd|front)\$' | tr '\n' ',' ; echo -n '|'; \
      docker ps --filter label=k31.run --format '{{.Label \"k31.run\"}}' | sort -u | tr '\n' ',' ; echo -n '|'; \
      nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; echo -n '|'; \
      m=0; for z in /sys/class/thermal/thermal_zone*; do case \$(cat /sys/bus/acpi/devices/LNXTHERM:0\${z##*zone}/path 2>/dev/null) in \
        *TS0E|*TS0P|*TS1E|*TS1P) t=\$(cat \$z/temp 2>/dev/null); [ \"\${t:-0}\" -gt \$m ] 2>/dev/null && m=\$t ;; esac; done; echo -n \$m; echo -n '|'; \
      if [ -e /etc/systemd/system/k31-clockd.service ]; then ca=\$(systemctl is-active k31-clockd.service 2>/dev/null); \
        cs=\$(sha256sum /usr/local/lib/k31/k31_clockd.py 2>/dev/null | cut -c1-16); \
        cq=\$( (exec 3<>/dev/tcp/127.0.0.1/${IDLE_CLOCK_PORT:-8139} && echo state >&3 && timeout 2 head -c 800 <&3) 2>/dev/null | grep -o '\"state\": \"[a-z]*\"' | head -1 | cut -d'\"' -f4); \
        echo -n \"\${ca:-unknown},\${cs:--},\${cq:--}\"; else echo -n none; fi")
  # cpu_temp: the hottest of the CPU clusters' ACPI zones (TS0E/TS0P/TS1E/TS1P), °C;
  # gpu: "°C,%,MHz"
  # clockd: the node's k31_clockd as
  # "<systemctl is-active>,<sha256 of its k31_clockd.py, 16>,<its state: up | down | - (no answer)>", or none (not installed)
  echo "$r" | while read -r n rc j; do
    role=other; case " $TP_NODES " in *" $n "*) role=tp ;; esac; case " $PEN_NODES " in *" $n "*) role=pendant ;; esac
    IFS='|' read -r mt ma ct rn gp cm ck <<<"$j"
    cm=${cm// /}; ctj=null; [[ "$cm" =~ ^[0-9]+$ ]] && [ "$cm" -gt 0 ] && ctj="$((cm / 1000)).$(( (cm % 1000) / 100 ))"
    if [ "$rc" = 0 ] && [[ "$mt" =~ ^[0-9]+$ ]] && [[ "$ma" =~ ^[0-9]+$ ]]; then
      echo "{\"node\": $n, \"name\": \"$(name $n)\", \"role\": \"$role\", \"mem_total\": $mt, \"mem_available\": $ma, \"containers\": \"${ct%,}\", \"runs\": \"${rn%,}\", \"gpu\": \"${gp// /}\", \"cpu_temp\": $ctj, \"clockd\": \"${ck//[^a-z0-9,-]/}\"}"
    else echo "{\"node\": $n, \"name\": \"$(name $n)\", \"role\": \"$role\", \"error\": \"no answer (ssh $rc)\"}"; fi
  done
}
# ---------------------------------------------------------------- cores
cores() {      # cores a725|os|show: k31_cores_live.py on every node of the topology at once (its stdin: no -n here)
  local mode=$1 d n pids= bad= rc
  case "$mode" in a725|os|show) ;; *) echo "FAILED cores: a725, os or show"; return 2 ;; esac
  d=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || return 1
  for n in $ALLN; do ( timeout 40 ssh ${SSHO#-n } "$(addr $n)" "python3 - $mode" < "$TOOLS/k31_cores_live.py" > "$d/$n.out" 2>&1; echo $? > "$d/$n.rc" ) & pids="$pids $!"; done
  [ -n "$pids" ] && wait $pids
  for n in $ALLN; do
    rc=$(cat "$d/$n.rc" 2>/dev/null || echo 255)
    if [ "$rc" = 0 ]; then echo "NODE $n ok $(tail -1 "$d/$n.out" | sed "s/^ok //")"; else echo "NODE $n ng $(tail -1 "$d/$n.out" 2>/dev/null) (exit $rc)"; bad="$bad $(name $n)"; fi
  done
  rm -f "$d"/*.out "$d"/*.rc; rmdir "$d"
  [ -n "$bad" ] && { echo "FAILED cores $mode:$bad"; return 1; }
  echo "CORES $mode"
}
# ---------------------------------------------------------------- logs
logs() {      # logs NODE [ROLE] [BYTES]: of the newest start (RAM's or the disk's, whichever is newer)
  local n=${1:-} role=${2:-} b=${3:-200000}
  [[ "$n" =~ ^[0-9]+$ ]] && [[ "$b" =~ ^[0-9]+$ ]] || { echo "k31ctl.sh logs NODE [engine|pexd|front|launcher] [BYTES]" >&2; return 2; }
  case "$role" in ""|engine|pexd|front|launcher) ;; *) echo "FAILED logs: engine, pexd, front or launcher" >&2; return 2 ;; esac
  topology >/dev/null || return 1
  ssh $SSHO "$(addr $n)" "d=$RUNK/cur; [ \"\$(readlink $DISKLOG/cur 2>/dev/null)\" \> \"\$(readlink $RUNK/cur 2>/dev/null)\" ] && d=$DISKLOG/cur; \
    case '$role' in '') echo \"\$d -> \$(readlink \$d)\"; ls -l \$d/ ;; \
      launcher) f=\$(ls -t $RUNK/launcher.log $DISKLOG/launcher.log 2>/dev/null | head -1); [ -n \"\$f\" ] && cat \"\$f.1\" \"\$f\" 2>/dev/null | tail -c $b ;; \
      *) cat \$d/$role.log.1 \$d/$role.log 2>/dev/null | tail -c $b ;; esac"
}
# ---------------------------------------------------------------- dump
# a node's state for a dump: the K3.1 containers (state, pid, exit, labels), each program's /proc status and its threads
# counted by state / wchan / name, memory, GPU, the kernel's last lines (Xid ...), the end of each log of the newest start
dprobe='B=$1; RUNK=$2; DISKLOG=$3
echo "=== node $(hostname) $(date "+%F %T %Z")"
echo "=== containers"
docker ps -a --filter label=k31.run --format "{{.Names}} | {{.Status}} | run {{.Label \"k31.run\"}} | {{.Label \"k31.role\"}} {{.Label \"k31.rank\"}}{{.Label \"k31.pex\"}} | release {{.Label \"k31.release\"}}"
for c in k31-run k31-pexd k31-front; do
  i=$(docker inspect -f "{{.State.Status}} pid={{.State.Pid}} started={{.State.StartedAt}} finished={{.State.FinishedAt}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}" $c 2>/dev/null) || continue
  echo "=== $c: $i"
  p=$(docker inspect -f "{{.State.Pid}}" $c)
  [ "${p:-0}" -gt 0 ] 2>/dev/null || continue
  grep -E "^(Name|State|Threads|VmRSS|VmHWM|SigCgt|voluntary_ctxt_switches|nonvoluntary_ctxt_switches):" /proc/$p/status
  echo "--- $c threads: count, state, wchan, name"
  for t in /proc/$p/task/*; do echo "$(sed "s/.*) //" $t/stat 2>/dev/null | cut -d" " -f1) $(cat $t/wchan 2>/dev/null) $(cat $t/comm 2>/dev/null)"; done | sort | uniq -c | sort -rn | head -60
done
echo "=== memory"; grep -E "^(MemTotal|MemAvailable|SwapTotal|SwapFree|Shmem):" /proc/meminfo
echo "=== gpu"; nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,clocks.sm,power.draw --format=csv 2>&1; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1
echo "=== kernel (the last 80 lines, apparmor audits left out)"; sudo -n dmesg -T 2>/dev/null | grep -v " audit: " | tail -80
d=$RUNK/cur; [ "$(readlink $DISKLOG/cur 2>/dev/null)" \> "$(readlink $RUNK/cur 2>/dev/null)" ] && d=$DISKLOG/cur
echo "=== logs $d -> $(readlink $d)"
for r in engine pexd front; do [ -e $d/$r.log ] || continue; echo "=== $r.log (the last $B bytes)"; cat $d/$r.log.1 $d/$r.log 2>/dev/null | tail -c $B; echo; done'
dump() {      # dump DIR: every node at once (25 s each), a file a node; first the front's Python threads into its log
  local dir=${1:-} n pids= big
  [ -n "$dir" ] && [ -d "$dir" ] || { echo "FAILED dump: no directory '$dir'"; return 2; }
  settings >/dev/null 2>&1 || { topology || return 1; ALLN=$FLEET; }
  # SIGUSR1 only to a front that catches it (faulthandler: SigCgt bit 10), else the signal would end it
  timeout 10 ssh $SSHO "$(addr $HEAD_NODE)" "p=\$(docker inspect -f '{{.State.Pid}}' k31-front 2>/dev/null); [ \"\${p:-0}\" -gt 0 ] && \
    m=\$(awk '/^SigCgt/{print \$2}' /proc/\$p/status) && [ \$(( 0x\$m >> 9 & 1 )) = 1 ] && docker kill -s USR1 k31-front >/dev/null && echo 'NOTE the front printed its threads'" 2>/dev/null
  sleep 1
  for n in $ALLN; do
    big=1048576; [ "$n" = "$HEAD_NODE" ] && big=8388608      # the head: rank 0 and the front, 8 MiB of each log
    ( timeout 25 ssh $SSHO "$(addr $n)" "bash -c $(printf %q "$dprobe") _ $big $RUNK $DISKLOG" 2>&1 | head -c 20971520 > "$dir/$(name $n).txt" ) & pids="$pids $!"
  done
  [ -n "$pids" ] && wait $pids
  for n in $ALLN; do [ -s "$dir/$(name $n).txt" ] || echo "NOTE $(name $n): nothing"; done
  echo "DUMPED $dir"
}
# ---------------------------------------------------------------- start
WATCH= STARTED=0 READY_OK=0 DOWN_DONE=0 RUN= LD=
MEMSTOP=$(mktemp -u "${TMPDIR:-/tmp}/k31ctl.memstop.XXXXXX")
# during the start: every node at once each 5 s (6 s a node at most); under MEM_STOP_GB: the K3.1 containers stopped at
# once, then the start itself ended (its trap stops everything again, after whatever it was starting)
memwatch() {
  exec 9>&-      # not the start's lock
  local lim=$((MEM_STOP_GB * 1024)) r low miss last=
  while :; do
    r=$(pall 6 "$ALLN" "awk '/MemAvailable/{print int(\$2/1024)}' /proc/meminfo")
    low=$(echo "$r" | awk -v l=$lim '$2 == 0 && $3 ~ /^[0-9]+$/ && $3 + 0 < l {print $1, $3}' | while read -r n m; do printf '%s %s MB, ' "$(name $n)" "$m"; done)
    if [ -n "$low" ]; then
      say "FAILED MemAvailable under $MEM_STOP_GB GB (${low%, }): stopping everything"
      touch "$MEMSTOP"
      pall 20 "$ALLN" "docker stop --time=5 k31-run k31-pexd k31-front >/dev/null 2>&1; true" >/dev/null
      kill -TERM $$ 2>/dev/null; pkill -TERM -P $$ 2>/dev/null
      exit 0
    fi
    miss=$(echo "$r" | awk '$2 != 0 || $3 !~ /^[0-9]+$/ {print $1}' | while read -r n; do printf '%s ' "$(name $n)"; done)
    [ "$miss" != "$last" ] && [ -n "$miss" ] && say "NOTE the memory watch cannot read: $miss"
    last=$miss
    sleep 5
  done
}
stop_watch() { [ -n "$WATCH" ] && kill $WATCH 2>/dev/null; WATCH=; }
refuse() { say "FAILED $*"; stop_watch; exit 1; }      # before anything started: nothing to stop
fail() { say "FAILED $*"; stop_watch; [ "$STARTED" = 1 ] && { DOWN_DONE=1; down >/dev/null 2>&1; }; exit 1; }
memcheck() { [ -e "$MEMSTOP" ] && { trap - TERM INT; stop_watch; DOWN_DONE=1; down >/dev/null 2>&1; rm -f "$MEMSTOP"; exit 1; }; return 0; }
# the start's EXIT: after its first container and without READY (set -u, an error, a kill the traps did not
# see through) everything stopped again; the lock given back
up_exit() {
  local rc=$1
  stop_watch; rm -f "$MEMSTOP"
  if [ "${STARTED:-0}" = 1 ] && [ "${READY_OK:-0}" = 0 ] && [ "${DOWN_DONE:-0}" = 0 ]; then
    DOWN_DONE=1
    say "FAILED the start ended part-way (exit $rc): what it started is stopped"
    down >/dev/null 2>&1
  fi
  unlock
}
on_term() {      # the memory watch (its marker) or the launcher (abort: the process group) ends the start
  trap - TERM INT
  memcheck
  fail "the start was cancelled"
}
up() {
  local t0 n x p t port KL= cs r bad d pids= v
  t0=$(ts)
  trap on_term TERM INT
  trap 'up_exit $?' EXIT
  say "PHASE check"
  r=$(pall 20 "$ALLN" "docker ps --format '{{.Names}}' | grep -E '^k31-(run|pexd|front)\$' | tr '\n' ','; true")
  bad=$(echo "$r" | awk '$2 == 0 && NF > 2 {sub(/,$/, "", $3); print $1, $3}' | while read -r n c; do printf '%s (%s) ' "$(name $n)" "$c"; done)
  [ -n "$bad" ] && refuse "K3.1 containers already run: $bad- stop first"
  bad=$(echo "$r" | failed_of); [ -n "$bad" ] && refuse "no answer over ssh: $bad"
  for v in $EXTRA_ENV; do [ "$v" = K31_MOE_PLANE16=0 ] && [ "${N_PEX:-0}" -gt 0 ] && refuse "K31_MOE_PLANE16=0 (the fp32 plane) must not run on the Pendant daemons"; done
  [ -n "$W_XPART" ] || refuse "no experts part chosen (the launch screen)"
  say "WEIGHTS $W_PARTS (Pendants $N_PEX); the engine's weight switches: $W_ENV"
  [ -n "${W_MIX:-}" ] && say "NOTE weights: the mixed set $W_MIX (experts of $W_XPART2 in MXFP4, the rest of $W_XPART in EXL3-3)"
  [ -n "${W_ARQ:-}" ] && say "NOTE weights: ARQ v4.0 dynamic cache $W_ARQ (Soft-Pin 100% over $W_XPART in EXL3-3)"
  [ -n "${W_PLACE:-}" ] && say "NOTE weights: the placement $W_PLACE (which experts the Pendants hold, against the map of $W_XPART)"
  [ -n "$W_WARN" ] && say "NOTE weights: EXTRA_ENV changes how the weights are read ($W_WARN): not guaranteed"
  say "RELEASE $RELEASE${DEV_STAGE:+ with the development stage $DEV_STAGE} ($IMAGE_REF)"
  say "KV $KV_SIZE positions, $POOL_SESSIONS cacheable sessions ($POOL_SNAPS saved states), max model len $CONTEXT_LENGTH, DCP $DCP"
  check || refuse "the pre-flight check failed"
  # a placement: the slices of the experts it moves copied to the
  # nodes that get them (k31_weights.py place build: ssh A extract | ssh B putmany through the head; nothing when every node
  # holds it). This process holds the common lock: the tool does not take it again
  if [ -n "${VISION_PATH:-}" ]; then
    local VFILE="$W_PARTS_ROOT/vision/vision.safetensors"
    if ! timeout 15 ssh $SSHO "$(addr $HEAD_NODE)" "[ -s '$VFILE' ]"; then
      local VSRC="" VNODE="" sn
      for sn in $HEAD_NODE ${SOURCE_NODES_RESOLVED:-}; do
        for cand in "$HOST_ROOT/source/original/Kimi-K3.1-Pro" "$HOST_ROOT/source/original"; do
          if timeout 10 ssh $SSHO "$(addr $sn)" "[ -f '$cand/model.safetensors.index.json' ]" 2>/dev/null; then
            VSRC="$cand"; VNODE="$sn"; break 2
          fi
        done
      done
      if [ -n "$VSRC" ]; then
        say "NOTE vision: extracting MoonViT + PatchMergerV2 BF16 weights from $(name $VNODE):$VSRC"
        if timeout 120 ssh ${SSHO#-n } "$(addr $VNODE)" "python3 - pack --src '$VSRC' --out '$VFILE'" < "$TOOLS/weights/vision_pack.py"; then
          if [ "$VNODE" != "$HEAD_NODE" ]; then
            local vsha0 got_vsha0
            vsha0=$(timeout 30 ssh $SSHO "$(addr $VNODE)" "sha256sum '$VFILE' | cut -d' ' -f1")
            got_vsha0=$(timeout 120 ssh $SSHO "$(addr $VNODE)" "cat '$VFILE'" | timeout 120 ssh ${SSHO#-n } "$(addr $HEAD_NODE)" "mkdir -p '$(dirname "$VFILE")' && cat > '$VFILE.tmp' && mv '$VFILE.tmp' '$VFILE' && sha256sum '$VFILE' | cut -d' ' -f1")
            [ "$got_vsha0" = "$vsha0" ] || { [ "${VISION_REQ:-0}" = 1 ] && refuse "vision.safetensors transfer to $(name $HEAD_NODE) failed sha256 check"; }
          fi
        else
          [ "${VISION_REQ:-0}" = 1 ] && refuse "failed to extract $VFILE from $(name $VNODE):$VSRC" || say "NOTE vision: extraction skipped"
        fi
      fi
    fi
    if timeout 15 ssh $SSHO "$(addr $HEAD_NODE)" "[ -s '$VFILE' ]"; then
      local vnode vsha
      vnode=$(set -- $TP_NODES; [ $# -gt 1 ] && echo "$2" || echo "$1")
      if [ "$vnode" != "$HEAD_NODE" ]; then
        local vsz; vsz=$(timeout 15 ssh $SSHO "$(addr $HEAD_NODE)" "stat -c %s '$VFILE'" 2>/dev/null)
        if [ "$(timeout 15 ssh $SSHO "$(addr $vnode)" "stat -c %s '$VFILE' 2>/dev/null" 2>/dev/null)" != "$vsz" ]; then
          say "NOTE vision: copying vision.safetensors to encoder rank $(name $vnode)"
          vsha=$(timeout 30 ssh $SSHO "$(addr $HEAD_NODE)" "sha256sum '$VFILE' | cut -d' ' -f1")
          local got_vsha
          got_vsha=$(timeout 120 ssh $SSHO "$(addr $HEAD_NODE)" "cat '$VFILE'" | timeout 120 ssh ${SSHO#-n } "$(addr $vnode)" "mkdir -p '$(dirname "$VFILE")' && cat > '$VFILE.tmp' && mv '$VFILE.tmp' '$VFILE' && sha256sum '$VFILE' | cut -d' ' -f1")
          [ "$got_vsha" = "$vsha" ] || refuse "vision.safetensors transfer to $(name $vnode) failed sha256 check"
        fi
      fi
    elif [ "${VISION_REQ:-0}" = 1 ]; then
      refuse "vision part missing ($VFILE)"
    fi
  fi
  if [ -n "${W_PLACE:-}" ]; then
    say "NOTE the placement $W_PLACE: its files on every node (copied now when they are not)"
    python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" place build "$W_PLACE" --caller-holds-lock 2>&1 | while IFS= read -r l; do
      case "$l" in *"PLACE "*) say "NOTE ${l#* }" ;; *rror*|*FAILED*|*k31_weights:*) say "NOTE placement: ${l:0:300}" ;; esac
    done
    x=$(python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" place check "$W_PLACE" 2>&1 | tail -1)
    case "$x" in *'"ok": true'*) ;; *) refuse "the placement $W_PLACE is not on every node: ${x:0:300}" ;; esac
    if [ -n "${W_ARQ:-}" ]; then
      python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" place build "$W_PLACE" --arq --arq-part "$W_ARQ" --caller-holds-lock 2>&1 | while IFS= read -r l; do
        case "$l" in *"PLACE_ARQ "*) say "NOTE ${l#* }" ;; *rror*|*FAILED*|*k31_weights:*) say "NOTE ARQ placement: ${l:0:300}" ;; esac
      done
      x=$(python3 "$TOOLS/weights/k31_weights.py" --data "$DATA" place check "$W_PLACE" --arq --arq-part "$W_ARQ" 2>&1 | tail -1)
      case "$x" in *'"ok": true'*) ;; *) refuse "the ARQ placement $W_PLACE is not on every node: ${x:0:300}" ;; esac
    fi
  fi
  # this start's log directory on every node (LD), cur pointed at it, the older starts' logs beyond the
  # last 2 (RAM) / 10 (disk) removed (their log files, then the directory if nothing else is in it)
  RUN=$(date +%Y%m%d-%H%M%S); LR=$RUNK; KEEP=2; [ "$LOG_MODE" = disk ] && { LR=$DISKLOG; KEEP=10; }; LD=$LR/$RUN
  bad=$(pall 20 "$ALLN" "[ -d $RUNK ] || sudo -n install -d -o \$(id -u) -g \$(id -g) -m 0755 $RUNK 2>/dev/null; mkdir -p $LD && [ -w $LD ] && ln -sfn $RUN $LR/cur && \
    for d in \$(ls -1d $LR/20[0-9]*-[0-9]* 2>/dev/null | sort | head -n -$KEEP); do rm -f \$d/*.log \$d/*.log.1 \$d/softpin.bin \$d/kl_w2_pp.bin \$d/arq_bits.bin \$d/mix.u8 \$d/mix.json; rmdir \$d/eval_hid \$d 2>/dev/null; done; true" | failed_of)
  [ -n "$bad" ] && refuse "the log directory $LD cannot be made on $bad"
  say "NOTE logs: $LOG_MODE, $LD on every node"
  # a mixed set: built or resized to the requested TP & Pendant 4-bit MXFP4 promotion slot counts, then copied
  # to every node's log directory with its sha256 checked there; the engine and the Pendant daemons read it at /w/mix.u8
  local DMIX_TMP="" EFF_MIX_U8="${W_MIX_U8:-}"
  if [ -n "${W_MIX:-}" ]; then
    local SC_MIX="$TOOLS/weights/presets/arq_scores.bin"
    [ -s "$SC_MIX" ] || refuse "Soft-Pin scores preset $SC_MIX is missing"
    DMIX_TMP=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.mix.XXXXXX") || refuse "no temporary directory"
    local MMAP=""; [ "${N_PEX:-0}" -gt 0 ] && MMAP="$( [ -n "${W_PLACE:-}" ] && echo "$(dirname "$W_PARTS_ROOT")/placements/$W_PLACE/map.bin" || echo "$W_PARTS_ROOT/$W_XPART/map.bin" )"
    if [ "${N_PEX:-0}" -gt 0 ] && [ ! -s "$MMAP" ]; then
      timeout 20 ssh $SSHO "$(addr $HEAD_NODE)" "cat '$MMAP'" > "$DMIX_TMP/map.bin" || { rm -rf "$DMIX_TMP"; refuse "cannot read map $MMAP on head"; }
      MMAP="$DMIX_TMP/map.bin"
    fi
    local USAGE_F=""
    if [ -n "${LEARN:-}" ] && [ -s "$DATA/panel/usage/$LEARN.json" ]; then
      USAGE_F="$DATA/panel/usage/$LEARN.json"
    elif [ -s "$DATA/panel/usage/seed-ops8.json" ]; then
      USAGE_F="$DATA/panel/usage/seed-ops8.json"
    elif [ -s "$TOOLS/weights/presets/panel/usage/seed-ops8.json" ]; then
      USAGE_F="$TOOLS/weights/presets/panel/usage/seed-ops8.json"
    fi
    local BMIX_ARGS=""
    if [ -n "${W_MIX_U8:-}" ] && [ -s "${W_MIX_U8:-}" ]; then
      BMIX_ARGS="--base-mix $W_MIX_U8 --base-json ${W_MIX_U8%.u8}.json"
    fi
    local mix_info EFF_MIX_SHA n_mx_tot n_mx_tp n_mx_pen
    mix_info=$(python3 "$TOOLS/weights/arq_pack.py" build-mix --scores "$SC_MIX" ${MMAP:+--map "$MMAP"} $BMIX_ARGS \
      ${USAGE_F:+--usage "$USAGE_F"} --tp-slots "${W_MIX_TP_SLOTS:-0}" --pen-slots "${W_MIX_PEN_SLOTS:-0}" \
      --base-part "$W_XPART" --mx-part "${W_XPART2:-}" --placement "${W_PLACE:-}" \
      --out-u8 "$DMIX_TMP/mix.u8" --out-json "$DMIX_TMP/mix.json") || { rm -rf "$DMIX_TMP"; refuse "failed to build startup MXFP4 mix table"; }
    read -r EFF_MIX_SHA n_mx_tot n_mx_tp n_mx_pen <<<"$mix_info"
    EFF_MIX_U8="$DMIX_TMP/mix.u8"
    say "NOTE weights: MXFP4 promotion slots TP=$n_mx_tp Pendant=${W_MIX_PEN_SLOTS:-0}/node (total $n_mx_tot experts in 4-bit)"
    pids=""; d=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || { rm -rf "$DMIX_TMP"; refuse "no temporary directory"; }
    for n in $ALLN; do ( timeout 30 ssh ${SSHO#-n } "$(addr $n)" "cat > $LD/mix.u8 && sha256sum $LD/mix.u8 | cut -d' ' -f1" < "$EFF_MIX_U8" > "$d/$n" 2>/dev/null ) & pids="$pids $!"; done      # (SSHO's -n would send nothing)
    wait $pids; pids=""
    bad=""; for n in $ALLN; do [ "$(cat "$d/$n" 2>/dev/null)" = "$EFF_MIX_SHA" ] || bad="$bad $(name $n)"; done
    rm -f "$d"/*; rmdir "$d"
    [ -n "$bad" ] && { rm -rf "$DMIX_TMP"; refuse "the mixed set's file did not arrive whole on$bad"; }
    timeout 30 ssh ${SSHO#-n } "$(addr $HEAD_NODE)" "cat > $LD/mix.json" < "$DMIX_TMP/mix.json" || { rm -rf "$DMIX_TMP"; refuse "the mixed set's json did not reach the head"; }
  fi
  # Soft-Pin + KL sensitivity tables: generated for ARQ v4.0 OR LIVE_MIX (EXL3-3 <-> MXFP4 live async swap, including TP8 Slice-8)
  if [ -n "${W_ARQ:-}" ] || [ "${W_XFMT:-}" = s8 ] || { [ -n "${W_MIX:-}" ] && [ "${LIVE_MIX:-1}" = 1 ]; }; then
    local SC="$TOOLS/weights/presets/arq_scores.bin"
    [ -s "$SC" ] || { [ -n "$DMIX_TMP" ] && rm -rf "$DMIX_TMP"; refuse "Soft-Pin scores preset $SC is missing"; }
    d=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.sp.XXXXXX") || { [ -n "$DMIX_TMP" ] && rm -rf "$DMIX_TMP"; refuse "no temporary directory"; }
    local AMAP=""; [ "${N_PEX:-0}" -gt 0 ] && AMAP="$( [ -n "${W_PLACE:-}" ] && echo "$(dirname "$W_PARTS_ROOT")/placements/$W_PLACE/map.bin" || echo "$W_PARTS_ROOT/$W_XPART/map.bin" )"
    if [ "${N_PEX:-0}" -gt 0 ] && [ ! -s "$AMAP" ]; then
      timeout 20 ssh $SSHO "$(addr $HEAD_NODE)" "cat '$AMAP'" > "$d/map.bin" || { rm -rf "$d" $DMIX_TMP; refuse "cannot read map $AMAP on head"; }
      AMAP="$d/map.bin"
    fi
    local SP_MIX_ARGS=""
    if [ -n "${W_MIX:-}" ] && [ "${LIVE_MIX:-1}" = 1 ] && [ -n "$EFF_MIX_U8" ]; then
      SP_MIX_ARGS="--mix-u8 $EFF_MIX_U8 --seed-max 8.0 --seed-min 1.0"
    fi
    python3 "$TOOLS/weights/arq_pack.py" softpin --scores "$SC" ${AMAP:+--map "$AMAP"} $SP_MIX_ARGS --out-softpin "$d/softpin.bin" --out-kl "$d/kl_w2_pp.bin" >/dev/null \
      || { rm -rf "$d" $DMIX_TMP; refuse "failed to generate Soft-Pin table"; }
    local sp_sha; sp_sha=$(sha256sum "$d/softpin.bin" | cut -d' ' -f1)
    pids=""
    for n in $ALLN; do ( timeout 30 ssh ${SSHO#-n } "$(addr $n)" "cat > $LD/softpin.bin && sha256sum $LD/softpin.bin | cut -d' ' -f1" < "$d/softpin.bin" > "$d/$n" 2>/dev/null ) & pids="$pids $!"; done
    wait $pids; pids=""
    bad=""; for n in $ALLN; do [ "$(cat "$d/$n" 2>/dev/null)" = "$sp_sha" ] || bad="$bad $(name $n)"; done
    [ -n "$bad" ] && { rm -rf "$d" $DMIX_TMP; refuse "softpin.bin did not arrive whole on$bad"; }
    local kl_sha; kl_sha=$(sha256sum "$d/kl_w2_pp.bin" | cut -d' ' -f1)
    for n in $ALLN; do ( timeout 30 ssh ${SSHO#-n } "$(addr $n)" "cat > $LD/kl_w2_pp.bin && sha256sum $LD/kl_w2_pp.bin | cut -d' ' -f1" < "$d/kl_w2_pp.bin" > "$d/kl_$n" 2>/dev/null ) & pids="$pids $!"; done
    wait $pids; pids=""
    bad=""; for n in $ALLN; do [ "$(cat "$d/kl_$n" 2>/dev/null)" = "$kl_sha" ] || bad="$bad $(name $n)"; done
    [ -n "$bad" ] && { rm -rf "$d" $DMIX_TMP; refuse "kl_w2_pp.bin did not arrive whole on$bad"; }
    rm -rf "$d"
  fi
  [ -n "$DMIX_TMP" ] && rm -rf "$DMIX_TMP"
  say "RUN $RUN $LOG_MODE $LD"
  if [ "$DROP_CACHES" = 1 ]; then      # (standing rule) the page caches dropped on every node before the Pendant daemons
    say "PHASE caches"
    bad=$(pall 60 "$ALLN" "sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null" | failed_of)
    [ -n "$bad" ] && refuse "the page caches were not dropped on $bad"
    # then the free memory compacted, and the share of it in blocks of 2 MB or more told for every node.
    # An engine started on free memory without whole 2 MB blocks prefilled about 20 % slower for its whole run (40K:
    # 758-766 vs 967-1,011 tok/s; the slow run of 11-26 10:48 790); at 70 % it was full speed. Compaction cannot move
    # what the kernel holds, so a low share stays: below 50 % [est.] on a TP node (only TP nodes were tested; the
    # Pendant share is told but not judged) a NOTE names the nodes (a reboot clears it).
    blk=$(pall 60 "$ALLN" "echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null; \
      awk '/Normal/ {f = 0; b = 0; for (i = 5; i <= NF; i++) { s = \$i * 2 ^ (i - 5); f += s; if (i - 5 >= 9) b += s }; printf \"%d\", f ? 100 * b / f : 100; exit}' /proc/buddyinfo")
    say "NOTE free memory in blocks of 2 MB or more: $(echo "$blk" | while read -r n rc v; do [ "$rc" = 0 ] && [ -n "$v" ] && printf '%s %s %%, ' "$(name $n)" "$v"; [ "$rc" != 0 ] && printf '%s ?, ' "$(name $n)"; done | sed 's/, $//')"
    low=$(echo "$blk" | awk -v tp=" $TP_NODES " '$2 == 0 && $3 + 0 < 50 && index(tp, " " $1 " ") {print $1, $3}' | while read -r n v; do printf '%s (%s %%) ' "$(name $n)" "$v"; done | sed 's/ $//')
    [ -n "$low" ] && say "NOTE memory in small pieces on $low: prefill can be about 20 % slower for this run; a reboot of those nodes clears it"
  fi
  STARTED=1
  memwatch & WATCH=$!
  # what every container shares: the release's image (its labels), the fleet's root read only, nothing written
  # but /tmp (a tmpfs) and the log directory; a development stage over /opt/k31
  local IMGL="--label k31.release=$RELEASE${DEV_STAGE:+ --label k31.dev=$DEV_STAGE}"
  local DEVM=""; [ -n "$DEV_STAGE" ] && DEVM="--mount type=bind,src=$HOST_ROOT/dev/$DEV_STAGE,dst=$APP,readonly"
  # the weight parts: no fleet root at /w; each role sees only the chosen parts, read only. The
  # engine: every child of every chosen part at /w/tp8/<child> (named as the indexes point at them; listed on each TP node,
  # whose indexes carry its rank), the experts part's map.bin at PEX_MAP; the Pendant daemon: the experts part's pex/ at
  # PEX_DIR and its map.bin at PEX_MAP; the front: base/model at MODEL and the map. Pendant 0: no map, no K31_PEX
  local ROOT="--mount type=bind,src=$LD,dst=/log --read-only -e TZ=$TZ_NAME -e HOME=/tmp"
  local RO="type=bind,readonly" XR=$W_PARTS_ROOT/$W_XPART W_MAPM="" W_PEX="" W_FRONT=""
  # a placement: its folder on every node (weights/placements/<name>: map.bin, the TP
  # ranks' indexes and place/, the Pendants' pex/); its map instead of the part's everywhere
  local PR=""; [ -n "${W_PLACE:-}" ] && PR=$(dirname "$W_PARTS_ROOT")/placements/$W_PLACE
  [ "${N_PEX:-0}" -gt 0 ] && W_MAPM="--mount $RO,src=${PR:-$XR}/map.bin,dst=$PEX_MAP"
  W_PEX="--mount $RO,src=$XR/pex,dst=$PEX_DIR $W_MAPM"
  # a mixed set: the MXFP4 part's pex/ at PEX_DIR2 (host/pex.cu looks there for a file PEX_DIR lacks), the u8
  local W_MIXM=""; [ -n "${W_MIX:-}" ] && W_MIXM="--mount $RO,src=$LD/mix.u8,dst=/w/mix.u8"
  [ -n "${W_MIX:-}" ] && W_PEX="$W_PEX --mount $RO,src=$W_PARTS_ROOT/$W_XPART2/pex,dst=$PEX_DIR2 $W_MIXM -e K31_XMIX=/w/mix.u8 -e K31_PEX_DIR2=$PEX_DIR2"
  [ -n "${W_MIX:-}" ] && [ "${LIVE_MIX:-1}" = 1 ] && W_PEX="$W_PEX -e K31_LIVE_MIX=1 -e K31_LIVE_MIX_SOFTPIN=/log/softpin.bin"
  [ -n "$PR" ] && W_PEX="$W_PEX --mount $RO,src=$PR/pex,dst=$PEX_DIR3 -e K31_PEX_DIR3=$PEX_DIR3"      # the experts it gets from the TP
  if [ -n "${W_ARQ:-}" ]; then
    W_PEX="$W_PEX --mount $RO,src=$W_PARTS_ROOT/$W_ARQ/pex,dst=$PEX_ARQ_DIR -e K31_PEX_ARQ_DIR=$PEX_ARQ_DIR -e K31_PEX_ARQ_MODE=cache -e K31_ARQ_CODEC=pair_tcq -e K31_PEX_ARQ_BUDGET_MB=3200 -e K31_PEX_ARQ_SOFTPIN_FILE=/log/softpin.bin -e K31_PEX_ARQ_PROMOTE_PER_STEP=1 -e K31_PEX_ARQ_EVICT_RATIO=1.50 -e K31_PEX_ARQ_MIN_AGE=12 -e K31_PEX_ARQ_ADMIT_HITS=2"
    [ -n "$PR" ] && W_PEX="$W_PEX --mount $RO,src=$PR/pex_arq,dst=$PEX_ARQ_DIR3 -e K31_PEX_ARQ_DIR2=$PEX_ARQ_DIR3"
  fi
  [ -n "$PR" ] && W_FRONT="--mount $RO,src=$XR/map.bin,dst=/w/base_map.bin"      # the parts' map: the front's expert移動
  local FRONT_MODEL_SRC="$W_PARTS_ROOT/base/model"
  if [ "${W_XFMT:-}" = s8 ] && ! timeout 10 ssh $SSHO "$(addr $HEAD_NODE)" "[ -d '$FRONT_MODEL_SRC' ]"; then
    for cand in "$HOST_ROOT/source/original/Kimi-K3.1-Pro" "$HOST_ROOT/source/original" "$HOST_ROOT/s8_cache/ne"; do
      if timeout 10 ssh $SSHO "$(addr $HEAD_NODE)" "[ -f '$cand/tokenizer.model' ] || [ -f '$cand/tiktoken.model' ] || [ -f '$cand/tokenizer_config.json' ]"; then
        FRONT_MODEL_SRC="$cand"; break
      fi
    done
    if [ "$FRONT_MODEL_SRC" = "$W_PARTS_ROOT/base/model" ]; then
      local sn cand_r
      for sn in ${SOURCE_NODES_RESOLVED:-}; do
        [ "$sn" = "$HEAD_NODE" ] && continue
        for cand_r in "$HOST_ROOT/source/original/Kimi-K3.1-Pro" "$HOST_ROOT/source/original"; do
          if timeout 10 ssh $SSHO "$(addr $sn)" "[ -f '$cand_r/tiktoken.model' ] || [ -f '$cand_r/tokenizer_config.json' ]" 2>/dev/null; then
            say "NOTE front: syncing tokenizer/config files from $(name $sn) to $(name $HEAD_NODE):$FRONT_MODEL_SRC"
            timeout 30 ssh $SSHO "$(addr $sn)" "cd '$cand_r' && tar -cf - --exclude='*.safetensors' --exclude='model.safetensors.index.json' ." \
              | timeout 30 ssh ${SSHO#-n } "$(addr $HEAD_NODE)" "mkdir -p '$FRONT_MODEL_SRC' && tar -C '$FRONT_MODEL_SRC' -xf -" \
              || refuse "failed to sync tokenizer/config files from $(name $sn)"
            break 2
          fi
        done
      done
    fi
  fi
  W_FRONT="$W_FRONT --mount $RO,src=$FRONT_MODEL_SRC,dst=$MODEL $W_MAPM"
  clocks_up "$ALLN"      # no node left at the idle clock by a front that ended without a word
  nvme_power "${NVME_APST:-extend}" "$ALLN"
  say "PHASE pendant"
  # the Pendant daemons get the MoE planes and the CUDA wait settings (host/cores.h) of EXTRA_ENV
  CENV="-e K31_ENGINE_CORES=$ENGINE_CORES"; for v in $EXTRA_ENV; do case $v in K31_MOE_PLANE8=*|K31_MOE_PLANE16=*|K31_CUDA_SYNC=*|K31_SYNC_SPIN_US=*|K31_SYNC_MARGIN_US=*) CENV="$CENV -e $v" ;; esac; done
  local LDV=${LINK_DEVS//,/+}
  local -A tp_rk=(); local rki=0 tn; for tn in $TP_NODES; do tp_rk[$tn]=$rki; rki=$((rki + 1)); done
  for x in $PENDANT_LINKS; do IFS=: read -r p t n <<<"$x"; port=$((29810 + p))
    local la=LINK_ADDR_$n; la=${!la}
    local LARGS="--link $LINK_DEVS:$la:$port" x2 p2 t2 n2 la2 port2
    KL="$KL${KL:+,}$p:$LDV:$la:$port"
    for x2 in ${PENDANT_LINKS2:-}; do
      IFS=: read -r p2 t2 n2 <<<"$x2"
      if [ "$p2" = "$p" ] && [ "$n2" = "$n" ] && [ -n "${tp_rk[$t2]:-}" ]; then
        la2=LINK2_ADDR_$n; la2=${!la2:-}
        if [ -n "$la2" ]; then
          port2=$((29820 + p))
          LARGS="$LARGS --link ${LINK2_DEVS:-rocep1s0f1,roceP2p1s0f1}:$la2:$port2"
          KL="$KL,$p@${tp_rk[$t2]}:$LDV:$la2:$port2"
        fi
      fi
    done
    memcheck
    cs=$(cpuset $n) || fail "$(name $n) has no $ENGINE_CORES core"
    timeout 60 ssh $SSHO "$(addr $n)" "docker rm -f k31-pexd >/dev/null 2>&1; docker run -d --init --name k31-pexd --label k31.run=$RUN --label k31.role=pendant --label k31.pex=$p $IMGL --log-driver none --ulimit core=0 --gpus all --ipc host --network host --privileged --ulimit memlock=-1 $cs \
      --tmpfs /tmp:rw,size=256m,mode=1777 --entrypoint '' -u \$(id -u):\$(id -g) $CENV -e K31_PEX_BOOT_MS=0 $ROOT $W_PEX $DEVM -w /w $IMAGE_REF \
      bash -c 'exec $APP/bin/pexd --pex $p --map $PEX_MAP --dir $PEX_DIR --mmax $MMAX $LARGS >>/log/pexd.log 2>&1' >/dev/null" \
      || fail "the Pendant daemon on $(name $n) did not start"
  done
  # every Pendant node every 2 s, side by side (was: one after another,
  # in PENDANT_LINKS's order): its daemon's word (slices loaded, or failed), else the last layer it has read whole: the
  # daemon's rchar (its preads) against its files' sizes in the order it reads them (L01.q0 .. L92.q7). For the panel
  # "LAYERS pendant <the layer of p0> .. <of p(n-1)>" (0: none yet, 92: all) when one moves
  local done_n=0 total_n l k p t n pids lays lays0="" pd="$XR/pex" d2; local -A pdone=() play=()
  total_n=$(echo $PEN_NODES | wc -w)
  local probe='p=$1; d=$2; f=$3
l=$(cat "$f.1" "$f" 2>/dev/null | grep -E "slices loaded|failed|rror" | head -1)
if [ -n "$l" ]; then echo "D $l"; exit 0; fi
i=$(docker inspect -f "{{.State.Pid}}" k31-pexd 2>/dev/null); r=$(awk "/^rchar/{print \$2}" /proc/$i/io 2>/dev/null)
cd "$d/p$p" 2>/dev/null || { echo "R 0"; exit 0; }
ls L*.safetensors | xargs stat -c "%n %s" | awk -v r="${r:-0}" "{L=substr(\$1,2,2)+0; c+=\$2; e[L]=c; if(!(L in s)){s[L]=1; o[++m]=L}} END{t=0; for(i=1;i<=m;i++) if(e[o[i]]<=r) t=o[i]; print \"R \" t}"'
  d2=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || fail "no temporary directory"
  for k in $(seq 1 300); do
    memcheck; pids=""
    for x in $PENDANT_LINKS; do IFS=: read -r p t n <<<"$x"; [ -n "${pdone[$p]:-}" ] && continue
      ( timeout 15 ssh $SSHO "$(addr $n)" "bash -c $(printf %q "$probe") _ $p $pd $LD/pexd.log" > "$d2/$p" 2>/dev/null ) & pids="$pids $!"
    done
    [ -n "$pids" ] && wait $pids
    for x in $PENDANT_LINKS; do IFS=: read -r p t n <<<"$x"; [ -n "${pdone[$p]:-}" ] && continue
      l=$(head -1 "$d2/$p" 2>/dev/null)
      case "$l" in
        "D "*"slices loaded"*) pdone[$p]=1; play[$p]=92; done_n=$((done_n + 1)); say "PROGRESS pendant $done_n $total_n $(name $n): $(echo "$l" | grep -oE '[0-9.]+ GB of slices loaded in [0-9.]+ s')" ;;
        "D "*) rm -f "$d2"/*; rmdir "$d2"; fail "the Pendant daemon on $(name $n): ${l#D }" ;;
        "R "[0-9]*) play[$p]=${l#R } ;;
      esac
    done
    lays=""; for p in $(seq 0 $((total_n - 1))); do lays="$lays ${play[$p]:-0}"; done
    [ "$lays" != "$lays0" ] && { say "LAYERS pendant$lays"; lays0=$lays; }
    [ $done_n -ge $total_n ] && break
    sleep 2
  done
  rm -f "$d2"/*; rmdir "$d2"
  [ $done_n -ge $total_n ] || fail "the Pendant daemons: $done_n of $total_n loaded in 10 minutes"
  memcheck
  say "PHASE engine"
  local PENV=""; [ "${N_PEX:-0}" -gt 0 ] && PENV="K31_PEX=$PEX_MAP K31_PEX_LINK=$KL"
  local COPY_ENV="K31_SV_COPY=6,7 K31_SV_COPY_EXT=1"; [ "${COPY_DRAFT:-1}" = 0 ] && COPY_ENV="K31_SV_COPY=0"
  local GPU_ENV="K31_GPU_SAMP=${GPU_SAMP:-1} K31_DSP_COMMIT_GRAPH=${DSP_COMMIT_GRAPH:-1} K31_FUSE_SYNC=${FUSE_SYNC:-1} K31_SV_BURST=${SV_BURST:-4}"
  local P12_ENV="K31_DSP_P12=${DSP_P12:-1} K31_REM_P12=${REM_P12:-1} K31_MLAT_12=${MLAT_12:-off} K31_ROCE_P12=$([ "${ROCE_P12:-1}" = 1 ] && echo 7 || echo 0)"
  local TP4_ENV="K31_TP4_2PASS=${TP4_2PASS:-0} K31_TP4_2PASS_K=${TP4_2PASS_K:-16} K31_TP4_2PASS_OVERLAP=${TP4_2PASS_OVERLAP:-1}"
  [ "${S8_KL_CAP:-0}" -gt 0 ] 2>/dev/null && TP4_ENV="$TP4_ENV K31_S8_KL_CAP=$S8_KL_CAP"
  local r_=0 envs="K31_DCP=$DCP K31_POOL=$POOL K31_POOL_SNAPS=$POOL_SNAPS K31_LANES=$LANES K31_SV_DECODE_SHARE=$DECODE_SHARE K31_SV_SHORT=$SHORT_PROMPT K31_SV_SHORT_PREEMPT=$SHORT_PREEMPT \
    K31_SPEC_TREE=${SPEC_TREE:-auto} K31_DSP_COST=$DSP_COST K31_DSP_DRAFT_MS=$DSP_DRAFT_MS $COPY_ENV $GPU_ENV $P12_ENV $TP4_ENV $PENV K31_ENGINE_CORES=$ENGINE_CORES $W_ENV $EXTRA_ENV"
  local DENV=""; for v in $envs; do DENV="$DENV -e $v"; done
  local DARGS=""; [ -n "$DSPARK_PATH" ] && DARGS="--dspark $DSPARK_PATH --spec $SPEC --dsp-adapt $DSP_ADAPT"
  local VARGS=""; [ -n "${VISION_PATH:-}" ] && VARGS="--vision $VISION_PATH --vision-req ${VISION_REQ:-0}"
  local -A tcs=()
  for n in $TP_NODES; do tcs[$n]=$(cpuset $n) || fail "$(name $n) has no $ENGINE_CORES core"; done
  d=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || fail "no temporary directory"
  local S8_ARGS=""
  if [ "${W_XFMT:-}" = s8 ]; then
    S8_ARGS="--s8-cache /w/s8_cache --s8-source /w/source"
    for n in $TP_NODES; do
      ( timeout 20 ssh $SSHO "$(addr $n)" "mkdir -p '$HOST_ROOT/s8_cache'; \
          echo -n \"--mount type=bind,src=$HOST_ROOT/s8_cache,dst=/w/s8_cache\"; \
          [ -d '$HOST_ROOT/source' ] && echo -n \" --mount $RO,src=$HOST_ROOT/source,dst=/w/source\"; \
          if [ -d '$W_PARTS_ROOT/dspark/dspark' ]; then echo -n \" --mount $RO,src=$W_PARTS_ROOT/dspark/dspark,dst=/w/tp8/dspark\"; \
          elif [ -d '$HOST_ROOT/source/dspark/Kimi-K3.1-Pro-DSpark' ]; then echo -n \" --mount $RO,src=$HOST_ROOT/source/dspark/Kimi-K3.1-Pro-DSpark,dst=/w/tp8/dspark\"; \
          elif [ -f '$HOST_ROOT/source/dspark/config.json' ]; then echo -n \" --mount $RO,src=$HOST_ROOT/source/dspark,dst=/w/tp8/dspark\"; fi; \
          [ -n '${VISION_PATH:-}' ] && [ -f '$W_PARTS_ROOT/vision/vision.safetensors' ] && echo -n \" --mount $RO,src=$W_PARTS_ROOT/vision/vision.safetensors,dst=/w/tp8/vision.safetensors\"; \
          echo" > "$d/m$n" ) & pids="$pids $!"
    done
    wait $pids; pids=""
    for n in $TP_NODES; do grep -q "dst=/w/s8_cache" "$d/m$n" 2>/dev/null || fail "s8_cache is not writable on $(name $n)"; done
  else
    for n in $TP_NODES; do      # each TP node's mounts of the parts (its own indexes), side by side
      # a placement: its indexes (the parts' without the experts gone to a Pendant, with the ones come from them)
      # and its place/ instead of the parts' indexes
      ( timeout 20 ssh $SSHO "$(addr $n)" "for p in $W_PARTS; do for c in $W_PARTS_ROOT/\$p/*; do b=\${c##*/}; case \$p/\$b in $W_XPART/map.bin|$W_XPART/pex|${W_XPART2:-.}/map.bin|${W_XPART2:-.}/pex|${W_ARQ:-.}/map.bin|${W_ARQ:-.}/pex) continue ;; esac; \
          case \$b in index.tp*.x3.json|index.tp*.mx4.json|index.tp*.d1.json|index.tp*.d1s.json) [ -n '$PR' ] && continue ;; esac; \
          echo \"--mount $RO,src=\$c,dst=/w/tp8/\$b\"; done; done; \
          if [ -n '$PR' ]; then for c in $PR/index.tp*.json $PR/place ${W_ARQ:+$PR/place_arq}; do [ -e \"\$c\" ] && echo \"--mount $RO,src=\$c,dst=/w/tp8/\${c##*/}\"; done; fi; \
          [ -n '${VISION_PATH:-}' ] && [ -f '$W_PARTS_ROOT/vision/vision.safetensors' ] && echo \"--mount $RO,src=$W_PARTS_ROOT/vision/vision.safetensors,dst=/w/tp8/vision.safetensors\"" | tr '\n' ' ' > "$d/m$n" ) & pids="$pids $!"
    done
    wait $pids; pids=""
    for n in $TP_NODES; do grep -q "dst=/w/tp8/" "$d/m$n" 2>/dev/null || fail "the parts are not readable on $(name $n)"; done
  fi
  local RING_SIM=0
  case " $EXTRA_ENV " in *" K31_ROCE_RING_SIM=1 "*) RING_SIM=1 ;; esac
  [ "${TOPO_MODE:-full}" = ring4 ] || [ "$RING_SIM" = 1 ] && MASTER=$(addr $HEAD_NODE)
  for n in $TP_NODES; do
    local GID=GID_$n; GID=${!GID:-}
    local MIF=MGMT_IF_$n; MIF=${!MIF:-$SOCKET_IFNAME}
    local FNL=FENCED_NCCL_$n; FNL=${!FNL:-}
    local RSW=RING_PORT_SWAP_$n; RSW=${!RSW:-0}
    local NENV="" FMNT="" RHCA="$NCCL_HCA"
    [ "$RING_SIM" = 1 ] && [ "${TOPO_MODE:-full}" != ring4 ] && RHCA="rocep1s0f1,roceP2p1s0f1"
    if [ "${TOPO_MODE:-full}" = ring4 ] || [ "$RING_SIM" = 1 ]; then
      NENV="-e NCCL_IB_HCA=$RHCA -e NCCL_SOCKET_IFNAME=$MIF -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ROCE_VERSION_NUM=2 \
        -e NCCL_IB_MERGE_NICS=0 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_CROSS_NIC=1 \
        -e NCCL_ALGO=Ring -e NCCL_PAT_ENABLE=0 -e NCCL_NVLS_ENABLE=0 -e NCCL_RUNTIME_CONNECT=1 -e NCCL_CUMEM_ENABLE=1 \
        -e NCCL_PROTO=LL,LL128,Simple -e NCCL_DEBUG=WARN -e NCCL_MIN_NCHANNELS=8 -e NCCL_MAX_NCHANNELS=8 \
        -e K31_TOPOLOGY=ring4 -e K31_ROCE_TOPO=ring4 -e K31_ROCE_DEV=${K31_ROCE_DEV:-$RHCA} -e K31_RING_PORT_SWAP=$RSW"
      if [ -n "$FNL" ]; then
        FMNT="--mount $RO,src=$FNL,dst=/opt/nccl-fenced/libnccl.so.2 -e LD_PRELOAD=/opt/nccl-fenced/libnccl.so.2"
      fi
    else
      NENV="-e NCCL_IB_HCA=$NCCL_HCA -e NCCL_IB_GID_INDEX=$GID -e NCCL_SOCKET_IFNAME=$SOCKET_IFNAME -e NCCL_PROTO=LL,Simple -e NCCL_ALGO=Ring \
        -e NCCL_CUMEM_ENABLE=0 -e NCCL_NVLS_ENABLE=0 -e NCCL_DEBUG=WARN -e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4"
      if [ -n "$FNL" ] && [ "${K31_USE_FENCED_NCCL:-0}" = 1 ]; then
        FMNT="--mount $RO,src=$FNL,dst=/opt/nccl-fenced/libnccl.so.2 -e LD_PRELOAD=/opt/nccl-fenced/libnccl.so.2"
      fi
    fi
    cs=${tcs[$n]}
    ( timeout 60 ssh $SSHO "$(addr $n)" "docker rm -f k31-run >/dev/null 2>&1; docker run -d --init --name k31-run --label k31.run=$RUN --label k31.role=engine --label k31.rank=$r_ $IMGL --log-driver none --ulimit core=0 --gpus all --ipc host --network host --privileged $cs \
      --shm-size 16g --ulimit memlock=-1 --ulimit nofile=1048576:1048576 --tmpfs /tmp:rw,size=256m,mode=1777 --entrypoint '' -u \$(id -u):\$(id -g) \
      $NENV $FMNT $DENV \
      $ROOT $(cat "$d/m$n") $W_MAPM $W_MIXM $DEVM -w /w $IMAGE_REF bash -c 'if [ \"\${K31_RING_PORT_SWAP:-0}\" = 1 ]; then eval \"\$(python3 $APP/tools/k31_ring_nccl_topo.py 2>>/log/engine.log)\"; fi; exec $APP/bin/k31 --rank $r_ --world $(echo $TP_NODES | wc -w) --master $MASTER --port $RANK_PORT \
      $S8_ARGS --cmax $KV_SIZE --mmax $MMAX serve --serve-port $ENGINE_PORT $DARGS $VARGS >>/log/engine.log 2>&1' >/dev/null"; echo $? > "$d/$n" ) & pids="$pids $!"
    r_=$((r_ + 1))
  done
  wait $pids
  bad=$(for n in $TP_NODES; do [ "$(cat "$d/$n" 2>/dev/null)" = 0 ] || echo -n "$(name $n) "; done); rm -f "$d"/*; rmdir "$d"      # (its own files only)
  [ -n "$bad" ] && fail "the engine rank did not start on $bad"
  # every 2 s while the
  # engine reads its MXFP4 experts: the file each TP rank has open (/proc/<pid>/fd: expertsmx/L<l>/src<s>, read in that
  # order, 8 a layer), the slowest rank's count of files read whole; "LAYERS engine <files read> <files>" when it moves.
  # EXL3 experts the same way: experts<K>/L<l>/src<s> (tools/weights/x3_pack.py), index.tp<r>.x3.json
  local last="" tfiles tdone=0 tl0="" tp pr lr d3; local -A tpos=()
  tfiles=$(timeout 20 ssh $SSHO "$(addr $HEAD_NODE)" "ls -d $XR/expertsmx/L*/src*.safetensors $XR/experts[0-9]/L*/src*.safetensors 2>/dev/null | wc -l") || tfiles=0
  local tprobe='i=$(docker inspect -f "{{.State.Pid}}" k31-run 2>/dev/null)
case "$i" in ""|0) echo "F -1"; exit 0 ;; esac
f=$(ls -l /proc/$i/fd 2>/dev/null | grep -oE "(expertsmx|experts[0-9])/L[0-9]+/src[0-9]+" | sort | head -1)
if [ -n "$f" ]; then L=${f#*/L}; L=${L%%/*}; s=${f##*src}; echo "F $(( (10#$L - 1) * 8 + s ))"
elif cat "$1.1" "$1" 2>/dev/null | grep -qE "(mx4|x3)\.json: [0-9]+ files \("; then echo "F done"
else echo "F -1"; fi'
  d3=$(mktemp -d "${TMPDIR:-/tmp}/k31ctl.XXXXXX") || fail "no temporary directory"
  local EFF_TIMEOUT=$READY_TIMEOUT
  [ "${W_XFMT:-}" = s8 ] && [ "${EFF_TIMEOUT:-900}" -lt 14400 ] && EFF_TIMEOUT=14400
  for k in $(seq 1 $((EFF_TIMEOUT / 2))); do
    memcheck
    l=$(timeout 20 ssh $SSHO "$(addr $HEAD_NODE)" "cat $LD/engine.log.1 $LD/engine.log 2>/dev/null | grep -E '\[s8\] .* L[0-9]+/[0-9]+|loaded [0-9]+/[0-9]+ files|\[serve\] ready|MEM dspark loaded|FATAL|failed|rror' | tail -1")
    case "$l" in
      *"[serve] ready"*) break ;;
      *"[s8] "*" L"[0-9]*"/"[0-9]*) f=$(echo "$l" | grep -oE 'L[0-9]+/[0-9]+' | tail -1); f=${f#L}; [ "$l" != "$last" ] && { say "PROGRESS engine $((10#${f%/*})) ${f#*/} ${l#*\[s8\] }"; last=$l; } ;;
      *"loaded "*"files"*) f=$(echo "$l" | grep -oE 'loaded [0-9]+/[0-9]+' | grep -oE '[0-9]+/[0-9]+'); [ "$f" != "$last" ] && { say "PROGRESS engine ${f%/*} ${f#*/} $(echo "$l" | grep -oE '[0-9.]+ GB, [0-9]+ s')"; last=$f; } ;;
      *"MEM dspark loaded"*) [ "$last" != drafter ] && { say "PHASE drafter"; last=drafter; } ;;
      *FATAL*|*failed*|*rror*) fail "rank 0: $(echo "$l" | cut -c1-200)" ;;
    esac
    if [ $((k % 5)) = 0 ]; then      # every rank alive (a rank gone leaves the others waiting in a collective)
      bad=$(pall 20 "$TP_NODES" "docker ps --filter name=k31-run --format '{{.Status}}' | grep -q Up" | awk '$2 != 0 {print $1}')
      if [ -n "$bad" ]; then x=${bad%%$'\n'*}
        fail "the engine rank stopped (or does not answer) on $(for n in $bad; do printf '%s ' "$(name $n)"; done): $(timeout 20 ssh $SSHO "$(addr $x)" "cat $LD/engine.log.1 $LD/engine.log 2>/dev/null | grep -E 'FATAL|rror|failed' | head -1" 2>/dev/null | cut -c1-160)"
      fi
    fi
    if [ "${tfiles:-0}" -gt 0 ] && [ "$tdone" = 0 ]; then      # the TP's experts read so far (the slowest rank)
      pids=""; for n in $TP_NODES; do ( timeout 10 ssh $SSHO "$(addr $n)" "bash -c $(printf %q "$tprobe") _ $LD/engine.log" > "$d3/$n" 2>/dev/null ) & pids="$pids $!"; done
      wait $pids
      tp=$tfiles
      for n in $TP_NODES; do lr=$(head -1 "$d3/$n" 2>/dev/null)
        case "$lr" in "F done") tpos[$n]=$tfiles ;; "F "[0-9]*) pr=${lr#F }; [ "$pr" -gt "${tpos[$n]:-0}" ] && tpos[$n]=$pr ;; esac
        [ "${tpos[$n]:-0}" -lt "$tp" ] && tp=${tpos[$n]:-0}
      done
      [ "$tp" != "$tl0" ] && { say "LAYERS engine $tp $tfiles"; tl0=$tp; }
      [ "$tp" -ge "$tfiles" ] && tdone=1
    fi
    sleep 2
  done
  rm -f "$d3"/*; rmdir "$d3"
  memcheck
  timeout 20 ssh $SSHO "$(addr $HEAD_NODE)" "cat $LD/engine.log.1 $LD/engine.log 2>/dev/null | grep -q '\[serve\] ready'" || fail "the engine was not ready after $EFF_TIMEOUT s"
  say "PHASE front"
  local FARGS="--model $MODEL --engine 127.0.0.1:$ENGINE_PORT --port $FRONT_PORT --context $CONTEXT_LENGTH --model-id $NAME --max-tokens-default $MAX_TOKENS --byte-resume $BYTE_RESUME --panel-dir $PANEL_DIR"
  [ "${N_PEX:-0}" -gt 0 ] && FARGS="$FARGS --pex-map $PEX_MAP"
  [ -n "${W_PLACE:-}" ] && FARGS="$FARGS --base-map /w/base_map.bin --placement $W_PLACE"
  # the learning data the front begins with (<panel dir>/usage/)
  [ -n "${LEARN:-}" ] && FARGS="$FARGS --learn $LEARN"
  # the experts' bits for the panel: the part's form, a mixed set's u8 over it
  local PXFMT="${W_XFMT:-}"
  if [ "${W_XFMT:-}" = s8 ]; then
    case " $W_ENV " in
      *" K31_S8_BASE_BITS=1 "*) PXFMT="exl3-1" ;;
      *" K31_S8_BASE_BITS=2 "*) PXFMT="exl3-2" ;;
      *" K31_S8_BASE_BITS=3 "*) PXFMT="exl3-3" ;;
    esac
  fi
  FARGS="$FARGS --expert-format $PXFMT"; [ -n "${W_MIX:-}" ] && FARGS="$FARGS --bits-mix /w/mix.u8 --mix-name $W_MIX"
  # a mixed set: the engine exchanges the 3 / 4 bits while running (host/bits.h); BITS_SWAP=0 or LIVE_MIX=1: manual swap not offered
  [ -n "${W_MIX:-}" ] && [ "${BITS_SWAP:-1}" = 1 ] && [ "${LIVE_MIX:-1}" != 1 ] && FARGS="$FARGS --bits-swap"
  local W_MIXJ=""; [ -n "${W_MIX:-}" ] && W_MIXJ="--mount $RO,src=$LD/mix.json,dst=/w/mix.json"      # no mix.usage: LEARN
  local W_VISF=""
  if [ -n "${VISION_PATH:-}" ] && timeout 10 ssh $SSHO "$(addr $HEAD_NODE)" "[ -f '$W_PARTS_ROOT/vision/vision.safetensors' ]"; then
    FARGS="$FARGS --vision on"
  else
    FARGS="$FARGS --vision off"
  fi
  local W_ARQF=""
  [ -n "${W_ARQ:-}" ] && W_ARQF="-e K31_ARQ_SOFTPIN_FILE=/log/softpin.bin -e K31_ARQ_KL_FILE=/log/kl_w2_pp.bin"
  [ -n "${W_MIX:-}" ] && [ "${LIVE_MIX:-1}" = 1 ] && W_ARQF="-e K31_LIVE_MIX=1 -e K31_LIVE_MIX_SOFTPIN=/log/softpin.bin -e K31_ARQ_KL_FILE=/log/kl_w2_pp.bin"
  [ -n "${W_ARQ:-}" ] && FARGS="$FARGS --mix-name ARQ-v4.0-Soft-Pin"
  if [ "${W_XFMT:-}" = s8 ]; then
    case " $W_ENV " in
      *" K31_S8_BASE_BITS=1 "*)
        W_ARQF="-e K31_S8_BASE_BITS=1 -e K31_ARQ_LIVE_FILE=/log/arq_bits.bin -e K31_ARQ_SOFTPIN_FILE=/log/softpin.bin -e K31_ARQ_KL_FILE=/log/kl_w2_pp.bin -e K31_ARQ_CODEC=trellis_r2"
        FARGS="$FARGS --mix-name ARQ-1-2-3-4bit-Soft-Pin"
        ;;
      *" K31_S8_BASE_BITS=2 "*)
        case " $W_ENV " in
          *" K31_ARQ_DIR="*)
            W_ARQF="-e K31_ARQ_LIVE_FILE=/log/arq_bits.bin -e K31_ARQ_SOFTPIN_FILE=/log/softpin.bin -e K31_ARQ_KL_FILE=/log/kl_w2_pp.bin -e K31_ARQ_CODEC=trellis_r2"
            FARGS="$FARGS --mix-name ARQ-2-3-4bit-Soft-Pin"
            ;;
        esac
        ;;
      *" K31_LIVE_MIX=1 "*)
        W_ARQF="-e K31_LIVE_MIX=1 -e K31_LIVE_MIX_SOFTPIN=/log/softpin.bin -e K31_ARQ_KL_FILE=/log/kl_w2_pp.bin"
        ;;
    esac
  fi
  # the swap of experts while it runs: MXFP4 with Pendants only (the engine's exchange)
  [ "$SWAP" = 1 ] && [ "${N_PEX:-0}" -gt 0 ] && case " $W_ENV " in *" K31_XMX=1 "*) FARGS="$FARGS --swap" ;; esac
  # the front puts every node's GPU clock down after
  # IDLE_CLOCK_S seconds with nothing on the engine, up before the next job (k31_clockd.py on the nodes: k31-install.sh
  # clockd install; a node without one is left as it is)
  if [ "${IDLE_CLOCK:-1}" = 1 ]; then local CLK=; for n in $ALLN; do CLK="$CLK,$(addr $n)"; done
    FARGS="$FARGS --idle-clock ${CLK#,} --idle-clock-s ${IDLE_CLOCK_S:-30} --idle-clock-port ${IDLE_CLOCK_PORT:-8139}"; fi
  # a log: on the disk only; its directory writable then (it must be there: k31-install.sh makes it)
  local TRACE=""; [ "$LOG_MODE" = disk ] && [ -n "$FRONT_TRACE" ] && TRACE="-e K31_FRONT_TRACE=$FRONT_TRACE --mount type=bind,src=$HOST_ROOT${FRONT_TRACE#/w},dst=$FRONT_TRACE"
  # (B07) the launcher's port: the front passes the launch routes on to it. the tokenizer's module cache in a
  # tmpfs, no library from the fleet's root (K31_PYLIB empty: the image's own).
  # the structured output's switches (the launcher's STRUCTURED*; on by default)
  local SO="-e K31_STRUCTURED=${STRUCTURED:-1} -e K31_STRUCTURED_AUTO=${STRUCTURED_AUTO:-0} -e K31_STRUCTURED_DRAFTS=${STRUCTURED_DRAFTS:-1}"
  SO="$SO -e K31_STRUCTURED_ROW2_TEXT=${STRUCTURED_ROW2_TEXT:-0} -e K31_STRUCTURED_WAIT_S=${STRUCTURED_WAIT_S:-15}"
  timeout 60 ssh $SSHO "$(addr $HEAD_NODE)" "docker rm -f k31-front >/dev/null 2>&1; docker run -d --init --name k31-front --label k31.run=$RUN --label k31.role=front $IMGL --log-driver none --ulimit core=0 --network host --entrypoint '' -u \$(id -u):\$(id -g) \
    --tmpfs /tmp:rw,size=64m,mode=1777 --tmpfs /run/k31hf:rw,size=64m,mode=0700,uid=\$(id -u),gid=\$(id -g) -e HF_HOME=/run/k31hf -e HF_MODULES_CACHE=/run/k31hf/modules -e PYTHONDONTWRITEBYTECODE=1 -e K31_PYLIB= \
    -e K31_API_KEY=\${K31_API_KEY:-} -e K31_LAUNCHER_PORT=${K31CTL_LAUNCHER_PORT:-$LAUNCHER_PORT} $SO $TRACE $ROOT $W_FRONT $W_MIXM $W_MIXJ $W_ARQF --mount type=bind,src=$HOST_ROOT${PANEL_DIR#/w},dst=$PANEL_DIR $DEVM -w /w $IMAGE_REF \
    bash -c 'exec python3 $APP/tools/k31_openai.py $FARGS >>/log/front.log 2>&1' >/dev/null" || fail "the front did not start"
  for k in $(seq 1 60); do memcheck; curl -sf -m 3 http://127.0.0.1:$FRONT_PORT/health >/dev/null && break; sleep 2; done
  curl -sf -m 3 http://127.0.0.1:$FRONT_PORT/health >/dev/null || fail "the front does not answer /health"
  if [ "$SMOKE" = 1 ]; then
    say "PHASE smoke"
    s=$(curl -s -m 300 http://127.0.0.1:$FRONT_PORT/v1/chat/completions -H 'Content-Type: application/json' \
      -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"日本の首都はどこですか？一文で答えてください。\"}],\"max_tokens\":400,\"reasoning_effort\":\"low\",\"k31_thinking\":{\"share\":100,\"at_budget\":0}}")
    memcheck
    echo "$s" | grep -q "東京" || fail "the smoke request did not answer 東京: $(echo "$s" | cut -c1-200)"
  fi
  memcheck
  stop_watch
  trap - TERM INT
  READY_OK=1
  say "READY $(( $(ts) - t0 ))"
}
case "$CMD" in
  up) settings || exit 1; lock || exit 1; up ;;
  down) lock || exit 1; trap unlock EXIT; down ;;
  check) settings || exit 1; check ;;
  topology) shift; K31_DATA="$DATA" python3 "$TOOLS/k31_ring_topo.py" --topo "$DATA/conf/topology.yaml" "$@" ;;
  nodes) nodes ;;
  memblocks) memblocks ;;
  cores) settings || exit 1; lock || exit 1; trap unlock EXIT; cores "${2:-}" ;;
  nvme) if settings >/dev/null 2>&1; then nv_nodes=$ALLN; else topology || exit 1; nv_nodes=$FLEET; fi; nvme_power "${2:-show}" "$nv_nodes" 1 ;;
  logs) logs "${2:-}" "${3:-}" "${4:-}" ;;
  dump) dump "${2:-}" ;;
  *) echo "k31ctl.sh [-c CONF] up | down | check | topology [--json] | nodes | memblocks | cores a725|os|show | nvme extend|off|restore|show | logs NODE [ROLE] [BYTES] | dump DIR" >&2; exit 2 ;;
esac
