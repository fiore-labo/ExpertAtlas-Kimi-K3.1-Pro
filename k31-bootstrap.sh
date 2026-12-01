#!/bin/bash
# k31-bootstrap.sh: the first step of the K3.1
# package on the head node of a DGX Spark fleet, bash, docker, zstd and tar only. From the package's
# k31-<release>.files.tar.zst (Fiore-lab's files) it takes the release's own k31-install.sh to <root>/bin, which assembles
# k31:<release> here (the runtime built from NVIDIA's CUDA base image, NVIDIA's and Ubuntu's packages and PyPI: the internet
# is needed) and runs its init (the nodes checked, the directories, the launcher's ssh key, the conf, the registry, the
# release on every node, the launcher's container). Run again, it keeps the keys, the conf and the weights.
#
#   bash k31-bootstrap.sh FILES [--root DIR] [--topology FILE]
#     FILES   k31-<release>.files.tar.zst (k31-install.sh export); also a k31:<release> image already here, or its docker
#             save tar (*.image.tar.zst, *.tar)
#     --root  the fleet's root on every node (default ~/kimi31: the weights are there; topology.yaml's host_root)
#     --topology  this fleet's topology.yaml (the first time; topology.example.yaml shows the form)
set -u
img=${1:-}; [ $# -gt 0 ] && shift
root=$HOME/kimi31 topo=
while [ $# -gt 0 ]; do case "$1" in --root) root=${2%/} ;; --topology) topo=$2 ;; *) echo "k31-bootstrap.sh FILES [--root DIR] [--topology FILE]" >&2; exit 2 ;; esac; shift 2; done
[ -n "$img" ] || { sed -n '2,/^set -u$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
command -v docker >/dev/null || { echo "ERROR no docker on this node" >&2; exit 1; }
command -v nvidia-ctk >/dev/null || command -v nvidia-container-cli >/dev/null || { echo "ERROR no NVIDIA Container Toolkit (docker --gpus)" >&2; exit 1; }
[ -d "$root" ] || { echo "ERROR $root is not there (the fleet's root with the weights)" >&2; exit 1; }
mkdir -p "$root/bin" "$root/conf"
case "$img" in
  *.files.tar.zst)
    command -v zstd >/dev/null || { echo "ERROR no zstd to unpack $img (apt install zstd)" >&2; exit 1; }
    v=$(set -o pipefail; zstd -dc "$img" | tar -xOf - k31/VERSION | tr -d ' \n') || { echo "ERROR $img has no k31/VERSION" >&2; exit 1; }
    [[ "$v" =~ ^[0-9]{8}-[0-9a-f]{8}$ ]] || { echo "ERROR $img: VERSION '$v' is not a release" >&2; exit 1; }
    t="$root/bin/.k31-install.sh.new"
    (set -o pipefail; zstd -dc "$img" | tar -xOf - k31/tools/k31-install.sh > "$t") && [ -s "$t" ] && chmod 0755 "$t" && mv "$t" "$root/bin/k31-install.sh" \
      || { echo "ERROR the install script cannot be taken out of $img" >&2; exit 1; }
    echo "release $v: assembling k31:$v on this head (the runtime from NVIDIA, Ubuntu and PyPI: a few minutes)"
    "$root/bin/k31-install.sh" -r "$root" assemble "$img" || exit 1
    exec "$root/bin/k31-install.sh" -r "$root" init --release "$v" ${topo:+--topology "$topo"} ;;
  *.tar.zst) command -v zstd >/dev/null || { echo "ERROR no zstd to unpack $img" >&2; exit 1; }
             out=$(set -o pipefail; zstd -dc "$img" | docker load) || { echo "ERROR docker load $img" >&2; exit 1; } ;;
  *.tar)     out=$(docker load -i "$img") || { echo "ERROR docker load $img" >&2; exit 1; } ;;
  *)         docker image inspect "$img" >/dev/null 2>&1 || { echo "ERROR $img is neither a file nor an image here" >&2; exit 1; }
             out="Loaded image: $img" ;;
esac
ref=$(echo "$out" | sed -n 's/^Loaded image: //p' | grep -E '^k31:[0-9]{8}-[0-9a-f]{8}$' | head -1)
[ -n "$ref" ] || { echo "ERROR no k31:<release> in $img ($out)" >&2; exit 1; }
v=${ref#k31:}
[ "$(docker image inspect -f '{{index .Config.Labels "k31.release"}}' "$ref")" = "$v" ] || { echo "ERROR $ref is not a K3.1 release (its label)" >&2; exit 1; }
echo "loaded $ref"
docker run --rm --log-driver none --entrypoint '' "$ref" cat /opt/k31/tools/k31-install.sh > "$root/bin/k31-install.sh" && chmod 0755 "$root/bin/k31-install.sh" \
  || { echo "ERROR the install script cannot be copied out of $ref" >&2; exit 1; }
exec "$root/bin/k31-install.sh" -r "$root" init --release "$v" ${topo:+--topology "$topo"}
