#!/usr/bin/env python3
"""Generate an NCCL_TOPO_FILE XML that swaps port 1 <-> port 2 (f0 <-> f1) on each ConnectX-7 half
for ring4 ranks whose clockwise outgoing link is cabled on p1 instead of p0."""
import os
import subprocess
import sys

DUMP_HELPER = r"""
import ctypes, glob
rts = sorted(glob.glob("/usr/local/cuda*/targets/*/lib/libcudart.so.*") + glob.glob("/usr/local/cuda*/lib64/libcudart.so.*"))
c = ctypes.CDLL(rts[0])
n = ctypes.CDLL("/opt/nccl-fenced/libnccl.so.2")
c.cudaSetDevice(0)
u = (ctypes.c_char * 128)()
assert n.ncclGetUniqueId(u) == 0
m = ctypes.c_void_p()
assert n.ncclCommInitRank(ctypes.byref(m), 1, u, 0) == 0
n.ncclCommDestroy(m)
"""


def main():
    if os.environ.get("K31_RING_PORT_SWAP") != "1":
        return 0
    raw_xml = "/tmp/k31_nccl_raw.xml"
    swap_xml = "/tmp/k31_nccl_swap.xml"
    env = dict(os.environ, NCCL_TOPO_DUMP_FILE=raw_xml, NCCL_IB_MERGE_NICS="0")
    env.pop("NCCL_TOPO_FILE", None)
    subprocess.run([sys.executable, "-c", DUMP_HELPER], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=20)
    lines = open(raw_xml, "r", encoding="utf-8").read().splitlines()
    out = []
    i = 0
    while i < len(lines):
        if (
            i + 1 < len(lines)
            and "<net " in lines[i]
            and "<net " in lines[i + 1]
            and 'f0"' in lines[i]
            and 'f1"' in lines[i + 1]
        ):
            a = lines[i].replace('port="1"', 'port="2"')
            b = lines[i + 1].replace('port="2"', 'port="1"')
            out.extend([b, a])
            i += 2
        else:
            out.append(lines[i])
            i += 1
    with open(swap_xml, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"export NCCL_TOPO_FILE={swap_xml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
