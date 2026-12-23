# K3.1 package guide

This guide is translated from the Japanese guide (K31_GUIDE_ja.md); if they differ, the Japanese one is authoritative. The panel shows English with `?lang=en` (e.g. `http://<head>:8141/panel?lang=en`).

This is the package for running Kimi K3.1-Pro on 16 DGX Spark nodes (or 12, 8 TP8 standalone, or 4 TP4 standalone, with native Vision image input). It is written so that someone who has just received it can go
through it in this order: prepare, install, get the weights ready, start, and use it through the API. Follow it from the top.

| Section | Contents | Rough time |
|---|---|---|
| 1 | What this is | |
| 2 | What you need (machines, cabling, software, disk) | |
| 3 | Preparation (all nodes) | 1–2 hours [est.] |
| 4 | Write the topology | 30 minutes [est.] |
| 5 | Install (bootstrap) | a few minutes to over 10 minutes [est.] |
| 6 | Getting the weights (what each configuration needs) | Download 1.56 TB (about 3.5 hours at 1 Gbps). 1.02 TB more for the 12-node configuration; about 3.31 TB in all for 8 nodes and 3.65 TB in all for 4 nodes |
| 7 | What cutting is, why it is needed, and after cutting | |
| 8 | Automatic weight cutting at start and pre-cutting by CLI (in order when storage is short) | 1st time only: about 20 minutes |
| 9 | Start (the "Inference" screen `[ LAUNCH ]`, or `k31-launch`) | about 3.5 minutes |
| 10 | Use (API) | |
| 11 | Daily operation | |
| 12 | Troubleshooting | |
| 13 | Command list | |
| 14 | Terms | |
| 15 | License | |

Estimated figures are marked [est.].

---

## 1. What this is

This runs Kimi K3.1-Pro (Moonshot AI; an MoE with 92 layers and 896 experts per layer + 27-layer MoonViT vision encoder; 1.56 TB as the original checkpoint)
on 16, 12, 8 (TP8 standalone · Slice-8), or **4 (TP4 standalone · Dual-Half Slice-8 `1/2/3/4-bit` 100 % VRAM-resident + live `High-Precision 2-Pass Decode`)** DGX Spark nodes (NVIDIA GB10, 128 GB of unified memory per node).

- **The 8 TP nodes** (4 in 4-node standalone): the core of the engine. They hold the non-expert part (attention, KDA, and so on) split evenly between them, and also hold some of the experts (or all of them in 8-node and 4-node standalone mode).
  The rank-0 node is called the **head**. The head also runs the API front, the control panel (the launcher), and the image distributor (registry).
- **The 8 Pendant nodes** (4 in the 12-node configuration, 0 in 8-node and 4-node standalone; any 2–8 Pendant subset is also supported): they hold the rest of the experts and do only that computation. Each Pendant is connected by cable directly to one of the TP nodes
  (one Pendant per TP node).

**Getting it running is straightforward.**

1. Place the un-sliced base weights **on `head` (or the designated storage nodes) under `~/expertatlas/kimi31/source/`** (§6; the panel's `Guide` tab also lists exact paths and commands).
2. On `[ LAUNCH ]` (or with `k31-launch`), pick **1) Nodes to use** and **2) Weight format**, optionally press **`Check`** to run the startup check standalone, and press **`Start`** (§9).
3. **On the first start only**, any missing engine container image is pushed and missing weight slices (parts or Slice-8) are automatically cut from `source/`, distributed over 200GbE RoCE, and verified (about 20 minutes; if `head` storage is tight, you can pre-cut one source at a time by CLI as in §8). **Subsequent starts** open each node's local files read-only in about 3.5 minutes with zero network transfers and zero disk writes.

In the **12-node configuration**, with 4 Pendants, the experts are cut in two forms: EXL3 3bit and MXFP4 (the original 4bit).
The most used experts (21 % of all, 17,192) are read in MXFP4, and the rest in EXL3 3bit (**3/4-bit mixing**, §7 "3/4-bit mixing").
This is more accurate than reading them all in EXL3 3bit. For 12 nodes, this is what is recommended. It also runs with all the experts in EXL3 3bit
(§7 "Using EXL3 for the experts").

Package contents:

| File | Contents |
|---|---|
| `k31-<Version>.files.tar.zst` | What Fiore-lab wrote: the engine, the Pendant daemon (pexd), the front, the panel, the launcher, the start scripts, and the weight tools; with them, the only two third-party parts, the panel's font and llguidance (`bin/libllguidance.so`, §15). It also holds the maker's records for 3/4-bit mixing on 12 nodes (§7), which are put in the root when you install. The bootstrap assembles the docker image `k31:<Version>` on the head from these and the runtime (§5) |
| `k31-bootstrap.sh` | The script you run once, first, on the head |
| `k31-install.sh` | The script to install, change the Version, roll back, and so on (the same as the one in the files; you can read it before running it) |
| `topology.example.yaml` | A sample topology (the node names and addresses are fictional). Rewrite it for your own fleet (§4) |
| `K31_GUIDE_ja.md` | This guide, the original (Japanese) |
| `K31_GUIDE_en.md`, `K31_GUIDE_zh-CN.md` | This guide in English and in Simplified Chinese (translations) |
| `K31_WEIGHTS_FORMAT_en.md` (a translation of `K31_WEIGHTS_FORMAT_ja.md`, the original; `_zh-CN.md` is the Chinese one) | The format of the weight parts: how the source files are cut into parts, the forms of the maps, tables and placements, and what the engine checks. For cutting or checking without the tool, and for getting help from an AI |
| `README.md`, `README.ja.md`, `README.zh-CN.md` | The front page (English, Japanese, Chinese), shown first on GitHub |
| `MANIFEST.json` | Every file in the files with its sha256, the number of the settings format, and the runtime |
| `standard-map.bin` | The expert placement (map, 83 KB). For 8 Pendants. Put it in `source/maps/` in §6 |
| `pendant4-map.bin` | The expert placement (map, 83 KB). For 4 Pendants (experts in 3/4-bit mixing or EXL3 3bit). Put it in `source/maps/` in §6 |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` | Licenses (§15) |
| `SHA256SUMS` | The sha256 of the files above |

The package does not contain weights. Download the original model (Moonshot AI), DSpark (the draft model that Inferact made with the Red Hat AI speculators team),
and the non-expert EXL3 5bit (quantized by the maker for this package) from Hugging Face (§6).

**Download the package**: the maker is Fiore-lab, and the package is in the releases (Releases) of `fiore-labo/ExpertAtlas-Kimi-K3.1-Pro`
on GitHub. Send questions and bug reports to the Issues of that repository. On the head, download all the release files into one folder:

    v=<Version>; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                       # every file must show OK

## 2. What you need

### Machines and cabling

- 4, 8, 12 or 16 DGX Spark nodes (GB10). Make one of them the head. To keep all the source weights on the head, it needs about 1.71 TB free with 16 nodes, 1.75–2.85 TB with 12 and 3.54 TB with 8, so use a model with a 4 TB SSD. With 4 nodes they do not fit on one node: spread them over several ("Disk" below).
- **The TP nodes** (8, or 4 in TP4 standalone): connect one port of the CX7 to a 200G switch (communication between the TP nodes, NCCL).
  4 nodes also run as a direct ring without a switch (§4.1).
- **8-node and 4-node standalone**: there are no Pendants, so no other cables are needed.
- **The 8 Pendant nodes** (16-node configuration): connect the other CX7 port directly to one of the TP nodes. One Pendant for each of the 8 TP nodes.
  The TP side also uses its other port for this.
- **The 12-node configuration** (experts in 3/4-bit mixing or EXL3 3bit, 4 Pendants): connect one Pendant directly to each of 4 TP nodes.
  `pendant4-map.bin` assumes that the Pendants are connected to the nodes of **TP ranks 2, 5, 6, 7**.
  Which node gets which rank is decided in the topology (§4), so the cabling is up to you. Write the 4 TP nodes that have Pendants
  as the 3rd, 6th, 7th and 8th entries of `roles.tp_nodes` (the 1st is the head, rank 0. Do not connect a Pendant to the head).
- Every node must be reachable over the **management network** (ssh).

In the sample fleet (`topology.example.yaml`), NCCL uses `enp1s0f1np1` (RDMA device `rocep1s0f1`), and the Pendant links use
`enp1s0f0np0` and `enP2p1s0f0np0` (`rocep1s0f0` and `roceP2p1s0f0`; on DGX Spark one port appears as two halves).

### Software (all nodes)

- DGX OS (with the driver).
- docker and the NVIDIA Container Toolkit. Containers that use the GPU must run **without sudo** (add the user to the docker group).
- python3. The head also needs zstd. The topology's YAML is read by the Python inside the container, so the host does not need PyYAML.
- The internet on the head (the install builds the runtime: Docker Hub, NVIDIA's CUDA repository, Ubuntu, PyPI; the
  weights come from Hugging Face). The package's only third-party parts are the panel's font and llguidance (MIT,
  `bin/libllguidance.so`, the grammar engine of the structured output, which is on by default), so the runtime comes
  from its publishers.
- A user with the same name and the same uid on every node. `sudo -n true` must work as that user (passwordless sudo. It is used to
  drop the page cache and to create `/run/k31`).
- Useful to have: `ib_write_bw` (perftest. Measures cable speed. Everything works without it).

### Disk

| Node | 16-node configuration | 12 nodes, 3/4-bit mixing | 12 nodes, EXL3 3bit only | 8 nodes, TP8 standalone (`exl3-2+arq`) | 4 nodes, TP4 standalone (`exl3-1+2+arq`) | Breakdown |
|---|---|---|---|---|---|---|
| All source weights | about 1.60 TB | about 2.62 TB | about 2.62 TB | about 3.31 TB | about 3.65 TB | What `pull-weights` downloads (§6) |
| head (with all the sources on it) | about 1.71 TB | about 2.85 TB (about 1.75 TB if you cut in order) | about 2.7 TB (about 1.71 TB in order) | about 3.54 TB | about 4.19 TB (more than a 4 TB model holds: spread them) | Source weights (original model 1.56 TB, DSpark 5 GB, non-expert EXL3 5bit 34 GB; the 12-node configuration adds the EXL3 3bit experts, 1.02 TB; 8 and 4 nodes add EXL3 2bit 684 GB, ARQ R1 341 GB and ARQ R2 681 GB, and 4 nodes also EXL3 1bit 344 GB) + the head's own parts |
| Other TP nodes | about 110 GB | about 215 GB | about 110 GB | about 230 GB | about 540 GB | Parts (§7) or Slice-8 |
| Pendant nodes | about 103 GB | about 255 GB | about 106 GB | — | — | Parts |

- In the 16-node configuration the head needs about 1.71 TB (= 1.56 TiB). The T in `df -h` means TiB (1 TB = 0.91 TiB). For the head, aim for
  **1.7T or more** in the Avail column of `df -h` (a value with a little margin).
- The source weights normally go on the head. When they do not fit there, **you can spread them over several nodes, folder by folder**
  (`--source-nodes`, §6). The head can be a storage node too. In 8-node and 4-node standalone, choose the storage nodes from the TP nodes.
  - A folder cannot be split, so the node that holds the original model (1.56 TB) needs room for it and for its own Slice-8: about 2.1 TB
    in 4-node standalone, so **one node must be a 4 TB model** (2 TB models are enough for the other 3); about 1.8 TB in 8-node standalone,
    which by calculation fits on a 2 TB model, but with only about 0.1 TB to spare.
- After cutting, you may delete the source weights (§7 "After cutting"). But you need them again when you change the configuration and cut again.
- In the 12-node configuration, you also put the EXL3 expert source (1.02 TB) on the head. Placed together with the original model, this gives
  the values above; if you place them one at a time and cut in order, it takes less (§8 "When storage is short").
- With 3/4-bit mixing, each node holds the expert parts in both EXL3 3bit and MXFP4. A start reads only the ones the table chooses.

## 3. Preparation (all nodes)

bootstrap only checks these; it does not fix them. If something is missing, it prints that node's name and the reason after `NG:`, and stops.

1. **Decide the root**. Use the same absolute path on every node (the default is `/home/<user>/expertatlas/kimi31`). The bootstrap creates
   the folders on every node, so you do not have to; only make sure that the user can write to the parent folder.

2. **docker without sudo**: run `sudo usermod -aG docker <user>`, then log in again.
3. **Passwordless sudo**: `sudo -n true` must work (for example, `<user> ALL=(ALL) NOPASSWD: ALL` in `/etc/sudoers.d/`).
4. **ssh**: from the head, you must be able to log in to every node (the head itself too) with that user's key, without a password. Also,
   **log in once to each node at the management address (IP)** that you will write in the topology in §4, and confirm the fingerprint (it is then listed by IP in the head's `~/.ssh/known_hosts`).
   Records of logins by host name do not count.

       for a in <every node's management address>; do ssh $a hostname; done  # on the head; at the first login to a node, check the fingerprint and answer yes

5. **CX7 addresses**: set the NCCL addresses (the TP nodes) and, if you have Pendants, the addresses at both ends of each Pendant cable beforehand, with netplan or similar.
   Use a separate network for each cable (in the sample, 10.2.<TP rank>.1 and .2). The parts are also distributed over these addresses.
   An example for a TP node on a switch (the `enp1s0f0np0` line only on a node with a Pendant cable; the addresses differ on each node;
   write `mtu: 9000` only if the switch ports also allow jumbo frames):

       # /etc/netplan/60-k31-cx7.yaml
       network:
         version: 2
         ethernets:
           enp1s0f1np1: {addresses: [10.0.1.10/24], mtu: 9000}
           enp1s0f0np0: {addresses: [10.2.0.1/24], mtu: 9000}

       sudo chmod 600 /etc/netplan/60-k31-cx7.yaml && sudo netplan apply

6. **Ports**: keep 8131 (API), 8141 (panel) and 127.0.0.1:5000 (registry) free on the head. To use the idle GPU clock (§11), also
   8139 on every node (it takes requests from the head only).

## 4. Write the topology

The topology (`topology.yaml`) holds the fixed facts of the fleet (nodes, addresses, devices). Copy `topology.example.yaml` from the package and rewrite it.

    cp topology.example.yaml my-topology.yaml

Meaning of the entries (a sample with comments; the names and addresses are fictional):

```yaml
schema: 1                         # always 1
user: k31                         # the user name on every node
host_root: /home/k31/expertatlas/kimi31       # the root. An absolute path without ~ (the same as bootstrap's --root)
tz: UTC                           # time zone for the times in the logs (an IANA name; see below)
head: 0                           # id of the head node (one of the TP nodes; it becomes rank 0)
nccl: {hca: rocep1s0f1, socket_ifname: enp1s0f1np1}      # RDMA device and network names between the TP nodes
pendant_link: {devs: [rocep1s0f0, roceP2p1s0f0], ifnames: [enp1s0f0np0, enP2p1s0f0np0]}   # Pendant links (list the same number of each)
registry_port: 5000               # registry on the head (127.0.0.1 only)
roles: {tp_nodes: "0 1 2 3 4 5 6 7"}    # ids of the 8 TP nodes in rank order, as a quoted, space-separated string (head first)
nodes:                            # all 16 nodes
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: {addr: 10.0.1.10, gid: 3}, link: {addr: 10.2.0.1}}   # TP: NCCL address and GID number
  - {id: 8, name: node-8, addr: 10.0.0.18, link: {addr: 10.2.0.2, peer: 0}}     # Pendant: address on the cable, id of the TP node it connects to
  # … (the remaining nodes)
```

- `id` is an integer from 0 to 999, `name` is the name used for display, and `addr` is the management address (the one you put in known_hosts in §3, item 4).
- `tz` is an IANA time zone name (`Asia/Tokyo`, `UTC`, `America/New_York`, and so on; list them with `timedatectl list-timezones`).
  It is used for the times in the engine and launcher logs. Do not write abbreviations such as `JST` (they are treated as UTC).
  If you leave it out, it is `Asia/Tokyo`.
- A CX7 port is split into two halves, and each half may have its own address (for example, addresses on separate networks on the two
  halves of the NCCL port). In `tp.addr`, write the address of `nccl.socket_ifname`; in `link.addr`, write the address of the first entry of
  `pendant_link.ifnames`.
- TP nodes have `tp: {addr, gid}`. `gid` is the index of the NCCL device's RoCE v2 GID that holds the IPv4-mapped address. It can differ between nodes
  (in the maker's fleet, some nodes have 3 and some have 5; the sample uses 3 everywhere), so check it on each of the 8 TP nodes:

      d=/sys/class/infiniband/rocep1s0f1/ports/1
      for i in $(ls $d/gids); do t=$(cat $d/gid_attrs/types/$i 2>/dev/null); g=$(cat $d/gids/$i); \
        case "$t $g" in "RoCE v2 0000:0000:0000:0000:0000:ffff:"*) echo "gid $i $g";; esac; done

- Nodes with a Pendant cable have `link`. On the Pendant side, write `peer` (the id of the TP node it connects to); do not write it on the TP side.
- The **TP rank** is the order you write in `roles.tp_nodes` (the 1st is rank 0 = head). The map decides which TP rank each Pendant
  connects to (standard-map: one on every rank; `pendant4-map.bin`: ranks 2, 5, 6, 7).
  In the 12-node configuration, write the 4 TP nodes that have Pendants as the 3rd, 6th, 7th and 8th entries. For example, if the TP ids are 0–7 and
  the Pendants are connected to TP 1, 2, 3, 4, write `tp_nodes: "0 5 1 6 7 2 3 4"`.
  Even in a 16-node fleet, if you start with `pendant4-map.bin`, only the Pendants on ranks 2, 5, 6, 7 are used (the other 4 are idle).
- If your sample has `roles.pendant_links`, it is left over from an older format. It is no longer used (you may delete it).
  Which Pendants are used is decided by the expert part you choose at start (§9).

**8-node TP8 standalone or 4-node TP4 standalone on a switch**: there are no Pendants, so leave out `pendant_link` and each node's `link`.
Each node only needs `tp: {addr, gid}`.

```yaml
# 8-node TP8 standalone (on a switch)
schema: 1
user: k31
host_root: /home/k31/expertatlas/kimi31
tz: UTC
head: 0
nccl: {hca: rocep1s0f1, socket_ifname: enp1s0f1np1}
registry_port: 5000
roles: {tp_nodes: "0 1 2 3 4 5 6 7"}      # 4-node TP4 standalone: "0 1 2 3", and 4 nodes below
nodes:
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: {addr: 10.0.1.10, gid: 3}}
  - {id: 1, name: node-1, addr: 10.0.0.11, tp: {addr: 10.0.1.11, gid: 3}}
  # ... (the remaining nodes in the same form)
```

With 4 nodes on a switch, adding the line `topology: full` treats them as switched without the automatic check for a direct ring (§4.1).
To keep the source weights on several nodes, you can list the storage nodes' ids as `source_nodes: [0, 1, 2, 3]` (the `--source-nodes` of
the bootstrap and of `pull-weights` writes the same line).

### 4.1 Switchless 4-Node DGX Spark Direct Ring (`TOPOLOGY=auto` / `ring4`)

The 4-node configuration (`TP4` standalone Slice-8) also runs **without a 200GbE switch** on 4 NVIDIA DGX Sparks cabled directly in a 200 Gb/s ring (same engine, weights, High-Precision 2-Pass Decode, Vision, and Control Panel; RoCE decode collectives and prefill all-to-all relay the opposite rank's halves across both neighbors).

1. **Crossed Cabling & Per-Half `/24` Subnets**:
   - Connect **port 0 (`enp1s0f0np0` / `enP2p1s0f0np0`) of each node to port 1 (`enp1s0f1np1` / `enP2p1s0f1np1`) of the next node** around the ring (never port 0-to-0 or 1-to-1, which breaks NCCL subnet-aware routing).
   - Assign one distinct `/24` per cable and PCIe half (4 cables × 2 halves = 8 `/24` subnets, MTU 9000), and install `lldpd` (`sudo apt install lldpd`) on all 4 nodes. SSH and TCP rendezvous use the management LAN (`addr`), so opposite nodes need no direct cable.
   - An example of netplan for one node (each cable end has its own address; give the other nodes theirs in the same form):

     # /etc/netplan/60-k31-cx7.yaml (node-0)
     network:
       version: 2
       ethernets:
         enp1s0f0np0:   {addresses: [172.16.88.1/24], mtu: 9000}
         enP2p1s0f0np0: {addresses: [172.16.89.1/24], mtu: 9000}
         enp1s0f1np1:   {addresses: [172.16.92.2/24], mtu: 9000}
         enP2p1s0f1np1: {addresses: [172.16.93.2/24], mtu: 9000}

2. **Ring `topology.yaml`**:
   - Set `topology: auto` (or `ring4`) and `tp: true` on each node (`nccl` and `pendant_link` may be omitted). Under `auto`, every `check`, `topology-check`, and start validates cabling via LLDP + `/24` subnets and automatically orders the 4 ranks around the ring keeping `head` at rank 0 (`~/expertatlas/kimi31/bin/k31ctl topology` prints the verdict).

```yaml
schema: 1
user: k31
host_root: /home/k31/expertatlas/kimi31
tz: UTC
head: 0
topology: auto
roles: {tp_nodes: "0 1 2 3"}
nodes:
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: true}
  - {id: 1, name: node-1, addr: 10.0.0.11, tp: true}
  - {id: 2, name: node-2, addr: 10.0.0.12, tp: true}
  - {id: 3, name: node-3, addr: 10.0.0.13, tp: true}
```

3. **AArch64 Acquire-Fenced NCCL (Recommended on Ring)**:
   - Placing `libnccl.so.2.30.7` built from `v2.30.7-1` + `NVIDIA/nccl#2393` (`05d026f4`, `-gencode=arch=compute_121,code=sm_121`) at `~/fenced-nccl/libnccl.so.2.30.7` on all 4 nodes causes `k31ctl.sh` to bind-mount and preload it automatically on `ring4`.
   - Without it, the engine starts with the runtime's own NCCL. On a ring it is strongly recommended, to prevent silent stops in long runs (it is not used on a switch).
   - How to build it (on one DGX Spark, then copy it to all 4; needs the CUDA Toolkit and git):

         git clone -b v2.30.7-1 https://github.com/NVIDIA/nccl.git && cd nccl
         git fetch origin 05d026f4685c1c15f53f8f76af91766e3e0eb4b6 && git cherry-pick -n FETCH_HEAD
         make -j src.build CUDA_HOME=/usr/local/cuda NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
         mkdir -p ~/fenced-nccl && cp build/lib/libnccl.so.2.30.7 ~/fenced-nccl/

## 5. Install (bootstrap)

On the head, run it as the user from §3 (without sudo).

    sha256sum -c SHA256SUMS                       # every file must show OK (it fails if even one is missing)
    bash k31-bootstrap.sh k31-<Version>.files.tar.zst --topology my-topology.yaml      # if you changed the root, add --root <root>
    ~/expertatlas/kimi31/bin/k31-install.sh topology-check    # check the topology against the actual nodes

If you changed the root from `~/expertatlas/kimi31`, read every `~/expertatlas/kimi31` in this guide as your root (the commands in `<root>/bin/`
act on their own root).

What bootstrap does:

1. Assembles the image on the head: it builds the runtime (`k31-runtime:r4`) from its publishers (a few minutes; the
   internet is needed), puts the files over it as `k31:<Version>`, and checks each file against the sha256 in
   `MANIFEST.json` (`ASSEMBLED k31:<Version>`). The runtime is built once; later Versions reuse it.
2. Checks every node: docker, NVIDIA Container Toolkit, sudo, python3, the root, the uid. A node passes when it shows `ok`.
   It also creates the folders under the root on every node (`weights/parts`, `s8_cache`, `logs`, `dev`; on storage nodes also `source/maps`).
   At the same time, it uses sudo to put `/etc/tmpfiles.d/k31.conf` (a setting that creates `/run/k31` at every OS boot) on every node.
3. Creates an ssh key for the launcher only, and adds one line to `~/.ssh/authorized_keys` on every node (`key added`; from the second time, `key kept`.
   The file as it was before the change is kept as `authorized_keys.bak-<date>-pre-k31launcher`).
4. Creates `<root>/conf/k31.conf` (the launch settings). `MIGRATED {"commented": {}, "set": {}, "already": 7}` means that the settings format
   is already this Version's (format number 7) (a new install shows this). The number is not the Version's name: it goes up
   in a Version that changes the settings format.
5. Runs the registry on the head (its image from Docker Hub), distributes the image to every node, and verifies it (`VERIFIED <Version> on every node (16)`). During the few minutes
   of distribution, the output stops; when it finishes, the lines for each node appear all at once.
   If the image is already on every node (for example, the second time), it does not distribute, and this line does not appear.
6. Runs the launcher (`LAUNCHER k31:<Version> on 8141: stopped`). The final `stopped` is the engine's state (the launcher is running).
   It also puts the maps (`standard-map.bin`, `pendant4-map.bin`) in `source/maps/` on the head and the storage nodes, and installs the
   idle GPU clock's daemon (`k31_clockd`, §11) on every node.

**A new install ends with the following 2 ERROR lines (exit code 1). This is normal** (because there are no parts yet):

    ERROR EXPERTS: expert の部品を選ぶ（起動画面）
    ERROR installed. Before the first start (normal on a new install): download weights onto designated storage node(s) with '…/k31-install.sh pull-weights --profile <tp4|tp8|tp8-pen4|tp8-pen8>' …

(The first line means: choose the expert part (launch screen).)

If these 2 are the only ERRORs, it succeeded. For any other ERROR, fix the reason it gives, and run bootstrap again.
Running it again does not delete the keys, the settings or the weights.

**topology-check** checks each node's user, root, NCCL address, GID and cable addresses, and pings across the Pendant cables.
It passes if `TOPOLOGY OK` appears at the end. What `NG:` means:

| Output | Meaning |
|---|---|
| `NG:user` | The `user` in the topology differs from that node's user |
| `NG:no-<root>` | That node has no root, or it cannot be created (§3, item 1) |
| `NG:tp-addr-not-<address>` | The address in the topology is not on the NCCL network |
| `NG:gid-<number>-not-RoCEv2-IPv4` | That GID number is not RoCE v2 IPv4 (fix the number with the method in §4) |
| `NG:link-<address>-not-here` | The cable address is not on that node |
| `cable … NG:no-answer` | Ping does not reach the other end of the cable (check the wiring, the addresses and `peer`) |
| `NG:ssh`, `NG:no-answer` | Cannot ssh into that node |

To fix the topology after installing, edit `~/expertatlas/kimi31/conf/topology.yaml` directly and run topology-check again
(if you pass a different my-topology.yaml to bootstrap, it prints "is there and differs" and stops).

For the panel, open `http://<head management address>:8141/panel` in a browser. Use the switch at the top to choose the "Inference", "Architecture", "Links",
"Engine settings" and "Guide" screens. For English, use `http://<head>:8141/panel?lang=en`.

**The panel and the API have no authentication**. Use them only inside a trusted LAN, and do not expose them to the internet.

## 6. Getting the weights

**Weights each configuration needs**

| Weights | 16 nodes (TP 8 + Pendant 8, experts in MXFP4) | 12 nodes, 3/4-bit mixing (TP 8 + Pendant 4; recommended) | 8 nodes, TP8 standalone (`exl3-2+arq`) | 4 nodes, TP4 standalone (`exl3-1+2+arq`) |
|---|---|---|---|---|
| Original model (1.56 TB) | Needed (non-expert, output layer, router, DSA, Vision and all experts) | Needed (non-expert, output layer, router, DSA, Vision and MXFP4 experts) | Needed (non-expert, output layer, router, DSA and Vision are cut from it) | Needed (same) |
| DSpark (5 GB) | Needed (not needed if you run without DSpark) | Same | Same | Same |
| Non-expert EXL3 5bit (34 GB) | Optional (decode about 20 % faster) | Recommended | Required (to fit in memory) | Required (to fit in memory) |
| EXL3 3bit experts (1.02 TB) | Not needed | Needed ([`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)) | Not needed (only for standalone EXL3 3bit) | Not needed |
| EXL3 2bit experts (684 GB) | Not needed | Not needed | Needed ([`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit)) | Needed (same) |
| EXL3 1bit experts (344 GB) | Not needed | Not needed | Not needed | Needed ([`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit)) |
| ARQ R1 3bit residuals (341 GB) | Not needed | Not needed | Needed ([`fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit)) | Needed (same) |
| ARQ R2 4bit residuals (681 GB) | Not needed | Not needed | Needed ([`fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit)) | Needed (same) |
| Map | `standard-map.bin` (this package) | `pendant4-map.bin` (this package) | Not needed (even Slice-8) | Not needed (Dual-Half Slice-8) |

- Even the 12-node configuration needs the whole original model. In the original model, each layer's experts and non-expert part are in one
  file (92 of the 96 safetensors; each holds about 15.7 GB of experts and about 1.3 GB of non-expert), so you cannot choose to download only
  the non-expert part.
- If you cannot put the original model and the EXL3 experts on the head at the same time, place them one at a time and cut in order (§8 "When storage is short").

The following is the placement for the 16-node configuration. For the 12-node configuration, also see "Additions for the 12-node configuration" below.

If you start the download after §5 has passed, you will not find problems in the fleet only afterwards (the download is long, so you may run it
alongside other work). On the head, put the following under `<root>/source/` at these paths (3 folders and 1 file).

| Location | Contents | Where to get it |
|---|---|---|
| `source/original/Kimi-K3.1-Pro/` | The original model (1.56 TB, 111 files; non-expert in BF16, experts in MXFP4) | Hugging Face [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e), revision (commit) `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| `source/dspark/Kimi-K3.1-Pro-DSpark/` | DSpark (the small draft model, made by Inferact with the Red Hat AI speculators team. 5 GB, 5 files; 6 files including `.gitattributes` when downloaded) | Hugging Face [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark/tree/e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f), revision (commit) `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` (the earlier `-preview` is a different model. Later revisions change only the README and do not match the list) |
| `source/ne-exl3-v3/` | The non-expert EXL3 5bit and the output layer EXL3 6bit (34 GB, 188 files), quantized for this package. Not needed if you use BF16 for the non-expert part and the output layer (see "Non-expert: BF16 or EXL3 5bit" below) | Hugging Face [`fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| `source/maps/standard-map.bin` | The expert placement (map): which experts go on TP and on which Pendant | `standard-map.bin` in this package |

**Download from Hugging Face** (example; the huggingface_hub CLI `hf`):

    sudo apt install pipx && pipx install huggingface_hub && pipx ensurepath   # a plain pip install does not work on DGX OS; if hf is not found, log in again
    hf download moonshotai/Kimi-K3.1-Pro --revision d9e99b0792a5e93b78ea9bea62a68167e36ddd9e \
      --local-dir ~/expertatlas/kimi31/source/original/Kimi-K3.1-Pro
    hf download Inferact/Kimi-K3.1-Pro-DSpark --revision e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f \
      --local-dir ~/expertatlas/kimi31/source/dspark/Kimi-K3.1-Pro-DSpark
    # non-expert EXL3 5bit (only if you use it): download to a separate place, verify, then move ne-exl3-v3 into the root
    hf download fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit --local-dir ~/k31-ne5
    (cd ~/k31-ne5 && sha256sum -c SHA256SUMS) && mv ~/k31-ne5/ne-exl3-v3 ~/expertatlas/kimi31/source/

- If the model page asks you to log in (`hf auth login`) or to accept terms of use, follow it.
- On a node that already has another `hf`, pipx may not create the `hf` link (it prints "symlink missing or pointing to
  unexpected location"). Check with `hf version` that it is version 2.x; if not, use the one pipx installed,
  `~/.local/share/pipx/venvs/huggingface-hub/bin/hf`.
- After the `mv` of EXL3 5bit, the LICENSE, README.md, SHA256SUMS and `.cache/` left in `~/k31-ne5` are not needed (you may delete them.
  The LICENSE has the same text as the LICENSE in the original model's folder).
- The file counts exclude files whose names start with ".", such as `.gitattributes` (when downloaded, the original model has 112 files and DSpark
  6 files). Files starting with "." are not used for checking, so they may stay.
- The `.cache/` created inside `--local-dir` is not counted either (it may stay).
- If the head has no internet connection, download on another machine and carry the whole folder (without changing the file names or sizes)
  to the same path on the head with rsync or similar.

**The maps** (both) are placed in `source/maps/` on the head and the storage nodes by the bootstrap. Only to place them again by hand, in the package folder:

    mkdir -p ~/expertatlas/kimi31/source/maps && cp standard-map.bin pendant4-map.bin ~/expertatlas/kimi31/source/maps/

**Additions for the 12-node configuration** (3/4-bit mixing, or all the experts in EXL3 3bit, running with 4 Pendants):

    # EXL3 3bit experts (1.02 TB): download to a separate place, verify, then move exl3-3-v3 into the root
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit --local-dir ~/k31-x3
    (cd ~/k31-x3 && sha256sum -c SHA256SUMS) && mv ~/k31-x3/exl3-3-v3 ~/expertatlas/kimi31/source/

- The location is `source/exl3-3-v3/` (1,472 files). The package has the list of names and sizes, so it is registered once you place it.
- Use the map `pendant4-map.bin` ("The maps" above).
- If you cannot place it on the head together with the original model, follow the order in §8 "When storage is short".

**Additions for 8-node (`TP8` `exl3-2+arq`) and 4-node (`TP4` `exl3-1+2+arq`), or automated download with `pull-weights`**:

With `k31-install.sh pull-weights`, you can download and SHA256-verify all required weights directly into `<root>/source/` on your designated storage node(s) (`--source-nodes`, folder-level distribution across multiple nodes supported) without installing `pipx` on the host:

    ~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp8 --source-nodes "0"   # 8-node TP8 (tp8-exl3-2 for pure 2-bit without ARQ, tp4 for 4-node TP4, tp8-pen4 for 12-node)

To spread them over several nodes, say which folder goes to which node with `--on <key>=<node id>` (run from a terminal without `--on`, it asks for each one).
An example for 4-node TP4 where only node 0 is a 4 TB model:

    ~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp4 --source-nodes "0,1,2,3" \
      --on original=0 --on exl3-2=1 --on ne-exl3=1 --on dspark=1 --on arq-r2=2 --on exl3-1=3 --on arq-r1=3

- Before downloading, `pull-weights --list` shows the keys and sizes, and the same command with `--dry-run` only checks the placement and the free space.
- If it is interrupted, run the same command again: files already verified are skipped and the download goes on from there.
- To use a Hugging Face token, set it in the environment variable `HF_TOKEN`, or pass it on standard input with `--hf-token-stdin`
  (it does not appear on any command line).
- The first start cuts and distributes directly from each storage node.

Or manually with `hf download` (1,472 files each, moved under `<root>/source/` after verification):

    # Both 8-node TP8 and 4-node TP4: exl3-2-v3 (684 GB), arq-k2r1 (341 GB), arq-k2r2 (681 GB)
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit --local-dir ~/k31-x2 && (cd ~/k31-x2 && sha256sum -c SHA256SUMS) && mv ~/k31-x2/exl3-2-v3 ~/expertatlas/kimi31/source/
    hf download fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit --local-dir ~/k31-r1 && (cd ~/k31-r1 && sha256sum -c SHA256SUMS) && mv ~/k31-r1/arq-k2r1 ~/expertatlas/kimi31/source/
    hf download fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit --local-dir ~/k31-r2 && (cd ~/k31-r2 && sha256sum -c SHA256SUMS) && mv ~/k31-r2/arq-k2r2 ~/expertatlas/kimi31/source/
    # 4-node TP4 only: exl3-1-v3 (344 GB)
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit --local-dir ~/k31-x1 && (cd ~/k31-x1 && sha256sum -c SHA256SUMS) && mv ~/k31-x1/exl3-1-v3 ~/expertatlas/kimi31/source/

If you received an extra weights package from the maker (`k31-weights-extra-<date>/`), run `sha256sum -c SHA256SUMS`, then
put its `ne-exl3-v3/` and `maps/standard-map.bin` at the same paths; then you do not need to download EXL3 5bit from Hugging Face.

**Non-expert: BF16 or EXL3 5bit**:

- The non-expert part runs in BF16 (as in the original model; no extra download needed).
- If you download `fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit` (34 GB) from Hugging Face and use EXL3 5bit,
  accuracy stays almost the same and the output speed (decode) goes up by about 20 %. Because it uses less memory, you can hold more
  KV (the memory that holds the context). The reading speed (prefill) is about the same for both.
- Both start with the new-install defaults (context limit 1M, DCP 4). The KV default is 1,048,576 positions for BF16 and
  1,310,720 positions for EXL3 5bit.

| | non-expert BF16 | non-expert EXL3 5bit |
|---|---|---|
| Getting it | Included in the original model | 34 GB from Hugging Face |
| Accuracy (KL against BF16, natural text) | Baseline | 0.0017 (the difference from only reordering the computation in the same BF16 is 0.0011) |
| Top-1 token match | — | 99.1 % (99.2 % from only reordering) |
| prefill (32K) | 993 tok/s | 1,005 tok/s |
| decode (64K, with DSpark) | 25–28 tok/s | 32–34 tok/s |
| Context length (new-install default) | 1M (KV 1,048,576, DCP 4). Free memory after start is about 8 GB on the TP nodes, and stays about the same during a 134,000-token prompt | 1M (KV 1,310,720, DCP 4) |

The figures were measured on the maker's fleet (8 TP nodes + 8 Pendant nodes, experts in MXFP4). For the output layer (head), the speed
hardly changes between BF16 and EXL3 6bit. Using EXL3 6bit also needs ne-exl3-v3.

**How to check**: the package has a list of the names and sizes of these 4. When you put them at the paths above, the launcher checks them in
the background and registers them (about 1 minute after you place them, even without opening the panel). You can see the result
with `~/expertatlas/kimi31/bin/k31-weights status` (if nothing is registered yet, status prints nothing).

- Anything that matches the list becomes "Registered" right away, without being read again.
- Anything at the paths above that does not match (a copy in progress, a different revision) shows "Does not match the list" and is not used. Check that
  the copy has finished, and that the Hugging Face revision (commit) is the same as above (that you downloaded with `--revision`).
- A folder placed anywhere other than the paths above is registered as a new source once it has not changed for 5 minutes (quality is not guaranteed in that case).

## 7. What cutting is, why it is needed, and after cutting

**Cutting** means taking, from the source weights (the files in the form downloaded from Hugging Face), only the share each node handles,
rearranging it into a form the engine can read directly, and putting it on that node's SSD. The head reads the source weights, cuts them, and sends them to each node over CX7.
The receiving node checks each file's sha256 before putting it in place. What is cut is called a **part**.
This stage is needed once before starting (§8).

Why it is needed:

- **It does not fit in one node**: the original model is 1.56 TB, and one node has 128 GB of memory. There is no choice but to split it across 16 nodes.
- **Each node needs a different portion**: TP rank r uses only the r-th 1/8 of the non-expert matrices and the experts it is in charge of.
  A Pendant uses only the experts the map assigns to it. With the source files as they are, every node would read 1.56 TB
  at every start.
- **Faster start**: if you cut once in advance and put the result on each node, at start each node only reads its own share (around 100 GB)
  (start takes about 3.5 minutes).
- **You can choose formats**: non-expert in BF16 (as in the source) or EXL3 5bit (decode about 20 % faster, less memory, and that memory can go to KV; §6);
  the output layer (lm_head) in BF16 or EXL3 6bit; the experts in MXFP4 (as in the source). You choose which to use at start.

What is cut is called a **part**. Parts are made per kind and placed on each node in `<root>/weights/parts/<part>/`.
The parts' records (the content lists and the state on each node) are in `<root>/weights/catalog/` on the head.
What is in the parts' files (how the tensors are cut and laid out, the forms of the map and the tables, what the engine checks at start) is in
`K31_WEIGHTS_FORMAT_en.md`. Read it when you cut without the tool, or when you fit a configuration the tool does not support.

| Part | Contents | Nodes | Size per node |
|---|---|---|---|
| `base` | non-expert BF16, output layer BF16, DSA (the index for long context), the model's config files | 8 TP nodes | 20 GB |
| `ne5` | non-expert EXL3 5bit | 8 TP nodes | 6 GB |
| `head6` | output layer EXL3 6bit | 8 TP nodes | 0.1 GB |
| `dspark` | DSpark | 8 TP nodes | 5 GB |
| `experts-<format>-<assignment id>` | The experts (the TP share and each Pendant's share) and the map | 8 TP nodes and the Pendants the map uses | TP 78 GB, Pendant 103 GB |

- `base` is always needed (EXL3 is loaded on top of BF16, replacing part of it).
- The "assignment id" in an expert part's name is the first 8 digits of the sha256 of the map's number of Pendants and its table of which expert goes where
  (the ranks the Pendants connect to are not in it; `K31_WEIGHTS_FORMAT_en.md` §5).
  standard-map is `58d9739e`, so the part name is `experts-mxfp4-58d9739e`. `pendant4-map.bin` is `957a2cfd`, so the part is
  `experts-exl3-3-957a2cfd`.
- A part is tied to the topology at the time you made it (the order of the TP ranks, which Pendant connects to which TP).
  If you swap nodes or move cables, make the parts again.
- The head cuts the parts from the source and sends them to each node over CX7. The receiving node checks each file's sha256 before putting it in place.
- **Using EXL3 for the experts** (the 12-node configuration): besides MXFP4, the experts can also be made in EXL3 3bit. The source is the EXL3
  experts quantized by the maker (`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit` on Hugging Face, §6); put it in `source/exl3-3-v3/` and it is registered.
  Combined with the map `pendant4-map.bin`, the part is `experts-exl3-3-957a2cfd` (about 77 GB of experts per TP node, about
  106 GB per Pendant), and it runs with 4 Pendants.
  - Quality guide (the maker's fleet, compared with the source weights): on natural text, top-1 token match 98.5 % (the floor from changing only the order of
    computation is 99.1 %), KL 0.0043 (floor 0.0011). With the non-expert part also in EXL3 5bit: 98.3 %, 0.0046.
- **Making MXFP4 experts with `pendant4-map.bin`** is for 3/4-bit mixing (the part `experts-mxfp4-957a2cfd`, about 107 GB per TP node,
  about 148 GB per Pendant). Read all in MXFP4, they do not fit in a Pendant's memory (128 GB). Do not choose this part alone as the
  expert and start.

### 3/4-bit mixing (recommended for 12 nodes)

In the 12-node configuration, you make two expert parts. Both are laid out by `pendant4-map.bin`.

- `experts-exl3-3-957a2cfd`: EXL3 3bit
- `experts-mxfp4-957a2cfd`: MXFP4 (the original model's experts as they are)

At start, each expert is read in one of the two, following the **table**.

- 21 % of all the experts (17,192) are read in MXFP4, and the rest in EXL3 3bit.
- The experts to put in MXFP4 are chosen from the most used. With the shipped tables, MXFP4 raises the memory used by about 9.1 GB per
  TP node and about 3.1 GB per Pendant (when the tool chooses again, its default limits are 8.7 GB per TP node and 3.0 GB per Pendant).

Three terms are used:

| Term | Meaning |
|---|---|
| **Combination** | An EXL3 3bit part and an MXFP4 part of the same map, given a name |
| **Table** | The table of which experts are read in MXFP4. One combination can have any number of them |
| **Placement** | Which experts are computed on TP and which on a Pendant, moved from the map |

The package holds the maker's records. When you install (§5) and when you change the Version (§11), only the ones not yet in the root
are put there (files already in the root are not overwritten).

| Record | Contents |
|---|---|
| Combination `combo-2980f3d5` "EXL3-3/4 · Pendant 4" | The two parts above |
| Table `mix-17192-5c2a2313` (coding default) | This combination's first table |
| Table `mix-17192-3805ab5f` | The table used with the placement `place-p4-25` |
| Table `mix-17192-01e21cb9` (set A) | Chosen by the size of each expert's error. The KL below was measured with it |
| Placement `place-p4-25` (coding default) | A placement that gives the Pendants about 25 % of the computation. In the maker's measurements, 20–25 % is the fastest |
| Counts `seed-ops8` | How many times each expert was used, from which the tables above were chosen. Counts only; it holds no text. The default learning data a start reads |
| Sensitivity table `arq_scores.bin` | Per-expert initial scores and KL sensitivity used by live 3/4-bit swapping (Soft-Pin), bundled inside the image |

- The part names are decided by the map. Made with the same map, they have the same names on any fleet. Once the two parts exist (§8),
  this combination can be used as it is.
- On the launch screen, choose the combination for expert, and `place-p4-25` for Placement (§9). When you choose the placement, the initial
  table becomes that placement's (`3805ab5f`).
- **Live swapping while running (on by default)**: once started, a background thread promotes and demotes experts between MXFP4 and EXL3 3-bit
  from NVMe in real time by recent frequency and KL sensitivity without pausing decode (§11), raising pick-count effective bits to ~3.7–3.8 bpw
  and routing-weight² / KL-weighted quality bpw to ~4.0+ bpw. Turning off "3/4-bit live swap" (`LIVE_MIX`) in Engine settings keeps the startup
  table fixed so you can re-choose it manually from `[ BITS ]` (§11).

A guide to quality and speed (the maker's fleet: TP 8 + Pendant 4, non-expert EXL3 5bit, DSpark on, placement place-p4-25):

| | All EXL3 3bit | 3/4-bit mixing |
|---|---|---|
| KL against the original model (code and operations text; the floor from changing only the order of computation is about 0.011) | 0.0286 | 0.0146 (static table) |

- Time per step (context 16K, 1 / 2 / 4 / 8 rows): 59.7 / 70.7 / 92.2 / 121.65 ms.
- prefill (32K–128K): 925–950 tok/s.
- Sustained decode: 25–27 tok/s.
- Free memory after start: TP 4.6–5.1 GB, Pendant 4.4–5.6 GB.

### After cutting

- **Only the parts are used at start.** The source weights are not read at start. Once you have made the parts, you may delete the source weights.
  The tool only notes that the source is gone and moves its record aside (`SOURCE_GONE`); the parts you made remain usable.
- **When you change the configuration, cut again.** For that, you need the source weights again.

  | What you change | Parts to cut again | Sources needed |
  |---|---|---|
  | The number of Pendants (the map used), e.g. 16 nodes ↔ 12 nodes | Only the expert part (`base`, `ne5`, `head6` and `dspark` can be used as they are if the 8 TP nodes are the same) | For MXFP4 experts, the original model; for EXL3 experts, the EXL3 source; and the map |
  | Swapping nodes, moving cables (the order of the TP ranks, which Pendant connects to which TP) | All | The original model (and DSpark and the EXL3 source, if you use them) |

- To cut again after deleting the source weights, download them again (the original model is 1.56 TB, about 3.5 hours at 1 Gbps).
  If you have disk space to spare, keeping the source makes things easier.
- You can keep the expert parts for several configurations side by side (for example `experts-mxfp4-58d9739e` and `experts-exl3-3-<ID>`). If each node's disk
  holds both, you can switch configurations just by choosing at start, without cutting again (§9).

## 8. Automatic weight cutting at start and pre-cutting by CLI

Starting in R3, there is no separate manual "Weights" cutting tab in the panel. Once the un-sliced base weights and maps
from §6 are placed in `~/expertatlas/kimi31/source/` on `head`, **pressing `Start` on `[ LAUNCH ]` automatically cuts, transfers, and
verifies any weight slices (`weights/parts/` or 8-node TP8 `s8_cache/`) not yet placed on the selected nodes** (sending
about 1.6 TB in ~20 minutes for 16 nodes, or ~2.7 TB for 12-node 3/4-bit mixing; during the first ~4 minutes progress
stays at `0/8` while `head` cuts the ~114 GB non-expert tensors across 8 ranks—just wait and it proceeds `1/8`, `2/8`, …).

- You can still cut, verify, or remove parts explicitly from the CLI (`k31-weights`) **while the engine is stopped** (if
  the engine or another GPU process runs on any node, or a node does not answer, the tool refuses; cutting uses up to
  96 GB of RAM on `head`).
- Once slices are placed on the nodes, subsequent starts open them read-only with zero network transfers and zero disk
  writes, even if `source/` on `head` is removed afterwards.

### When storage is short (place the sources one at a time and cut in order)

Parts can be made separately per source. `base` and the like are made only from the original model; the EXL3 expert part is made only from the EXL3 source and the map.
So when you cannot place the sources on the head at the same time (about 2.7 TB for the 12-node configuration), place them one at a time and cut in order by CLI.

1. Place the original model and DSpark (and EXL3 5bit) (§6), and make the parts other than the experts.
   `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark` (`base,dspark` if you did not download EXL3 5bit).
   For 3/4-bit mixing, also make the MXFP4 expert part here
   (`~/expertatlas/kimi31/bin/k31-weights make experts --map pendant4-map --format mxfp4`).
2. With `~/expertatlas/kimi31/bin/k31-launch parts`, check that the parts you made are `verified`.
3. Delete the original model's folder `~/expertatlas/kimi31/source/original/Kimi-K3.1-Pro/`. You may also delete the DSpark and EXL3 5bit sources.
4. Place the EXL3 expert source and the map in `source/`, and once they are registered (`k31-weights status`), make the expert part.
   `~/expertatlas/kimi31/bin/k31-weights make experts --map pendant4-map --format exl3-3`
5. When it is done, you may also delete the EXL3 expert source (you need it again to cut again with a different map).
   The combination for 3/4-bit mixing is in the package's records, so once the two parts exist it can be used as it is (see `k31-launch parts`).

In this order, the free space the head needs is about 1.71 TB, at step 1, which needs the most (3/4-bit mixing needs more by the MXFP4 part: about 1.75 TB). In the 16-node configuration (the experts are also cut from the original model),
the whole original model is used, so about 1.71 TB is needed even in this order.

## 9. Start (the "Inference" screen)

On the "Inference" screen's `[ LAUNCH ]` card, pick **1) Nodes** → **2) Weight format**, then press **3) `Check` or `Start`**
(the **`Guide`** tab in the top bar also shows directory layout, required files, and launch instructions).

- **1) Nodes (`使うノード`)**: choose with presets (`4 nodes` = TP4 standalone / `8n` = TP8 standalone, Slice-8 without Pendants / `12n` = 4 Pendants recommended / `16n` = all 8 Pendants) or individual Pendant checkboxes (any 2–8 Pendant subset is supported).
- **2) Weight format & primary options**:
  - **expert**: choose `EXL3 3-bit + MXFP4 (3/4-bit mixed)` (recommended on 12 nodes), `EXL3 3-bit`, `MXFP4 (4-bit)` (for 15–16 nodes), `EXL3 3-bit + ARQ`, `EXL3 2-bit + ARQ (Slice-8)` (8-node TP8 standalone only), or `EXL3 1/2-bit + ARQ` (4-node TP4 standalone only, `exl3-1+2+arq`).
  - **non-expert**: `BF16` or `EXL3 5bit` (recommended: ~20 % faster decode, expands default KV to 1,310,720 tokens). **head** (output layer): `BF16` or `EXL3 6bit`. **DSpark**: `On` / `Off`.
  - **SpecTree**: tree draft verification mode when DSpark is on (`Auto` [recommended, default] / `By config` / `On` / `Off`; also switchable live on `[ NODE ]`).
  - **KV size** & **Concurrent inference**: pick total shared KV pool capacity (`Auto` or explicit tokens) and parallel lanes (`1..8`) directly.
  - **Promotion slots**: for each configuration you can set, before starting, how many experts are promoted to the higher bit width and kept there. The field is pre-filled with the default: the number that leaves about 3 GB of memory (`MemAvailable`) free once the engine is up (`Auto` / `Custom` toggle in Engine settings). More slots keep more experts at the higher bit width and leave less free memory (the whole fleet stops if any node falls below the stop threshold, 2 GB by default). The setting names are `PROMO_TP4_X2` (2-bit) and `PROMO_TP4_ARQ` (3/4-bit) for 4 nodes, `PROMO_TP8_ARQ` (3/4-bit) for 8 nodes standalone, and `PROMO_MIX_TP` (4-bit on the TP side) and `PROMO_MIX_PEN` (4-bit per Pendant) for the 12-node mix.
  - **▸ Advanced** (collapsible): **Set** (save/load named presets), **Placement** (`place-p4-25` recommended on 12-node mixing), **Allocation**, **3/4-bit live swap** (default `On`), and **Usage data** (default `None`).
- **3) `Check` button and `Start` button**:
  - **`Check` (`チェック`)**: **runs standalone the exact same pre-flight check executed when `Start` is pressed** (no transfers and no start). It validates settings/ports/KV rules, node×weight compatibility and **128 GB memory fit**, and probes all selected nodes over parallel SSH in ~0.2 s (RoCE link carrier, GPU health & no foreign GPU processes, live `MemAvailable`, Docker image layers/manifest, and exact byte-size verification of sliced weight files), showing `Check OK` / `Check NG (cannot start)` plus a toggleable per-node **`Details`** breakdown.
  - **`Start` (`起動`)**: requires **two presses** (first press turns red `Start (confirm)`, second press within 8 s starts). It runs the exact same `dist_check` first; if `NG`, stops with the same reasons; if `OK`, automatically pushes any missing engine container image (`k31:<Version>`), slices & transfers any missing weights from `source/` (`distribute` phase), and boots the engine (or starts immediately with zero transfers if already placed).

Fine-grained settings live in the "Engine settings" tab (stored in `<root>/conf/k31.conf`; do not edit by hand).

The stages (`check` [→ `distribute` when needed] → `caches` → `pendant` → `engine` → `drafter` → `front` → `smoke`) proceed, and in about 3.5 minutes (once weights are placed) the `[ NODE ]` badge shows "Running".

Press "Health check" on `[ NODE ]` to run one short inference (`Inference OK` within a few seconds; logged as `inference check: ok` in `/run/k31/launcher.log`).

### Starting by command (without the panel)

Node selection, weight selection, standalone pre-check, and startup (including automatic slicing & distribution when missing) can all be run from the `head` CLI via `k31-launch` (same HTTP routes, checks, locks, and memory watch as the panel, without the two-press step):

    # Example 1: Recommended 12-node setup (TP8 + 4 Pendants, 3/4-bit mixed, EXL3 5-bit, SpecTree Auto, live swap On)
    ~/expertatlas/kimi31/bin/k31-launch choose --pendants pen4 --format exl3-3+mxfp4 \
      --non-expert exl3-5 --head exl3-6 --dspark 1 --spec-tree auto --live-mix 1
    ~/expertatlas/kimi31/bin/k31-launch dist-check                  # standalone pre-launch check (verdict, est. RAM, per-node status)
    ~/expertatlas/kimi31/bin/k31-launch start --check               # start (auto-slices/transfers if missing) -> wait for RUNNING -> health check
    ~/expertatlas/kimi31/bin/k31-launch status                      # running (ready)

    # Example 2: Switch to another configuration
    # 16-node MXFP4 (TP8 + 8 Pendants)
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants all --format mxfp4 --non-expert exl3-5
    # 8-node TP8 standalone, recommended (2/3/4-bit, Slice-8 + ARQ)
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants none --format exl3-2+arq --non-expert exl3-5 --head exl3-6
    # 8-node TP8 standalone, pure EXL3 2-bit (no ARQ residuals; e.g. custom EXL3 2-bit expert weights)
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants none --format exl3-2 --non-expert exl3-5 --head exl3-6
    # 4-node TP4 standalone, recommended (1/2/3/4-bit, all resident, Slice-8 + ARQ)
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 4 --pendants none --format exl3-1+2+arq --non-expert exl3-5 --head exl3-6
    # Live 0 ms toggle between 1-Pass and High-Precision 2-Pass Decode on 4-node TP4 without restart:
    curl -X POST http://<head>:8131/v1/schedule -H 'Content-Type: application/json' -d '{"two_pass": true}'

- Explicit CLI pre-cutting with `k31-weights plan` / `k31-weights make` (§8, §13) also remains available.
- View or change settings such as `CONTEXT_LENGTH` or `DCP` via `k31-launch get` and `k31-launch set KEY=VALUE` ("From next start" items apply on `k31-launch restart`).
- Stop with `k31-launch stop` and restart with `k31-launch restart` (leaving `start` with Ctrl-C does not abort the start; monitor with `k31-launch status`).

## 10. Use (API)

It is an OpenAI-compatible API. Send requests to port 8131 on the head (the front).

    curl http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "kimi-k3.1-pro", "stream": true, "messages": [{"role": "user", "content": "こんにちは"}]}'

(`こんにちは` means "Hello".)

- The model name is the "Model name" (モデル名) setting (default `kimi-k3.1-pro`). You can check it with `curl http://<head>:8131/v1/models`.
  The `model` in a request is not read, so any name works.
- Reasoning comes before the answer (`reasoning_content`). With reasoning included, the first answer can take tens of seconds, so
  `"stream": true` is recommended. The reasoning limit and other settings can be changed in [ REASONING CONTROL ] on the "Inference" screen.
- Speed guide (the maker's fleet, 3/4-bit mixing on 12 nodes): reading a long prompt about 930 tok/s (32K); generation about 25–35 tok/s
  for a single stream (a guide for coding use). The speed depends on the text: the more often DSpark's drafts or copy drafts are right,
  the faster (§14). Much reasoning brings it near 25; many edits that write earlier code out again make it faster. Measured examples:
  - A Japanese novel (Kokoro) read and discussed in Japanese: about 23–25 tok/s (§7)
  - Python code (21K–27K tokens) read and explained in Japanese: reasoning about 25 tok/s, answer about 31 tok/s (about 26 tok/s for the whole request)
  - A rewrite of code or a document (writing earlier text out again nearly as it is): about 55–58 tok/s
- There is no authentication. Use it only inside a trusted LAN.

### The front's paths

| Path | Contents |
|---|---|
| `POST /v1/chat/completions` | Inference (with or without stream). This is the only path for inference (there is no `/v1/completions`, `/v1/responses` or `/v1/embeddings`) |
| `GET /v1/models` | The model name, context length (`max_model_len`), and multimodal vision readiness (`"vision": true/false`) |
| `GET /health` | 200 if it is connected to the engine, 503 if not. `vision` holds the `MoonViT` encoder state, `structured` that of structured output, `clock` that of the GPU clock |
| `GET /v1/clock` | The idle GPU clock (§11): every node's state and clock, how many times and how long the clocks went down and up |
| `POST /v1/tokenize` | Counts tokens. `{"prompt": "…"}`, or a chat body with `messages` (laid out in the same form as for inference, then counted). The answer has `count`, `max_model_len` and `tokens` |
| `GET /metrics` | Prometheus format (the same names as vLLM, such as `vllm:num_requests_running`) |

### What a request can hold

| Field | Meaning |
|---|---|
| `messages` | Required. There are 4 roles: `system`, `user`, `assistant` and `tool` (`developer` gives 400; send it as `system`) |
| `stream` | Return the answer bit by bit over SSE |
| `stream_options.include_usage` | Add a chunk with only `usage` at the end |
| `max_tokens` / `max_completion_tokens` | The limit for the reasoning and the answer together (if both are given, `max_completion_tokens`). If left out, "the smaller of the Engine settings default (196,608) and the rest of the context". If it goes over the context together with the prompt, 400 (code `context_length_exceeded`) |
| `temperature`, `top_p` | Default 1.0 and 0.95 |
| `top_k`, `min_p` | The same meaning as in vLLM. The default is 0 (not used) |
| `seed` | An integer. If left out, random every time (when it runs at the same time as other requests, the answer may change even with the same seed) |
| `stop` | A string, or an array of them. It applies only to the answer (`content`), not to the reasoning or the tool arguments |
| `n` | 1 only (anything else gives 400; `"n": null` also gives 400) |
| `reasoning_effort` (`chat_template_kwargs.reasoning_effort` also works) | How hard it reasons. `none` means no reasoning. `low`, `minimal` → low; `medium`, `high` → high; `xhigh`, `max` → max (default) |
| `chat_template_kwargs.enable_thinking: false` | No reasoning (`chat_template_kwargs.thinking: false` is the same) |
| `thinking_budget` | The reasoning limit (in tokens) for this request only. It is used instead of the limit in [ REASONING CONTROL ] |
| `tools`, `tool_choice`, `parallel_tool_calls` | Tool calls ("Tool calls" below) |
| `response_format`, `guided_json`, `structured_outputs` | Structured output ("Structured output" below) |
| `image_url` inside `messages[].content` | Multimodal image input (`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`; supports multiple images, RGBA PNG/JPEG/WebP, and `json_schema`) |
| `k31_high_precision` | `true` / `false`: forces High-Precision 2-Pass `Self-SpecTree` Decode on or off for this request on 4-node `TP4 1/2/3/4-bit` |

`presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logprobs`, `logit_bias`, `user` and the like are not read (sending them is not
an error).

### Multimodal image input (Vision / `MoonViT` + `PatchMergerV2`)

- With `VISION=auto` (default), `weights/parts/vision/vision.safetensors` (`853.3 MiB` unquantized BF16) is extracted automatically on first start from `source/original` and loaded only on the designated encoder rank (`TP Rank 1`), running in zero-PyTorch native C++/CUDA (`+0 MB` on `head`, other TP ranks, and Pendants; `0.0 %` text throughput impact).
- Multi-turn conversations use SHA-256 negative synthetic token IDs so `pool` KV prefix caching hits automatically, **skipping `MoonViT` in `0 ms`** on follow-up turns while preventing same-resolution collisions. On the panel's `[ CHAT ]`, use the **`Image` button, drag & drop, or `Ctrl+V` clipboard paste**.

    curl http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
            {"type": "text", "text": "Describe this image in detail."}
          ]}]}'

### What comes back

An answer without stream:

    {"id": "chatcmpl-…", "object": "chat.completion", "created": …, "model": "kimi-k3.1-pro",
     "choices": [{"index": 0, "finish_reason": "stop",
                  "message": {"role": "assistant", "content": "…", "reasoning_content": "…", "tool_calls": […]}}],
     "usage": {"prompt_tokens": …, "completion_tokens": …, "total_tokens": …,
               "prompt_tokens_details": {"cached_tokens": …}, "completion_tokens_details": {"reasoning_tokens": …}}}

- `content` is the answer. It is `null` when there are only tool calls and no text.
- `reasoning_content` is the reasoning (only when there is some).
- `finish_reason`: `stop` (the end of the answer, or a `stop` string), `length` (`max_tokens` or the context ran out), `tool_calls` (there is
  at least one call).
- `usage.completion_tokens` is all of the reasoning, the answer and the text that [ REASONING CONTROL ] put in. This is also what `max_tokens` counts.
  `cached_tokens` is the number of positions reused from the cache from the earlier conversation.

With stream:

- First comes `{"role": "assistant", "content": ""}` (`"content": null` when the answer starts with a tool call), then the deltas of
  `reasoning_content` and `content`.
- If nothing comes out for 9 seconds, the SSE comment `: ping` is sent to keep the connection alive (while queued, while reading a long prompt, while a call is being written).
- A tool call comes whole when the model closes it (a chunk with the name and an empty `arguments`, then a chunk with all of `arguments`).
  The arguments never come bit by bit.
- At the end come the `finish_reason` chunk and `data: [DONE]`. Without `include_usage`, the finish chunk carries `usage`.
  With `include_usage: true`, the finish chunk does not carry it; after it comes a chunk with only `"choices": []` and `usage`.
- If it fails midway, a chunk with `error` and `finish_reason: "error"` comes, then `data: [DONE]`.

To continue a conversation, also put the previous answer's `reasoning_content` in the assistant message you send (and
`reasoning_details` too, if it came back). With reasoning on, the conversation format of Kimi K3.1-Pro also holds the earlier reasoning.

### Tool calls

- `tools` is in the OpenAI form (`{"type": "function", "function": {"name": …, "description": …, "parameters": {JSON schema}}}`).
  The list goes, as JSON, into the system message at the start of the conversation, and the model reads it.
- When the model calls a tool, `tool_calls` holds `{"id": "call_…", "type": "function", "function": {"name": …, "arguments": "<JSON string>"}}`,
  and `finish_reason` becomes `tool_calls`. One answer can hold several calls (in the order written). A short text may also come in
  `content` before the calls.
- Return the result as `{"role": "tool", "tool_call_id": "call_…", "content": "…"}`. Also send the previous assistant message (the one with
  `tool_calls`) as it is. The tool's name is looked up from `tool_call_id`.

How `tool_choice` works depends on whether structured output (below) is on or off.

| `tool_choice` | Structured output off (default) | Structured output on |
|---|---|---|
| Left out, `"auto"` | The model decides | The same (with default `STRUCTURED_AUTO=1`, the name and the arguments are constrained to the declared tools when it calls) |
| `"none"` | Tells the model not to call | The same (it only tells) |
| `"required"` | Tells the model to call (it does not always call) | Always writes 1–16 calls (1 with `parallel_tool_calls: false`) |
| `{"type": "function", "function": {"name": "X"}}` | Tells the same as `"required"` (the name is not used) | Always calls X, exactly once |

- With structured output on, a `tool_choice` of the wrong form, a name that is not in `tools`, or `"required"` with empty `tools` gives 400
  (the error text always contains the word `tool_choice`).
- "Always writes" and "always calls" hold while structured output is usable (`structured.state` in `/health` is `ready`). While it is not usable,
  for a tool list it cannot make a grammar for, and when a system message carries `tools` (`{"role": "system", "tools": […]}`), it runs without constraints (only instructions to the model).
- The arguments of a constrained call (`"required"`, a name) are made to follow the `parameters` schema. Where it cannot be fully constrained, it is loosened. The model
  writes string arguments as raw strings without quotes, so `pattern` and `format` are not kept, only the type. Keywords the grammar library does not accept also keep only the type,
  and `additionalProperties: true`, a root `anyOf` and the like keep only the form of the call and the tool's name (the argument keys are free). If the root of `parameters` has no `additionalProperties`, it is taken as a closed form with only the keys written.
  A tool's schema never causes a 400.

Example (ask for the weather, then return the result: 2 requests):

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [{"role": "user", "content": "What is the weather in Nagano?"}],
      "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    }'
    # → finish_reason "tool_calls", tool_calls[0] = {"id": "call_abc…", "type": "function",
    #     "function": {"name": "get_weather", "arguments": "{\"city\": \"Nagano\"}"}}

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [
        {"role": "user", "content": "What is the weather in Nagano?"},
        {"role": "assistant", "content": null, "reasoning_content": "<the reasoning_content that came back>",
         "tool_calls": [{"id": "call_abc…", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Nagano\"}"}}]},
        {"role": "tool", "tool_call_id": "call_abc…", "content": "{\"temp_c\": -3, \"sky\": \"snow\"}"}],
      "tools": [ …the same list… ]
    }'

### Structured output

This makes the answer follow a JSON schema. With the grammar library llguidance (`bin/libllguidance.so`, 1.9.1), each token of the answer is
narrowed down to the ones that fit the schema.

**Setting**: it is on by default. To turn it off, switch off "Structured output" (構造化出力; `STRUCTURED`) in Engine settings and restart (by command,
`k31-launch set STRUCTURED=0`, then `restart`). It can be used when `structured.state` in `curl http://<head>:8131/health` is `ready`.

**When it is off**: `response_format` only becomes an instruction to the model (a system text saying "answer only in JSON" and "follow this schema"),
and there is no guarantee that it is followed. `guided_json` and `structured_outputs` are not read. None of them is an error.

**When it is on, the forms it accepts**:

| How it is written | What it is constrained to |
|---|---|
| `"response_format": {"type": "json_object"}` | Any JSON object |
| `"response_format": {"type": "json_schema", "json_schema": {"schema": {…}}}` | That schema (`schema` may also be a JSON string. `name`, `strict` and `description` are not read; it always constrains) |
| `"guided_json": {…}` (the vLLM form) | That schema |
| `"structured_outputs": {"json": {…}}` / `{"json_object": true}` | That schema / any object |
| `"response_format": {"type": "text"}` or `null` | Not constrained |

If there are several, only one is used, in the order `response_format`, `guided_json`, `structured_outputs`.

**Together**:

| Request | Answer |
|---|---|
| A JSON format only | JSON that follows the schema, in `content` |
| A JSON format + `tools` (`tool_choice` left out or `auto`) | Either JSON that follows the schema (no call), or calls (`content` empty) |
| A JSON format + `tools` + `tool_choice: "none"` | JSON that follows the schema |
| `tool_choice: "required"` or a name | As in the table in "Tool calls" above |
| A JSON format + `"required"` or a name | `content` is empty; calls only |

**How it works with reasoning**: the reasoning is not constrained. Only the answer is. The front closes the reasoning and constrains from the first token of the answer.

- For an answer that is constrained, the reasoning limit is the smaller of the limit in [ REASONING CONTROL ] (or `thinking_budget`, if given) and `max_tokens − 547`.
  547 is the share kept for the answer (256 for the answer, 256 for waiting for a line break, 35 for the text that cuts the reasoning and the closing tag).
- If `max_tokens` is 547 or less, that request answers without reasoning.
- If `max_tokens` runs out in the middle of the answer, you get HTTP 200 and `finish_reason: "length"`, and `content` is the JSON up to that point (incomplete
  as JSON). Give a `max_tokens` large enough for the reasoning and the whole JSON.

**About the JSON that comes back**:

- It may have line breaks and indentation. Do not compare it as a string; read it as JSON.
- An object that has `properties` and has neither `additionalProperties` nor `patternProperties` is made a closed form with only the keys written
  (`additionalProperties: false` is added; not in `allOf` branches). Keys that are not in `required` may be left out.
- Japanese and other text is written as it is, without `\u`.

**The main things refused** (400, `invalid_request_error`. All of them are in `tools/k31_schema.py`):

- regex, choice and grammar constraints (`guided_regex`, `guided_choice`, `guided_grammar`, and `regex`, `choice`,
  `grammar` in `structured_outputs`).
- `stop` together with a JSON format (because it would cut the JSON midway).
- Schema errors, and forms that are not accepted: `nullable` (write `"type": [..., "null"]`), `items` as an array (write `prefixItems`),
  `additionalItems`, a `$ref` other than `#`, `#/$defs/<name>` and `#/definitions/<name>`, integers over 2^53 (bounds, `const`, `enum`),
  NaN and Infinity, a `multipleOf` that cannot be written, `minProperties` and `maxProperties` of an open object, a `$schema` other than 2020-12 and the older drafts (draft-04/06/07,
  2019-09), `x-guidance`. An error in a part of the schema is shown in the form `<field>: <keyword> at <JSON Pointer>: <reason>`, which says where the
  problem is.
- What the grammar library does not accept: `uniqueItems`, `not`, `if`/`then`/`else`, `contains`, `dependentRequired`,
  `unevaluatedProperties`, `$dynamicRef`, `propertyNames` (other than `true`, `{}` and `{"type": "string"}`), unknown `format`s, a `pattern` that uses lookahead, lookbehind or
  backreferences, a `oneOf` whose branches overlap (use `anyOf`).
- What is too large: a schema of 64 KiB (the JSON without whitespace), nesting of 32 levels, `$ref` chains of 64 levels, 4,096 characters in all for strings whose length is counted (`minLength`,
  `maxLength`, a `pattern` that counts), 64 optional properties in one object (128 with the `anyOf` branches), 256 arrays and objects among
  the `enum` and `const` values one place chooses between. A schema whose grammar takes more than 1 second to make is also refused.

**Note when you turn it on**: a request with a `response_format` of the wrong form or a wrong `tool_choice` value gives 400, even if it is not constrained (with it off,
these went through without a word).

**While it is not usable**: even with structured output on, while `structured.state` in `/health` is not `ready` (no grammar library, the "pause" below, and so on), a JSON format gives 400 (`… structured output is not available on this server now …`), and calls with `"required"` or a name
run without constraints. Right after start, requests wait until the vocabulary has been handed over with the engine (up to 15 seconds, the setting `STRUCTURED_WAIT_S`).

**Speed** (the maker's fleet):

- Requests that are not constrained run at the same speed whether it is on or off (43.81 / 43.72 ms per token; 8K–128K of the novel *Kokoro*).
- An answer that is constrained adds on average about 0.4 ms of CPU work on rank 0 per step. With a schema that has a `pattern` or a string whose length is counted beyond 256 characters,
  DSpark's drafts are not used during the answer, so it is slower.
- A new grammar is made and put in the engine's cache (64 of them, up to 256 KiB in all). While it is being made, other requests stop too (0.02 seconds for
  a list of 100 tools). A large grammar that does not fit in the cache (for example, a list of 9,000 tools, about 390 KB) is made again for every
  request (0.17 seconds each time).
- All 44 tests passed (one at a time, and 2–4 at the same time, mixing constrained and unconstrained ones).

**When it fails**:

- The grammar cannot go on: 400, code `structured_output_failed` (the same request stops at the same place). With stream, HTTP stays 200, and
  a chunk with an `error` of this code comes.
- A failure of one engine step: 500, or `server_error` in the stream (sending it again may work). After 3 in a row, constraining pauses for 60 seconds
  (during that time it is the same as "While it is not usable" above).

Example (classify with a schema; little reasoning; stream):

    curl -sN http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "stream": true, "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [{"role": "user", "content": "Classify the following inquiry: I would like to book for 2 people next Tuesday."}],
      "response_format": {"type": "json_schema", "json_schema": {"name": "label", "schema": {
        "type": "object",
        "properties": {"label": {"enum": ["billing", "booking", "complaint", "other"]},
                       "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
        "required": ["label", "confidence"]}}}
    }'

Example (any JSON object; no reasoning):

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "none", "max_tokens": 400,
      "messages": [{"role": "user", "content": "Describe Nagano City in JSON with its name, population and features"}],
      "response_format": {"type": "json_object"}
    }'

Example (always call one of the tools / call a chosen tool once; add one of the following to the request of the weather example above, next to `tools`):

    "tool_choice": "required"
    "tool_choice": {"type": "function", "function": {"name": "get_weather"}}

### Common pitfalls

- Reasoning is at its maximum by default. For short jobs such as extraction or classification, setting `reasoning_effort` to `low` or `none` gives a faster answer.
- `max_tokens` also counts the reasoning. If left out, it becomes a large value (196,608 or the rest of the context).
- The role `developer` gives 400. Send it as `system`.
- Tool arguments do not come bit by bit. They come whole when the call is closed.
- When an unconstrained call is cut off by `max_tokens`, it may come back with the arguments only partly written, with `finish_reason: "tool_calls"`. Check that the arguments
  can be read as JSON.
- While structured output is off, both `response_format` and `tool_choice: "required"` only ask the model ("please"). When you must get JSON, turn it on.

## 11. Daily operation

- **Stop / restart**: "Stop" and "Start" on [ NODE ] (both take two presses: the first press changes the button to "… (confirm)" (〜する（確認）), and the second press runs it).
  By command: `~/expertatlas/kimi31/bin/k31-launch stop`, `start`, `restart`.
- **Change settings**: the "Engine settings" screen. Items marked "From next start" (次の起動から) take effect after a restart.
- **Updating the Version (program)** (when a new Version appears in the GitHub releases; download and verify it as in §1, then on the head):

      ~/expertatlas/kimi31/bin/k31-install.sh assemble k31-<new Version>.files.tar.zst   # assemble it on the head
      ~/expertatlas/kimi31/bin/k31-install.sh push <new Version>              # distribute to every node and verify
      ~/expertatlas/kimi31/bin/k31-install.sh upgrade <new Version>           # replace the launcher (the engine at the next start; --restart restarts it now)
      ~/expertatlas/kimi31/bin/k31-install.sh rollback                     # go back to the previous Version (--restart can be added too)

  A Version name is "the date it was first built - the first 8 digits of the content's sha". It is the program only and contains no weights (the parts stay
  usable when you change the Version). upgrade puts in place the records of that Version for 3/4-bit mixing (§7) that are not in the root yet. If you changed the root from the default, use `<root>/bin/k31-install.sh` (it acts on that root; to call it from another path, use `-r <root>`).
- **Live 3/4-bit swapping, saving, and manual re-selection** (12-node mixing):
  - **Live swapping (default, `LIVE_MIX=1`)**: experts are promoted and demoted between MXFP4 (4-bit) and EXL3 3-bit automatically in the
    background by recent frequency and KL sensitivity without pausing inference. Promoted cells fly counter-clockwise toward 9 o'clock and
    demoted cells fly clockwise along each layer's ring, keeping 4-bit and 3-bit arcs cleanly separated. `[ BITS ]` shows live pick-count
    `Effective bpw`, `Quality bpw (KL)`, and `Live turnover` (share of initial 4-bit slots replaced and total swap count). Pressing "Save"
    (保存) saves the current 4-bit allocation under a name so you can pick it as a future startup allocation.
  - **Fixed allocation & manual re-selection (`LIVE_MIX=0`)**: if you turn off "3/4-bit live swap" in Engine settings and start, the table stays
    fixed until you press "Expert optimization" (expert最適化) in `[ BITS ]`. That computes an estimate from usage counts (experts swapped,
    layers changed, estimated 4-bit pick rate and bpw) and turns the button into "Run optimization" (最適化実行), which swaps the table in while
    no inference runs (if counts grew in between, it refreshes the estimate and stops). Use "Save" (保存) to keep the new table for future starts.
- **Built-in panel chat (`[ CHAT ]`)**: click `[ CHAT ]` below the circle and speed averages to expand a lightweight streaming chat directly in
  the browser. Messages are stored in browser memory (`localStorage`) with collapsible thinking blocks and multi-turn KV cache continuation;
  "Save locally" (ローカル保存) downloads the conversation as Markdown (`.md`), and "Clear" (クリア, two presses) clears it.
- **SpecTree (live draft tree verification mode)**: while running with DSpark on, switch `SpecTree` (`Auto` / `By config` / `On` / `Off`)
  instantly (0 ms, no restart) on `[ NODE ]` or via `POST /v1/schedule {"spec_tree": "auto"}`. The default `Auto` mode selects multi-branch
  tree verification vs fast linear draft verification per step from config, temperature, thinking state, draft confidence, and acceptance length.
- **Usage data** (`使用頻度データ`, how many times each expert was used): choose the one a start reads under `▸ Advanced` → "Usage data"
  on `[ LAUNCH ]`, one or none (default **`None`**; `seed-ops8` is also bundled; via CLI: `k31-launch choose --usage <name|none>`). The ring's
  order (`使用順`) and manual "Expert optimization" use the usage data read plus this run's counts. Nothing is saved automatically when you stop.
  To keep counts, "Save usage data" (`使用頻度データ保存`) in `[ BITS ]` saves the read usage data plus this run's counts under a new name in
  `<root>/panel/usage/` (existing names are not overwritten). "Reset" (`リセット`) in `[ BITS ]` restarts counts from 0 without stopping the
  endpoint: "This run's counts only" (`今回の回数だけ`) keeps the usage data read, while "Also drop usage data" (`使用頻度データも外す`) acts
  like starting with `None`. No file is deleted, though unsaved counts cannot be restored.
- **Structured output** (JSON schemas in `response_format`, forced tool calls) is on by default. To turn it off, switch off "Structured output"
  (構造化出力; `STRUCTURED`) in Engine settings and restart (by command, `k31-launch set STRUCTURED=0`, then `restart`).
  The forms it accepts and the ones it refuses are in §10 "Structured output".
- **The GPU clock while there is no inference**: after 30 seconds with no request and no exchange of experts, the front puts every
  node's GPU at 300 MHz. When the next request comes, it puts them back before the engine gets it (it waits for every node's
  answer: a few ms). On [ NODE ], a moon mark is shown before the name of a node whose GPU is at 300 MHz or below (also while the
  engine is stopped, if the GPU rests at a low clock).
  A small daemon on every node (`k31_clockd`, a systemd service run as root) does this. The bootstrap and `upgrade` install it, so you
  need these commands only to install it again, look at it or remove it (each node's sudo must work without a password):

      ~/expertatlas/kimi31/bin/k31-install.sh clockd install      # on every node (--nodes "ids ..." for some)
      ~/expertatlas/kimi31/bin/k31-install.sh clockd status       # each node's state and clock
      ~/expertatlas/kimi31/bin/k31-install.sh clockd remove       # remove it (the clock back up, the files to each node's ~/trash/<date>/)

  The clock it goes back to is the node's `gpu-clock-cap.service` (`nvidia-smi -lgc low,high`) if there is one, else no lock
  (or give it, e.g. `--up 300,2200`). The daemon takes requests from the head only. If the GPU is used while the clock is down
  (another program, for example), the daemon puts it back by itself. A node without the daemon is left as it is. To stop
  using it, turn off "GPU idling" (`IDLE_CLOCK`) in Engine settings; the seconds before the clocks go down are
  `IDLE_CLOCK_S` (both from the next start).
  The daemon is a service apart from the engine: each node's systemd starts and stops it (it comes up with the node and is
  started again if it falls). "Clock control ● running nodes/all" under the [ NODE ] title shows how it is (also while the engine
  is stopped). The dot is green when it runs on every node, amber when a node's is stopped, not answering, missing or older, and
  grey when no node has it or it is off. A node with a problem gets a "!" before its name; its row's tooltip says why. "Older"
  means the node's `k31_clockd.py` differs from this Version's: `upgrade` replaces it, but if the mark stays, run
  `clockd install` again.
- **Remove a part** (not in the panel; stop the engine first): `~/expertatlas/kimi31/bin/k31-weights remove <part> --confirm <part>`.
  A part used in the current launch settings cannot be removed. Removed parts are only moved to `~/trash/<date>/` on each node, so delete that to free space.

## 12. Troubleshooting

| Problem | Where to look / what to do |
|---|---|
| `Check` or `Start` reports base weights missing in `head`'s `source/` | Slices are not yet placed on the selected nodes and `~/expertatlas/kimi31/source/` on `head` lacks the base files. Place the required folders/maps as in §6 (or the `Guide` tab) and run again |
| The launch screen says "rank r is …" (ランク r は …) or "the cable differs from topology.yaml" (ケーブルが topology.yaml と違う) | The nodes or cables differ from when the parts were made. Put them back, or make the parts again |
| ① shows "Does not match the list" | The copy is incomplete, or the Hugging Face revision is different (§6) |
| `ERROR no source for ne` from `k31-weights plan` or `make` | The EXL3 5bit source (`source/ne-exl3-v3/`) is not registered yet (§6). Download and place it, or make the parts without ne5 and head6 |
| `NOTE free memory in blocks of 2 MB or more: … %` in the start log | Information shown every time: the share of each node's free memory that is in blocks of 2 MB or more. If it is below 50 % on a TP node, the line in the next row appears |
| `NOTE memory in small pieces on …` in the start log | That node's memory is fragmented, and reading long prompts is about 20 % slower. Rebooting that node (OS) fixes it. After heavy work, restart once before use |
| Everything stopped midway | The free memory (MemAvailable) on some node fell below the "Stop engine if free memory drops below" setting (メモリ残量がこれを下回ったらエンジン停止; default 2 GB). Lower the KV or the number of concurrent inferences |
| A Pendant node broke | Put in a replacement node with the same wiring (connected to the same TP node), fix the topology, and make the expert part again |
| Inference seems stuck | Save the state with "Dump" on [ NODE ], and give it to the maker |
| The panel does not open | Check with `~/expertatlas/kimi31/bin/k31-install.sh status`. Restart it with `~/expertatlas/kimi31/bin/k31-install.sh launcher restart`. The log is `/run/k31/launcher.log` |

**Logs**: by default, logs are kept in memory (`/run/k31/<start time>/` on each node; lost at OS reboot). The "Logs" (ログ) setting can put them on disk as well.

    ~/expertatlas/kimi31/bin/k31ctl logs <node id>                  # list of the logs of that node's latest start
    ~/expertatlas/kimi31/bin/k31ctl logs <node id> engine           # the engine / pexd / front / launcher log

## 13. Command list (on the head)

| Command | What it does |
|---|---|
| `~/expertatlas/kimi31/bin/k31-install.sh status` | Version, launcher and registry state |
| `~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile <tp4\|tp8\|tp8-exl3-2\|tp8-pen4\|tp8-pen8> [--source-nodes "…"] [--on KEY=ID …] [--dry-run]`, `pull-weights --list` | Download the source weights from Hugging Face into `source/` on the storage nodes and check their SHA256. `--list` lists them, `--dry-run` only checks (§6) |
| `~/expertatlas/kimi31/bin/k31-install.sh topology-check` | Check the topology against the actual nodes |
| `~/expertatlas/kimi31/bin/k31-install.sh push <Version> [--nodes "ids …"]` | Distribute a Version to every node (or specified nodes) and verify it |
| `~/expertatlas/kimi31/bin/k31-install.sh upgrade <Version> [--restart] [--nodes "ids …"]` | Switch to a Version |
| `~/expertatlas/kimi31/bin/k31-install.sh rollback [--restart]` | Go back to the previous Version |
| `~/expertatlas/kimi31/bin/k31-install.sh launcher restart [<Version>]` | Restart the launcher |
| `~/expertatlas/kimi31/bin/k31-install.sh clockd install\|status\|remove` | Put on, look at or remove the idle GPU clock's daemon on every node (§11) |
| `~/expertatlas/kimi31/bin/k31-weights status` | List of source weights, parts and jobs |
| `~/expertatlas/kimi31/bin/k31-weights plan base,ne5,head6,dspark,experts --map standard-map` | Placement estimate (same as the screen) |
| `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map standard-map` | Make parts (same as the screen) |
| `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map pendant4-map --format exl3-3+mxfp4` | Make the parts for 3/4-bit mixing on 12 nodes (the EXL3 3bit and MXFP4 expert parts; makes the combination if it is not in the records) |
| `~/expertatlas/kimi31/bin/k31-weights combo list` | List of the expert combinations |
| `~/expertatlas/kimi31/bin/k31-weights place build <placement>`, `place check <placement>` | Make / check the placement's files on each node (also done automatically at start) |
| `~/expertatlas/kimi31/bin/k31-weights verify <part> [--quick]` | Re-read the files on each node and check their sha256 (--quick checks only names and sizes) |
| `~/expertatlas/kimi31/bin/k31-weights remove <part> --confirm <part>` | Move a part to the trash on each node |
| `~/expertatlas/kimi31/bin/k31-launch status` | Engine state, Version, and selected node & weight settings (same as `[ LAUNCH ]` and `[ NODE ]`) |
| `~/expertatlas/kimi31/bin/k31-launch dist-check` (alias `precheck`) | Run standalone the exact pre-launch check performed on `Start` (config, 128 GB RAM estimate, per-node link/GPU/RAM, and container/weight placement) |
| `~/expertatlas/kimi31/bin/k31-launch parts` | Parts (verified or not) and saved weight sets |
| `~/expertatlas/kimi31/bin/k31-launch choose [--tp 4\|8] --pendants <pen4\|all\|none\|id,…> --format <exl3-3+mxfp4\|exl3-3\|mxfp4\|exl3-3+arq\|exl3-2+arq\|exl3-2\|exl3-1+2+arq> [--non-expert bf16\|exl3-5] [--head bf16\|exl3-6] [--dspark 1\|0] [--spec-tree auto\|config\|on\|off] [--kv-size N] [--lanes 1..8] [--live-mix 1\|0]` | Select nodes to use and weight format (same as `[ LAUNCH ]`) |
| `~/expertatlas/kimi31/bin/k31-launch choose --experts <part\|only>` / `--combo <combination> [--placement <placement>\|none] [--mix <table>]` | Directly select a specific part, combination, placement, or allocation (`--set <name>` applies a saved set) |
| `~/expertatlas/kimi31/bin/k31-launch choose --usage <usage data\|none>` | Choose the usage data read at start (default `none`; `--learn` also accepted) |
| `~/expertatlas/kimi31/bin/k31-launch save <name>` | Save the current choice as a weight set (same as "Save as") |
| `~/expertatlas/kimi31/bin/k31-launch get [key …]`, `set key=value …` | View or change settings (the same checks as the Engine settings screen. Example: `set DCP=2`) |
| `~/expertatlas/kimi31/bin/k31-launch start [--check]` | Start, follow the stages, and wait until "Running" (no two-press step. `--check` runs the health check right after. If you stop watching with Ctrl-C, the start continues) |
| `~/expertatlas/kimi31/bin/k31-launch stop`, `restart [--check]` | Stop, restart |
| `~/expertatlas/kimi31/bin/k31-launch check` | Health check (one short inference) |
| `~/expertatlas/kimi31/bin/k31ctl check` | Pre-start check (every node and the parts) |
| `~/expertatlas/kimi31/bin/k31ctl nodes` | State of the containers on each node |
| `~/expertatlas/kimi31/bin/k31ctl down` | Stop the engine (same as "Stop" in the panel) |
| `~/expertatlas/kimi31/bin/k31ctl logs <node id> [engine\|pexd\|front\|launcher]` | Logs |

- `k31-weights make` takes about 20 minutes and does not return until it is done. Run it in tmux or with `nohup` so that it does not stop if ssh disconnects.
  You can see the progress with `k31-weights status` (the `job` line) in another terminal. When you make parts from the panel, you do not need to worry about this.

**HTTP that does the same as the panel** (what `k31-launch` calls; for use from other programs. On the head,
`curl http://127.0.0.1:8141/...`; for POST, add `-H 'Content-Type: application/json' -d '<body>'`):

| HTTP | Body | What it does |
|---|---|---|
| `GET /v1/launch/status` | | State (`state`: stopped / starting / running, `phase`: the start stage) |
| `POST /v1/launch/settings` | `{"values": {"PENDANTS": "12,13,14,15", "EXPERT_FMT": "exl3-3+mxfp4"}}` | Change launch settings (same checks as `[ LAUNCH ]` and Engine settings; see keys with `GET /v1/launch/settings`) |
| `POST /v1/launch/dist-check` | `{"force": true}` | Run the pre-launch check standalone (`ok`, `errors`, `memory`, `actions`, per-node `nodes`) |
| `POST /v1/launch/start` | `{}` | Start (no two-press step; auto-pushes/slices any missing container image or weights) |
| `POST /v1/launch/stop` | `{}` | Stop |
| `POST /v1/launch/inference-check` | `{}` | Health check. Get the result with `GET` on the same path |

## 14. Terms

| Term | Meaning |
|---|---|
| TP | The 8 nodes of the engine core (4 in TP4 standalone; tensor parallel). The rank-0 node is the head |
| head (node) | The TP rank-0 node. It also runs the front, the panel and the registry |
| Output layer (lm_head) | The last layer of the model. "head BF16 / EXL3 6bit" on the screen refers to this |
| Pendant | A node that computes only some of the experts. Connected directly to one TP node |
| expert / non-expert | The MoE experts (896 per layer), and everything else (attention, KDA, shared layers, and so on) |
| KDA | A linear attention used by some of the K3.1 layers |
| DSA | The index that selects which positions to read in a long context |
| KV | The memory that holds the context. More KV allows longer contexts and more concurrent inferences |
| DCP | A way of splitting the KV of a long context across the TP nodes |
| BF16 / MXFP4 / EXL3 | Number formats of the weights. BF16 is as in the source, MXFP4 is the 4bit format of the source experts, EXL3 is a quantization that makes the weights smaller (5bit, 6bit) |
| CX7 | The 200G network of DGX Spark (ConnectX-7) |
| GID | The index of an RDMA (RoCE v2) address |
| Front | The program that receives API requests (8131) |
| Launcher | The program that serves the panel and runs start, stop and part making (8141) |
| Test (smoke) | The short inference check at the end of start |
| Source weights | The weights obtained from Hugging Face or elsewhere, before cutting (`source/`) |
| Cutting | Taking each node's share from the source weights, putting it into the form the engine reads, and placing it on each node (§7). Done once before starting, and again when you change the configuration |
| Part | A set of weights cut and placed on each node (`weights/parts/`) |
| Weight set | The combination of parts chosen on the launch screen. It can be saved under a name |
| Map | The table of which experts go on TP and on which Pendant |
| Assignment id | The first 8 digits of the sha256 of the map's number of Pendants and its table of which expert goes where. It is part of an expert part's name |
| 3/4-bit mixing | In the 12-node configuration, reading each expert in either EXL3 3bit or MXFP4 (4bit), chosen per expert (§7) |
| Combination | The EXL3 3bit and MXFP4 expert parts of the same map, given a name (`weights/combos/`) |
| Table | In 3/4-bit mixing, the table of which experts are read in MXFP4 (`weights/mixes/`). The "Allocation" (割り当て) row on the launch screen (a different thing from the map's "assignment id") |
| Placement | Which experts are computed on TP and which on a Pendant, moved from the map (`weights/placements/`). The "Placement" (配置) row on the launch screen |
| Learning data | How many times each expert was used (`panel/usage/`). A start reads one; with this run's counts added it orders the ring and feeds "Expert optimization". Saved only by the panel's "Save learning data" |
| Version | The name of the program package (the image `k31:<Version>`). It contains no weights |
| DSpark | The small draft model. It speeds up generation with speculative decoding |
| Weight cycle | One pass of the computation through the whole model (92 layers). In one cycle, the main model checks the current token and DSpark's draft (up to 7) together, and advances at once by as many tokens as were correct. The "Speculative decoding (DSpark)" items in Engine settings are written in terms of this word |
| Copy drafts | When the answer writes out again text that is already in the conversation (a file or a document rewritten with a few changes), the draft is taken from where that text appeared, instead of DSpark's, and checked in the same weight cycle. On such requests a token takes 18–33 % less time; other requests are unchanged. Adding `K31_SV_COPY=0` to Engine settings' "Other environment variables" turns it off |

## 15. License

What Fiore-lab wrote (the engine k31 and the Pendant daemon pexd, the front, the panel, the launcher, the scripts, the weight tools,
`standard-map.bin`, `pendant4-map.bin`) is under the Apache License 2.0 (`LICENSE`, `NOTICE`). The font M PLUS 1 Code embedded in the panel is under the
SIL Open Font License 1.1, and llguidance (`bin/libllguidance.so`, the grammar engine of the structured output, which is
on by default) under the MIT License. The package holds no other third-party software: the runtime (NVIDIA's CUDA base
image, the CUDA runtime and cuBLAS, Ubuntu's packages, NCCL and the Python packages) and the registry image are fetched
from their publishers when you install, and their own licenses apply to you (`THIRD_PARTY_NOTICES.md` lists them).

The original model and all weights made from it (the parts, the non-expert EXL3 5bit, the expert EXL3 3bit) follow the Kimi K3.1-Pro License (Moonshot AI; `LICENSE` in the model's
folder). Copies must carry the copyright and license notices. A Model-as-a-Service business over US$20 million a year
needs an agreement with Moonshot AI, and products with over 100 million monthly users or over US$20 million a month must display "Kimi K3.1-Pro" (except internal use).
DSpark (Inferact) is under the same license (`LICENSE` in the DSpark folder).

Kimi is a trademark of Moonshot AI. NVIDIA, CUDA, DGX Spark and ConnectX are trademarks of NVIDIA Corporation. This
project is independent: it is not affiliated with, sponsored or endorsed by Moonshot AI, NVIDIA, Inferact or Red Hat. The
acknowledgments of the projects this one owes to are in `README.md` ("Acknowledgments").
