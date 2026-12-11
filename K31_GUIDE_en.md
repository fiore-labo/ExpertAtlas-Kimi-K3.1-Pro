# K3.1 package guide

This guide is translated from the Japanese guide (K31_GUIDE_ja.md); if they differ, the Japanese one is authoritative. The panel shows English with `?lang=en` (e.g. `http://<head>:8141/panel?lang=en`).

This is the package for running Kimi K3.1-Pro on 16 DGX Spark nodes (or 12). It is written so that someone who has just received it can go
through it in this order: prepare, install, get the weights ready, start, and use it through the API. Follow it from the top.

| Section | Contents | Rough time |
|---|---|---|
| 1 | What this is | |
| 2 | What you need (machines, cabling, software, disk) | |
| 3 | Preparation (all nodes) | 1–2 hours [est.] |
| 4 | Write the topology | 30 minutes [est.] |
| 5 | Install (bootstrap) | a few minutes to over 10 minutes [est.] |
| 6 | Getting the weights (what each configuration needs) | Download 1.56 TB (about 3.5 hours at 1 Gbps). 1.02 TB more for the 12-node configuration |
| 7 | What cutting is, why it is needed, and after cutting | |
| 8 | Cut the weights (the "Weights" screen; also by command; in order when storage is short) | about 20 minutes |
| 9 | Start (the "Inference" screen, or the command `k31-launch`) | about 3.5 minutes |
| 10 | Use (API) | |
| 11 | Daily operation | |
| 12 | Troubleshooting | |
| 13 | Command list | |
| 14 | Terms | |
| 15 | License | |

Estimated figures are marked [est.].

---

## 1. What this is

This runs Kimi K3.1-Pro (Moonshot AI; an MoE with 92 layers and 896 experts per layer; 1.56 TB as the original checkpoint)
on 16 DGX Spark nodes (NVIDIA GB10, 128 GB of unified memory per node), or on 12.

- **The 8 TP nodes**: the core of the engine. They hold the non-expert part (attention, KDA, and so on) split 8 ways, and also hold some of the experts.
  The rank-0 node is called the **head**. The head also runs the API front, the control panel (the launcher), and the image distributor (registry).
- **The 8 Pendant nodes** (4 in the 12-node configuration): they hold the rest of the experts and do only that computation. Each Pendant is connected by cable directly to one of the TP nodes
  (one Pendant per TP node).

**Getting it running takes 3 stages.**

1. Download the source weights to the head (§6).
2. **Before starting, cut the source weights into each node's share and put it on each node** (§7, §8). The engine cannot start from the source weights as they are.
   You do this stage only the first time and when you change the configuration (the number of Pendants, the nodes or the cables).
3. Start (§9). At each start, each node reads only its own share that you put on it.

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

- 16 DGX Spark nodes (12 for the 12-node configuration; GB10). Make one of them the head. The head needs about 1.71 TB free (about 1.75–2.85 TB in the 12-node configuration), so use a model with a 4 TB SSD ("Disk" below).
- **The 8 TP nodes**: connect one port of the CX7 to a 200G switch (communication between the TP nodes, NCCL).
- **The 8 Pendant nodes**: connect the other CX7 port directly to one of the TP nodes. One Pendant for each of the 8 TP nodes.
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
- python3. The head also needs PyYAML (`python3 -c 'import yaml'` must work) and zstd.
- The internet on the head (the install builds the runtime: Docker Hub, NVIDIA's CUDA repository, Ubuntu, PyPI; the
  weights come from Hugging Face). The package's only third-party parts are the panel's font and llguidance (MIT,
  `bin/libllguidance.so`, the grammar engine of the structured output, which is off by default), so the runtime comes
  from its publishers.
- A user with the same name and the same uid on every node. `sudo -n true` must work as that user (passwordless sudo. It is used to
  drop the page cache and to create `/run/k31`).
- Useful to have: `ib_write_bw` (perftest. Measures cable speed. Everything works without it).

### Disk

| Node | 16-node configuration | 12 nodes, 3/4-bit mixing | 12 nodes, EXL3 3bit only | Breakdown |
|---|---|---|---|---|
| head | about 1.71 TB | about 2.85 TB (about 1.75 TB if you cut in order) | about 2.7 TB (about 1.71 TB in order) | Source weights (original model 1.56 TB, DSpark 5 GB, non-expert EXL3 5bit 34 GB; the 12-node configuration adds the EXL3 3bit experts, 1.02 TB) + the head's own parts |
| Other TP nodes | about 110 GB | about 215 GB | about 110 GB | Parts (§7) |
| Pendant nodes | about 103 GB | about 255 GB | about 106 GB | Parts |

- The head needs about 1.71 TB (= 1.56 TiB). The T in `df -h` means TiB (1 TB = 0.91 TiB). For the head, aim for
  **1.7T or more** in the Avail column of `df -h` (a value with a little margin).
- The source weights go on the head only. The other nodes need nothing until you first make the parts.
- After cutting, you may delete the source weights (§7 "After cutting"). But you need them again when you change the configuration and cut again.
- In the 12-node configuration, you also put the EXL3 expert source (1.02 TB) on the head. Placed together with the original model, this gives
  the values above; if you place them one at a time and cut in order, it takes less (§8 "When storage is short").
- With 3/4-bit mixing, each node holds the expert parts in both EXL3 3bit and MXFP4. A start reads only the ones the table chooses.

## 3. Preparation (all nodes)

bootstrap only checks these; it does not fix them. If something is missing, it prints that node's name and the reason after `NG:`, and stops.

1. **Create the root on every node**. Use the same absolute path on every node (the default is `/home/<user>/kimi31`).

       mkdir -p ~/kimi31          # on all 16 nodes

2. **docker without sudo**: run `sudo usermod -aG docker <user>`, then log in again.
3. **Passwordless sudo**: `sudo -n true` must work (for example, `<user> ALL=(ALL) NOPASSWD: ALL` in `/etc/sudoers.d/`).
4. **ssh**: from the head, you must be able to log in to every node (the head itself too) with that user's key, without a password. Also,
   **log in once to each node at the management address (IP)** that you will write in the topology in §4, and confirm the fingerprint (it is then listed by IP in the head's `~/.ssh/known_hosts`).
   Records of logins by host name do not count.

       for a in <the 16 nodes' management addresses>; do ssh $a hostname; done  # on the head; at the first login to a node, check the fingerprint and answer yes

5. **CX7 addresses**: set the NCCL addresses (the 8 TP nodes) and the addresses at both ends of each Pendant cable beforehand, with netplan or similar.
   Use a separate network for each cable (in the sample, 10.2.<TP rank>.1 and .2). The parts are also distributed over these addresses.
6. **Ports**: keep 8131 (API), 8141 (panel) and 127.0.0.1:5000 (registry) free on the head. To use the idle GPU clock (§11), also
   8139 on every node (it takes requests from the head only).

## 4. Write the topology

The topology (`topology.yaml`) holds the fixed facts of the fleet (nodes, addresses, devices). Copy `topology.example.yaml` from the package and rewrite it.

    cp topology.example.yaml my-topology.yaml

Meaning of the entries (a sample with comments; the names and addresses are fictional):

```yaml
schema: 1                         # always 1
user: k31                         # the user name on every node
host_root: /home/k31/kimi31       # the root. An absolute path without ~ (the same as bootstrap's --root)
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

## 5. Install (bootstrap)

On the head, run it as the user from §3 (without sudo).

    sha256sum -c SHA256SUMS                       # every file must show OK (it fails if even one is missing)
    bash k31-bootstrap.sh k31-<Version>.files.tar.zst --topology my-topology.yaml      # if you changed the root, add --root <root>
    ~/kimi31/bin/k31-install.sh topology-check    # check the topology against the actual nodes

If you changed the root from `~/kimi31`, read every `~/kimi31` in this guide as your root (the commands in `<root>/bin/`
act on their own root).

What bootstrap does:

1. Assembles the image on the head: it builds the runtime (`k31-runtime:r3`) from its publishers (a few minutes; the
   internet is needed), puts the files over it as `k31:<Version>`, and checks each file against the sha256 in
   `MANIFEST.json` (`ASSEMBLED k31:<Version>`). The runtime is built once; later Versions reuse it.
2. Checks every node: docker, NVIDIA Container Toolkit, sudo, python3, the root, the uid. A node passes when it shows `ok`.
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

**A new install ends with the following 2 ERROR lines (exit code 1). This is normal** (because there are no parts yet):

    ERROR EXPERTS: expert の部品を選ぶ（起動画面）
    ERROR installed. Before the first start (normal on a new install): put the weights under …

(The first line means: choose the expert part (launch screen).)

If these 2 are the only ERRORs, it succeeded. For any other ERROR, fix the reason it gives, and run bootstrap again.
Running it again does not delete the keys, the settings or the weights.

**topology-check** checks each node's user, root, NCCL address, GID and cable addresses, and pings across the Pendant cables.
It passes if `TOPOLOGY OK` appears at the end. What `NG:` means:

| Output | Meaning |
|---|---|
| `NG:user` | The `user` in the topology differs from that node's user |
| `NG:no-<root>` | That node has no root (§3, item 1) |
| `NG:tp-addr-not-<address>` | The address in the topology is not on the NCCL network |
| `NG:gid-<number>-not-RoCEv2-IPv4` | That GID number is not RoCE v2 IPv4 (fix the number with the method in §4) |
| `NG:link-<address>-not-here` | The cable address is not on that node |
| `cable … NG:no-answer` | Ping does not reach the other end of the cable (check the wiring, the addresses and `peer`) |
| `NG:ssh`, `NG:no-answer` | Cannot ssh into that node |

To fix the topology after installing, edit `~/kimi31/conf/topology.yaml` directly and run topology-check again
(if you pass a different my-topology.yaml to bootstrap, it prints "is there and differs" and stops).

For the panel, open `http://<head management address>:8141/panel` in a browser. Use the switch at the top to choose the "Inference", "Links", "Weights"
and "Engine settings" screens. For English, use `http://<head>:8141/panel?lang=en`.

**The panel and the API have no authentication**. Use them only inside a trusted LAN, and do not expose them to the internet.

## 6. Getting the weights

**Weights each configuration needs**

| Weights | 16 nodes (TP 8 + Pendant 8, experts in MXFP4) | 12 nodes, 3/4-bit mixing (TP 8 + Pendant 4; recommended) | 12 nodes, EXL3 3bit only |
|---|---|---|---|
| Original model (1.56 TB) | Needed (the non-expert part, output layer, router, DSA and all the experts are cut from it) | Needed (the non-expert part, output layer, router, DSA and the MXFP4 experts are cut from it) | Needed (the non-expert part, output layer, router and DSA are cut from it; its experts are not used) |
| DSpark (5 GB) | Needed (not needed if you run without DSpark) | Same | Same |
| Non-expert EXL3 5bit (34 GB) | Optional (decode about 20 % faster; see "Non-expert: BF16 or EXL3 5bit" below) | Same | Same |
| EXL3 3bit experts (1.02 TB) | Not needed | Needed (Hugging Face [`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)) | Needed (the same) |
| Map | `standard-map.bin` (this package) | `pendant4-map.bin` (this package) | `pendant4-map.bin` (this package) |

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
      --local-dir ~/kimi31/source/original/Kimi-K3.1-Pro
    hf download Inferact/Kimi-K3.1-Pro-DSpark --revision e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f \
      --local-dir ~/kimi31/source/dspark/Kimi-K3.1-Pro-DSpark
    # non-expert EXL3 5bit (only if you use it): download to a separate place, verify, then move ne-exl3-v3 into the root
    hf download fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit --local-dir ~/k31-ne5
    (cd ~/k31-ne5 && sha256sum -c SHA256SUMS) && mv ~/k31-ne5/ne-exl3-v3 ~/kimi31/source/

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

**Place the maps** (in the package folder; you may place both):

    mkdir -p ~/kimi31/source/maps && cp standard-map.bin pendant4-map.bin ~/kimi31/source/maps/

**Additions for the 12-node configuration** (3/4-bit mixing, or all the experts in EXL3 3bit, running with 4 Pendants):

    # EXL3 3bit experts (1.02 TB): download to a separate place, verify, then move exl3-3-v3 into the root
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit --local-dir ~/k31-x3
    (cd ~/k31-x3 && sha256sum -c SHA256SUMS) && mv ~/k31-x3/exl3-3-v3 ~/kimi31/source/

- The location is `source/exl3-3-v3/` (1,472 files). The package has the list of names and sizes, so it is registered once you place it.
- Use the map `pendant4-map.bin` ("Place the maps" above).
- If you cannot place it on the head together with the original model, follow the order in §8 "When storage is short".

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
the background and registers them (about 1 minute after you place them, even without opening the panel). You can see the result in
① Weights and map files on the "Weights" screen, or with `~/kimi31/bin/k31-weights status` (if nothing is registered yet, status prints nothing).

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

## 8. Cut the weights (the "Weights" screen, [ WEIGHTS ])

Make, check and remove parts **only while the engine is stopped**. If the engine is running on any node, something is running on the GPU of any node,
or a node does not answer, the tool refuses (`the engine (or something on a GPU) runs, or a node does
not answer`). Use the 16 nodes for this purpose only, and do not run other GPU work at the same time. The tool that makes parts uses up to
96 GB of memory on the head. To make them by command without the panel, follow "Starting by command" in §9.

1. **① Weights and map files**: check that the 4 items you placed in §6 (3 if you did not download EXL3 5bit) are "Registered".
   Without EXL3 5bit, the rows for non-expert EXL3-5 and head EXL3-6 in ② show "(EXL3 not registered)" (（EXL3 が未登録）) and cannot be chosen.
2. **② Make weights for loading**: there is a row for each thing the engine reads (non-expert BF16 / EXL3-5, output layer BF16 / EXL3-6,
   DSA, DSpark, expert). Parts that do not exist yet have the "Make (part name)" (作る（部品名）) box checked. For the experts, choose the format (MXFP4) and
   the map (standard-map · Pendant 8). The first time, make everything you can choose.
   For 3/4-bit mixing on 12 nodes, choose the format "EXL3-3 + MXFP4" and the map pendant4-map. The two expert parts are made one after the other.
   If that combination is in the package's records (§7), it is used as it is. A combination that is not in the records can be made with
   "Make the combination" (組み合わせを作る) on the "Expert combinations" (expert の組み合わせ) card.
3. **Placement estimate**: a table shows the amount to place and the free space on each node. If a node does not have enough, it shows "Short of space" and you cannot start. Free up space on that node,
   then run the estimate again (parts that already exist are not counted).
4. **Start**: ③ Weight distribution shows the progress (stages: Weight check → non-expert → expert → Indexes → Check → Done (ウェイト確認 → non-expert → expert → インデックス作成 → チェック → 完了)).
   It sends about 1.6 TB to the 16 nodes and takes about 20 minutes (3/4-bit mixing on 12 nodes sends about 2.7 TB). If you "Pause" midway, you can continue later with "Resume". While parts are being made, the engine cannot be started.
   **For about the first 4 minutes, it stays at "non-expert 0/8", and the remaining time does not change**. During this time the head reads the original model's non-expert part (about 114 GB) in
   one pass and cuts it into the 8 ranks' shares. It has not stopped, so just wait (after that it moves on: 1/8, 2/8, …).
5. **④ Parts**: shows the parts you made, their state, and their size on each node. It has succeeded when all of them are "Checked" and "Selectable in the launch settings".
   The ones chosen in the current launch settings show "chosen".

Making parts does not change the launch settings. You choose which to use in §9.

### When storage is short (place the sources one at a time and cut in order)

Parts can be made separately per source. `base` and the like are made only from the original model; the EXL3 expert part is made only from the EXL3 source and the map.
So when you cannot place the sources on the head at the same time (about 2.7 TB for the 12-node configuration), place them one at a time and cut in order.

1. Place the original model and DSpark (and EXL3 5bit) (§6), and make the parts other than the experts.
   `~/kimi31/bin/k31-weights make base,ne5,head6,dspark` (`base,dspark` if you did not download EXL3 5bit).
   In the panel, uncheck the expert row in ② and make them.
   For 3/4-bit mixing, also make the MXFP4 expert part here
   (`~/kimi31/bin/k31-weights make experts --map pendant4-map --format mxfp4`).
2. With `~/kimi31/bin/k31-launch parts`, check that the parts you made are `verified`.
3. Delete the original model's folder `~/kimi31/source/original/Kimi-K3.1-Pro/`. You may also delete the DSpark and EXL3 5bit sources.
4. Place the EXL3 expert source and the map in `source/`, and once they are registered (`k31-weights status`), make the expert part.
   `~/kimi31/bin/k31-weights make experts --map pendant4-map --format exl3-3`
5. When it is done, you may also delete the EXL3 expert source (you need it again to cut again with a different map).
   The combination for 3/4-bit mixing is in the package's records, so once the two parts exist it can be used as it is (see `k31-launch parts`).

In this order, the free space the head needs is about 1.71 TB, at step 1, which needs the most (3/4-bit mixing needs more by the MXFP4 part: about 1.75 TB). In the 16-node configuration (the experts are also cut from the original model),
the whole original model is used, so about 1.71 TB is needed even in this order.

## 9. Start (the "Inference" screen)

On the "Inference" screen, in the "Weights" field of the [ LAUNCH ] card, decide the combination of parts to use (the weight set).

- **expert**: choose one of the checked expert parts (for example "MXFP4 · Pendant 8 · 58d9739e"). This decides how many Pendants are used and which nodes;
  the names of the nodes used appear below, like "Pendant 8: node-8 · …".
- **3/4-bit mixing on 12 nodes**: in the expert field, choose the combination ("EXL3-3/4 · Pendant 4"). If you choose `place-p4-25`
  (coding default) under it in **Placement** (配置), **Allocation** (割り当て) becomes that placement's table. If you choose no placement, the table is the
  combination's first one (coding default), and the experts are placed as the map says.
- **non-expert**: BF16 or EXL3 5bit. **head** (output layer): BF16 or EXL3 6bit. **DSpark**: on / off. Options without parts cannot be chosen.
  The new-install default is non-expert BF16, output layer BF16, DSpark on. If you have EXL3 5bit (ne-exl3-v3 downloaded from Hugging Face),
  setting non-expert to EXL3 5bit makes decode faster (the setting on the maker's fleet; for the difference, see §6
  "Non-expert: BF16 or EXL3 5bit").
- **Set**: you can save the current choice under a name ("Save as"). Choosing a saved set restores all 4 at once.
- If there is a reason it cannot start (a part is missing or broken, it does not match the topology, and so on), the reason appears in red and the start button cannot be pressed
  ("Start" on [ LAUNCH ] and on [ NODE ] turns gray. On [ NODE ], hover the mouse over the button to see the reason).

Other settings (context length, KV, the number of concurrent inferences, DCP, and so on) are changed on the "Engine settings" screen. The settings are stored in `<root>/conf/k31.conf`.
Only the launch screen and Engine settings write it (the weight tools do not). Do not edit it by hand.
If you do not use a browser, follow "Starting by command" at the end of this section.

Press "Start" ("Start" on [ LAUNCH ] and "Start" on [ NODE ] are the same). **The start and stop buttons take two presses**: one press changes the button
to a red "Start (confirm)" (起動する（確認）), so press it again within a few seconds (if you do not, it goes back and nothing happens).

The stages (Check → Caches → Pendant → Weights → DSpark → Front → Test (確認 → キャッシュ → Pendant → ウェイト → DSpark → 窓口 → 試し); in the logs and the HTTP `phase`: check, caches, pendant,
engine, drafter, front, smoke. The DSpark stage may finish inside the Weights stage and not appear) proceed, and in about 3.5 minutes
the [ NODE ] badge shows "Running".
When it shows "Running", it has succeeded.

Press "Health check" on [ NODE ] to run one short inference. If "Inference OK" appears within a few seconds, it passes (it disappears after 5 seconds; it is recorded as
`inference check: ok` in `/run/k31/launcher.log`). If not, "Inference not OK" and the reason stay until the next press.

### Starting by command (without the panel)

Everything from making the parts in §8 to starting can also be done with commands on the head alone. `k31-launch` calls the same HTTP as the panel, so the start checks,
the lock and the memory watch are the same as for a start from the panel (there is no two-press step). An example that starts with the new-install defaults (non-expert BF16,
output layer BF16, DSpark on):

    ~/kimi31/bin/k31-weights status                     # ① are the 4 source weights (3 without EXL3 5bit) registered?
    ~/kimi31/bin/k31-weights plan base,ne5,head6,dspark,experts --map standard-map     # ② placement estimate (space OK)
    nohup ~/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map standard-map > ~/k31-make.log 2>&1 &
    ~/kimi31/bin/k31-weights status                     # progress (the job line); it finishes in about 20 minutes
    ~/kimi31/bin/k31-launch parts                       # ④ are all the parts verified?
    ~/kimi31/bin/k31-launch choose --experts only       # choose the expert part to start with (the verified one, if there is exactly one)
    ~/kimi31/bin/k31-launch start --check               # start; follow the stages, wait until RUNNING (about 3.5 minutes), then run the health check
    ~/kimi31/bin/k31-launch status                      # running (ready)

- If you did not download EXL3 5bit, remove `ne5,head6` from the parts in `plan` and `make`.
- 3/4-bit mixing on 12 nodes (after you have placed and registered what §6 "Additions for the 12-node configuration" lists): `k31-weights plan base,ne5,head6,dspark,experts --map pendant4-map --format exl3-3+mxfp4`,
  then `make` with the same arguments (it makes the two expert parts, EXL3 3bit and MXFP4, one after the other). Choose with
  `k31-launch choose --combo combo-2980f3d5 --placement place-p4-25 --non-expert exl3-5`. `k31-launch parts` shows the combinations and placements,
  and `k31-launch status` the chosen table and placement.
- With all the experts in EXL3 3bit on 12 nodes: `k31-weights plan base,ne5,head6,dspark,experts --map pendant4-map --format exl3-3`,
  then `make` with the same arguments (with `--source exl3=<source name>` when there are 2 or more sources). The EXL3 expert source is read one file at a time.
  Choose with `k31-launch choose --experts experts-exl3-3-957a2cfd --non-expert exl3-5`. The number of Pendants is decided by that part's map.
- To use EXL3 5bit: `choose --experts only --non-expert exl3-5` (add `--head exl3-6` if the output layer is also EXL3 6bit).
- See the context length, KV, DCP and so on with `k31-launch get`, and change them like `k31-launch set CONTEXT_LENGTH=262144`
  (the same checks as on the Engine settings screen. Settings marked "From next start" take effect with `k31-launch restart`). A smaller DCP
  increases the KV on each node (with BF16, if you set DCP 2, also lower the KV size; §12 "Everything stopped midway").
- Stop with `k31-launch stop`, and restart with `k31-launch restart`. If you leave `start` with Ctrl-C, the start continues
  (check with `k31-launch status`).
- If there is a reason it cannot start, `start` prints `REFUSED <key>: <reason>` and does nothing (the same as the red text in the panel).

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
| `GET /v1/models` | The model name and the context length (`max_model_len`) |
| `GET /health` | 200 if it is connected to the engine, 503 if not. `structured` holds the state of the structured output, `clock` that of the GPU clock |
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

`presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logprobs`, `logit_bias`, `user` and the like are not read (sending them is not
an error). Images cannot be read (an image part only becomes the string `<|kimi_image_placeholder|>`).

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
| Left out, `"auto"` | The model decides | The same (not constrained. With the setting `STRUCTURED_AUTO=1`, the name and the arguments are constrained when it calls) |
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

**Turning it on**: it is off by default. Turn on "Structured output" (構造化出力; `STRUCTURED`) in Engine settings and restart (by command,
`k31-launch set STRUCTURED=1`, then `restart`). It can be used when `structured.state` in `curl http://<head>:8131/health` is `ready`.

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
  By command: `~/kimi31/bin/k31-launch stop`, `start`, `restart`.
- **Change settings**: the "Engine settings" screen. Items marked "From next start" (次の起動から) take effect after a restart.
- **Updating the Version (program)** (when a new Version appears in the GitHub releases; download and verify it as in §1, then on the head):

      ~/kimi31/bin/k31-install.sh assemble k31-<new Version>.files.tar.zst   # assemble it on the head
      ~/kimi31/bin/k31-install.sh push <new Version>              # distribute to every node and verify
      ~/kimi31/bin/k31-install.sh upgrade <new Version>           # replace the launcher (the engine at the next start; --restart restarts it now)
      ~/kimi31/bin/k31-install.sh rollback                     # go back to the previous Version (--restart can be added too)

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
- **Learning data** (how many times each expert was used): choose the one a start reads on the launch screen's "Learning data" (学習データ)
  row, one or none (default `seed-ops8`; on the command line `k31-launch choose --learn <name>`). The ring's order (使用順) and "Expert
  optimization" use the learning data read plus this run's counts. Nothing is saved when you stop. To keep them, "Save learning data"
  (学習データ保存) in [ BITS ] saves the learning data read plus this run's counts under a new name in `<root>/panel/usage/` (a name already
  there is not overwritten). "Reset" (リセット) in [ BITS ] starts the counts again from 0 without stopping the endpoint: "This run's
  counts only" (今回の回数だけ) keeps the learning data read, "Also drop the learning data" (学習データも外す) is the same as a start with
  none. No file is removed, but counts not saved cannot be brought back.
- **Structured output** (JSON schemas in `response_format`, forced tool calls) is off by default. To use it, turn on "Structured output"
  (構造化出力; `STRUCTURED`) in Engine settings and restart (by command, `k31-launch set STRUCTURED=1`, then `restart`).
  The forms it accepts and the ones it refuses are in §10 "Structured output".
- **The GPU clock while there is no inference**: after 30 seconds with no request and no exchange of experts, the front puts every
  node's GPU at 300 MHz. When the next request comes, it puts them back before the engine gets it (it waits for every node's
  answer: a few ms). On [ NODE ], a moon mark is shown before the name of a node whose GPU is at 300 MHz or below (also while the
  engine is stopped, if the GPU rests at a low clock).
  A small daemon (`k31_clockd`, a systemd service run as root) is put on every node once; each node's sudo must work without a
  password:

      ~/kimi31/bin/k31-install.sh clockd install      # on every node (--nodes "ids ..." for some)
      ~/kimi31/bin/k31-install.sh clockd status       # each node's state and clock
      ~/kimi31/bin/k31-install.sh clockd remove       # remove it (the clock back up, the files to each node's ~/trash/<date>/)

  The clock it goes back to is the node's `gpu-clock-cap.service` (`nvidia-smi -lgc low,high`) if there is one, else no lock
  (or give it, e.g. `--up 300,2200`). The daemon takes requests from the head only. If the GPU is used while the clock is down
  (another program, for example), the daemon puts it back by itself. A node without the daemon is left as it is. To stop
  using it, turn off "GPU clock with no inference" (`IDLE_CLOCK`) in Engine settings; the seconds before the clocks go down are
  `IDLE_CLOCK_S` (both from the next start).
  The daemon is a service apart from the engine: each node's systemd starts and stops it (it comes up with the node and is
  started again if it falls). "Clock control ● running nodes/all" under the [ NODE ] title shows how it is (also while the engine
  is stopped). The dot is green when it runs on every node, amber when a node's is stopped, not answering, missing or older, and
  grey when no node has it or it is off. A node with a problem gets a "!" before its name; its row's tooltip says why. "Older"
  means the node's `k31_clockd.py` differs from this Version's: an upgrade does not replace the daemon, so run
  `clockd install` again.
- **Remove a part** (not in the panel; stop the engine first): `~/kimi31/bin/k31-weights remove <part> --confirm <part>`.
  A part used in the current launch settings cannot be removed. Removed parts are only moved to `~/trash/<date>/` on each node, so delete that to free space.

## 12. Troubleshooting

| Problem | Where to look / what to do |
|---|---|
| The launch screen says "Part … is missing (make it on the weights screen)" (部品 … がない) or "Part … is not checked (…)" (チェック済みでない) | Check the parts' state in ④ on the "Weights" screen. If one is broken, make it again in ② (only missing or broken files are made again) |
| The launch screen says "rank r is …" (ランク r は …) or "the cable differs from topology.yaml" (ケーブルが topology.yaml と違う) | The nodes or cables differ from when the parts were made. Put them back, or make the parts again |
| ① shows "Does not match the list" | The copy is incomplete, or the Hugging Face revision is different (§6) |
| `ERROR no source for ne` from `k31-weights plan` or `make` | The EXL3 5bit source (`source/ne-exl3-v3/`) is not registered yet (§6). Download and place it, or make the parts without ne5 and head6 |
| `NOTE free memory in blocks of 2 MB or more: … %` in the start log | Information shown every time: the share of each node's free memory that is in blocks of 2 MB or more. If it is below 50 % on a TP node, the line in the next row appears |
| `NOTE memory in small pieces on …` in the start log | That node's memory is fragmented, and reading long prompts is about 20 % slower. Rebooting that node (OS) fixes it. After heavy work, restart once before use |
| Everything stopped midway | The free memory (MemAvailable) on some node fell below the "Min free memory" setting (止める空きメモリ; default 2 GB). Lower the KV or the number of concurrent inferences |
| A Pendant node broke | Put in a replacement node with the same wiring (connected to the same TP node), fix the topology, and make the expert part again |
| Inference seems stuck | Save the state with "Dump" on [ NODE ], and give it to the maker |
| The panel does not open | Check with `~/kimi31/bin/k31-install.sh status`. Restart it with `~/kimi31/bin/k31-install.sh launcher restart`. The log is `/run/k31/launcher.log` |

**Logs**: by default, logs are kept in memory (`/run/k31/<start time>/` on each node; lost at OS reboot). The "Logs" (ログ) setting can put them on disk as well.

    ~/kimi31/bin/k31ctl logs <node id>                  # list of the logs of that node's latest start
    ~/kimi31/bin/k31ctl logs <node id> engine           # the engine / pexd / front / launcher log

## 13. Command list (on the head)

| Command | What it does |
|---|---|
| `~/kimi31/bin/k31-install.sh status` | Version, launcher and registry state |
| `~/kimi31/bin/k31-install.sh topology-check` | Check the topology against the actual nodes |
| `~/kimi31/bin/k31-install.sh push <Version> [--nodes "ids …"]` | Distribute a Version to every node (or specified nodes) and verify it |
| `~/kimi31/bin/k31-install.sh upgrade <Version> [--restart] [--nodes "ids …"]` | Switch to a Version |
| `~/kimi31/bin/k31-install.sh rollback [--restart]` | Go back to the previous Version |
| `~/kimi31/bin/k31-install.sh launcher restart [<Version>]` | Restart the launcher |
| `~/kimi31/bin/k31-install.sh clockd install\|status\|remove` | Put on, look at or remove the idle GPU clock's daemon on every node (§11) |
| `~/kimi31/bin/k31-weights status` | List of source weights, parts and jobs |
| `~/kimi31/bin/k31-weights plan base,ne5,head6,dspark,experts --map standard-map` | Placement estimate (same as the screen) |
| `~/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map standard-map` | Make parts (same as the screen) |
| `~/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map pendant4-map --format exl3-3+mxfp4` | Make the parts for 3/4-bit mixing on 12 nodes (the EXL3 3bit and MXFP4 expert parts; makes the combination if it is not in the records) |
| `~/kimi31/bin/k31-weights combo list` | List of the expert combinations |
| `~/kimi31/bin/k31-weights place build <placement>`, `place check <placement>` | Make / check the placement's files on each node (also done automatically at start) |
| `~/kimi31/bin/k31-weights verify <part> [--quick]` | Re-read the files on each node and check their sha256 (--quick checks only names and sizes) |
| `~/kimi31/bin/k31-weights remove <part> --confirm <part>` | Move a part to the trash on each node |
| `~/kimi31/bin/k31-launch status` | Engine state, Version, weight set, and the reasons it cannot start (same as [ LAUNCH ] and [ NODE ] in the panel) |
| `~/kimi31/bin/k31-launch parts` | Parts (verified or not) and saved weight sets |
| `~/kimi31/bin/k31-launch choose --experts <part\|only> [--non-expert bf16\|exl3-5] [--head bf16\|exl3-6] [--dspark 1\|0]` | Choose the weights to use for start (same as "Weights" in [ LAUNCH ]. only means the verified expert part when there is exactly one. `--set <name>` chooses a saved set) |
| `~/kimi31/bin/k31-launch choose --combo <combination> [--placement <placement>\|none] [--mix <table>]` | Choose 3/4-bit mixing (same as the combination, Placement and Allocation on the launch screen; with a placement, that placement's table) |
| `~/kimi31/bin/k31-launch choose --learn <learning data\|none>` | Choose the learning data a start reads (same as "Learning data" on the launch screen; none: none) |
| `~/kimi31/bin/k31-launch save <name>` | Save the current choice as a weight set (same as "Save as") |
| `~/kimi31/bin/k31-launch get [key …]`, `set key=value …` | View or change settings (the same checks as the Engine settings screen. Example: `set DCP=2`) |
| `~/kimi31/bin/k31-launch start [--check]` | Start, follow the stages, and wait until "Running" (no two-press step. `--check` runs the health check right after. If you stop watching with Ctrl-C, the start continues) |
| `~/kimi31/bin/k31-launch stop`, `restart [--check]` | Stop, restart |
| `~/kimi31/bin/k31-launch check` | Health check (one short inference) |
| `~/kimi31/bin/k31ctl check` | Pre-start check (every node and the parts) |
| `~/kimi31/bin/k31ctl nodes` | State of the containers on each node |
| `~/kimi31/bin/k31ctl down` | Stop the engine (same as "Stop" in the panel) |
| `~/kimi31/bin/k31ctl logs <node id> [engine\|pexd\|front\|launcher]` | Logs |

- `k31-weights make` takes about 20 minutes and does not return until it is done. Run it in tmux or with `nohup` so that it does not stop if ssh disconnects.
  You can see the progress with `k31-weights status` (the `job` line) in another terminal. When you make parts from the panel, you do not need to worry about this.

**HTTP that does the same as the panel** (what `k31-launch` calls; for use from other programs. On the head,
`curl http://127.0.0.1:8141/...`; for POST, add `-H 'Content-Type: application/json' -d '<body>'`):

| HTTP | Body | What it does |
|---|---|---|
| `GET /v1/launch/status` | | State (`state`: stopped / starting / running, `phase`: the start stage) |
| `POST /v1/launch/settings` | `{"values": {"EXPERTS": "experts-mxfp4-58d9739e"}}` | Change the launch settings (it goes through the same checks as the launch screen and Engine settings. See the keys with `GET /v1/launch/settings`) |
| `POST /v1/launch/start` | `{}` | Start (no two-press step as in the panel) |
| `POST /v1/launch/stop` | `{}` | Stop |
| `POST /v1/launch/inference-check` | `{}` | Health check. Get the result with `GET` on the same path |

## 14. Terms

| Term | Meaning |
|---|---|
| TP | The 8 nodes of the engine core (tensor parallel). The rank-0 node is the head |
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
off by default) under the MIT License. The package holds no other third-party software: the runtime (NVIDIA's CUDA base
image, the CUDA runtime and cuBLAS, Ubuntu's packages, NCCL and the Python packages) and the registry image are fetched
from their publishers when you install, and their own licenses apply to you (`THIRD_PARTY_NOTICES.md` lists them).

The original model and all weights made from it (the parts, the non-expert EXL3 5bit, the expert EXL3 3bit) follow the Kimi K3.1-Pro License (Moonshot AI; `LICENSE` in the model's
folder). Copies must carry the copyright and license notices. A Model-as-a-Service business over US$20 million a year
needs an agreement with Moonshot AI, and products with over 100 million monthly users or over US$20 million a month must display "Kimi K3.1-Pro" (except internal use).
DSpark (Inferact) is under the same license (`LICENSE` in the DSpark folder).

Kimi is a trademark of Moonshot AI. NVIDIA, CUDA, DGX Spark and ConnectX are trademarks of NVIDIA Corporation. This
project is independent: it is not affiliated with, sponsored or endorsed by Moonshot AI, NVIDIA, Inferact or Red Hat. The
acknowledgments of the projects this one owes to are in `README.md` ("Acknowledgments").
