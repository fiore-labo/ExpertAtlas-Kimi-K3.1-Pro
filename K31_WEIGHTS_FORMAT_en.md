# The format of the weight parts

This document is translated from the Japanese one (`K31_WEIGHTS_FORMAT_ja.md`); if they differ, the Japanese one is authoritative.

This document describes what is in the **parts** that the weights tool of Expert Atlas Kimi K3.1-Pro (`k31-weights`, the "Weights" screen
in the panel) makes, and what the engine requires at start. Use it when you make parts without the tool, when you check parts you made,
and when you fit a configuration the tool does not support (for example, 6 Pendants). It goes down to the numbers and the order of the
bytes, so that a person can read it, or give it to an AI for help.

- How to use it (getting the source weights, cutting with the tool, starting) is in §6–§9 of the guide (`K31_GUIDE_en.md`). This document
  is about the forms underneath.
- The tool's source code is in `k31/tools/` inside the release's `k31-<Version>.files.tar.zst`. When this document and the source code
  differ, the source code of that Version is right.

  | Source code | Contents |
  |---|---|
  | `tools/weights/k31_weights.py` | Registering sources; making, sending, checking and removing parts; the records (catalog) |
  | `tools/weights/tp8_reslice.py` | Cuts the non-expert BF16 (`base`) into the 8 TP ranks |
  | `tools/weights/tp8_reslice_ne_exl3.py` | Cuts the non-expert EXL3 5bit (`ne5`) and the output layer EXL3 6bit (`head6`) |
  | `tools/weights/tp8_dsa_indexer.py` | The DSA (the index for long context) files |
  | `tools/weights/latup_bf16.py`, `tp8_latup_all.py` | The latent up of all ranks |
  | `tools/weights/mx4_pack.py` | Cuts and reorders the MXFP4 experts |
  | `tools/weights/x3_pack.py` | Cuts the EXL3 3bit experts |
  | `tools/weights/k31_wrecv.py` | Receives on each node, checks the sha256, and puts the files in place |
  | `tools/k31_mix.py`, `tools/k31_place.py` | Combinations and tables; placements |
  | `tools/k31ctl.sh`, `tools/k31_launcher.py` | Connect the parts to the engine at start |

- The engine (`bin/k31`) and the Pendant daemon (`bin/pexd`) come as binaries only. How they read is written in §3 and §10 of this document.
- This document keeps these 2 apart:
  - **What the engine requires**: if you do not keep to it, it does not start, or the answers break.
  - **The tool's rules**: the form the tool makes. The engine does not look at it, so you may change it when you make parts by hand.
- The maker has not tested parts made by hand. If they come out as the same bytes as what the tool makes, they work the same.

## 1. Numbers and names

| Item | Value |
|---|---|
| Layers | 93 (layer 0 is a dense MLP, layers 1–92 are MoE) |
| expert | 896 per layer, 92 × 896 = 82,432 in all |
| hidden | 7,168 |
| latent (the width of an expert's input and output) | 3,584 |
| An expert's intermediate width | 3,072 (384 per rank with TP 8) |
| experts a token chooses | 16 |
| attention heads | 96 (12 per rank). Layer L is MLA when `L == 92` or `L % 4 == 3` (24 layers); the others are KDA (69 layers, including layer 0) |
| Vocabulary | 163,840 (20,480 per rank) |
| TP | 8 ranks (fixed) |
| Pendant | 1–8 nodes (one per cable) |

- The tensor names are as in the original model: `language_model.model.layers.<L>.…`. The experts are
  `language_model.model.layers.<L>.block_sparse_moe.experts.<e>.{w1,w2,w3}.…` (w1 = gate, w3 = up, w2 = down).
- A matrix W is written [output N][input K] (the same orientation as a torch weight). Only EXL3 uses the exllamav3 orientation [k = input, n = output].

## 2. The overall flow

    source (the head's source/) ── cut ──▶ parts (each node's weights/parts/<part>/)
                                           record (the head's weights/catalog/<part>.json)
                                                    │
                         start: k31ctl.sh connects the parts to the containers; the engine (TP) and pexd (Pendant) read them

### 2.1 Where the sources go, and registering them

Put them in `source/` in the root (default `~/expertatlas/kimi31`).

| Source | Location | Contents |
|---|---|---|
| The original model (Hugging Face `moonshotai/Kimi-K3.1-Pro`) | `source/original/Kimi-K3.1-Pro/` | 111 files, 1,561,355,965,369 bytes |
| DSpark | `source/dspark/Kimi-K3.1-Pro-DSpark/` | 5 files (`config.json`, `model.safetensors`, and so on) |
| non-expert EXL3 5bit (`fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`) | `source/ne-exl3-v3/` | `ne-exl3-K5-L00..92.safetensors` and `.json`, `ne-exl3-K6-head.{safetensors,json}` |
| expert EXL3 3bit (`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`) | `source/exl3-3-v3/` | `experts-L01..92.rank0..7.safetensors` and `.json` (1,472 files) |
| Maps | `source/maps/*.bin` | §5 |

- The tool looks at the folders under `source/` (up to 2 levels down). If the names and sizes of the files are the same as in a list in the
  package (`tools/weights/sources/*.json`), it registers the folder under that list's name (it does not read the contents, and uses the
  sha256 in the list). A folder at a list's location (`default_path`) that does not match the list is not registered (it is only shown as
  mismatch). Other folders that are in no list are registered as a new source once they have not changed for 5 minutes, but the sha256 is
  taken only for the files that are sent as they are (the original model's small files, DSpark, maps). An EXL3 expert source you made
  yourself needs the sha256 before parts can be made from it, so register it with `k31-weights source add <name> <path>` (this reads everything).
- A list's `list_sha256` is the sha256 of the string that `json.dumps(…, sort_keys=True, separators=(",", ":"))` makes of `files`
  (`[[path, size, sha256], …]`).
- When parts are made, every file of the sources used must still have the size and modification time it had when it was registered
  (files that are not read, for example the image part of the original model, must also all be there).

### 2.2 Ranks and nodes

- TP rank r is the r-th node (counting from 0) in `roles.tp_nodes` of `topology.yaml` (if it is not written: the head, then the nodes that have `tp:`, in
  file order). The 8 nodes must all be different, and **the head must be rank 0**.
- Pendant slot p is the Pendant node connected by `link.peer` to the TP node of the rank `home[p]` of the map (§5). There is one
  Pendant per cable.
- Parts are tied to this mapping. The contents of a part's folder differ from rank to rank, and the record's `placement` names the nodes.
  Only some file names contain the rank (`*.tp<r>.*`, `index.tp<r>.*`. The experts' TP files `expertsmx/…` and `experts3/…` do not,
  but their contents are rank r's slices).
- If you swap nodes, `remove` the parts and make them again. The tool's `make` says "nothing to make" when all the checked parts are
  there, and stops when only some are, so `remove` first. To fix it by hand, move the part folders node by node, rewrite the record's
  `placement` and `nodes`, and `verify` (if the record is not fixed, the check before start stops with `rank r is on …`).

### 2.3 Parts and records

- Each node holds only its own share, in `<root>/weights/parts/<part>/`. The part names are `base`, `ne5`, `head6`, `dspark` and
  `experts-<format>-<aid>` (§5). `base`, `ne5`, `head6` and `dspark` are put only on the 8 TP nodes, not on the Pendants.
- The record is only on the head, in `<root>/weights/catalog/<part>.json` (the nodes have no list or marker files).

  | Field | Contents |
  |---|---|
  | `schema` | 1 |
  | `name`, `kind` | The part's name and kind (`base`, `ne5`, `head6`, `dspark`, `experts`) |
  | `format` | `bf16`, `exl3-5`, `exl3-6`, `dspark`, `mxfp4`, `exl3-3`, and so on |
  | `map`, `layers` | Expert parts only. `map` = `{aid, sha256 (of the whole file), n_pex, home, source}`, `layers` = `"1-92"` |
  | `state` | `making` → `made` or `broken` → `verified` |
  | `placement` | `{node name: {"role": "tp", "rank": r, "id": …} or {"role": "pendant", "slot": p, "tp_peer": …, "id": …}}` |
  | `nodes` | `{node name: {"id", "files": [[path in the part, size, sha256], …], "bytes", "verify", "verified_unix", "bad", "verify_kind"}}` (`verify` and after are the results of the check) |
  | `label` | The display name of an expert part (1–64 characters; may be absent) |
  | `sources`, `recipe`, `made_by`, `made_unix`, `job` | The sources it was made from (`name@list_sha256`), a mark of the code that cut it, the Version, the time, the job's number (for reading only) |

- Each node checks the sha256 of the files as it receives them. When making is done, each node's folder is compared with the record by
  names and sizes, and if everything matches, the part becomes `verified`. With `k31-weights verify <part>`, each node reads the files
  again and compares the sha256.
- Only `verified` parts can be used to start. Before start, `k31_weights.py check` compares the record's `placement` with the current
  topology, and the names and sizes of the files on each node.

### 2.4 Connecting at start

- TP nodes: everything directly inside the chosen parts' folders (the children) is connected read-only at `/w/tp8/<child>` (except
  an expert part's `map.bin` and `pex/`). Children of different parts must not have the same name. The engine root is `--tp8 /w/tp8`.
- The front (API) reads `base/model/` as `/w/model` (the tokenizer and the chat format). The engine does not read it.
- The switches for the engine are decided by the chosen parts.

  | Chosen | Switches |
  |---|---|
  | non-expert BF16 / EXL3 5bit | `K31_NE=bf16 K31_NE_P12=1` / `K31_NE=k5` |
  | output layer BF16 / EXL3 6bit | `K31_HEAD=bf16` / `K31_HEAD=k6` |
  | expert MXFP4 / EXL3 3bit | `K31_XMX=1` / `K31_X3=1` |
  | Pendants used | `K31_PEX=<map> K31_PEX_LINK=p:dev:ip:port,…`, and `K31_PEX_DROP=1` on TP |
  | 3/4-bit mixing | `K31_X3=1` and `K31_XMIX=<the table's .u8>` (§8) |

  **If `K31_NE` and `K31_HEAD` are not written, the engine goes to read EXL3 (5bit, 6bit).** When you start by hand with `base` only,
  add `K31_NE=bf16 K31_HEAD=bf16`.
- Pendant nodes: `pexd --pex <p> --map <map> --dir <expert part>/pex --mmax <M> --link dev:ip:port`. Mixing adds
  `K31_PEX_DIR2=<MXFP4 part>/pex` and `K31_XMIX`; a placement adds `K31_PEX_DIR3=<placement>/pex`.

## 3. Rules common to all files

The part files are safetensors (the first 8 bytes are the header length in little endian, then the JSON header, then the data).

**What the engine requires**:

- The engine opens only the **indexes** with fixed names (`index.*.json`). It finds the tensors by following the index's `weight_map`
  (`{tensor name: path from the engine root}`). It does not read the index's fields other than `weight_map`, nor the safetensors `__metadata__`.
- Which file holds which tensors, and the names of the files in the subfolders, are up to you (as long as the index points to them). But
  the names of the Pendant files are fixed (§6, §7).
- It checks only the names, dtype and shape. It does not look at the sha256. It does not look at the rank either, so **it silently reads
  another rank's file if the shapes match**.
- The data is put on the GPU keeping, for each tensor, the remainder of its "position from the start of the data section" divided by 256.
  So each tensor's position (`data_offsets[0]`) must be a multiple of: 4 for EXL3 `trellis`, `suh` and `svh`; 16 for MXFP4 experts; 16
  for the DSA index matrices (`indexer.wk` is in `base`). The tool puts EXL3, MXFP4 and DSA at multiples of 64 or 256. When you make
  them by hand, multiples of 256 are also recommended.
- Files with a header over 1 GiB are not read. In that case, and when the header is cut off midway or a tensor's entry has no `dtype`,
  `shape` or `data_offsets`, **it may exit without a message**.

**The tool's rules** (the engine does not look): start the data section at a multiple of 4096 in the file (DSA, `ne5`, `head6` and expert
files; `ne-even` and `latup-all` only pad the header to a multiple of 8, `latup-bf16` to 64), write marks in `__metadata__`, the extra
`.sha256` files, `.sha256.json`.

## 4. The non-expert parts

### 4.1 `base` (non-expert BF16, as in the source)

The contents of `base/` on the TP node of rank t:

| Path | Contents |
|---|---|
| `ne-even/ne.tp<t>.p00..p03.safetensors` | Rank t's share of all the non-expert tensors (2,580) |
| `index.tp<t>.even.json` | Their index (2,580 in `weight_map`) |
| `dsa/dsa-indexer.tp<t>.safetensors`, `index.tp<t>.dsa.json` | DSA (§4.2) |
| `latup-bf16/latup.tp0..7.safetensors`, `index.latup.bf16.json` | The latent up of all ranks (§4.3) |
| `model/` | The original model's top-level files that do not start with `model-` (`config.json`, `tiktoken.model`, `encoding_k3.py`, `model.safetensors.index.json`, and so on). The front reads them |

From the `weight_map` of the original model's `model.safetensors.index.json`, take the keys that start with `language_model.` and do not
contain `.block_sparse_moe.experts.` (2,580), and cut each one by the rules below. The name and dtype stay as in the source; the bytes of
the cut part are laid out in C order.

| Tensor (for a layer's, after `layers.<L>.`) | Source shape | Rank t's share |
|---|---|---|
| `model.embed_tokens.weight`, `lm_head.weight` | [163840, 7168] | 20,480 rows from row 20480t |
| Norms (`input_layernorm`, `post_attention_layernorm`, `*_res_norm`, `*_res_proj`, `model.norm`, `model.output_attn_res_{norm,proj}`) | — | All |
| KDA `self_attn.{q,k,v,g}_proj.weight` | [12288, 7168] | 1,536 rows from row 1536t |
| KDA `self_attn.f_b_proj.weight` | [12288, 128] | 1,536 rows from row 1536t |
| KDA `self_attn.b_proj.weight` | [96, 7168] | 12 rows from row 12t |
| KDA `self_attn.{q,k,v}_conv1d.weight` | [12288, 1, 4] | 1,536 rows from row 1536t |
| KDA `self_attn.o_proj.weight` | [7168, 12288] | 1,536 columns from column 1536t |
| KDA `self_attn.dt_bias` | [12288] | 1,536 values from 1536t |
| KDA `self_attn.f_a_proj.weight`, `self_attn.A_log`, `self_attn.o_norm.weight` | — | All (`A_log` is a [128] of the 96 heads' values and 32 zeros. The engine takes its own 12 heads) |
| MLA `self_attn.q_a_proj.weight`, `q_a_layernorm`, `kv_a_proj_with_mqa`, `kv_a_layernorm` | — | All |
| MLA `self_attn.q_b_proj.weight` | [18432, 1536] | 2,304 rows from row 2304t (12 heads × 192) |
| MLA `self_attn.kv_b_proj.weight` | [24576, 512] | 3,072 rows from row 3072t (12 heads × 256) |
| MLA `self_attn.{g,o}_proj.weight` | Same as KDA | Same as KDA |
| MLA `self_attn.indexer.wq_b.weight` | [4096, 1536] | 512 rows from row 512t (replaced by the whole one in the DSA file of §4.2) |
| MLA `self_attn.indexer.weights_proj.weight` | [32, 7168] | 4 rows from row 4t (the same) |
| MLA `self_attn.indexer.wk.weight`, `indexer.k_norm.{weight,bias}` | — | All |
| MoE `block_sparse_moe.gate.weight` (router) | [896, 7168] | 112 rows from row 112t |
| MoE `block_sparse_moe.gate.e_score_correction_bias`, `routed_expert_norm.weight` | — | All |
| MoE `block_sparse_moe.routed_expert_down_proj.weight` (latent down) | [3584, 7168] | 448 rows from row 448t |
| MoE `block_sparse_moe.routed_expert_up_proj.weight` (latent up) | [7168, 3584] | 896 rows from row 896t |
| MoE `block_sparse_moe.shared_experts.{gate,up}_proj.weight` | [6144, 7168] | 768 rows from row 768t |
| MoE `block_sparse_moe.shared_experts.down_proj.weight` | [7168, 6144] | 768 columns from column 768t |
| Layer 0 `mlp.{gate,up}_proj.weight` | [33792, 7168] | 4,224 rows from row 4224t |
| Layer 0 `mlp.down_proj.weight` | [7168, 33792] | 4,224 columns from column 4224t |

- The tool (`ne_rule` in `tp8_reslice.py`) stops at a name that is not in this table.
- The files are split every 4 GB (`p00`–`p03`). The header is padded with spaces to a multiple of 8, and the data is packed without gaps.
  `__metadata__` is `{tp_rank, tp_world: 8, latent_split: "even", format: "pt", note}`.
- Index `index.tp<t>.even.json` = `{"metadata": {…}, "weight_map": {key: "ne-even/<file>"}}`.

### 4.2 DSA (`base/dsa/`)

The index for long context (DSA) uses all 32 index heads on every rank. So a file is put in place that holds, whole and as in the source,
the `self_attn.indexer.wq_b.weight` [4096, 1536] and `self_attn.indexer.weights_proj.weight` [32, 7168] of the 24 MLA layers (BF16, 48 tensors).

- `dsa/dsa-indexer.tp<t>.safetensors`: wq_b, weights_proj, in layer order. Each tensor's position is a multiple of 256; the data section
  starts at 4096 in the file. The rank is not written in `__metadata__`, so **the bytes are the same on all ranks, even though the name has `tp<t>`**.
- `index.tp<t>.dsa.json` = `{"metadata": {…}, "weight_map": {48 keys: "dsa/dsa-indexer.tp<t>.safetensors"}}`.
- With a setting where the context is over 2,048 (every ordinary start), the engine removes these 48 from the `base` index and replaces
  them with the whole ones in this file. Without it, the engine stops with `model: cannot read <engine root>/index.tp<r>.dsa.json`.

### 4.3 The latent up of all ranks (`base/latup-bf16/`, `ne5/latup-all/`)

When reading a long prompt (sequence parallel), each rank applies the whole latent up to its own rows. So the latent up of all 8 ranks is
put on every rank. The files are the same on all ranks.

- BF16 (`base`): `latup-bf16/latup.tp<s>.safetensors` (s = 0..7) holds rank s's `…routed_expert_up_proj.weight` [896, 3584] BF16 of the 92
  layers, with `@tp<s>` added to the names (the data section starts at a multiple of 64). Index `index.latup.bf16.json` =
  `{"metadata": {…}, "weight_map": {"<key>@tp<s>": "latup-bf16/latup.tp<s>.safetensors"}}`.
- EXL3 5bit (`ne5`): `latup-all/latup.tp<s>.safetensors` holds rank s's `…routed_expert_up_proj.{trellis,suh,svh}` (no `mcg`), with
  `@tp<s>` added. Index `index.latup.json`.
- It starts without them (reading takes a slower path). But **if some ranks have them and some do not, it does not start**
  (`eng_init: the ranks differ in their latent-up slices of all ranks`).

### 4.4 `ne5` (non-expert EXL3 5bit)

The source is `source/ne-exl3-v3/ne-exl3-K5-L00..92.safetensors` (93 files; exllamav3 1.6.6, codebook mcg). One matrix is 4 tensors
(`<matrix>` = `language_model.model.layers.<L>.<module>`).

| Tensor | dtype, shape | Meaning |
|---|---|---|
| `<matrix>.trellis` | I16 [k/16, n/16, 16·K] (the last is 80 when K = 5) | The codes of each 16×16 tile |
| `<matrix>.suh` | F16 [k] | Signs and magnitudes on the input side |
| `<matrix>.svh` | F16 [n] | Signs and magnitudes on the output side |
| `<matrix>.mcg` | I32 [] (scalar) | The codebook's mark. The engine does not read it |

W [k, n] = diag(suh) · H · Ŵ · H · diag(svh) (H is block diagonal, made of 128×128 Hadamard blocks).

880 matrices are made EXL3 (the engine checks this number).

- Layer 0: `self_attn.{q,k,v,g,o}_proj`, `mlp.{gate,up,down}_proj`
- KDA layers: `self_attn.{q,k,v,g,o}_proj` and the 5 MoE matrices
- MLA layers: `self_attn.{q_b,g,o}_proj` and the 5 MoE matrices (`q_a`, `kv_a` and `kv_b` stay BF16 in `base`)
- The 5 MoE matrices: `block_sparse_moe.shared_experts.{gate,up,down}_proj`, `block_sparse_moe.routed_expert_{up,down}_proj`

They are cut in the same directions as in the table of §4.1. The matrices are not quantized again; only their bytes are cut out.

| Cut in §4.1 | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| Rows (output) a to b | `[:, a/16 : b/16, :]` | All | `[a : b]` | As is |
| Columns (input) a to b | `[a/16 : b/16, :, :]` | `[a : b]` | All | As is |

- a and b must be multiples of 128 (so as not to split a Hadamard block).
- **Only latent down is cut differently**. 448 is not a multiple of 128, so ranks 0–3 get 512 rows and ranks 4–7 get 384 rows (starting at
  0, 512, 1024, 1536, 2048, 2432, 2816, 3200). The engine decides the same split from `K31_NE` (448 each for BF16).
- Files `ne-exl3-K5/ne-exl3-K5.tp<t>.p00..p02.safetensors` (past 2 GB, the next file starts at a layer boundary), index `index.tp<t>.exl3-K5.json`.
  For a matrix whose `<matrix>.trellis` is in the index, the engine does not read `<matrix>.weight` from `base`.
- `ne5` also holds the `latup-all/` and `index.latup.json` of §4.3.

### 4.5 `head6` (output layer EXL3 6bit)

The source is `language_model.lm_head.{trellis,suh,svh,mcg}` in `source/ne-exl3-v3/ne-exl3-K6-head.safetensors` (k = 7168, n = 163840). It
is cut by vocabulary rows: `trellis[:, 1280t : 1280t + 1280, :]` ([448, 1280, 96]), `svh[20480t : 20480t + 20480]`, and all of `suh` and `mcg`.

- File `head-exl3-K6/head-exl3-K6.tp<t>.safetensors`, index `index.tp<t>.head-K6.json`.
- When this is used, the engine does not read `lm_head.weight` from `base`. DSpark also uses the same output layer.

### 4.6 `dspark`

The 5 source files are put, uncut and as they are, in `dspark/dspark/` on all TP nodes (the folder is doubled, because it is connected
at `/w/tp8/dspark`). Each rank cuts its own share when it reads them. The engine reads only `config.json` and `model.safetensors`.

## 5. The map (PEXMAP1)

The table of which experts are computed on TP, and which on which Pendant. Little endian, no padding.

| Offset | Size | Contents |
|---|---|---|
| 0 | 8 | `PEXMAP1\0` (the 8th byte is 0) |
| 8 | 4 | int32 `n_pex`: the number of Pendant slots (1–8) |
| 12 | 4 × n_pex | int32 `home[p]`: the TP rank (0–7) that the Pendant of slot p connects to |
| 12 + 4 × n_pex | 93 × 896 | int8 `owner[L][e]` (in the order L = 0..92, e = 0..895): −1 = TP, p = the Pendant of slot p |

- The size is 12 + 4 × n_pex + 83,328 bytes (`standard-map.bin` is 83,372 with n_pex 8, `pendant4-map.bin` 83,356 with n_pex 4).
- Layer 0's row is all −1 (layer 0 has no experts).
- **Experts with owner −1 (TP) are split across the 8 ranks**. Each rank takes 384 of the intermediate width of 3,072 (the "slices" of
  §6 and §7). **For an expert a Pendant holds, that Pendant holds all 8 slices**, and computes the 8 ranks' shares in their place.
- The order of the experts within a node has no meaning (the engine finds them by name, and builds a table of 896 for each layer).
- The maps in the package: `standard-map.bin` has home `[7, 6, 5, 2, 0, 1, 3, 4]`, and per layer 384 experts on TP and 64 on each Pendant.
  `pendant4-map.bin` has home `[7, 6, 5, 2]`, 529 on TP and 91–92 on each Pendant.

**Assignment id (aid)**: the aid in the part name `experts-<format>-<aid>` is **the first 8 digits of the sha256 of the bytes of `n_pex`
(4 bytes) followed by all of owner (83,328 bytes)**. The mark at the start and home are not in it.

    aid = sha256(map[8:12] + map[12 + 4 * n_pex:]).hexdigest()[:8]     # standard-map → 58d9739e, pendant4-map → 957a2cfd

Maps that differ only in home get the same aid. The tool refuses to make such a map's part over the same part (remove the earlier part
first, then make it).

**Who checks what**:

| What is checked | Engine, pexd | Tool |
|---|---|---|
| The mark at the start | Yes | Yes |
| n_pex is 1–8 | Yes | Yes |
| The file size is exact | No (reads only what it needs) | Yes |
| home is 0–7 | Yes | Yes, and also **that they are all different** |
| owner is −1 to n_pex−1 | Yes | Yes (layers 1–92) |
| Every layer keeps at least 1 on TP | No (but if a rank has 0 experts in a layer, it stops with `model: L… moe_layer_init failed`, or with `… no expert on this rank` when mixing) | Yes (`layer L keeps no expert on TP`) |
| Whether the map and the parts match | **No** (if they do not, it just stops with "missing tensor") | Compared by the aid in the record |

- The engine can use Pendants only with TP 8. Each rank takes the slots with `home == its own rank`, and each of them needs an entry in
  `K31_PEX_LINK` (`p:dev:ip:port`).
- The computation of a layer waits for the slowest Pendant. Do not just even out the number of experts per Pendant; also keep the
  often-called experts from piling up on one node.

## 6. Expert part: MXFP4 (`experts-mxfp4-<aid>`)

### Source

The original model's `language_model.model.layers.<L>.block_sparse_moe.experts.<e>.{w1,w2,w3}.{weight_packed,weight_scale}`
(L = 1..92, e = 0..895, `mxfp4-pack-quantized`, one scale per 32 values).

- Shapes: w1 and w3 are [N 3072][K 3584], w2 is [3584][3072].
- `weight_packed` U8 [N][K/2]: byte b of a row holds input 2b (low 4 bits) and 2b+1 (high). 4 bits = sign bit << 3 | value number;
  numbers 0–7 → {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
- `weight_scale` U8 [N][K/32]: inputs 32j to 32j+31 are multiplied by 2^(s − 127).
- 1 expert = 3 × (N·K/2 + N·K/32) = 17,547,264 bytes.

**The rule for the scales (what the engine requires)**: the engine decodes exactly for s = 2–252. A group with s = 0 is 0 in the original
computation too, so it is rewritten as "0 (the sign kept), s = 127" (the group's 16 bytes in `weight_packed` are `& 0x88`). If a group
has s of 1 or 253–255, the part cannot be made (the original model has none).

### TP 8 slices

| Matrix | Slice t (t = 0..7) | Slice shape [N][K] |
|---|---|---|
| w1, w3 (split by output) | 384 rows from row 384t of `weight_packed` and `weight_scale` | [384][3584] |
| w2 (split by input) | 192 columns from column 192t of `weight_packed`, 12 columns from column 12t of `weight_scale` | [3584][384] |

### The MX4T layout (the order of the bytes in a slice)

A slice [N][K] is reordered into 272-byte blocks [K/32][N/16]. Block (j, c) covers outputs 16c to 16c+15 and inputs 32j to 32j+31.
The block's position is `(j × (N/16) + c) × 272`.

- Bytes 0–127 are tile 0 (inputs 32j to 32j+15), 128–255 are tile 1 (inputs 32j+16 to 32j+31). One tile = 32 lanes × 4 bytes.
  Byte bp = 2w + h (w = 0..1, h = 0..1) of lane = 4g + u (g = 0..7, u = 0..3) gets the source byte of output 16c + g + 8h that holds
  input (the tile's first) + 2u + 8w and the one after it.
- Bytes 256–271 are the scales. Byte 256 + 2g + h = the scale of group j of output 16c + g + 8h.
- In numpy (`wp` = the slice's `weight_packed` [N][K/2], `sc` = the slice's `weight_scale` [N][K/32], `nt = N/16`, `nk = K/32`):

      a = wp.reshape(nt, 2, 8, nk, 2, 2, 4).transpose(3, 0, 4, 2, 6, 5, 1).reshape(nk, nt, 256)
      s = sc.reshape(nt, 2, 8, nk).transpose(3, 0, 2, 1).reshape(nk, nt, 16)
      mx4t = np.concatenate([a, s], axis=2).reshape(-1)

- Every matrix's slice is **731,136 bytes** (112 × 24 × 272; the same as the number of source bytes). The tensor is U8 [731136], at a
  multiple of 16 (what the engine requires).

### Files

| Node that holds it | Path (in the part) | Tensor name | Contents |
|---|---|---|---|
| TP rank t (owner −1) | `expertsmx/L<LL>/src<Q>.safetensors` (Q = e % 8) | `…experts.<e>.<w>.mx4` | Rank t's slice |
| Pendant slot p | `pex/p<p>/L<LL>.q<Q>.safetensors` (Q = e % 8) | `…experts.<e>.<w>.mx4@tp<s>` (s = 0..7) | All 8 slices |

- `<LL>` is the layer in 2 digits (`L01`–`L92`). `<w>` is `w1`, `w2`, `w3`. Inside, the order is by expert number, then w1, w2, w3, then
  (on a Pendant) s.
- No file is made for a layer and Q with no expert to hold.
- **The Pendant file names are fixed** (pexd looks for every `L<LL>.q<i>` and collects them by the `@tp<s>` names). For the engine, the TP
  file names are free as long as the index points to them. But if you use the tool's `mx4_pack.py index`, put them in
  `expertsmx/L<LL>/src*.safetensors`, with the data section at a multiple of 4096 and the tensors at multiples of 64.
- The tool's rules: the data section starts at a multiple of 4096, and the tensors are packed, 731,136 bytes each. `__metadata__` = `{"format": "mx4t", "layer", "source",
  "tp_rank" or "pex", "experts"}` (all values are strings). Each file has a `<file>.sha256`. Its line 1 is
  `# mx4t layer L source Q: scale-0 groups rewritten in this layer N` (N is the count for the whole of that layer and that Q), and from
  line 2: "the sha256 of the `weight_packed` slice after the s = 0 rewrite followed by the `weight_scale` slice, 2 spaces, the name".
- TP rank t's index `index.tp<t>.mx4.json` = `{"metadata": {"format": "mx4t", "layers": "1-92", "rank": t, "keys": …, "map": …},
  "weight_map": {name: "expertsmx/L<LL>/src<Q>.safetensors"}}`. It must have all of w1, w2 and w3 for the experts the map puts on TP, and
  not a single Pendant expert.
- The map is put in the part as `map.bin` (on all TP nodes and the Pendant nodes used).

## 7. Expert part: EXL3 3bit (`experts-exl3-3-<aid>`)

### Source

`source/exl3-3-v3/experts-L<LL>.rank<R>.safetensors`: the uncut matrices of the 112 experts of layer L whose number has e % 8 == R
(`experts-L<LL>.rank<R>.json` is the quantization record, and is not read when cutting). One matrix of one expert is 4 tensors (as in §4.4):

| Matrix | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| w1, w3 | I16 [224, 192, 48] | F16 [3584] | F16 [3072] | I32 [] |
| w2 | I16 [192, 224, 48] | F16 [3072] | F16 [3584] | I32 [] |

### TP 8 slices (whole tiles; not quantized again)

| Matrix | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| w1, w3 (split by output) | `[:, 24t : 24t + 24, :]` → [224, 24, 48] | All | `[384t : 384t + 384]` | As is |
| w2 (split by input) | `[24t : 24t + 24, :, :]` → [24, 224, 48] | `[384t : 384t + 384]` | All | As is |

1 slice = 3 × (516,096 + 7,168 + 768 + 4) = 1,572,108 bytes.

### Files

| Node that holds it | Path (in the part) | Contents |
|---|---|---|
| TP rank t | `experts3/L<LL>/src<R>.safetensors` (R = e % 8) | Rank t's slice. The names are as in the source (no mark added) |
| Pendant slot p | `pex/p<p>/L<LL>.s<t>.safetensors` (t = 0..7) | Slice t of all the experts it holds in that layer. The names are as in the source |

- **The Pendant file names are fixed**. In a layer where it holds experts, all 8 of `L<LL>.s0..s7` are needed.
- Within one (layer, node), there is only one K (number of bits). The engine can read K = 2–4.
- Positions: the engine requires `trellis`, `suh` and `svh` at multiples of 4. The tool puts them at multiples of 64, and packs the `mcg`
  at the end at multiples of 4. The data section starts at a multiple of 4096. `__metadata__` = `{"format": "exl3", "K", "layer", "source", "tp_rank", "experts"}` (on a Pendant `"pex", "slice",
  "experts"`; all values are strings). If you use the tool's `x3_pack.py index`, put them in `experts<K>/L<LL>/src*.safetensors`, with the
  data section at a multiple of 4096, `trellis`, `suh` and `svh` at multiples of 64, and `mcg` at multiples of 4.
- TP rank t's index `index.tp<t>.x3.json` = `{"metadata": {"format": "exl3", "K": 3, "layers", "rank", "keys", "map"},
  "weight_map": {name: "experts3/L<LL>/src<R>.safetensors"}}`. The tool's index requires `mcg` to be there too (the engine does not read it).
- The map is put as `map.bin`, as in §6.

## 8. 3/4-bit mixing

The recommended configuration for 12 nodes. The EXL3 3bit part and the MXFP4 part of the same map are **both put whole** on each node,
and each expert is read from one of the two.

### Table (`weights/mixes/<name>.u8` and `.json`, `.usage`)

The launcher reads both `weights/mixes/` and `panel/mixes/`, where the panel saves.

- `.u8`: 83,328 bytes = u8 [93][896] (offset L × 896 + e). 1 = read in MXFP4, 0 = read in EXL3 3bit. Layer 0 is all 0. The bytes do not
  depend on the map (where each expert is computed is decided by the map or the placement used).
- `.json`: `{"schema": 1, "name", "kind": "mix", "base": <EXL3 3bit part>, "mx": <MXFP4 part>, "aid", "n_mx", "sha256": <sha256 of the .u8>,
  "extra_bytes_an_expert", "nodes": {"tp": {"mx", "extra_bytes", "extra_bytes_a_rank"}, "p0": {"mx", "extra_bytes"}, …}, "layers_mixed",
  "source": {…}, "usage_share"?, "placement"?: <placement name>}`. The default name is `mix-<n_mx>-<first 8 digits of the sha256>`.
  `extra_bytes_an_expert` is the increase per expert, worked out from the total bytes in the two parts' records (4,959,502 in the package; it
  includes the files' headers and padding, so it differs a little from the 4,970,400 of the tensors alone below);
  the tool uses it to compare against the limits, and the panel to work out the bytes of a new table. Put it in when you write the file by hand too.
- What the launcher checks: `kind`, the name, the size, 0/1, layer 0, sha256. Also that `base` is the chosen expert part and is EXL3 3bit,
  that `mx` is a `verified` MXFP4 part, that the aids are the same, and the pairing with the placement (§9).
- `.usage`: the counts the table was chosen by (in the form of the learning data below).
- In the tables in the package, TP 14,664 + 632 on each Pendant = 17,192 experts are MXFP4 (an increase of 9.1 GB per TP rank and 3.14 GB
  per Pendant, more than the tool's default limits below).

**Memory estimate**: putting an expert in MXFP4 adds 17,547,264 − 12,576,864 = 4,970,400 bytes. TP experts are split across 8 ranks,
so per rank it is 4,970,400 × (the number put in MXFP4 on TP) / 8. On a Pendant, 4,970,400 × (the number put in MXFP4 on that Pendant).
The tool's default limits are 8.7 GB per TP rank and 3.0 GB per Pendant.

**At start**: the engine runs with `K31_X3=1` (all layers) and `K31_XMIX=<.u8>`, and for each expert reads only the tensors of the chosen form
(MXFP4 from `index.tp<r>.mx4.json`, EXL3 from `index.tp<r>.x3.json`). A Pendant reads `L<LL>.s<t>` for layers that are all EXL3,
`L<LL>.q<i>` for layers that are all MXFP4, and by name for mixed layers (MXFP4 from the part in `K31_PEX_DIR2`).

**Swapping while running** ([ BITS ] in the panel): within the same node, pairs are made of an EXL3 expert u to turn into MXFP4 and an
MXFP4 expert d to turn into EXL3; u's MXFP4 bytes are written into d's MXFP4 place, d's EXL3 bytes into u's EXL3 place, and the table
entries are swapped. No new memory is taken, so **the number of MXFP4 experts per node does not change**. The new bytes are read from the
part files on that node, so **both parts must remain on the node**. If a (layer, node) has only one of the two forms, it cannot be swapped there.

### Combination (`weights/combos/<id>.json`)

`id = "combo-" + sha256("<EXL3 3bit part>|<MXFP4 part>")[:8]`. Fields: `schema`, `id`, `kind: "combo"`, `label` (1–64 characters,
one line), `base`, `mx`, `aid`, `map_src`, `n_pex`, `first` (the first table), `first_how`, `made_unix`. The two parts must be `verified`
and have the same aid.

### Learning data (`panel/usage/<name>.json`, format `k31-usage`)

    {"format": "k31-usage", "version": 1, "name": …, "kind": "seed" | "set" | "learn", "saved_unix": …, "mix": …,
     "layers": [1, 92], "experts": 896, "rows": {"decode": …, "prompt": …},
     "total": {"decode": <base64 of u64 LE [92 × 896]>, "prompt": <the same>}}

- The offset is (L − 1) × 896 + e. `decode` adds 1 to each expert chosen, for each decode row that was kept after checking (drafts that were wrong are not counted); `prompt` is the counts from
  reading prompts. The sum over one layer is 16 × the number of rows.
- `kind`: `seed` is from the package, `set` is a table's `.usage`, `learn` is from the panel's "Save learning data". Versions before 20261205-fa872365 also wrote `run` at every stop.
- The score for choosing a table is 0.7 × decode + 0.3 × prompt. How the choice is made differs by tool.
  - `k31_mix.py select`, and when a combination is made: by score, highest first, experts are put in MXFP4 up to each node's limit (in bytes). A score of 0 is not chosen.
  - The panel's "Expert optimization", and a placement's first table: the same number per node as in the current table is chosen,
    highest score first. Any shortfall is filled with the current table's experts, then in number order (score 0 included).
  - When swapping while running: in addition, a (layer, node) with only one form is not changed, and every other (layer, node) keeps at least 1 of each form.

## 9. Placement (`weights/placements/<name>.{json,map}`)

Experts moved between TP and the Pendants, starting from the map.

- `.map` is a complete map (§5, with the same n_pex and home as the map). `map_sha256` in the `.json` is its sha256, and `aid` is the aid of
  the part it starts from (a placement is not a part).
- Rules: the number on each Pendant in each layer is the same as in the source map. Moves are only TP ↔ Pendant (nothing moves from a
  Pendant to a Pendant). For each layer, if the Pendants' share of the score ("Pendant share" (Pendant 割合)) is below the target, the
  highest-scoring expert on TP is swapped with the lowest on a Pendant; if it is above, the other way round, the highest on a Pendant with
  the lowest on TP; it stops at the point closest to the target. Experts that were already on a Pendant stay on that Pendant, and those
  that come from TP go, highest score first, to the Pendant with the lightest total score.
- On each node, only the slices of the experts that moved are put, in `weights/placements/<name>/`. TP rank t: `place/L<LL>.p<p>.safetensors`
  (slice t of the experts that came from Pendant p; EXL3 under the source names, MXFP4 as `….mx4`), `index.tp<t>.x3.json` and `.mx4.json`
  (the part's indexes without the ones that went to Pendants, with `place/…` added), `map.bin`, `PLACE.json` (written last; the mark that
  "this node has it"). Pendant p: `pex/p<p>/L<LL>.s<t>.safetensors` and `L<LL>.q<t>.safetensors` (t here is the number of the TP slice,
  not the Q of §6; pexd opens every `L<LL>.q*` and gathers by name, so the number means nothing to it), `map.bin`, `PLACE.json`.
- At start, the placement's `map.bin` takes the place of the part's map; TP reads the placement's indexes and `place/`, and the Pendants
  read `K31_PEX_DIR3`.
- A placement can start only paired with its table (one whose `.json` has the placement's name in `placement`). The other way round, a
  table with `placement` cannot be used without that placement. `k31_mix.py import` has no argument that names a placement, so when you
  make a table for a placement by hand, add `"placement"` to the `.json`. Placements are also read from both `weights/placements/` and
  `panel/placements/`, where the panel saves.

## 10. What is checked at start, and the errors

Before start, the script (`k31ctl.sh`) stops with these (for the MXFP4 part in mixing, the lines start with `MIX `).

- `FAILED the part X is not there` / `… is <state>` / `rank r is on …` (no record, not checked, a different node)
- `FAILED <part>: slot p is on <node> (cabled to …), its home rank r is <node>` (the Pendant's node and the map's home do not match)
- `NODE <id> ng <part>: N files missing or of another size`

The engine (each rank) stops with that one line for errors in the indexes and files (`cannot read`, `bad json`, `st_open`, `not in`). For
the checks after reading (from `missing tensor` in the table below), it prints them all and then stops with `[rank r] model: N errors`;
errors in the preparation after that stop with `[rank r] eng_init failed`. **If a header is broken, it may exit without printing anything** (§3).

| Error | Meaning |
|---|---|
| `model: cannot read <engine root>/<index>` | The index is missing. This is also what you get when `K31_NE` or `K31_HEAD` was left out and `index.tp<r>.exl3-K5.json` or `index.tp<r>.head-K6.json` is missing, or when DSA's `index.tp<r>.dsa.json` is missing |
| `model: bad json <path>` | The index's JSON is broken |
| `st_open: cannot open …` / `st_open: bad header …` | The file is missing / its header is broken |
| `model: <name> not in <path>` | The file the index points to does not have that name |
| `model: missing tensor <name>` | A needed tensor is in no index (also when the map and the parts do not match) |
| `model: <name> dtype X, want …` / `dim0 … want …` / `dim1 …` | The dtype or shape differs |
| `model: <name> trellis shape/dtype unexpected (want [k/16,n/16,16K])` | An EXL3 shape differs |
| `model: L… e… <w> shape …x… K…` | A TP EXL3 expert's shape or K differs |
| `model: <name>: want U8 [731136], 16-byte aligned` | An MXFP4 expert's size or position is wrong |
| `model: expected 880 EXL3 non-expert matrices` | The number of matrices in `ne5` is wrong |
| `model: K6 head missing` / `model: no head weights` | The head-K6 index has no output layer / the output layer is in no form |
| `model: L… matrix slot … has neither BF16 nor EXL3 weights` | A non-expert matrix is in neither form |
| `model: L… indexer weights not 16-byte aligned` | The position of DSA's index matrices (`wk` is in `base`) |
| `model: <name> (<dtype>, N dims) cannot be held as P12` | A tensor that cannot be read with `K31_NE_P12=1` (the launcher's default for BF16) |
| `layer … latent-up slice of rank … missing in index.latup.json` | Part of the EXL3 latent up of all ranks is missing |
| `layer … BF16 latent-up slice of rank … missing in index.latup.bf16.json` / `… P12 latent-up slice of rank … missing …` | Part of the BF16 latent up of all ranks is missing |
| `eng_init: the ranks differ in their latent-up slices of all ranks …` | Some ranks have the latent up and some do not |
| `model: L… moe_layer_init failed` | In an EXL3 layer: a rank has 0 experts, K is mixed within the layer, or the position of `trellis`, `suh` or `svh` is not a multiple of 4 |
| `model: L… moe_layer_init_mx4 failed` / `… moe_layer_init_mix failed` | An MXFP4 layer / a mixed layer cannot be prepared |
| `model: L… (K31_XMIX): no expert on this rank` | In a mixed layer, a rank has 0 experts |

pexd (Pendant):

| Error | Meaning |
|---|---|
| `pex: …: L… expert … <w> slice … missing` | An MXFP4 expert slice it should hold is missing (when mixing, `(MXFP4)` at the end) |
| `pex: <file>: expert e <w> missing` | An EXL3 expert it should hold is missing |
| `pex: <file>: expert e <w> shape …x… K…` | An EXL3 expert's shape differs / K is mixed |
| `layer … has neither L<LL>.s0… nor L<LL>.q<Q>…` | That layer's files are missing |
| `pex: …: misaligned` | An EXL3 tensor's position is not a multiple of 4 |
| `unexpected (dtype, size, alignment or a second copy)` | The size, position or overlap of an MXFP4 tensor |

When it has finished reading, pexd prints `pexd <p>: <n> experts in <m> layers, <x> GB of slices loaded in <s> s, device free <f> GB`.

## 11. Making them by hand

### (a) The non-expert parts (8 ranks)

    ORIG = source/original/Kimi-K3.1-Pro ; NE = source/ne-exl3-v3 ; DSP = source/dspark/Kimi-K3.1-Pro-DSpark
    for t in 0..7:                                 # t = the order of roles.tp_nodes (the head is 0)
      P = <root of the node of rank t>/weights/parts
      # base
      for key in ORIG's weight_map (the 2,580 that start with "language_model." and do not contain ".block_sparse_moe.experts."):
          x = that tensor (dtype as it is)
          write x, cut by the table of §4.1, under its name, to P/base/ne-even/*.safetensors
      P/base/index.tp{t}.even.json = {"weight_map": {key: "ne-even/<file>"}}
      P/base/dsa/dsa-indexer.tp{t}.safetensors = indexer.wq_b and indexer.weights_proj of the 24 MLA layers (uncut)  # §4.2
      P/base/index.tp{t}.dsa.json
      for s in 0..7: P/base/latup-bf16/latup.tp{s}.safetensors = rank s's latent up (92 layers) as "<key>@tp{s}"  # §4.3
      P/base/index.latup.bf16.json
      ORIG's top-level files that do not start with "model-" → P/base/model/
      # ne5 (when EXL3 5bit is used)
      for each matrix in NE/ne-exl3-K5-L00..92.safetensors: cut by the table of §4.4 (a, b multiples of 128; latent down 512/384)
      P/ne5/ne-exl3-K5/*.safetensors, P/ne5/index.tp{t}.exl3-K5.json
      P/ne5/latup-all/latup.tp{0..7}.safetensors, P/ne5/index.latup.json
      # head6 (when EXL3 6bit is used)
      P/head6/head-exl3-K6/head-exl3-K6.tp{t}.safetensors, P/head6/index.tp{t}.head-K6.json   # §4.5
      # dspark
      DSP's 5 files → P/dspark/dspark/

### (b) The expert parts (for a given map)

    n, home, owner = read the map (§5); aid = sha256(map[8:12] + map[12+4n:])[:8]
    for L in 1..92, e in 0..895:
      o = owner[L][e]
      MXFP4: for w in w1, w2, w3:
          wp, sc = weight_packed, weight_scale (rewrite the groups with scale 0; stop if there is 1 or 253–255)    # §6
          for t in 0..7: blob = mx4t(slice t)                                                              # 731,136 bytes
            o == -1 → node of rank t: "…experts.{e}.{w}.mx4" in experts-mxfp4-<aid>/expertsmx/L{L:02}/src{e%8}.safetensors
            o == p  → Pendant of slot p: "…experts.{e}.{w}.mx4@tp{t}" in experts-mxfp4-<aid>/pex/p{p}/L{L:02}.q{e%8}.safetensors
      EXL3 3bit: trellis, suh, svh, mcg of w1, w2, w3 in experts-L{L:02}.rank{e%8}.safetensors
          for t in 0..7: cut slice t by the table of §7
            o == -1 → rank t: experts-exl3-3-<aid>/experts3/L{L:02}/src{e%8}.safetensors (names as they are)
            o == p  → Pendant p: experts-exl3-3-<aid>/pex/p{p}/L{L:02}.s{t}.safetensors (names as they are)
    index of each rank t: index.tp{t}.mx4.json / index.tp{t}.x3.json
    put the map as <part>/map.bin on all TP nodes and the Pendant nodes used

- The tool's `mx4_pack.py` and `x3_pack.py` run on their own, without the rest of the tool (Python 3; `mx4_pack.py` also needs numpy).
  - `index` can also be used on what you made by hand. The conditions on locations and positions are under "if you use the tool's `index`" in §6 and §7.
  - `check` needs the tool's output form. `mx4_pack.py check` reads each file's `.sha256`, and `x3_pack.py check` reads the EXL3 source (`--src`) and
    the layout of pack's output (`tp<t>/experts<K>/…`, `pex/p<p>/…`, `.sha256.json`), so they cannot be used on files made by hand or on
    parts already sent to the nodes. Check what you made by hand by starting, as in §10.

### (c) A new map (for example, 6 Pendants)

1. Write the 6 Pendants in `topology.yaml`, each with its `link.peer` on a different TP node (one per cable). home is those ranks
   (for example `[7, 6, 5, 2, 0, 1]`).
2. For each layer, decide which experts to give to the Pendants.
   - Keep at least 1 on TP in every layer, and make layer 0 all −1.
   - Even out the number on each Pendant, and keep the often-called experts from piling up on one node.
   - For how often they are called, you can use the learning data (§8).
3. Estimate the memory (for the experts only).
   - B = the bytes of 1 expert: 12,576,864 for EXL3 3bit, 17,547,264 for MXFP4.
   - 1 Pendant = 92 × (the number it holds per layer) × B.
   - 1 TP rank = 92 × (the number on TP per layer) × B / 8.
   - Working figures (the maker's fleet):
     - A Pendant with 91–92 EXL3 3bit experts per layer: about 106.3 GB (+3 GB with mixing; about 5 GB free after start).
     - A TP rank with 529 EXL3 3bit experts per layer: 76.5 GB (+9 GB with mixing; about 5 GB free with non-expert EXL3 5bit and KV of 1.31M tokens).
4. Write it in the form of §5, and put it in `source/maps/<name>.bin`.
   - The tool registers it as a map. You can make the parts with `k31-weights make experts --map <name> --format …`.
   - A new map has a different aid. The tables, placements and combinations of the earlier map cannot be used as they are.
   - A table's `.u8` does not depend on the map, so it can be read in again as a table of the new combination (`k31_mix.py import`).

### (d) Making a table by hand

- Make the 83,328 bytes of u8 ([L][e], 1 = MXFP4, layer 0 is 0).
- Write the `.json`: `kind: "mix"`, `name` = the file name (without extension), `base`, `mx` = the two parts, `aid` = their aid, `sha256` = the sha256 of the `.u8`,
  `extra_bytes_an_expert` (§8). For a placement, `placement` too. It can also be made with `k31_mix.py import --u8 <file> --base <EXL3 3bit part> --mx <MXFP4 part>`
  (it does not add `placement`, so add it if needed).
- Estimate each node's memory with the formulas of §8.
- If you will choose again while running, put at least 1 MXFP4 and 1 EXL3 in every (layer, node).

### (e) Using parts made by hand to start

The launcher uses only `verified` parts that have a record.

1. Write `weights/catalog/<part>.json` on the head in the form of §2.3.
   - Set `state` to `made`.
   - Write `placement` as in the current topology.
   - In `nodes`, write `[path in the part, size, sha256]` for every file on each node.
   - For an expert part, also write `map` and `layers`.
2. Run `~/expertatlas/kimi31/bin/k31-weights verify <part>`. Each node reads the files again and compares the sha256; if everything matches, the part becomes `verified`.
3. Choose it on the launch screen.

This procedure has not been tested on the maker's fleet.

## 12. What the engine cannot do

- In standard Pendant-capable parts mode (`parts/`), TP is 8 (Pendants up to 8; 2 Pendants on one cable are not accepted). In canonical `Slice-8` mode (`s8_cache/`), both **8-node TP8 standalone** and **4-node TP4 standalone via Dual-Half `Slice-8` (each rank loading `s(2r)` + `s(2r+1)`)** are supported.
- In standard parts mode, EXL3 K is 2–4 (mixing pairs MXFP4 with EXL3 of one K). In `Slice-8` mode, **`EXL3 K=1 / K=2 / K=3`** plus simultaneous **`ARQ 3-bit (R1) / 4-bit (Direct R2)` buddy pools** (including 4-node `TP4 1/2/3/4-bit` 100 % VRAM residency and live 2-Pass Decode arena) are supported.
- MXFP4 scales 1 and 253–255.
- Changing the number of MXFP4 experts per node with the 3/4-bit swap while running. Moving experts between TP and the Pendants while
  running ("Expert move" (expert移動) in the panel) works only when all are MXFP4.
- Moving from a Pendant to a Pendant in a placement. A placement with an n_pex or home different from the map.
- It does not check that the map and the parts match. It reads a file of a different rank if the shapes match.

## 13. Rough sizes (per node)

| Part | 1 TP node | 1 Pendant node |
|---|---|---|
| `base` | about 20.1 GB (non-expert 15.0, latent up of all ranks 4.7, DSA 0.3, model/ 0.06) | — |
| `ne5` | about 5.7 GB (ranks 0–3) / 5.6 GB (4–7) | — |
| `head6` | 0.11 GB | — |
| `dspark` | 4.96 GB | — |
| `experts-mxfp4-58d9739e` (standard-map) | 77.5 GB | 103.3 GB |
| `experts-exl3-3-957a2cfd` (pendant4-map) | 76.5 GB | about 106.3 GB |
| `experts-mxfp4-957a2cfd` (pendant4-map; for mixing) | 106.8 GB | about 148.2 GB |
| `vision` (`parts/vision/vision.safetensors`, `MoonViT + PatchMergerV2` 168 BF16 tensors, 64B-aligned) | `0.89 GB` (loaded on designated encoder `TP Rank 1` only; `0 B` on other TP ranks) | — |
| `s8_cache/` (8-node TP8 standalone Slice-8) | `ne` ~5.8 GB + `x3` ~121 GB + `mx4` ~27–174 GB (or `x2` ~82 GB + `r1`/`r2` ~7–9 GB) | — |
| `s8_cache/` (4-node TP4 standalone Dual-Half Slice-8) | `1/2/3/4-bit` 100 % VRAM-resident: ~96.6 GB/node resident (`x1` + `x2` + `r1`/`r2` + `ne` + `dspark`) | — |
