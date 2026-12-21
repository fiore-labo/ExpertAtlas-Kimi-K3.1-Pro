# ウェイトの部品の形式

Expert Atlas Kimi K3.1-Pro のウェイトの道具（`k31-weights`、パネルの「ウェイト」の画面）が作る **部品** の中身と、エンジンが起動の
ときに求めることを書いた文書です。道具を使わずに部品を作るとき、作った部品を確かめるとき、道具が対応しない構成（たとえば
Pendant 6 台）に合わせるときに使ってください。人が読んでも、AI に渡して手伝ってもらってもよいように、数とバイトの並びまで
書いています。

- 使い方（元のウェイトの入手、道具での切り分け、起動）は手引き（`K31_GUIDE_ja.md`）の §6〜§9 にあります。この文書はその下の
  形の話です。
- 道具のソースは、リリースの `k31-<Version>.files.tar.zst` の中の `k31/tools/` にあります。この文書とソースが食い違うときは、
  その Version のソースが正です。

  | ソース | 中身 |
  |---|---|
  | `tools/weights/k31_weights.py` | 元の登録、部品を作る・送る・確かめる・消す、記録（catalog） |
  | `tools/weights/tp8_reslice.py` | non-expert BF16（`base`）を TP 8 ランクに切る |
  | `tools/weights/tp8_reslice_ne_exl3.py` | non-expert EXL3 5bit（`ne5`）と出力層 EXL3 6bit（`head6`）を切る |
  | `tools/weights/tp8_dsa_indexer.py` | DSA（長い文脈の索引）のファイル |
  | `tools/weights/latup_bf16.py`、`tp8_latup_all.py` | 全ランク分の latent up |
  | `tools/weights/mx4_pack.py` | MXFP4 の expert を切って並べ替える |
  | `tools/weights/x3_pack.py` | EXL3 3bit の expert を切る |
  | `tools/weights/k31_wrecv.py` | 各台で受け取り、sha256 を照らして置く |
  | `tools/k31_mix.py`、`tools/k31_place.py` | 組み合わせ・割り当て、配置 |
  | `tools/k31ctl.sh`、`tools/k31_launcher.py` | 起動のときに部品をエンジンへつなぐ |

- エンジン（`bin/k31`）と Pendant のデーモン（`bin/pexd`）はバイナリだけです。その読み方は、この文書の §3・§10 に書きました。
- この文書では、次の 2 つを分けて書きます。
  - **エンジンが求めること**: 守らないと起動しないか、答えが壊れる。
  - **道具の決まり**: 道具が作る形。エンジンは見ないので、手で作るときは変えてもよい。
- 手で作った部品は、作り手は試していません。道具が作るものと同じバイトになれば、同じに動きます。

## 1. 数と名前

| もの | 値 |
|---|---|
| 層 | 93（層 0 は dense な MLP、層 1〜92 が MoE） |
| expert | 1 層に 896 個、全部で 92 × 896 = 82,432 個 |
| hidden | 7,168 |
| latent（expert の入出力の幅） | 3,584 |
| expert の中間の幅 | 3,072（TP 8 で 1 ランク 384） |
| 1 トークンが選ぶ expert | 16 |
| attention のヘッド | 96（1 ランク 12）。層 L が MLA なのは `L == 92` か `L % 4 == 3`（24 層）、ほかは KDA（69 層、層 0 を含む） |
| 語彙 | 163,840（1 ランク 20,480） |
| TP | 8 ランク（固定） |
| Pendant | 1〜8 台（1 本のケーブルに 1 台） |

- テンソルの名前は元のモデルのとおりです。`language_model.model.layers.<L>.…`。expert は
  `language_model.model.layers.<L>.block_sparse_moe.experts.<e>.{w1,w2,w3}.…`（w1 = gate、w3 = up、w2 = down）。
- 行列 W は [出力 N][入力 K] で書きます（torch の weight と同じ向き）。EXL3 だけは exllamav3 の向き [k = 入力, n = 出力] です。

## 2. 全体の流れ

    元（head の source/）── 切る ──▶ 部品（各台の weights/parts/<部品>/）
                                     記録（head の weights/catalog/<部品>.json）
                                              │
                         起動: k31ctl.sh が部品をコンテナにつなぎ、エンジン（TP）と pexd（Pendant）が読む

### 2.1 元の置き場と登録

置き場（既定 `~/expertatlas/kimi31`）の `source/` に置きます。

| 元 | 置く所 | 中身 |
|---|---|---|
| 元のモデル（Hugging Face `moonshotai/Kimi-K3.1-Pro`） | `source/original/Kimi-K3.1-Pro/` | 111 ファイル、1,561,355,965,369 バイト |
| DSpark | `source/dspark/Kimi-K3.1-Pro-DSpark/` | 5 ファイル（`config.json`、`model.safetensors` など） |
| non-expert EXL3 5bit（`fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`） | `source/ne-exl3-v3/` | `ne-exl3-K5-L00..92.safetensors` と `.json`、`ne-exl3-K6-head.{safetensors,json}` |
| expert EXL3 3bit（`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`） | `source/exl3-3-v3/` | `experts-L01..92.rank0..7.safetensors` と `.json`（1,472 ファイル） |
| マップ | `source/maps/*.bin` | §5 |

- 道具は `source/` の下（2 段まで）のフォルダを見て、ファイルの名前と大きさが一式の一覧（`tools/weights/sources/*.json`）と同じなら、
  その一覧の名前で登録します（中身は読まず、一覧の sha256 を使います）。一覧の置き場所（`default_path`）にあって一覧と合わない
  フォルダは登録しません（mismatch として出すだけ）。ほかの一覧にないフォルダは、5 分変わらなければ新しい元として登録しますが、
  sha256 を取るのはそのまま送るファイル（元のモデルの小さいファイル、DSpark、マップ）だけです。自分で作った EXL3 の expert の元は
  sha256 がないと部品を作れないので、`k31-weights source add <名前> <パス>`（全部を読む）で登録します。
- 一覧の `list_sha256` は、`files`（`[[パス, 大きさ, sha256], …]`）を `json.dumps(…, sort_keys=True, separators=(",", ":"))` にした
  文字列の sha256 です。
- 部品を作るとき、使う元のファイルは全部、登録したときの大きさと更新時刻のままでなければなりません（読まないファイル、たとえば
  元のモデルの画像の部分も、そろっている必要があります）。

### 2.2 ランクと台

- TP のランク r は、`topology.yaml` の `roles.tp_nodes` の r 番目（0 から数える）の台です（書いていなければ、head、続いて `tp:` を持つ台をファイルの
  順に）。8 台がすべて違い、**head がランク 0** でなければなりません。
- Pendant のスロット p は、マップの `home[p]`（§5）のランクの TP 台に `link.peer` でつながる Pendant 台です。1 本のケーブルに
  Pendant は 1 台です。
- 部品はこの対応に結びつきます。各台の部品のフォルダの中身はランクごとに違い、記録の `placement` が台を名指しします。ファイルの
  名前にランクが入るのは一部だけです（`*.tp<r>.*`、`index.tp<r>.*`。expert の TP のファイル `expertsmx/…`・`experts3/…` には入りません
  が、中身はランク r のスライスです）。
- 台を入れ替えたら、部品を `remove` して作り直します。道具の `make` は、確かめた部品が全部あると「作るものなし」、一部あると
  止まるので、先に `remove` します。手で直すなら、部品のフォルダを台ごと移し、記録の `placement` と `nodes` を書き直して `verify` します
  （記録を直さないと、起動の前の確かめが `rank r is on …` で止めます）。

### 2.3 部品と記録

- 各台の `<置き場>/weights/parts/<部品>/` に、その台の分だけを置きます。部品の名前は `base`、`ne5`、`head6`、`dspark`、
  `experts-<形式>-<aid>`（§5）です。`base`・`ne5`・`head6`・`dspark` は TP 8 台にだけ置き、Pendant には置きません。
- 記録は head の `<置き場>/weights/catalog/<部品>.json` だけです（各台には一覧や印のファイルはありません）。

  | フィールド | 中身 |
  |---|---|
  | `schema` | 1 |
  | `name`、`kind` | 部品の名前、種類（`base`、`ne5`、`head6`、`dspark`、`experts`） |
  | `format` | `bf16`、`exl3-5`、`exl3-6`、`dspark`、`mxfp4`、`exl3-3` など |
  | `map`、`layers` | expert の部品だけ。`map` = `{aid, sha256（ファイル全体）, n_pex, home, source}`、`layers` = `"1-92"` |
  | `state` | `making` → `made` か `broken` → `verified` |
  | `placement` | `{台の名前: {"role": "tp", "rank": r, "id": …} か {"role": "pendant", "slot": p, "tp_peer": …, "id": …}}` |
  | `nodes` | `{台の名前: {"id", "files": [[部品の中のパス, 大きさ, sha256], …], "bytes", "verify", "verified_unix", "bad", "verify_kind"}}`（`verify` 以降は確かめた結果） |
  | `label` | expert の部品の表示名（1〜64 文字。ないこともある） |
  | `sources`、`recipe`、`made_by`、`made_unix`、`job` | 作った元（`名前@list_sha256`）、切ったコードの印、Version、時刻、仕事の番号（読むためだけ） |

- ファイルは各台で受け取るときに sha256 を照らします。作り終えたら、各台のフォルダを記録と名前・大きさで比べ、全部合えば
  `verified` にします。`k31-weights verify <部品>` は、各台がファイルを読み直して sha256 を比べます。
- 起動に使えるのは `verified` の部品だけです。起動の前に `k31_weights.py check` が、記録の `placement` と今のトポロジー、各台の
  ファイルの名前と大きさを比べます。

### 2.4 起動のときのつなぎ

- TP 台: 選んだ部品のフォルダの直下のもの（子）を、全部 `/w/tp8/<子>` に読み取り専用でつなぎます（expert の部品の `map.bin` と
  `pex/` を除く）。違う部品の子が同じ名前を持ってはいけません。エンジンの根は `--tp8 /w/tp8` です。
- 窓口（API）は `base/model/` を `/w/model` として読みます（トークナイザと会話の書式）。エンジンは読みません。
- エンジンへのスイッチは、選んだ部品から決まります。

  | 選んだもの | スイッチ |
  |---|---|
  | non-expert BF16 / EXL3 5bit | `K31_NE=bf16 K31_NE_P12=1` / `K31_NE=k5` |
  | 出力層 BF16 / EXL3 6bit | `K31_HEAD=bf16` / `K31_HEAD=k6` |
  | expert MXFP4 / EXL3 3bit | `K31_XMX=1` / `K31_X3=1` |
  | Pendant を使う | `K31_PEX=<マップ> K31_PEX_LINK=p:dev:ip:port,…`、TP では `K31_PEX_DROP=1` |
  | 3/4 bit の混成 | `K31_X3=1` と `K31_XMIX=<割り当ての .u8>`（§8） |

  **`K31_NE` と `K31_HEAD` を書かないと、エンジンは EXL3（5bit・6bit）を読みにいきます。** `base` だけで手で起動するときは、
  `K31_NE=bf16 K31_HEAD=bf16` を付けてください。
- Pendant 台: `pexd --pex <p> --map <マップ> --dir <expert の部品>/pex --mmax <M> --link dev:ip:port`。混成では
  `K31_PEX_DIR2=<MXFP4 の部品>/pex` と `K31_XMIX`、配置では `K31_PEX_DIR3=<配置>/pex` が加わります。

## 3. ファイルの共通の決まり

部品のファイルは safetensors です（先頭 8 バイトが little endian のヘッダの長さ、続いて JSON のヘッダ、続いてデータ）。

**エンジンが求めること**:

- エンジンが開くのは、決まった名前の **索引**（`index.*.json`）だけです。索引の `weight_map`（`{テンソルの名前: 根からのパス}`）を
  たどってテンソルを探します。`weight_map` 以外の索引のフィールドと、safetensors の `__metadata__` は読みません。
- テンソルをどのファイルにまとめるか、サブフォルダの中のファイルの名前は自由です（索引が指していればよい）。ただし Pendant の
  ファイルの名前は決まっています（§6・§7）。
- 確かめるのは、名前・dtype・形だけです。sha256 は見ません。ランクも見ないので、**ほかのランクのファイルでも形が合えば黙って
  読みます**。
- データは、各テンソルの「データ部の先頭からの位置」を 256 で割った余りを保ったまま GPU に置きます。そのため、テンソルの位置
  （`data_offsets[0]`）が、次の倍数でなければなりません: EXL3 の `trellis`・`suh`・`svh` は 4、MXFP4 の expert は 16、DSA の索引の
  行列（`indexer.wk` は `base` の中）は 16。道具は EXL3・MXFP4・DSA を 64 か 256 の倍数に置いています。手で作るときも 256 の倍数を
  勧めます。
- ヘッダが 1 GiB を超えるファイルは読みません。このときと、ヘッダが途中で切れている、テンソルの項目に `dtype`・`shape`・
  `data_offsets` がないときは、**メッセージを出さずに終わる** ことがあります。

**道具の決まり**（エンジンは見ない）: データ部をファイルの 4096 の倍数の位置から始める（DSA・`ne5`・`head6`・expert のファイル。
`ne-even`・`latup-all` はヘッダを 8 の倍数に埋めるだけ、`latup-bf16` は 64）、`__metadata__` に印を書く、`.sha256` の付け足しの
ファイル、`.sha256.json`。

## 4. non-expert の部品

### 4.1 `base`（non-expert BF16、元のまま）

TP 台のランク t の `base/` の中身:

| パス | 中身 |
|---|---|
| `ne-even/ne.tp<t>.p00..p03.safetensors` | non-expert の全テンソル（2,580 個）のランク t の分 |
| `index.tp<t>.even.json` | その索引（`weight_map` に 2,580 個） |
| `dsa/dsa-indexer.tp<t>.safetensors`、`index.tp<t>.dsa.json` | DSA（§4.2） |
| `latup-bf16/latup.tp0..7.safetensors`、`index.latup.bf16.json` | 全ランク分の latent up（§4.3） |
| `model/` | 元のモデルの、`model-` で始まらない上の階層のファイル（`config.json`、`tiktoken.model`、`encoding_k3.py`、`model.safetensors.index.json` など）。窓口が読む |

元のモデルの `model.safetensors.index.json` の `weight_map` から、`language_model.` で始まり `.block_sparse_moe.experts.` を含まない
キー（2,580 個）を取り、1 つずつ次の決まりで切ります。名前と dtype は元のまま、切った部分のバイトを C の順に並べます。

| テンソル（層のものは `layers.<L>.` のあと） | 元の形 | ランク t の分 |
|---|---|---|
| `model.embed_tokens.weight`、`lm_head.weight` | [163840, 7168] | 行 20480t から 20,480 行 |
| ノルム（`input_layernorm`、`post_attention_layernorm`、`*_res_norm`、`*_res_proj`、`model.norm`、`model.output_attn_res_{norm,proj}`） | — | 全部 |
| KDA `self_attn.{q,k,v,g}_proj.weight` | [12288, 7168] | 行 1536t から 1,536 行 |
| KDA `self_attn.f_b_proj.weight` | [12288, 128] | 行 1536t から 1,536 行 |
| KDA `self_attn.b_proj.weight` | [96, 7168] | 行 12t から 12 行 |
| KDA `self_attn.{q,k,v}_conv1d.weight` | [12288, 1, 4] | 行 1536t から 1,536 行 |
| KDA `self_attn.o_proj.weight` | [7168, 12288] | 列 1536t から 1,536 列 |
| KDA `self_attn.dt_bias` | [12288] | 1536t から 1,536 個 |
| KDA `self_attn.f_a_proj.weight`、`self_attn.A_log`、`self_attn.o_norm.weight` | — | 全部（`A_log` は 96 ヘッドの値と 0 が 32 個の [128]。エンジンが自分の 12 ヘッドを取る） |
| MLA `self_attn.q_a_proj.weight`、`q_a_layernorm`、`kv_a_proj_with_mqa`、`kv_a_layernorm` | — | 全部 |
| MLA `self_attn.q_b_proj.weight` | [18432, 1536] | 行 2304t から 2,304 行（12 ヘッド × 192） |
| MLA `self_attn.kv_b_proj.weight` | [24576, 512] | 行 3072t から 3,072 行（12 ヘッド × 256） |
| MLA `self_attn.{g,o}_proj.weight` | KDA と同じ | KDA と同じ |
| MLA `self_attn.indexer.wq_b.weight` | [4096, 1536] | 行 512t から 512 行（§4.2 の DSA のファイルで全部に置き換わる） |
| MLA `self_attn.indexer.weights_proj.weight` | [32, 7168] | 行 4t から 4 行（同上） |
| MLA `self_attn.indexer.wk.weight`、`indexer.k_norm.{weight,bias}` | — | 全部 |
| MoE `block_sparse_moe.gate.weight`（router） | [896, 7168] | 行 112t から 112 行 |
| MoE `block_sparse_moe.gate.e_score_correction_bias`、`routed_expert_norm.weight` | — | 全部 |
| MoE `block_sparse_moe.routed_expert_down_proj.weight`（latent down） | [3584, 7168] | 行 448t から 448 行 |
| MoE `block_sparse_moe.routed_expert_up_proj.weight`（latent up） | [7168, 3584] | 行 896t から 896 行 |
| MoE `block_sparse_moe.shared_experts.{gate,up}_proj.weight` | [6144, 7168] | 行 768t から 768 行 |
| MoE `block_sparse_moe.shared_experts.down_proj.weight` | [7168, 6144] | 列 768t から 768 列 |
| 層 0 `mlp.{gate,up}_proj.weight` | [33792, 7168] | 行 4224t から 4,224 行 |
| 層 0 `mlp.down_proj.weight` | [7168, 33792] | 列 4224t から 4,224 列 |

- 道具（`tp8_reslice.py` の `ne_rule`）は、この表にない名前で止まります。
- ファイルは 4 GB ごとに分けています（`p00`〜`p03`）。ヘッダは 8 の倍数に空白で埋め、データは詰めて並べます。`__metadata__` は
  `{tp_rank, tp_world: 8, latent_split: "even", format: "pt", note}`。
- 索引 `index.tp<t>.even.json` = `{"metadata": {…}, "weight_map": {キー: "ne-even/<ファイル>"}}`。

### 4.2 DSA（`base/dsa/`）

長い文脈の索引（DSA）は、どのランクも 32 個の索引ヘッドの全部を使います。そのため、24 の MLA 層の `self_attn.indexer.wq_b.weight`
[4096, 1536] と `self_attn.indexer.weights_proj.weight` [32, 7168]（BF16、48 個）を、元のまま全部入れたファイルを置きます。

- `dsa/dsa-indexer.tp<t>.safetensors`: 層の順に wq_b、weights_proj。各テンソルの位置は 256 の倍数、データ部はファイルの 4096 から。
  `__metadata__` にランクを書かないので、**名前に `tp<t>` が付いていても、全ランクで同じバイト**です。
- `index.tp<t>.dsa.json` = `{"metadata": {…}, "weight_map": {48 個のキー: "dsa/dsa-indexer.tp<t>.safetensors"}}`。
- エンジンは文脈が 2,048 を超える設定（ふつうの起動は全部）で、`base` の索引からこの 48 個を外し、このファイルの全部で置き換えます。
  ないと `model: cannot read <根>/index.tp<r>.dsa.json` で止まります。

### 4.3 全ランク分の latent up（`base/latup-bf16/`、`ne5/latup-all/`）

長い prompt の読み込み（系列並列）では、各ランクが自分の行に latent up の全部をかけます。そのため、8 ランク分の latent up を
全ランクに置きます。全ランクで同じファイルです。

- BF16（`base`）: `latup-bf16/latup.tp<s>.safetensors`（s = 0..7）に、ランク s の 92 層の `…routed_expert_up_proj.weight` [896, 3584]
  BF16 を、名前に `@tp<s>` を付けて入れます（データ部は 64 の倍数から）。索引 `index.latup.bf16.json` =
  `{"metadata": {…}, "weight_map": {"<キー>@tp<s>": "latup-bf16/latup.tp<s>.safetensors"}}`。
- EXL3 5bit（`ne5`）: `latup-all/latup.tp<s>.safetensors` に、ランク s の `…routed_expert_up_proj.{trellis,suh,svh}`（`mcg` なし）を
  `@tp<s>` を付けて入れます。索引 `index.latup.json`。
- なくても起動します（読み込みが遅い道になります）。ただし、**ランクによってあったりなかったりすると起動しません**
  （`eng_init: the ranks differ in their latent-up slices of all ranks`）。

### 4.4 `ne5`（non-expert EXL3 5bit）

元は `source/ne-exl3-v3/ne-exl3-K5-L00..92.safetensors`（93 個。exllamav3 1.6.6、codebook mcg）です。1 つの行列は 4 つのテンソル
です（`<行列>` = `language_model.model.layers.<L>.<モジュール>`）。

| テンソル | dtype・形 | 意味 |
|---|---|---|
| `<行列>.trellis` | I16 [k/16, n/16, 16·K]（K = 5 なら最後は 80） | 16×16 のタイルごとの符号 |
| `<行列>.suh` | F16 [k] | 入力側の符号と大きさ |
| `<行列>.svh` | F16 [n] | 出力側の符号と大きさ |
| `<行列>.mcg` | I32 []（スカラー） | codebook の印。エンジンは読まない |

W [k, n] = diag(suh) · H · Ŵ · H · diag(svh)（H は 128×128 のアダマールを並べたブロック対角）。

EXL3 にする行列は 880 個です（エンジンはこの数を確かめます）。

- 層 0: `self_attn.{q,k,v,g,o}_proj`、`mlp.{gate,up,down}_proj`
- KDA の層: `self_attn.{q,k,v,g,o}_proj` と MoE の 5 つ
- MLA の層: `self_attn.{q_b,g,o}_proj` と MoE の 5 つ（`q_a`・`kv_a`・`kv_b` は `base` の BF16 のまま）
- MoE の 5 つ: `block_sparse_moe.shared_experts.{gate,up,down}_proj`、`block_sparse_moe.routed_expert_{up,down}_proj`

切り方は §4.1 の表と同じ向きです。行列を量子化し直さず、バイトを切り出すだけです。

| §4.1 の切り方 | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| 行（出力）a から b | `[:, a/16 : b/16, :]` | 全部 | `[a : b]` | そのまま |
| 列（入力）a から b | `[a/16 : b/16, :, :]` | `[a : b]` | 全部 | そのまま |

- a と b は 128 の倍数でなければなりません（アダマールのブロックを割らないため）。
- **latent down だけ切り方が違います**。448 は 128 の倍数ではないので、ランク 0〜3 は 512 行、4〜7 は 384 行です（始まりは
  0, 512, 1024, 1536, 2048, 2432, 2816, 3200）。エンジンは `K31_NE` から同じ分け方を決めます（BF16 なら 448 ずつ）。
- ファイル `ne-exl3-K5/ne-exl3-K5.tp<t>.p00..p02.safetensors`（2 GB を超えたら層の切れ目で次へ）、索引 `index.tp<t>.exl3-K5.json`。
  エンジンは `<行列>.trellis` が索引にある行列の `base` の `<行列>.weight` を読みません。
- `ne5` には §4.3 の `latup-all/` と `index.latup.json` も入ります。

### 4.5 `head6`（出力層 EXL3 6bit）

元は `source/ne-exl3-v3/ne-exl3-K6-head.safetensors` の `language_model.lm_head.{trellis,suh,svh,mcg}`（k = 7168、n = 163840）。語彙の
行で切ります: `trellis[:, 1280t : 1280t + 1280, :]`（[448, 1280, 96]）、`svh[20480t : 20480t + 20480]`、`suh` と `mcg` は全部。

- ファイル `head-exl3-K6/head-exl3-K6.tp<t>.safetensors`、索引 `index.tp<t>.head-K6.json`。
- これを使うとき、エンジンは `base` の `lm_head.weight` を読みません。DSpark も同じ出力層を使います。

### 4.6 `dspark`

元の 5 ファイルを、切らずにそのまま全 TP 台の `dspark/dspark/` に置きます（フォルダが 2 重になります。つないだ先が
`/w/tp8/dspark` になるため）。各ランクは読み込むときに自分の分を切ります。エンジンが読むのは `config.json` と `model.safetensors`
だけです。

## 5. マップ（PEXMAP1）

どの expert を TP で計算し、どれをどの Pendant で計算するかの表です。little endian、詰め物なし。

| 位置 | 大きさ | 中身 |
|---|---|---|
| 0 | 8 | `PEXMAP1\0`（8 バイト目は 0） |
| 8 | 4 | int32 `n_pex`: Pendant のスロットの数（1〜8） |
| 12 | 4 × n_pex | int32 `home[p]`: スロット p の Pendant がつながる TP のランク（0〜7） |
| 12 + 4 × n_pex | 93 × 896 | int8 `owner[L][e]`（L = 0..92、e = 0..895 の順）: −1 = TP、p = スロット p の Pendant |

- 大きさは 12 + 4 × n_pex + 83,328 バイトです（`standard-map.bin` は n_pex 8 で 83,372、`pendant4-map.bin` は n_pex 4 で 83,356）。
- 層 0 の行は全部 −1 にします（層 0 に expert はありません）。
- **owner −1（TP）の expert は 8 ランクに分けて持ちます**。各ランクが中間の幅 3,072 のうち 384 を受け持ちます（§6・§7 の
  「スライス」）。**Pendant が持つ expert は、8 つのスライスを全部** その Pendant が持ち、8 ランクの分を代わりに計算します。
- 台の中での expert の並び順は意味を持ちません（エンジンは名前で探し、層ごとに 896 個の表を作ります）。
- 同梱のマップ: `standard-map.bin` は home `[7, 6, 5, 2, 0, 1, 3, 4]`、1 層に TP 384 個・各 Pendant 64 個。`pendant4-map.bin` は
  home `[7, 6, 5, 2]`、TP 529 個・各 Pendant 91〜92 個。

**割り当て ID（aid）**: 部品の名前 `experts-<形式>-<aid>` の aid は、**`n_pex`（4 バイト）と owner の全部（83,328 バイト）を続けた
バイト列の sha256 の先頭 8 桁**です。先頭の印と home は入りません。

    aid = sha256(map[8:12] + map[12 + 4 * n_pex:]).hexdigest()[:8]     # standard-map → 58d9739e、pendant4-map → 957a2cfd

home だけが違うマップは同じ aid になります。道具はそれを同じ部品の上に作ることを断ります（前の部品を消してから作ります）。

**誰が何を確かめるか**:

| 確かめること | エンジン・pexd | 道具 |
|---|---|---|
| 先頭の印 | する | する |
| n_pex が 1〜8 | する | する |
| ファイルの大きさがちょうど | しない（必要な分だけ読む） | する |
| home が 0〜7 | する | する。さらに **全部違うこと** |
| owner が −1〜n_pex−1 | する | する（層 1〜92） |
| どの層も TP に 1 個以上残す | しない（ただし、あるランクに expert が 0 個の層があると `model: L… moe_layer_init failed`、混成では `… no expert on this rank` で止まる） | する（`layer L keeps no expert on TP`） |
| マップと部品が合っているか | **しない**（合わないと「missing tensor」で止まるだけ） | 記録の aid で照らす |

- エンジンは TP 8 のときだけ Pendant を使えます。各ランクは `home == 自分のランク` のスロットを受け持ち、それぞれに
  `K31_PEX_LINK` の項（`p:dev:ip:port`）が要ります。
- 1 層の計算は、いちばん遅い Pendant を待ちます。Pendant ごとの expert の数をそろえるだけでなく、よく呼ばれる expert が 1 台に
  偏らないようにしてください。

## 6. expert の部品: MXFP4（`experts-mxfp4-<aid>`）

### 元

元のモデルの `language_model.model.layers.<L>.block_sparse_moe.experts.<e>.{w1,w2,w3}.{weight_packed,weight_scale}`
（L = 1..92、e = 0..895、`mxfp4-pack-quantized`、32 個で 1 つの scale）。

- 形: w1・w3 は [N 3072][K 3584]、w2 は [3584][3072]。
- `weight_packed` U8 [N][K/2]: 1 行のバイト b に入力 2b（下位 4 ビット）と 2b+1（上位）。4 ビット = 符号ビット << 3 | 値の番号、
  番号 0〜7 → {0, 0.5, 1, 1.5, 2, 3, 4, 6}。
- `weight_scale` U8 [N][K/32]: 入力 32j〜32j+31 に 2^(s − 127) をかける。
- 1 expert = 3 × (N·K/2 + N·K/32) = 17,547,264 バイト。

**scale の決まり（エンジンが求めること）**: エンジンの復号は s = 2〜252 で正確です。s = 0 のグループは、元の計算でも 0 になるので、
「0（符号は残す）、s = 127」に書き換えます（`weight_packed` のそのグループの 16 バイトを `& 0x88`）。s が 1 か 253〜255 の
グループがあれば、作れません（元のモデルにはありません）。

### TP 8 のスライス

| 行列 | スライス t（t = 0..7） | スライスの形 [N][K] |
|---|---|---|
| w1・w3（出力で分ける） | `weight_packed` と `weight_scale` の行 384t から 384 行 | [384][3584] |
| w2（入力で分ける） | `weight_packed` の列 192t から 192 列、`weight_scale` の列 12t から 12 列 | [3584][384] |

### MX4T の並び（スライスの中のバイトの順）

スライス [N][K] を、272 バイトのブロック [K/32][N/16] に並べ替えます。ブロック (j, c) は出力 16c〜16c+15、入力 32j〜32j+31 です。
ブロックの位置は `(j × (N/16) + c) × 272`。

- バイト 0〜127 はタイル 0（入力 32j〜32j+15）、128〜255 はタイル 1（入力 32j+16〜32j+31）。1 つのタイル = 32 レーン × 4 バイト。
  レーン = 4g + u（g = 0..7、u = 0..3）のバイト bp = 2w + h（w = 0..1、h = 0..1）に、出力 16c + g + 8h の、入力（タイルの最初）+ 2u + 8w と
  その次の 1 つが入った元のバイトを置きます。
- バイト 256〜271 は scale。バイト 256 + 2g + h = 出力 16c + g + 8h のグループ j の scale。
- numpy では（`wp` = スライスの `weight_packed` [N][K/2]、`sc` = スライスの `weight_scale` [N][K/32]、`nt = N/16`、`nk = K/32`）:

      a = wp.reshape(nt, 2, 8, nk, 2, 2, 4).transpose(3, 0, 4, 2, 6, 5, 1).reshape(nk, nt, 256)
      s = sc.reshape(nt, 2, 8, nk).transpose(3, 0, 2, 1).reshape(nk, nt, 16)
      mx4t = np.concatenate([a, s], axis=2).reshape(-1)

- どの行列のスライスも **731,136 バイト** です（112 × 24 × 272。元のバイト数と同じ）。テンソルは U8 [731136]、位置は 16 の倍数
  （エンジンが求めること）。

### ファイル

| 持つ台 | パス（部品の中） | テンソルの名前 | 中身 |
|---|---|---|---|
| TP ランク t（owner −1） | `expertsmx/L<LL>/src<Q>.safetensors`（Q = e % 8） | `…experts.<e>.<w>.mx4` | ランク t のスライス |
| Pendant スロット p | `pex/p<p>/L<LL>.q<Q>.safetensors`（Q = e % 8） | `…experts.<e>.<w>.mx4@tp<s>`（s = 0..7） | 8 つのスライス全部 |

- `<LL>` は 2 桁の層（`L01`〜`L92`）。`<w>` は `w1`、`w2`、`w3`。中は expert の番号の順、w1・w2・w3、（Pendant は）s の順。
- 持つ expert がない組み合わせのファイルは作りません。
- **Pendant のファイルの名前は決まっています**（pexd が `L<LL>.q<i>` を全部探して、`@tp<s>` の名前で集めます）。TP のファイルの名前は、
  エンジンにとっては索引が指していれば自由です。ただし道具の `mx4_pack.py index` を使うなら、`expertsmx/L<LL>/src*.safetensors` に置き、
  データ部を 4096、テンソルを 64 の倍数にします。
- 道具の決まり: データ部は 4096 の倍数から、テンソルは詰めて 731,136 バイトずつ。`__metadata__` = `{"format": "mx4t", "layer", "source",
  "tp_rank" か "pex", "experts"}`（値は全部文字列）。各ファイルに `<ファイル>.sha256`。1 行目は
  `# mx4t layer L source Q: scale-0 groups rewritten in this layer N`（N はその層・その Q 全体の数）、2 行目からは「s = 0 を書き換えた
  あとの `weight_packed` のスライスに `weight_scale` のスライスを続けたものの sha256、空白 2 つ、名前」。
- TP のランク t の索引 `index.tp<t>.mx4.json` = `{"metadata": {"format": "mx4t", "layers": "1-92", "rank": t, "keys": …, "map": …},
  "weight_map": {名前: "expertsmx/L<LL>/src<Q>.safetensors"}}`。マップで TP の expert の w1・w2・w3 が全部あり、Pendant の expert が
  1 つもないこと。
- マップを `map.bin` として、部品の中（全 TP 台と使う Pendant 台）に置きます。

## 7. expert の部品: EXL3 3bit（`experts-exl3-3-<aid>`）

### 元

`source/exl3-3-v3/experts-L<LL>.rank<R>.safetensors`: 層 L の、番号が e % 8 == R の 112 個の expert の、切っていない行列です
（`experts-L<LL>.rank<R>.json` は量子化の記録で、切るときは読みません）。1 つの expert の 1 行列は 4 テンソル（§4.4 と同じ）:

| 行列 | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| w1・w3 | I16 [224, 192, 48] | F16 [3584] | F16 [3072] | I32 [] |
| w2 | I16 [192, 224, 48] | F16 [3072] | F16 [3584] | I32 [] |

### TP 8 のスライス（タイルを丸ごと。量子化し直さない）

| 行列 | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| w1・w3（出力で分ける） | `[:, 24t : 24t + 24, :]` → [224, 24, 48] | 全部 | `[384t : 384t + 384]` | そのまま |
| w2（入力で分ける） | `[24t : 24t + 24, :, :]` → [24, 224, 48] | `[384t : 384t + 384]` | 全部 | そのまま |

1 スライス = 3 × (516,096 + 7,168 + 768 + 4) = 1,572,108 バイト。

### ファイル

| 持つ台 | パス（部品の中） | 中身 |
|---|---|---|
| TP ランク t | `experts3/L<LL>/src<R>.safetensors`（R = e % 8） | ランク t のスライス。名前は元のまま（印を付けない） |
| Pendant スロット p | `pex/p<p>/L<LL>.s<t>.safetensors`（t = 0..7） | その層で持つ全 expert のスライス t。名前は元のまま |

- **Pendant のファイルの名前は決まっています**。持つ expert がある層では、8 つの `L<LL>.s0..s7` が全部要ります。
- 1 つの（層、台）の中で K（ビット数）は 1 つだけ。エンジンは K = 2〜4 を読めます。
- 位置: エンジンが求めるのは `trellis`・`suh`・`svh` が 4 の倍数。道具は 64 の倍数に置き、`mcg` を最後に 4 の倍数で詰めます。
  データ部は 4096 の倍数から。`__metadata__` = `{"format": "exl3", "K", "layer", "source", "tp_rank", "experts"}`（Pendant は `"pex", "slice",
  "experts"`。値は全部文字列）。道具の `x3_pack.py index` を使うなら、`experts<K>/L<LL>/src*.safetensors` に置き、データ部を 4096、
  `trellis`・`suh`・`svh` を 64、`mcg` を 4 の倍数にします。
- TP のランク t の索引 `index.tp<t>.x3.json` = `{"metadata": {"format": "exl3", "K": 3, "layers", "rank", "keys", "map"},
  "weight_map": {名前: "experts3/L<LL>/src<R>.safetensors"}}`。道具の索引は `mcg` もあることを求めます（エンジンは読みません）。
- マップを `map.bin` として置くのは §6 と同じです。

## 8. 3/4 bit の混成

12 台の推奨の構成です。同じマップの EXL3 3bit の部品と MXFP4 の部品を **両方とも丸ごと** 各台に置き、expert ごとにどちらか
一方を読みます。

### 割り当て（`weights/mixes/<名前>.u8` と `.json`、`.usage`）

ランチャーは `weights/mixes/` と、パネルが保存した `panel/mixes/` の両方を読みます。

- `.u8`: 83,328 バイト = u8 [93][896]（位置 L × 896 + e）。1 = MXFP4 で読む、0 = EXL3 3bit で読む。層 0 は全部 0。マップに
  よらないバイト列です（どこで計算するかは、使うマップか配置が決めます）。
- `.json`: `{"schema": 1, "name", "kind": "mix", "base": <EXL3 3bit の部品>, "mx": <MXFP4 の部品>, "aid", "n_mx", "sha256": <.u8 の sha256>,
  "extra_bytes_an_expert", "nodes": {"tp": {"mx", "extra_bytes", "extra_bytes_a_rank"}, "p0": {"mx", "extra_bytes"}, …}, "layers_mixed",
  "source": {…}, "usage_share"?, "placement"?: <配置の名前>}`。名前の既定は `mix-<n_mx>-<sha256 の先頭 8 桁>`。
  `extra_bytes_an_expert` は、2 つの部品の記録の合計バイトから出した expert 1 個あたりの増え分（同梱では 4,959,502。ファイルのヘッダや
  詰め物も入るので、下のテンソルだけの 4,970,400 とは少しずれます）で、道具が
  上限と比べるときと、パネルが新しい割り当てのバイト数を出すときに使います。手で書くときも入れてください。
- ランチャーが確かめること: `kind`、名前、大きさ、0/1、層 0、sha256。さらに、`base` が選んだ expert の部品で EXL3 3bit であること、
  `mx` が `verified` の MXFP4 の部品であること、aid が同じこと、配置との組（§9）。
- `.usage`: その割り当てを選んだ回数（下の学習データの形）。
- 同梱の割り当ては、TP 14,664 個 + Pendant 各 632 個 = 17,192 個が MXFP4 です（TP 1 ランク 9.1 GB、Pendant 1 台 3.14 GB の増え分で、
  下の道具の既定の上限より多い）。

**メモリの見積もり**: MXFP4 にすると、expert 1 個あたり 17,547,264 − 12,576,864 = 4,970,400 バイト増えます。TP の expert は 8 ランクに
分かれるので、1 ランクあたり 4,970,400 × (TP で MXFP4 にした数) / 8。Pendant は 4,970,400 × (その Pendant で MXFP4 にした数)。
道具の既定の上限は、TP 1 ランク 8.7 GB、Pendant 1 台 3.0 GB です。

**起動のとき**: エンジンは `K31_X3=1`（全層）と `K31_XMIX=<.u8>` で動き、expert ごとに選んだ形のテンソルだけを読みます
（MXFP4 は `index.tp<r>.mx4.json` から、EXL3 は `index.tp<r>.x3.json` から）。Pendant は、全部 EXL3 の層は `L<LL>.s<t>` を、全部
MXFP4 の層は `L<LL>.q<i>` を、混ざる層は名前ごとに読みます（MXFP4 は `K31_PEX_DIR2` の部品から）。

**稼働中の入れ替え**（パネルの [ BITS ]）: 同じ台の中で、EXL3 の expert u を MXFP4 に、MXFP4 の expert d を EXL3 にする組を作り、
u の MXFP4 のバイトを d の MXFP4 の場所に、d の EXL3 のバイトを u の EXL3 の場所に書き、表を入れ替えます。メモリを新しく取らない
ので、**台ごとの MXFP4 の数は変わりません**。新しいバイトはその台の部品のファイルから読むので、**両方の部品が台に残っている
必要があります**。1 つの（層、台）が片方の形だけだと、そこは入れ替えられません。

### 組み合わせ（`weights/combos/<id>.json`）

`id = "combo-" + sha256("<EXL3 3bit の部品>|<MXFP4 の部品>")[:8]`。フィールド: `schema`、`id`、`kind: "combo"`、`label`（1〜64 文字、
1 行）、`base`、`mx`、`aid`、`map_src`、`n_pex`、`first`（最初の割り当て）、`first_how`、`made_unix`。2 つの部品が `verified` で、
aid が同じであること。

### 学習データ（`panel/usage/<名前>.json`、形式 `k31-usage`）

    {"format": "k31-usage", "version": 1, "name": …, "kind": "seed" | "set" | "learn", "saved_unix": …, "mix": …,
     "layers": [1, 92], "experts": 896, "rows": {"decode": …, "prompt": …},
     "total": {"decode": <base64 の u64 LE [92 × 896]>, "prompt": <同じ>}}

- 位置は (L − 1) × 896 + e。`decode` は確かめて残った decode の行（当たらなかった下書きは数えない）ごとに、選ばれた expert に +1、`prompt` は prompt の読み込みの回数。1 層の
  合計は 16 × 行の数です。
- `kind`: `seed` は同梱、`set` は割り当ての `.usage`、`learn` はパネルの「学習データ保存」。Version 20261205-fa872365 より前の版は、止めるたびに `run` も書きました。
- 割り当てを選ぶときの点数は 0.7 × decode + 0.3 × prompt。選び方は道具によって違います。
  - `k31_mix.py select`・組み合わせを作るとき: 点数の高い順に、台ごとの上限（バイト）まで MXFP4 にします。点数 0 は選びません。
  - パネルの「expert最適化」と、配置の最初の割り当て: 今の割り当てと同じ台ごとの数を、点数の高い順に選びます。足りない分は
    今の割り当ての expert、次に番号の順で埋めます（点数 0 も入ります）。
  - 稼働中に入れ替えるとき: さらに、片方の形だけの（層、台）は変えず、ほかの（層、台）には両方の形を 1 個以上ずつ残します。

## 9. 配置（`weights/placements/<名前>.{json,map}`）

マップから、expert を TP と Pendant の間で動かしたものです。

- `.map` は完全なマップ（§5、マップと同じ n_pex と home）。`.json` の `map_sha256` はその sha256、`aid` は元の部品の aid です
  （配置は部品ではありません）。
- 決まり: 各 Pendant の層ごとの数は元のマップと同じ。動くのは TP ↔ Pendant だけ（Pendant から Pendant へは動かさない）。層ごとに、
  Pendant の点数の割合（「Pendant 割合」）が目標より低ければ、TP のいちばん点数の高いものと Pendant のいちばん低いものを入れ替え、
  高ければ逆に Pendant のいちばん高いものと TP のいちばん低いものを入れ替えて、目標にいちばん近いところで止めます。元から Pendant に
  いた expert はその Pendant に残り、TP から来たものは点数の高い順に、点数の合計が軽い Pendant へ入ります。
- 各台には `weights/placements/<名前>/` に、動いた expert のスライスだけを置きます。TP ランク t: `place/L<LL>.p<p>.safetensors`
  （Pendant p から来た expert のスライス t。EXL3 は元の名前、MXFP4 は `….mx4`）、部品の索引から Pendant へ行ったものを除き `place/…`
  を足した `index.tp<t>.x3.json`・`.mx4.json`、`map.bin`、`PLACE.json`（最後に書く。「この台は持っている」の印）。Pendant p:
  `pex/p<p>/L<LL>.s<t>.safetensors` と `L<LL>.q<t>.safetensors`（ここでの t は TP のスライスの番号で、§6 の Q とは
  意味が違います。pexd は `L<LL>.q*` を全部開いて名前で集めるので、番号の意味は問いません）、`map.bin`、`PLACE.json`。
- 起動では、配置の `map.bin` が部品のマップの代わりになり、TP は配置の索引と `place/` を、Pendant は `K31_PEX_DIR3` を読みます。
- 配置は、その配置の割り当て（`.json` の `placement` が配置の名前）と組でしか起動できません。逆に `placement` を持つ割り当ては、
  その配置なしでは使えません。`k31_mix.py import` には配置を指す引数がないので、配置用の割り当てを手で作るときは `.json` に
  `"placement"` を書き足します。配置も `weights/placements/` と、パネルが保存した `panel/placements/` の両方から読みます。

## 10. 起動のときに確かめること・出る誤り

起動の前に、スクリプト（`k31ctl.sh`）が次で止めます（混成の MXFP4 の部品の行は、先頭に `MIX ` が付きます）。

- `FAILED the part X is not there` / `… is <state>` / `rank r is on …`（記録がない、確かめていない、台が違う）
- `FAILED <部品>: slot p is on <台> (cabled to …), its home rank r is <台>`（Pendant の台とマップの home が合わない）
- `NODE <id> ng <部品>: N files missing or of another size`

エンジン（各ランク）は、索引とファイルの誤り（`cannot read`、`bad json`、`st_open`、`not in`）ならその 1 行で止まります。読み込んだ
あとの確かめ（下の表の `missing tensor` から）は全部を出してから `[rank r] model: N errors` で止まり、そのあとの準備の誤りは
`[rank r] eng_init failed` で止まります。**ヘッダが壊れていると、何も出さずに終わることがあります**（§3）。

| 誤り | 意味 |
|---|---|
| `model: cannot read <根>/<索引>` | 索引がない。`K31_NE`・`K31_HEAD` を書き忘れて `index.tp<r>.exl3-K5.json`・`index.tp<r>.head-K6.json` がない、DSA の `index.tp<r>.dsa.json` がない、もこれ |
| `model: bad json <パス>` | 索引の JSON が壊れている |
| `st_open: cannot open …` / `st_open: bad header …` | ファイルがない・ヘッダが壊れている |
| `model: <名前> not in <パス>` | 索引が指すファイルにその名前がない |
| `model: missing tensor <名前>` | 要るテンソルがどの索引にもない（マップと部品が合わないときもこれ） |
| `model: <名前> dtype X, want …` / `dim0 … want …` / `dim1 …` | dtype か形が違う |
| `model: <名前> trellis shape/dtype unexpected (want [k/16,n/16,16K])` | EXL3 の形が違う |
| `model: L… e… <w> shape …x… K…` | TP の EXL3 の expert の形・K が違う |
| `model: <名前>: want U8 [731136], 16-byte aligned` | MXFP4 の expert の大きさか位置が違う |
| `model: expected 880 EXL3 non-expert matrices` | `ne5` の行列の数が違う |
| `model: K6 head missing` / `model: no head weights` | head-K6 の索引に出力層がない・出力層がどの形にもない |
| `model: L… matrix slot … has neither BF16 nor EXL3 weights` | non-expert の行列がどちらの形でもない |
| `model: L… indexer weights not 16-byte aligned` | DSA の索引の行列（`wk` は `base`）の位置 |
| `model: <名前> (<dtype>, N dims) cannot be held as P12` | `K31_NE_P12=1`（BF16 のときのランチャーの既定）で読めないテンソル |
| `layer … latent-up slice of rank … missing in index.latup.json` | EXL3 の全ランク分の latent up の一部がない |
| `layer … BF16 latent-up slice of rank … missing in index.latup.bf16.json` / `… P12 latent-up slice of rank … missing …` | BF16 の全ランク分の latent up の一部がない |
| `eng_init: the ranks differ in their latent-up slices of all ranks …` | latent up がランクによってある・ない |
| `model: L… moe_layer_init failed` | EXL3 の層で、あるランクの expert が 0 個、層の中で K が混ざっている、`trellis`・`suh`・`svh` の位置が 4 の倍数でない |
| `model: L… moe_layer_init_mx4 failed` / `… moe_layer_init_mix failed` | MXFP4 の層・混成の層の準備ができない |
| `model: L… (K31_XMIX): no expert on this rank` | 混成の層で、あるランクの expert が 0 個 |

pexd（Pendant）:

| 誤り | 意味 |
|---|---|
| `pex: …: L… expert … <w> slice … missing` | 持つはずの MXFP4 の expert のスライスがない（混成では末尾に `(MXFP4)`） |
| `pex: <ファイル>: expert e <w> missing` | 持つはずの EXL3 の expert がない |
| `pex: <ファイル>: expert e <w> shape …x… K…` | EXL3 の expert の形が違う・K が混ざっている |
| `layer … has neither L<LL>.s0… nor L<LL>.q<Q>…` | その層のファイルがない |
| `pex: …: misaligned` | EXL3 のテンソルの位置が 4 の倍数でない |
| `unexpected (dtype, size, alignment or a second copy)` | MXFP4 のテンソルの大きさ・位置・重なり |

読み終えると、pexd は `pexd <p>: <n> experts in <m> layers, <x> GB of slices loaded in <s> s, device free <f> GB` を出します。

## 11. 手で作る手順

### (a) non-expert の部品（8 ランク）

    ORIG = source/original/Kimi-K3.1-Pro ; NE = source/ne-exl3-v3 ; DSP = source/dspark/Kimi-K3.1-Pro-DSpark
    for t in 0..7:                                 # t = roles.tp_nodes の順（head が 0）
      P = <ランク t の台の置き場>/weights/parts
      # base
      for key in ORIG の weight_map（"language_model." で始まり ".block_sparse_moe.experts." を含まない 2,580 個）:
          x = そのテンソル（dtype のまま）
          P/base/ne-even/*.safetensors に、§4.1 の表で切った x を名前のまま書く
      P/base/index.tp{t}.even.json = {"weight_map": {key: "ne-even/<ファイル>"}}
      P/base/dsa/dsa-indexer.tp{t}.safetensors = 24 の MLA 層の indexer.wq_b と indexer.weights_proj（切らない）  # §4.2
      P/base/index.tp{t}.dsa.json
      for s in 0..7: P/base/latup-bf16/latup.tp{s}.safetensors = ランク s の latent up（92 層）を "<key>@tp{s}" で  # §4.3
      P/base/index.latup.bf16.json
      ORIG の "model-" で始まらない上の階層のファイル → P/base/model/
      # ne5（EXL3 5bit を使うとき）
      for NE/ne-exl3-K5-L00..92.safetensors の各行列: §4.4 の表で切る（a・b は 128 の倍数、latent down は 512/384）
      P/ne5/ne-exl3-K5/*.safetensors、P/ne5/index.tp{t}.exl3-K5.json
      P/ne5/latup-all/latup.tp{0..7}.safetensors、P/ne5/index.latup.json
      # head6（EXL3 6bit を使うとき）
      P/head6/head-exl3-K6/head-exl3-K6.tp{t}.safetensors、P/head6/index.tp{t}.head-K6.json   # §4.5
      # dspark
      DSP の 5 ファイル → P/dspark/dspark/

### (b) expert の部品（あるマップで）

    n, home, owner = マップを読む（§5）; aid = sha256(map[8:12] + map[12+4n:])[:8]
    for L in 1..92, e in 0..895:
      o = owner[L][e]
      MXFP4: for w in w1, w2, w3:
          wp, sc = weight_packed, weight_scale（scale 0 のグループを書き換え、1・253〜255 があれば止める）    # §6
          for t in 0..7: blob = mx4t(スライス t)                                                          # 731,136 バイト
            o == -1 → ランク t の台: experts-mxfp4-<aid>/expertsmx/L{L:02}/src{e%8}.safetensors に "…experts.{e}.{w}.mx4"
            o == p  → スロット p の Pendant: experts-mxfp4-<aid>/pex/p{p}/L{L:02}.q{e%8}.safetensors に "…experts.{e}.{w}.mx4@tp{t}"
      EXL3 3bit: experts-L{L:02}.rank{e%8}.safetensors の w1・w2・w3 の trellis・suh・svh・mcg を
          for t in 0..7: §7 の表でスライス t を切る
            o == -1 → ランク t: experts-exl3-3-<aid>/experts3/L{L:02}/src{e%8}.safetensors（名前はそのまま）
            o == p  → Pendant p: experts-exl3-3-<aid>/pex/p{p}/L{L:02}.s{t}.safetensors（名前はそのまま）
    各ランク t の索引: index.tp{t}.mx4.json / index.tp{t}.x3.json
    マップを <部品>/map.bin として全 TP 台と使う Pendant 台に置く

- 道具の `mx4_pack.py` と `x3_pack.py` は、ほかの道具がなくても単独で動きます（Python 3。`mx4_pack.py` は numpy も要る）。
  - `index` は手で作ったものにも使えます。置き場所と位置の条件は §6・§7 の「道具の `index` を使うなら」です。
  - `check` は道具の出力の形が要ります。`mx4_pack.py check` は各ファイルの `.sha256` を、`x3_pack.py check` は元の EXL3（`--src`）と
    pack の出力の並び（`tp<t>/experts<K>/…`、`pex/p<p>/…`、`.sha256.json`）を読むので、手で作ったファイルや各台に配った部品には
    使えません。手で作ったものは、§10 のとおり起動して確かめます。

### (c) 新しいマップ（たとえば Pendant 6 台）

1. `topology.yaml` に Pendant 6 台を書き、それぞれの `link.peer` を違う TP 台にします（1 本のケーブルに 1 台）。home はそのランク
   （たとえば `[7, 6, 5, 2, 0, 1]`）。
2. 層ごとに、Pendant に渡す expert を決めます。
   - どの層も TP に 1 個以上残し、層 0 は全部 −1 にします。
   - 各 Pendant の数をそろえ、よく呼ばれる expert が 1 台に偏らないようにします。
   - 呼ばれる回数は、学習データ（§8）が使えます。
3. メモリを見積もります（expert の分だけ）。
   - B = 1 expert のバイト数。EXL3 3bit は 12,576,864、MXFP4 は 17,547,264 です。
   - Pendant 1 台 = 92 × (1 層に持つ数) × B。
   - TP 1 ランク = 92 × (1 層の TP の数) × B / 8。
   - 動いている目安（作り手の艦隊）:
     - Pendant 1 台に 1 層 91〜92 個の EXL3 3bit で約 106.3 GB（混成で +3 GB、起動後の空き約 5 GB）。
     - TP 1 ランクに 1 層 529 個の EXL3 3bit で 76.5 GB（混成で +9 GB、non-expert EXL3 5bit と KV 1.31M トークンで空き約 5 GB）。
4. §5 の形で書き、`source/maps/<名前>.bin` に置きます。
   - 道具はマップとして登録します。`k31-weights make experts --map <名前> --format …` で部品を作れます。
   - 新しいマップは aid が変わります。前のマップの割り当て・配置・組み合わせは、そのまま使えません。
   - 割り当ての `.u8` はマップによらないので、新しい組み合わせの割り当てとして読み込み直せます（`k31_mix.py import`）。

### (d) 割り当てを手で作る

- 83,328 バイトの u8 を作ります（[L][e]、1 = MXFP4、層 0 は 0）。
- `.json` を書きます。`kind: "mix"`、`name` = ファイルの名前（拡張子なし）、`base`・`mx` = 2 つの部品、`aid` = その aid、`sha256` = `.u8` の sha256、
  `extra_bytes_an_expert`（§8）。配置用なら `placement` も。`k31_mix.py import --u8 <ファイル> --base <EXL3 3bit の部品> --mx <MXFP4 の部品>`
  でも作れます（`placement` は付かないので、要るなら書き足します）。
- 台ごとのメモリは §8 の式で見積もります。
- 稼働中に選び直すなら、どの（層、台）にも MXFP4 と EXL3 を 1 個以上ずつ入れておきます。

### (e) 手で作った部品を起動に使う

ランチャーは、記録のある `verified` の部品しか使いません。

1. head の `weights/catalog/<部品>.json` を §2.3 の形で書きます。
   - `state` は `made` にします。
   - `placement` は今のトポロジーのとおりに書きます。
   - `nodes` には、各台の全ファイルの `[部品の中のパス, 大きさ, sha256]` を書きます。
   - expert の部品なら `map` と `layers` も書きます。
2. `~/expertatlas/kimi31/bin/k31-weights verify <部品>` を実行します。各台がファイルを読み直して sha256 を比べ、全部合えば `verified` になります。
3. 起動画面で選びます。

この手順は、作り手の艦隊では試していません。

## 12. エンジンにできないこと

- Pendant 付き標準部品モード（`parts/`）では TP は 8 固定（Pendant は 8 台まで。1 本のケーブルに Pendant 2 台は不可）。一方、共通最小単位 `Slice-8` モード（`s8_cache/`）では **TP 8 単体（8 台）** および **Dual-Half `Slice-8` による TP 4 単体（4 台、各ランクが `s(2r)` と `s(2r+1)` を担当）** に対応します。
- 標準部品モードの EXL3 K は 2〜4（混成は MXFP4 と EXL3 の 1 つの K の組）。`Slice-8` モードでは **`EXL3 K=1 / K=2 / K=3`** と **`ARQ 3-bit (R1) / 4-bit (Direct R2)` 同時バディプール**（TP4 の `1/2/3/4-bit` 全常駐および 2パス Decode アリーナを含む）に対応します。
- MXFP4 の scale 1・253〜255。
- 稼働中の 3/4 bit の入れ替えで、台ごとの MXFP4 の数を変えること。稼働中に TP と Pendant の間で動かすこと（パネルの
  「expert移動」）は、全部 MXFP4 のときだけです。
- 配置で、Pendant から Pendant へ動かすこと。マップと違う n_pex や home の配置。
- マップと部品が合っているかは確かめません。ランクの違うファイルも、形が合えば読みます。

## 13. 大きさの目安（1 台あたり）

| 部品 | TP 1 台 | Pendant 1 台 |
|---|---|---|
| `base` | 約 20.1 GB（non-expert 15.0、latent up 全ランク分 4.7、DSA 0.3、model/ 0.06） | — |
| `ne5` | 約 5.7 GB（ランク 0〜3）/ 5.6 GB（4〜7） | — |
| `head6` | 0.11 GB | — |
| `dspark` | 4.96 GB | — |
| `experts-mxfp4-58d9739e`（standard-map） | 77.5 GB | 103.3 GB |
| `experts-exl3-3-957a2cfd`（pendant4-map） | 76.5 GB | 約 106.3 GB |
| `experts-mxfp4-957a2cfd`（pendant4-map。混成用） | 106.8 GB | 約 148.2 GB |
| `vision`（`parts/vision/vision.safetensors`、`MoonViT + PatchMergerV2` 168 BF16 テンソル、64B 整列） | `0.89 GB`（指定エンコーダ `TP Rank 1` と `head` 抽出元のみ。他 TP は `0 B`） | — |
| `s8_cache/`（8 台 TP8 単体 Slice-8） | `ne` 約 5.8 GB + `x3` 約 121 GB + `mx4` 約 27〜174 GB（または `x2` 約 82 GB + `r1`/`r2` 約 7〜9 GB） | — |
| `s8_cache/`（4 台 TP4 単体 Dual-Half Slice-8） | `1/2/3/4-bit` 全常駐時: VRAM 常駐 約 96.6 GB/台（`x1` + `x2` + `r1`/`r2` + `ne` + `dspark`） | — |
