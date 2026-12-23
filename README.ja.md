# Expert Atlas Kimi K3.1-Pro

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

Kimi K3.1-Pro（Moonshot AI。92 層・各層 896 expert・公開時 1.56 TB、および 27 層 MoonViT 画像エンコーダ）を
NVIDIA DGX Spark（GB10、1 台 128 GB 統合メモリ）で動かす一式です。expert を公開時のまま（MXFP4）使う **16 台**、
Pendant 4 台の **12 台**、Pendant なしの **8 台（TP8 単体・Slice-8）** に加え、わずか **4 台（TP4 単体・100 % VRAM 常駐
`1/2/3/4-bit` ＋ ライブ切替式 `高精度 2パス Self-SpecTree Decode`）**、およびネイティブ C++/CUDA マルチモーダル
**Vision（`MoonViT` BF16）** に対応します。12 台の **3/4 bit 混成**（`EXL3-3 + MXFP4 21 %`）では、外部ベンチマーク **方法A**（[`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) の `8× B300` FP32 教師ロジット）に対する
応答 Top-1 一致率 **`97.54 %`（KLD `0.00712`）**、Prefill **`約 929 tok/s`**、Decode **`35.1〜37.5 tok/s`**（`1.31M` KV）に到達します。
パッケージ **R4.1 · 20261223-faf10d48**。

一式に入っているのは、Fiore-lab が書いたものです（`k31-20261223-faf10d48.files.tar.zst`）。エンジン、Pendant のデーモン、
OpenAI 互換の API（窓口）、パネル（Expert Atlas）、ランチャー、起動スクリプト、ウェイトの道具です。第三者のものは、
パネルのフォントと、構造化出力（既定でオン）の文法エンジン llguidance（MIT、`bin/libllguidance.so`）だけです
（「ライセンス」の節）。インストールのときに、head でイメージ `k31:20261223-faf10d48` を組み立てます。その下の runtime
k31-runtime:r4 は、配布元から直接取って head で作ります（NVIDIA の CUDA のベースイメージと CUDA のリポジトリ、Ubuntu、PyPI）。
ウェイトも一式に入っていません。Hugging Face から落とします。

## 誰のためのエンジンか

Kimi K3.1-Pro を DGX Spark のクラスタで動かせること自体に意味がある人のためのエンジンです。対象は広くありません。

向いている人:

- データを外に出せず、この規模のモデルを手元で動かす必要がある。
- データセンター向けの GPU サーバーは持てないが、DGX Spark を 4 台から 16 台なら置ける。
- 1 人か少人数で、長い文脈を使う（8 台以上で KV は最大 `1.31M` トークン）。
- 量子化や分散推論の方法と、その測定結果に関心がある（[benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md)）。

向いていない人:

- API で足りる。
- 多人数に同時に提供したい。同時に推論できるのは 8 本までです。
- DGX Spark（GB10）以外の GPU で動かしたい。エンジンは GB10 専用です。

入れる前に知っておいてほしいこと:

- **長い入力は待ちます。** 128K トークンの入力では、最初の 1 トークンが出るまで 8〜12 台で約 2 分強、4 台で約 4 分半〜5 分半
  です（実測は benchmarks/BENCHMARKS_ja.md の §7.1）。会話の続きは KV を使い回すので、2 回目からは短く済みます。
- **メモリの余裕は小さいです。** 稼働中の空きメモリは 1 台あたり 3〜5 GB ほどで、どれかの台が 2 GB（既定）を下回ると
  エンジンは止まります。エンジンの台で、ほかの重い処理を動かさないでください。
- **1 台止まると全体が止まります。** すべての台が 1 つのモデルを分けて持っているためです。
- **出力は元のモデルと完全には同じではありません。** 12 台以下の構成は expert を量子化しています。元のモデルとの一致の
  度合いは「構成」の表と benchmarks にあります。

## R4.1 で新しくなったこと（20261223-e6082a60 [R4] から）

- **エンジン側でのツールなし応答向け XTML 制御トークン・ロジットマスク（`K31_SV_F_NO_TOOLS`）**:
  - ツールなし要求（`tools` 未指定または `tool_choice="none"`）において、Kimi K3.1 の XTML 構造規則を `bin/k31` 内の特殊トークン（`163584..163839`）ロジットへ直接マスク適用するようにしました（CUDA Graph 対応、1-Pass / 2-Pass / SpecTree / 複数レーンバッチ / greedy / sampling 全経路対応、**速度低下ゼロ**）。
  - `response` 内で非空白本文が出る前の即クローズ（4 トークン空 `stop`）と、`<|open|>` による未要求のタグ生成（`reasoning_effort: "none"` 時の `reasoning_content` 擬似ツール呼び出しや無言消費）をサンプリング段階で確率 0 に遮断します。あわせて投機サンプリングでターゲット確率 0 のドラフトが採択され得る境界条件も修正しました。
- **`STRUCTURED_AUTO=1` の既定オン化と `Reply` パーサ・`finish_reason` の強化（`tools/k31_openai.py`, `tools/k31_launcher.py`, `tools/k31ctl.sh`）**:
  - `tools` を渡す `tool_choice="auto"`（または省略）の要求でも、既定（`STRUCTURED_AUTO=1`）で宣言済みツール名・JSON スキーマに `llguidance` 文法で拘束します。
  - 文法オフ時でも未宣言・名前なしの `call` を `tool_calls` 化せず、`max_tokens` 上限で途中切断された未クローズの呼び出しは破棄して `finish_reason: "length"` を返すように修正し、不正 XTML 破棄・空応答時の警告ログを追加しました。
- **ランチャーの `LANES` メモリ見積もり反映と `EXL3 2-bit` vs ARQ `R1`/`R2` 整合性チェック（`tools/k31_launcher.py`, `host/arq.cpp`, [Issue #2](https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues/2)）**:
  - メモリ見積もりと自動昇格枠計算に同時推論数 `LANES` の差分（`LANES=2` 基準：`LANES=1` で TP8 `-0.55 GB/rank`・TP4 `-0.85 GB/rank`、`LANES > 2` でレーンあたりワーク領域を加算）を反映しました。
  - `exl3-2+arq` / `exl3-1+2+arq` 起動前チェックおよびエンジン起動時に、`EXL3 2-bit` ベースが `fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit` と一致するか検証し、異なる 2-bit セットに対しては純粋 `EXL3 2bit`（`exl3-2`）を案内するよう保護しました（`K31_ARQ_SKIP_BASE_CHECK=1` で明示スキップ可）。

### R4 での主な更新（20261222-569d6b93〜20261223-e6082a60）

- **4 台 `TP4` 単体構成（`4 × DGX Spark = 512 GB UMA`）— 100 % VRAM 常駐 `1/2/3/4-bit` ＆ ライブ切替式 `高精度 2パス Self-SpecTree Decode`**:
  - 再変換不要の Dual-Half `Slice-8`（`s(2r)` + `s(2r+1)`）により **Pendant なしの 4 台** で全 `82,432` expert を VRAM に 100 % 常駐（高 KL・境界層の `4,456` 個を 1bit 重複なしの `EXL3 2-bit`、残り `77,976` 個を `EXL3 1-bit` ＋ 動的 `2-bit` ホットプール ＋ `3/4-bit ARQ` バディプール）：5 段パイプライン（先行ルータ `O_DIRECT`、KL 適応 `CAP=64`、`2×(M/2)` 往復 RoCE 重複、直接 BF16 結合、裏 `EXL3` Fold）により **Prefill `465〜568 tok/s`**・**通常 1パス Decode `23.7〜60.9 tok/s`** を実現しました。
  - **高精度 2パス Self-SpecTree Decode（追加 VRAM `0.0 MB`）**: 実ルーティング頻度（`rcal`）順で各層の最下位 `168` 個の超低頻度 `1-bit` 枠のみをインプレース借用（ヒット率 `93.6 %` の上位枠は無傷で保護）して **`8,696` 個の `>= 2-bit` ＋ `4,726` 個の `4-bit Direct R2` 直行枠** を構築。迷いトークン（`margin < 0.85`）の優先 4bit 昇格、2位/3位候補枝を接ぎ木した `M <= 16` CUDA Graph 単発木検証（採択率 `86.5〜100 %`）、および高確信チャンク（`margin >= 2.40`）の **`0.00 ms` ゼロコスト・バイパス** により、`8× NVIDIA B300` 教師ロジットの応答 KLD を **`1 / 3.57`（`0.09313 → 0.02609`、Top-1 `89.62 % → 94.83 %`、`1.15-bit` の `E8-1.15bpw` 比で誤差 `1 / 2.83`・`+4.29 pt`）** へ劇的に改善し、**`13.5〜14.4 tok/s`（最速 `17.7`）** で動作します（パネルまたはリクエスト単位の `"k31_high_precision": true` で稼働中 **`0 ms` 即時切替**）。
- **8 台 `TP8` 同時 `2/3/4-bit EXL3 + ARQ` バディプール ＆ `1.31M KV`（`DCP=8`）対応**:
  - 8 台単体で `EXL3 2-bit` 100 % 常駐 ＋ `ARQ 3-bit R1` / `4-bit Direct R2` 同時バディプール（4bit 比率 `60 %`）に対応しました。昇格枠の既定（`PROMO_TP8_ARQ=0`＝自動）は、起動後の空きメモリが約 3 GB になるように KV サイズから計算し（KV `1,048,576` で `6,293` 枠・約 `4.7 GB/rank`、KV `1,310,720` で `4,926` 枠・約 `3.7 GB/rank`）、起動前に枠数を指定することもできます。未使用の KV 領域も一時的に昇格に使います。測定時の条件（`5.60 GB/rank`）で、応答 KLD **`0.01500〜0.01849` / Top-1 `94.74〜95.77 %`**（`E8-1.15bpw` 比 `4.0〜4.9 倍` 低誤差）および **`1.31M` KV（`DCP=8`）** をサポートしました。
- **`TP8` 単体 ＆ `TP8 + Pen4` のゼロ追加 VRAM 高速化（`K31_TP8_FAST=1` 既定）**:
  - KDA 69 層 4-way ワイド融合 ＋ `[fa|b]` 融合、MLA 24 層 4-way `[qa|kva|ix_wk|ix_wp]` 融合、Layer 0 Dense MLP ＆ 92 層 MoE `G_FRONT` / `G_LU` 8-way 一括融合、`TP8 + Pen4` のゼロ FP32 バウンス直結 BF16 PEX チャンク加算（`pex_k_scatter_add_y16_chunk`）、および Greedy Decode の毎ステップ 8 台 `AllGather` 撤廃を実装。
  - 8 台 `TP8` の 8K/16K Prefill を **`+13.8〜14.2 %`（`789〜821 → 901〜934 tok/s`）**・Decode を **`+10.3 %`（`29.3 → 32.3 tok/s`、最速 `33.7`）** 高速化し、12 台 `TP8 + Pen4`（応答 KLD `0.00712` ＝ `E8-1.15bpw` 比 **`1 / 10.39`**、Top-1 **`97.54 %`**）の Decode を **平均 `35.1〜35.4 tok/s`（最速 `37.5 tok/s`）** へ引き上げました（追加 VRAM `0.0 MB`）。
- **C++/CUDA ネイティブ マルチモーダル Vision（`MoonViT` + `PatchMergerV2` BF16、`VISION=auto`）**:
  - PyTorch 非依存の 27 層 `MoonViT`（Blackwell `sm_121a` Tensor Core FlashAttention-2、2D RoPE、bilinear `pos_emb`）＋ `PatchMergerV2`（BF16 原重み `853.3 MiB`、PyTorch 参照実装と `cos_sim 0.9989〜0.9994`・前処理 `diff = 0.0` 完全一致）を指定単一ランク（`Rank 1`、`+0.94 GB`；**`head`・他 TP・Pendant は追加 `0 MB`**、warm 約 `33 ms` ＋ RoCE 配信、**テキスト推論への速度劣化 `0.0 %`**）で実行します。
  - 初回起動時の `source/original` からの `vision.safetensors` 自動抽出・転送、SHA-256 負数合成トークン ID による `pool` KV プレフィックスキャッシュ連携（マルチターン 2 ターン目以降 **`0 ms` で `MoonViT` スキップ**・同解像度別画像の非衝突）、OpenAI `/v1/chat/completions` の `image_url` 対応（複数画像・透過 RGBA・SSE ストリーミング・`json_schema` 構造化出力併用）、およびパネル `[ CHAT ]` の画像ボタン・ドラッグ＆ドロップ・`Ctrl+V` 貼り付け・サムネイルプレビューに対応しました。
- **方法A（[`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits)、`8× NVIDIA B300` FP32 教師ロジット）＆ 実測速度ベンチマーク集の同梱（`benchmarks/`）**:
  - 3 言語のベンチマーク報告書（[benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md)、[benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md)、[benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md)）と全 11 分野の生 JSON データを収録しました。

### R3（20261213-de1ff60c）での主な更新

- **ノード先行の起動画面（8〜16 台）と起動時の自動切り出し・コンテナ転送**:
  - `[ LAUNCH ]`（および `k31-launch choose`）を **① `使うノード`**（`8台` / `12台` / `16台` プリセット、または Pendant 2〜8 台の個別選択）→
    **② `使いたいウェイト`**（`EXL3 3bit + MXFP4`、`EXL3 3bit`、`MXFP4`、`EXL3 3bit + ARQ`、`EXL3 2bit + ARQ (Slice-8)`、
    `non-expert`、`head`、`DSpark`、`SpecTree`、`KV サイズ`、`同時推論`）→ **③ `チェック` / `起動`** の流れに統一しました。
  - 手動の「ウェイト切り分け画面」をなくし、`head` の `~/expertatlas/kimi31/source/` に未切り出しのベースウェイトを置いて `起動` を押すだけで、
    未転送のエンジン本体コンテナ（`k31:20261223-faf10d48`）の配布と未配置ウェイトの切り出し・転送・照合を自動で行います。2 回目以降は
    各ノードの分配済みファイルを読み取り専用で開くため、**再配布ゼロ・ディスク書き込みゼロ**で即起動します（分配完了後は `head` の
    `source/` を消しても起動できます）。
- **起動時チェックを単独実行する `チェック` ボタン（`k31-launch dist-check`）**:
  - `起動` を押したときに走る起動前チェック（設定・ポート・KV ルール、ノード×ウェイトの組み合わせと **128 GB メモリ収容見積もり**、
    選択ノードへの並列 SSH による RoCE ケーブルリンク・GPU・空きメモリ・コンテナ照合・切り出し済みウェイトのファイルサイズ照合）を、
    転送や起動を一切行わずに約 0.2 秒で単独実行し、ノード別の `内訳` と自動準備内容を表示します。
- **SpecTree（複数候補枝の木構造ドラフト検証、`SPEC_TREE=auto` 既定）**:
  - DSpark の複数候補枝（最大 4 枝）を木構造アテンションマスクで 1 回のウェイトサイクルでまとめて検証します。枝分かれを使わない
    ステップでは高速 Linear 経路へゼロオーバーヘッドでバイパスして prefill 速度（925〜950 tok/s）を維持し、`自動判別`（`auto`、既定）
    では構成・温度・思考状態・予測確信度・採択トークン長からステップごとに自動で切り替えます（稼働中も `[ NODE ]` から即時切替可）。
- **8 台 TP8 単体（Slice-8）対応・パネル内の `使い方` タブ・`使用頻度データ`（既定 `なし`）**:
  - Pendant なしの **8 台（TP8 単体）** で 4K 整列・CRC64 + SHA-256 検証済みの共通最小単位（Slice-8、`~/expertatlas/kimi31/s8_cache/`）による起動に
    対応しました。
  - パネル上部にディレクトリ構成・必要ディスク容量・ダウンロード手順・API 例をまとめた **`使い方`** タブを追加しました。従来の「学習データ」は
    **`使用頻度データ`** に名称を改め、ライブ入れ替えに合わせて既定を `なし` にしました。

### R2 までの主な機能（20261202-dd20409f〜20261211-2184eb3f）

- **推論を止めない 3/4 bit ライブ入れ替え（既定でオン、`LIVE_MIX=1`）。** 12 台の `EXL3-3 + MXFP4` 混成（21 %＝17,192 個の
  MXFP4 枠。切り分け済みの部品はそのまま使えます）で、推論（decode）を一切止めずに裏スレッドが NVMe から MXFP4 と EXL3 3bit を
  リアルタイムに昇格・降格します。
  - **Soft-Pin（全枠の動的追従）**: 初期割り当てに基礎スコアを持たせつつ固定ピン留めをなくし、直近の使用頻度（指数減衰）と
    expert ごとの KL 感度（同梱の `arq_scores.bin`）から会話や話題に合わせて 4bit 常駐 expert を自動で入れ替えます。
    専用コピーストリームと 1 ステップ隔離スロットにより、ステップ境界の待ち時間は実質 0 ms です。
  - **実効ビット数と実質品質の向上**: 保存の平均は 3.21 bit のまま、固定割り当て（実効 約 3.5 bpw）に対して、ライブ入れ替え時は
    回数ベースの実効ビット数が **約 3.7〜3.8 bpw**（EXL3 3.005 / MXFP4 4.25 bpw 換算）、上位 expert のルーティング重み二乗と
    KL 感度で重み付けした**実質品質 bpw で約 4.0+ bpw** に上がります。
  - 固定割り当てで使いたい場合（従来の手動「expert最適化」を使う場合）は、エンジン設定の「3/4bit ライブ入れ替え」（`LIVE_MIX`）を
    オフにして起動します。
- **12 台・3/4 bit 混成の高速化**: GB10 向けの混成カーネルと prefill の改良により、128K 文脈のコーディングベンチでも prefill
  約 **925〜950 tok/s**、decode の 1 ステップ（文脈 16K、1 / 2 / 4 / 8 行）が **59.7 / 70.7 / 92.2 / 121.65 ms**（長めの decode で
  **25〜27 tok/s**）になりました。
- **推論がないときの GPU クロック省電力（`k31_clockd`、`IDLE_CLOCK=1`）**: 要求も入れ替えもない時間が 30 秒続くと全台の GPU を
  300 MHz に下げ、次の要求を渡す前に自動で戻します（各台へ `~/expertatlas/kimi31/bin/k31-install.sh clockd install` で一度だけ常駐を導入。
  パネルの [ NODE ] に `クロック制御 ● 動いている台/全台` と省電力中の月の印が出ます）。
- **パネル（Expert Atlas）の進化**:
  - **ライブ移動アニメーションと 4bit / 3bit 整列**: 同心円リング上で 4bit 昇格（9 時方向へ反時計回り）と 3bit 降格（時計回り）の
    移動をリアルタイムに描画し、各層で常に 4bit と 3bit の弧が散らばらず分かれて並びます。
  - **[ BITS ] の品質指標**: `実効bpw` に加え、`実質品質bpw (KL / w²)` と `動的入れ替え`（TP / Pendant ごとの入れ替わり率と累計回数）、
    解説ヒントを表示します。
  - **折りたたみ式の [ CHAT ]**: サークルと平均速度の下に、ブラウザ内（`localStorage`）へ履歴を保持し Markdown（`.md`）で
    ローカル保存できるシンプルなチャットを追加しました（思考ブロックの折りたたみ、複数ターンの KV キャッシュ継続に対応）。
  - **モバイル・リモート回線向けの通信 71 % 削減と滑らかな点滅**: ライブ expert ストリームを 10bit バイナリパック化（`pack=1`）して
    推論中の通信量を約 7 割削減（初回取得は 97 % 削減）し、回線の往復遅延やジッタに合わせて点灯間隔を自動調整します。
- **12 台の 3/4 bit 混成と配置**: よく使われる 21 %（17,192 個）を MXFP4、残りを EXL3 3bit で読み、元のモデルとの KL を全部 EXL3 3bit の
  0.0286 から **0.0146** へ低減（計算順の違いだけの下限は約 0.011）。Pendant の分担率を約 25 % に揃えた配置 `place-p4-25` と初期割り当て・
  使用頻度データ `seed-ops8` を同梱しています。
- **Pendant のメモリ安定化と構造化出力**: 行数区切り（1, 2, 3, 6, 8, 12, 16）の CUDA Graph を起動時にすべて作成し同時推論後も空きメモリを
  維持。`response_format`（`json_object`、`json_schema`）と強制 `tool_choice` の構造化出力に対応（エンジン設定「構造化出力」でオン）。
- **文書**: 手引き（`K31_GUIDE_ja.md`）と、道具を使わずに部品を作る・確かめるところまで書いた「ウェイトの部品の形式」
  （`K31_WEIGHTS_FORMAT_ja.md`）を同梱しています。

## 動き方

- **TP の 8 台**（TP4 単体の構成では 4 台）がエンジンの本体です。non-expert の行列を台数で分けて 1 つずつ持ち、expert の一部
  （Pendant なしの構成ではすべて）も持ちます。
  1 台目の **head** は、API（8131）、パネル（8141）、イメージの配布役も動かします。
- **Pendant**（8 台か 4 台。8 台の TP8 単体と 4 台の TP4 単体では使いません）は、それぞれ TP の 1 台とケーブルで直結し、受け持ちの expert の計算をします。
- 下書き役の小さなモデル **DSpark** が次のトークンを予想し、本体が 1 回の計算（ウェイトサイクル）でまとめて確かめます。
  当たった分だけ一度に進むので、出力は同じまま decode が 1.5〜2 倍ほど速くなります。
- **コピーの下書き**: 会話の中にある文章を書き直して出すとき（ファイルや文書を少し変えて全体を出すなど）は、その文章が
  前に出た所から下書きを取り、同じように確かめます。そうした要求では 1 トークンの時間が 18〜33 % 短くなり、ほかの要求は
  変わりません。エンジン設定の「そのほかの環境変数」に `K31_SV_COPY=0` を足すと切れます。
- 初回起動時に、`head` の `source/` からウェイトを各台の分（**部品** または **Slice-8**）に自動で切り分けて各台に置きます。
  2 回目以降の起動では、各台が自分のローカルファイルだけを読み取り専用で開きます（約 3.5 分、再配布・書き込みゼロ）。

## 構成

| | 16 台 | 12 台・3/4 bit 混成（推奨） | 8 台・TP8 単体（Slice-8） | 4 台・TP4 単体（Slice-8） |
|---|---|---|---|---|
| 台 | TP 8 + Pendant 8 | TP 8 + Pendant 4 | TP 8（Pendant なし） | TP 4（Pendant なし） |
| expert | MXFP4（公開時のまま） | 21 %（17,192 個）を MXFP4、残りを EXL3 3bit（ライブ入れ替え） | EXL3 3bit（+ MXFP4 混成）または EXL3 2bit + 3/4bit ARQ | 100 % VRAM 常駐 `EXL3 1/2bit + 3/4bit ARQ`（＋ライブ `2パス Decode`）、または NVMe `2/3/4bit` |
| expert のマップ | `standard-map.bin` | `pendant4-map.bin`（Pendant は TP ランク 2・5・6・7 に） | なし（TP 8 等分 Slice-8） | なし（Dual-Half Slice-8） |
| 方法A 応答 KLD / Top-1（対 `8× B300` FP32） | 下限のまま | **`0.00712` / `97.54 %`** | **`0.01500` / `95.77 %`**（`2/3/4bit ARQ`） | **`0.02609` / `94.83 %`**（2パス）・`0.01666` / `95.23 %`（NVMe `2/3/4b`） |
| 方法A 全 `512` カット・`E8-1.15bpw` のカードと同じ数え方（応答 KLD / Top-1、Prefill 経路） | 未測定 | **`0.01501` / `96.78 %`** | **`0.03145` / `94.43 %`** | `0.06596` / `91.08 %` |
| Prefill / Decode 速度（`EXL3 5bit` NE, `SpecTree`） | 約 930+ / 約 27+ tok/s | **`約 929` / `35.1〜37.5 tok/s`**（`1.31M` KV） | **`901〜934` / `32.3〜33.7 tok/s`**（最大 `1.31M` KV） | **`465〜568` / `24〜61 tok/s`**（1パス）または **`13.5〜17.7 tok/s`**（2パス） |

**方法A**は、公開データセット [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits)（`8× NVIDIA B300` で採取された全 `163,840` 語彙 FP32 教師ロジット）に対する外部ベンチマークです。方法A の 2 行は条件が違います。上の行は `11` カットの部分集合を、応答の見出しを含まない数え方で採点した値、下の行は全 `512` カットを `E8-1.15bpw` のカード（応答 KLD `0.07391` / Top-1 `90.54 %`）と同じ数え方で採点した値です。カードとの比較には下の行を使ってください（詳細は [benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md) の §8）。

すべて同じイメージです。構成の違いは `[ LAUNCH ]` で選ぶノードとウェイト形式だけなので、1 つの艦隊でパネルから自在に
切り替えられます。non-expert は BF16（公開時のまま）か EXL3 5bit（decode が約 2 割速く、KV に回せるメモリが増える）です。

3/4 bit の混成は、同じマップの EXL3 3bit と MXFP4 の expert の部品を各台に置き、初期の割り当てを起動のときに選びます。
作り手の組み合わせ・割り当て・配置（Pendant が計算の約 25 % を受け持つ）は一式に入っていて、入れるときに置かれます。
稼働中は既定で推論を止めずに裏で MXFP4 と EXL3 3bit をライブ入れ替えし（設定で固定割り当て＋手動入れ替えにもできます）、
会話に合わせて実効精度を高めます。
作り手の艦隊での実測（non-expert EXL3 5bit、DSpark あり）: prefill 32K〜128K で 925〜950 tok/s、長めの decode で
25〜27 tok/s、1 ステップ 59.7 ms（1 行）〜121.65 ms（8 行）。

## 用意するもの

- DGX Spark 4 台・8 台・12 台・16 台のどれか、DGX OS。必要なディスクは構成で違います（内訳は手引き §2）。
  - 16 台: head に約 1.71 TB の空き（SSD が 4 TB の機種）、ほかの台は約 110 GB。
  - 12 台・3/4 bit の混成: head 約 1.75〜2.85 TB（元を 1 つずつ置けば少ない方）、ほかの TP 約 215 GB、Pendant 約 255 GB。
  - 8 台（TP8 単体）: 元のウェイトが合計約 3.31 TB、切り分けたあとの分が 1 台あたり約 230 GB。
  - 4 台（TP4 単体）: 元のウェイトが合計約 3.65 TB、切り分けたあとの分が 1 台あたり約 540 GB。4 TB の機種でも 1 台には
    入りきらないので、元のウェイトは複数の台に分けて置きます（`--source-nodes`）。元のモデル（1.56 TB）を置く台は 4 TB の機種にします。
- TP の台: CX7 の片方のポートを 200G のスイッチに（4 台なら、スイッチなしの直結リングでも動きます。手引き §4.1）。Pendant: CX7 のケーブルで TP の 1 台と直結。
- docker と NVIDIA Container Toolkit（sudo なしで GPU のコンテナが動くこと）、python3、zstd、パスワードなしの sudo、
  head から全台への ssh。
- インストールの間、head からインターネットにつながること。Docker Hub、NVIDIA の CUDA のリポジトリ、Ubuntu、PyPI
  （runtime を作る、数分）と Hugging Face（ウェイト）です。
- エンジンは GB10（DGX Spark）専用です。

## 始め方

    v=20261223-faf10d48; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # 全部 OK
    cp topology.example.yaml my-topology.yaml                  # 自分の艦隊（台、アドレス、デバイス）を書く
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # ここでイメージを組み立て、入れる
    ~/expertatlas/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

このあと head で:

1. **ベースウェイトを入手**して `head`（または指定した保存ノード）の `~/expertatlas/kimi31/source/` に置く（`~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp4|tp8|tp8-exl3-2|tp8-pen4|tp8-pen8 --source-nodes "<ノードID,...>"` で Hugging Face から自動取得・SHA256 照合可。マップはこの一式から。パネル上部の `使い方` タブに一覧とコマンド例あり）。
2. **ノードとウェイトを選んで起動する**: パネル（`http://<head>:8141/panel`）の `[ LAUNCH ]` で **使うノード**（`4台` / `8台` / `12台` / `16台` 等）と **ウェイト形式** を選び、任意で **`チェック`** を押して確認したあと **`起動`** を押す（コマンドでは `k31-launch choose --pendants pen4 --format exl3-3+mxfp4 --non-expert exl3-5` → `k31-launch dist-check` → `k31-launch start --check`）。初回は `source/` から自動で切り出し・転送され（約 20 分）、2 回目以降は転送ゼロで約 3.5 分で起動します（head の空きが足りないときは `k31-weights make` で元を 1 つずつ順番に切り分けることも可能）。
3. **API / [ CHAT ] を使う**: `http://<head>:8131/v1` の OpenAI 互換 API（モデル名 `kimi-k3.1-pro`）、またはパネル内の `[ CHAT ]`。

それぞれの手順、画面、コマンドは手引きにあります。

## ドキュメント

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| 手引きの全文（準備、入れる、ウェイト、切り分け、起動、API、困ったとき） | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |
| ウェイトの部品の形式: 元のファイルから部品への切り方、マップ・割り当て・配置の形、エンジンが確かめること（道具を使わずに、または AI と切り分ける・確かめるとき） | [K31_WEIGHTS_FORMAT_ja.md](K31_WEIGHTS_FORMAT_ja.md) | [K31_WEIGHTS_FORMAT_en.md](K31_WEIGHTS_FORMAT_en.md) | [K31_WEIGHTS_FORMAT_zh-CN.md](K31_WEIGHTS_FORMAT_zh-CN.md) |
| 精度（`8× NVIDIA B300` FP32 教師ロジット方法A・全 11 分野）および 12 / 8 / 4 台・Vision の実測速度ベンチマーク | [benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md) | [benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md) | [benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md) |

日本語が元で、英語と中国語はその訳です。エンジン（`k31`）と Pendant デーモン（`pexd`）の C++/CUDA ソースコード（`include/`、`kernels/`、`host/`、`tests/pex/`、`Makefile`）およびツール・ランチャー・窓口のソース（`tools/`）は本リポジトリで公開しています（リリースの `k31-<Version>.files.tar.zst` にはビルド済みの `k31/bin/` と `k31/tools/` が入っています）。

## ウェイト

| 中身 | `source/` 配下のパス | 使う構成 | Hugging Face |
|---|---|---|---|
| 元のモデル（BF16 NE + MXFP4 expert + Vision） | `original/Kimi-K3.1-Pro/` | 全構成で必須 | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)、revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| DSpark（下書き役） | `dspark/Kimi-K3.1-Pro-DSpark/` | 全構成（推奨） | [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)、revision `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` |
| non-expert EXL3 5bit ＋ head EXL3 6bit | `ne-exl3-v3/` | 全構成（推奨） | [fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| expert EXL3 3bit | `exl3-3-v3/` | 12 台（`TP8 + Pen4`） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit) |
| expert EXL3 2bit | `exl3-2-v3/` | 8 台（`TP8`）・4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit) |
| expert EXL3 1bit | `exl3-1-v3/` | 4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit) |
| expert ARQ 残差 R1（3bit 相当） | `arq-k2r1/` | 8 台（`TP8`）・4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit) |
| expert ARQ 残差 R2（4bit 相当） | `arq-k2r2/` | 8 台（`TP8`）・4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit) |

## セキュリティ

**パネルと API には認証がありません。** 信頼できる LAN の中だけで使い、インターネットに出さないでください。

## ライセンス

Fiore-lab が書いたもの（エンジン k31 と Pendant のデーモン pexd、窓口、パネル、ランチャー、スクリプト、ウェイトの道具、
`standard-map.bin`、`pendant4-map.bin`）は Apache License 2.0 です（`LICENSE`、`NOTICE`）。パネルに埋め込んだフォント
M PLUS 1 Code は SIL Open Font License 1.1、構造化出力（既定でオン）の文法エンジン llguidance（`bin/libllguidance.so`）は
MIT License です。この 2 つのほかに第三者のソフトウェアは、一式に入れていません。runtime はインストールのときに
配布元から取ります。NVIDIA の CUDA のベースイメージ（NVIDIA Deep Learning Container License）、
CUDA の runtime と cuBLAS（CUDA Toolkit EULA）、Ubuntu のパッケージ、PyPI の NCCL と Python のパッケージ、Docker Hub の
registry のイメージです。それぞれのライセンスが、入れる人に直接かかります（一覧は `THIRD_PARTY_NOTICES.md`）。

モデルと、そこから作ったすべてのウェイト（切り分けた部品、EXL3 5bit の non-expert、EXL3 3bit / 2bit / 1bit の expert、ARQ 残差 R1 / R2）は Kimi K3.1-Pro License（Moonshot AI、
モデルのフォルダの `LICENSE`）です。写しには必ず著作権表示と許諾の文を付けてください。年 2,000 万米ドルを超える
Model-as-a-Service の事業は Moonshot AI との契約が要り、月間 1 億ユーザーまたは月 2,000 万米ドルを超える製品は
「Kimi K3.1-Pro」と表示する必要があります（社内での利用は除く）。DSpark のモデル（Inferact）も同じライセンスです
（そのフォルダの `LICENSE`）。

Kimi は Moonshot AI の商標です。NVIDIA、CUDA、DGX Spark、ConnectX は NVIDIA Corporation の商標です。Expert Atlas
Kimi K3.1-Pro は Fiore-lab の独立したプロジェクトで、Moonshot AI、NVIDIA、Inferact、Red Hat との提携・後援・推奨の関係は
ありません。

## 謝辞

この一式は、ほかの人たちが公開した成果の上に成り立っています。次の方々に感謝します。

- **Moonshot AI**: Kimi K3.1-Pro（ウェイト、トークナイザー、会話の組み立て）を、開かれたライセンスで公開してくれました。
- **Inferact** と **Red Hat AI の speculators チーム**: DSpark の下書きモデル。
- **turboderp** と **ExLlamaV3** の貢献者: EXL3 の形式と、EXL3 のウェイトを作った量子化の道具。エンジンの EXL3 の
  カーネルは自前で、ExLlamaV3 とビット単位で同じ結果になるように書きました。
- **QTIP** の著者（Cornell RelaxML）: EXL3 の元になったトレリス量子化。
- **DeepSeek-AI**: モデルが使う注意の設計（Multi-head Latent Attention と DeepSeek Sparse Attention）。
- **flash-linear-attention（fla）**: その Kimi Delta Attention の実装を、KDA の層の参照にしました。
- **SGLang** と **vLLM**: 結果と API を照らし合わせた参照の実装。
- **TensorFold**（[ashhart/TensorFold](https://github.com/ashhart/TensorFold)、TensorFold contributors）: Expert Atlas は
  ここから始まりました。そのカーネルは、このエンジンのカーネルの参照と比べる相手でした。
- **NVIDIA**: DGX Spark、CUDA、NCCL。**Hugging Face**: hub、transformers、tokenizers、safetensors。
- **llguidance**（[guidance-ai/llguidance](https://github.com/guidance-ai/llguidance)、Microsoft）:
  構造化出力の文法エンジン。一式に `bin/libllguidance.so` として入れています。
- **M+ FONTS Project**: M PLUS 1 Code。

エンジンのコードは Fiore-lab が書いたものです。上のプロジェクトは読み、動かし、比べましたが、コードは写していません。

## 質問と不具合

このリポジトリの [Issues](https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues) へ。
