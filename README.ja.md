# Expert Atlas Kimi K3.1-Pro

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

Kimi K3.1-Pro（Moonshot AI。92 層、各層 896 個の expert、公開時 1.56 TB）を NVIDIA DGX Spark（GB10、1 台 128 GB の
統合メモリ）で動かす一式です。expert を公開時のまま（MXFP4）使う **16 台**の構成、Pendant を 4 台にした **12 台**の構成、
および Pendant なしの **8 台（TP8 単体・Slice-8）**（2〜8 Pendant の任意台数にも対応）があります。12 台では、よく使われる
expert を MXFP4 で、残りを EXL3 3bit で読み、推論中も裏で自動的に入れ替える **3/4 bit の混成**を勧めます（全部を EXL3 3bit で
読むより精度が高く、元のモデルとの KL は 0.0286 → 0.0146、ライブ入れ替え時の実質品質は約 4.0 bpw）。パッケージ **R3 · 20261213-de1ff60c**。

一式に入っているのは、Fiore-lab が書いたものです（`k31-20261213-de1ff60c.files.tar.zst`）。エンジン、Pendant のデーモン、
OpenAI 互換の API（窓口）、パネル（Expert Atlas）、ランチャー、起動スクリプト、ウェイトの道具です。第三者のものは、
パネルのフォントと、構造化出力（既定でオフ）の文法エンジン llguidance（MIT、`bin/libllguidance.so`）だけです
（「ライセンス」の節）。インストールのときに、head でイメージ `k31:20261213-de1ff60c` を組み立てます。その下の runtime
k31-runtime:r3 は、配布元から直接取って head で作ります（NVIDIA の CUDA のベースイメージと CUDA のリポジトリ、Ubuntu、PyPI）。
ウェイトも一式に入っていません。Hugging Face から落とします。

## R3 で新しくなったこと（20261211-2184eb3f [R2] から）

- **ノード先行の起動画面（8〜16 台）と起動時の自動切り出し・コンテナ転送**:
  - `[ LAUNCH ]`（および `k31-launch choose`）を **① `使うノード`**（`8台` / `12台` / `16台` プリセット、または Pendant 2〜8 台の個別選択）→
    **② `使いたいウェイト`**（`EXL3 3bit + MXFP4`、`EXL3 3bit`、`MXFP4`、`EXL3 3bit + ARQ`、`EXL3 2bit + ARQ (Slice-8)`、
    `non-expert`、`head`、`DSpark`、`SpecTree`、`KV サイズ`、`同時推論`）→ **③ `チェック` / `起動`** の流れに統一しました。
  - 手動の「ウェイト切り分け画面」をなくし、`head` の `~/kimi31/source/` に未切り出しのベースウェイトを置いて `起動` を押すだけで、
    未転送のエンジン本体コンテナ（`k31:20261213-de1ff60c`）の配布と未配置ウェイトの切り出し・転送・照合を自動で行います。2 回目以降は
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
  - Pendant なしの **8 台（TP8 単体）** で 4K 整列・CRC64 + SHA-256 検証済みの共通最小単位（Slice-8、`~/kimi31/s8_cache/`）による起動に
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
  300 MHz に下げ、次の要求を渡す前に自動で戻します（各台へ `~/kimi31/bin/k31-install.sh clockd install` で一度だけ常駐を導入。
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

- **TP の 8 台**がエンジンの本体です。non-expert の行列を 8 つに分けて 1 つずつ持ち、expert の一部も持ちます。
  1 台目の **head** は、API（8131）、パネル（8141）、イメージの配布役も動かします。
- **Pendant**（8 台か 4 台）は、それぞれ TP の 1 台とケーブルで直結し、受け持ちの expert の計算をします。
- 下書き役の小さなモデル **DSpark** が次のトークンを予想し、本体が 1 回の計算（ウェイトサイクル）でまとめて確かめます。
  当たった分だけ一度に進むので、出力は同じまま decode が 1.5〜2 倍ほど速くなります。
- **コピーの下書き**: 会話の中にある文章を書き直して出すとき（ファイルや文書を少し変えて全体を出すなど）は、その文章が
  前に出た所から下書きを取り、同じように確かめます。そうした要求では 1 トークンの時間が 18〜33 % 短くなり、ほかの要求は
  変わりません。エンジン設定の「そのほかの環境変数」に `K31_SV_COPY=0` を足すと切れます。
- 初回起動時に、`head` の `source/` からウェイトを各台の分（**部品** または **Slice-8**）に自動で切り分けて各台に置きます。
  2 回目以降の起動では、各台が自分のローカルファイルだけを読み取り専用で開きます（約 3.5 分、再配布・書き込みゼロ）。

## 構成

| | 16 台 | 12 台・3/4 bit の混成（推奨） | 12 台・EXL3 3bit だけ | 8 台・TP8 単体（Slice-8） |
|---|---|---|---|---|
| 台 | TP 8 + Pendant 8 | TP 8 + Pendant 4 | TP 8 + Pendant 4 | TP 8（Pendant なし） |
| expert | MXFP4（公開時のまま） | 21 %（17,192 個）を MXFP4、残りを EXL3 3bit | EXL3 3bit（[fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)） | EXL3 3bit（+ MXFP4 混成）または EXL3 2bit + ARQ |
| expert のマップ | `standard-map.bin` | `pendant4-map.bin`（Pendant は TP ランク 2・5・6・7 に） | 同じ | なし（TP 8 等分 Slice-8） |
| ダウンロード | 元のモデル 1.56 TB、DSpark 5 GB（+ 推奨 non-expert EXL3 5bit 34 GB） | 左と同じ + EXL3 3bit の expert 1.02 TB | 同じ | 左と同じ（2bit+ARQ は該当ソース） |
| expert のビット数（保存の平均 / 実効） | 4 / 4 | 3.21 / 約 3.7〜3.8（実質品質 KL 約 4.0） | 3 / 3 | 3〜3.17（または 2 + ARQ） |
| 元のモデルとの KL（コードと運用の文。計算の順番だけを変えた下限は約 0.011） | 下限のまま | 0.0146（固定時） | 0.0286 | 0.015〜0.0286（3/4bit〜3bit） |

すべて同じイメージです。構成の違いは `[ LAUNCH ]` で選ぶノードとウェイト形式だけなので、1 つの艦隊でパネルから自在に
切り替えられます。non-expert は BF16（公開時のまま）か EXL3 5bit（decode が約 2 割速く、KV に回せるメモリが増える）です。

3/4 bit の混成は、同じマップの EXL3 3bit と MXFP4 の expert の部品を各台に置き、初期の割り当てを起動のときに選びます。
作り手の組み合わせ・割り当て・配置（Pendant が計算の約 25 % を受け持つ）は一式に入っていて、入れるときに置かれます。
稼働中は既定で推論を止めずに裏で MXFP4 と EXL3 3bit をライブ入れ替えし（設定で固定割り当て＋手動入れ替えにもできます）、
会話に合わせて実効精度を高めます。
作り手の艦隊での実測（non-expert EXL3 5bit、DSpark あり）: prefill 32K〜128K で 925〜950 tok/s、長めの decode で
25〜27 tok/s、1 ステップ 59.7 ms（1 行）〜121.65 ms（8 行）。

## 用意するもの

- DGX Spark 16 台（または 12 台）、DGX OS。head には約 1.71 TB の空き（SSD が 4 TB の機種）、ほかの台は約 110 GB。
  12 台・3/4 bit の混成では、head 約 1.75〜2.85 TB（元を 1 つずつ置けば少ない方）、ほかの TP 約 215 GB、Pendant 約 255 GB。
- TP の台: CX7 の片方のポートを 200G のスイッチに。Pendant: CX7 のケーブルで TP の 1 台と直結。
- docker と NVIDIA Container Toolkit（sudo なしで GPU のコンテナが動くこと）、python3、zstd、パスワードなしの sudo、
  head から全台への ssh。
- インストールの間、head からインターネットにつながること。Docker Hub、NVIDIA の CUDA のリポジトリ、Ubuntu、PyPI
  （runtime を作る、数分）と Hugging Face（ウェイト）です。
- エンジンは GB10（DGX Spark）専用です。

## 始め方

    v=20261213-de1ff60c; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # 全部 OK
    cp topology.example.yaml my-topology.yaml                  # 自分の艦隊（台、アドレス、デバイス）を書く
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # ここでイメージを組み立て、入れる
    ~/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

このあと head で:

1. **ベースウェイトを入手**して `head` の `~/kimi31/source/` に置く（Hugging Face から。マップはこの一式から。パネル上部の `使い方` タブに一覧とコマンド例あり）。
2. **ノードとウェイトを選んで起動する**: パネル（`http://<head>:8141/panel`）の `[ LAUNCH ]` で **使うノード**（`8台` / `12台` / `16台` 等）と **ウェイト形式** を選び、任意で **`チェック`** を押して確認したあと **`起動`** を押す（コマンドでは `k31-launch choose --pendants pen4 --format exl3-3+mxfp4 --non-expert exl3-5` → `k31-launch dist-check` → `k31-launch start --check`）。初回は `source/` から自動で切り出し・転送され（約 20 分）、2 回目以降は転送ゼロで約 3.5 分で起動します（head の空きが足りないときは `k31-weights make` で元を 1 つずつ順番に切り分けることも可能）。
3. **API / [ CHAT ] を使う**: `http://<head>:8131/v1` の OpenAI 互換 API（モデル名 `kimi-k3.1-pro`）、またはパネル内の `[ CHAT ]`。

それぞれの手順、画面、コマンドは手引きにあります。

## ドキュメント

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| 手引きの全文（準備、入れる、ウェイト、切り分け、起動、API、困ったとき） | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |
| ウェイトの部品の形式: 元のファイルから部品への切り方、マップ・割り当て・配置の形、エンジンが確かめること（道具を使わずに、または AI と切り分ける・確かめるとき） | [K31_WEIGHTS_FORMAT_ja.md](K31_WEIGHTS_FORMAT_ja.md) | [K31_WEIGHTS_FORMAT_en.md](K31_WEIGHTS_FORMAT_en.md) | [K31_WEIGHTS_FORMAT_zh-CN.md](K31_WEIGHTS_FORMAT_zh-CN.md) |

日本語が元で、英語と中国語はその訳です。ウェイトの道具、ランチャー、窓口のソース（Python とシェル）は、リリースの
`k31-<Version>.files.tar.zst` の中の `k31/tools/` にあります（エンジンと Pendant のデーモンはバイナリだけです）。

## ウェイト

| 中身 | Hugging Face |
|---|---|
| 元のモデル | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)、revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| DSpark（下書き役） | [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)、revision `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` |
| non-expert の EXL3 5bit（任意） | [fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| expert の EXL3 3bit（12 台） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit) |

## セキュリティ

**パネルと API には認証がありません。** 信頼できる LAN の中だけで使い、インターネットに出さないでください。

## ライセンス

Fiore-lab が書いたもの（エンジン k31 と Pendant のデーモン pexd、窓口、パネル、ランチャー、スクリプト、ウェイトの道具、
`standard-map.bin`、`pendant4-map.bin`）は Apache License 2.0 です（`LICENSE`、`NOTICE`）。パネルに埋め込んだフォント
M PLUS 1 Code は SIL Open Font License 1.1、構造化出力（既定でオフ）の文法エンジン llguidance（`bin/libllguidance.so`）は
MIT License です。この 2 つのほかに第三者のソフトウェアは、一式に入れていません。runtime はインストールのときに
配布元から取ります。NVIDIA の CUDA のベースイメージ（NVIDIA Deep Learning Container License）、
CUDA の runtime と cuBLAS（CUDA Toolkit EULA）、Ubuntu のパッケージ、PyPI の NCCL と Python のパッケージ、Docker Hub の
registry のイメージです。それぞれのライセンスが、入れる人に直接かかります（一覧は `THIRD_PARTY_NOTICES.md`）。

モデルと、そこから切ったウェイト（部品、EXL3 5bit の non-expert、EXL3 3bit の expert）は Kimi K3.1-Pro License（Moonshot AI、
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
