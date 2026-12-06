# Expert Atlas Kimi K3.1-Pro

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

Kimi K3.1-Pro（Moonshot AI。92 層、各層 896 個の expert、公開時 1.56 TB）を NVIDIA DGX Spark（GB10、1 台 128 GB の
統合メモリ）で動かす一式です。expert を公開時のまま（MXFP4）使う **16 台**の構成と、Pendant を 4 台にした **12 台**の構成が
あります。12 台では、よく使われる expert を MXFP4 で、残りを EXL3 3bit で読む **3/4 bit の混成**を勧めます
（全部を EXL3 3bit で読むより精度が高く、元のモデルとの KL は 0.0286 → 0.0146）。パッケージ **20261206-85951374**。

一式に入っているのは、Fiore-lab が書いたものです（`k31-20261206-85951374.files.tar.zst`）。エンジン、Pendant のデーモン、
OpenAI 互換の API（窓口）、パネル（Expert Atlas）、ランチャー、起動スクリプト、ウェイトの道具です。第三者のものは、
パネルのフォントと、構造化出力（既定でオフ）の文法エンジン llguidance（MIT、`bin/libllguidance.so`）だけです
（「ライセンス」の節）。インストールのときに、head でイメージ `k31:20261206-85951374` を組み立てます。その下の runtime
k31-runtime:r3 は、配布元から直接取って head で作ります（NVIDIA の CUDA のベースイメージと CUDA のリポジトリ、Ubuntu、PyPI）。
ウェイトも一式に入っていません。Hugging Face から落とします。

## 新しくなったこと（20261202-dd20409f から）

- **12 台で精度が上がりました（3/4 bit の混成）。** expert ごとに、EXL3 3bit か MXFP4（元のモデルのままの 4bit）かを選んで
  読みます。よく使われる 21 %（17,192 個）を MXFP4 にすると、元のモデルとの KL は、全部 EXL3 3bit の 0.0286 から **0.0146** に
  下がりました。計算の順番だけを変えた下限（約 0.011）から見ると、量子化で増えた分の約 8 割を取り戻しています（作り手の
  艦隊、コードと運用の文で測定）。
  - **実効ビット数**: expert を保存する平均は 3.21 bit（MXFP4 を 4、EXL3 3bit を 3 と数える）ですが、選ばれる回数の多い expert を
    4bit にしたので、実際に選ばれた expert の平均（実効ビット数、パネルの中心に表示）は約 3.5 bit です。選ばれる expert の約半分が
    4bit です（コードと運用の文。日本語の小説では 3.3〜3.4 bit）。
  - 作り手の組み合わせ・割り当て・配置は一式に入っていて、入れるときに置き場に置かれます。expert の部品を 2 つ（EXL3 3bit と
    MXFP4）切り分ければ、そのまま選べます。
  - 稼働中に、パネルの [ BITS ] で、使われた回数からどの expert を MXFP4 にするかを選び直し、起動し直さずに入れ替えられます。
- **配置**: Pendant が受け持つ計算の割合を目標にして expert の置き方を決め、保存して起動のときに選べます。作り手の実測では
  20〜25 % が最も速く、一式の `place-p4-25` は約 25 % です。
- **decode のステップが速くなりました**（12 台・3/4 bit、文脈 16K、1 / 2 / 4 / 8 行）: 63.4 / 74.9 / 96.9 / 124.1 ms →
  60.55 / 71.75 / 92.2 / 121.65 ms。出力のビットは前と同じです。
- **Pendant のメモリが減らなくなりました**: Pendant の計算の graph を、行の数の区切り（1, 2, 3, 6, 8, 12, 16）で起動のときに
  すべて作ります。同時推論のあとも空きが減りません（作り手の艦隊で、最低 2.4 GB → 4.9 GB）。出力と速さは同じです。
- **構造化出力**（既定は切）: `response_format`（`json_object`、`json_schema`）と `tool_choice`（`required`、関数の名前）を
  JSON スキーマに沿わせます。エンジン設定の「構造化出力」をオンにして起動し直すと使えます。
- **パネル**: KV POOL のツリー表示、expert の弧のビットの色、[ BITS ] と [ PLACEMENT ] のカード、起動画面の組み合わせ・
  割り当て・配置。
- **コマンド**: `k31-weights make … --map pendant4-map --format exl3-3+mxfp4`（2 つの部品と組み合わせ）、
  `k31-launch choose --combo <組み合わせ> --placement <配置>`。
- **学習データ**: 止めても使われた回数を自動では保存しません。[ BITS ] の「学習データ保存」で保存し、起動画面で読む 1 つを選びます。
- **文書**: 手引き §10 に API（ツール呼び出し、構造化出力の受け付ける形と断るもの、curl の例）を詳しく書きました。新しく
  「ウェイトの部品の形式」（`K31_WEIGHTS_FORMAT_ja.md`）を足しました。元のファイルの切り方、マップ、割り当て・配置の形、
  起動のときの確かめと誤りを、道具を使わずに作れるところまで書いています。

## 動き方

- **TP の 8 台**がエンジンの本体です。non-expert の行列を 8 つに分けて 1 つずつ持ち、expert の一部も持ちます。
  1 台目の **head** は、API（8131）、パネル（8141）、イメージの配布役も動かします。
- **Pendant**（8 台か 4 台）は、それぞれ TP の 1 台とケーブルで直結し、受け持ちの expert の計算をします。
- 下書き役の小さなモデル **DSpark** が次のトークンを予想し、本体が 1 回の計算（ウェイトサイクル）でまとめて確かめます。
  当たった分だけ一度に進むので、出力は同じまま decode が 1.5〜2 倍ほど速くなります。
- **コピーの下書き**: 会話の中にある文章を書き直して出すとき（ファイルや文書を少し変えて全体を出すなど）は、その文章が
  前に出た所から下書きを取り、同じように確かめます。そうした要求では 1 トークンの時間が 18〜33 % 短くなり、ほかの要求は
  変わりません。エンジン設定の「そのほかの環境変数」に `K31_SV_COPY=0` を足すと切れます。
- 初めて起動する前に、ウェイトを各台の分（**部品**）に**切り分けて**各台に置きます。起動では各台が自分の分だけを読みます
  （約 3.5 分）。

## 構成

| | 16 台 | 12 台・3/4 bit の混成（推奨） | 12 台・EXL3 3bit だけ |
|---|---|---|---|
| 台 | TP 8 + Pendant 8 | TP 8 + Pendant 4 | TP 8 + Pendant 4 |
| expert | MXFP4（公開時のまま） | 21 %（17,192 個、よく使われるもの）を MXFP4、残りを EXL3 3bit | EXL3 3bit（[fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)） |
| expert のマップ | `standard-map.bin` | `pendant4-map.bin`（Pendant は TP のランク 2・5・6・7 に） | 同じ |
| ダウンロード | 元のモデル 1.56 TB、DSpark 5 GB（+ 任意で non-expert EXL3 5bit 34 GB） | 左と同じ + EXL3 3bit の expert 1.02 TB | 同じ |
| expert のビット数（保存の平均 / 実効。MXFP4 を 4、EXL3 3bit を 3 と数える） | 4 / 4 | 3.21 / 約 3.5 | 3 / 3 |
| 元のモデルとの KL（コードと運用の文。計算の順番だけを変えた下限は約 0.011） | 下限のまま | 0.0146 | 0.0286 |

3 つとも同じイメージです。構成の違いは、切り分けて起動のときに選ぶ部品だけなので、1 つの艦隊に並べて置いて、パネルで
切り替えられます。non-expert は BF16（公開時のまま）か EXL3 5bit（decode が約 2 割速く、KV に回せるメモリが増える）です。

3/4 bit の混成は、同じマップの EXL3 3bit と MXFP4 の expert の部品を各台に置き、どの expert を MXFP4 で読むか（割り当て）を
起動のときに選びます。作り手の組み合わせ・割り当て・配置（Pendant が計算の約 25 % を受け持つ）は一式に入っていて、
入れるときに置かれます。稼働中は、使われた回数から割り当てを選び直して、起動し直さずに入れ替えられます。
作り手の艦隊での実測（non-expert EXL3 5bit、DSpark あり）: prefill 32K で 925〜941 tok/s、長めの decode で 40.3 ms/トークン
（24.8 tok/s）、1 ステップ 60.55 ms（1 行）〜121.65 ms（8 行）。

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

    v=20261206-85951374; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # 全部 OK
    cp topology.example.yaml my-topology.yaml                  # 自分の艦隊（台、アドレス、デバイス）を書く
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # ここでイメージを組み立て、入れる
    ~/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

このあと head で:

1. **ウェイトを入手**して `~/kimi31/source/` に置く（Hugging Face から。マップはこの一式から）。
2. **部品に切り分ける**: パネルの「ウェイト」の画面（`http://<head>:8141/panel`）か、`k31-weights make`。16 台で約 20 分。
3. **起動する**: パネルの [ LAUNCH ]（expert の部品か組み合わせを選ぶと、使う Pendant が決まる）か、`k31-launch start --check`。
4. **API を使う**: `http://<head>:8131/v1` の OpenAI 互換（モデル名 `kimi-k3.1-pro`）。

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
