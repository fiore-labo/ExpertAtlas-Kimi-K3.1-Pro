# Expert Atlas Kimi K3.1-Pro

[English](README.md) | **日本語** | [简体中文](README.zh-CN.md)

Kimi K3.1-Pro（Moonshot AI。92 層、各層 896 個の expert、公開時 1.56 TB）を NVIDIA DGX Spark（GB10、1 台 128 GB の
統合メモリ）で動かす一式です。expert を公開時のまま（MXFP4）使う **16 台**の構成と、EXL3 3bit にした **12 台**の構成があります。
パッケージ **20261202-dd20409f**。

一式に入っているのは、Fiore-lab が書いたものだけです（`k31-20261202-dd20409f.files.tar.zst`）。エンジン、Pendant のデーモン、
OpenAI 互換の API（窓口）、パネル（Expert Atlas）、ランチャー、起動スクリプト、ウェイトの道具です。インストールのときに、
head でイメージ `k31:20261202-dd20409f` を組み立てます。その下の runtime k31-runtime:r3 は、配布元から直接取って head で作ります
（NVIDIA の CUDA のベースイメージと CUDA のリポジトリ、Ubuntu、PyPI）。ウェイトも一式に入っていません。Hugging Face から
落とします。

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

## 2 つの構成

| | 16 台 | 12 台 |
|---|---|---|
| 台 | TP 8 + Pendant 8 | TP 8 + Pendant 4 |
| expert | MXFP4（公開時のまま） | EXL3 3bit（[fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)） |
| expert のマップ | `standard-map.bin` | `pendant4-map.bin`（Pendant は TP のランク 2・5・6・7 に） |
| ダウンロード | 元のモデル 1.56 TB、DSpark 5 GB（+ 任意で non-expert EXL3 5bit 34 GB） | 左と同じ + EXL3 3bit の expert 1.02 TB |
| 元のウェイトとの 1 位の一致（自然文） | 元のまま | 98.3〜98.5 %（測り方の下限は 99.1 %） |

どちらも同じイメージです。構成の違いは、切り分けて起動のときに選ぶ部品だけなので、1 つの艦隊に両方を置いて、パネルで
切り替えられます。non-expert は BF16（公開時のまま）か EXL3 5bit（decode が約 2 割速く、KV に回せるメモリが増える）です。

## 用意するもの

- DGX Spark 16 台（または 12 台）、DGX OS。head には約 1.71 TB の空き（SSD が 4 TB の機種）、ほかの台は約 110 GB。
- TP の台: CX7 の片方のポートを 200G のスイッチに。Pendant: CX7 のケーブルで TP の 1 台と直結。
- docker と NVIDIA Container Toolkit（sudo なしで GPU のコンテナが動くこと）、python3、zstd、パスワードなしの sudo、
  head から全台への ssh。
- インストールの間、head からインターネットにつながること。Docker Hub、NVIDIA の CUDA のリポジトリ、Ubuntu、PyPI
  （runtime を作る、数分）と Hugging Face（ウェイト）です。
- エンジンは GB10（DGX Spark）専用です。

## 始め方

    v=20261202-dd20409f; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # 全部 OK
    cp topology.example.yaml my-topology.yaml                  # 自分の艦隊（台、アドレス、デバイス）を書く
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # ここでイメージを組み立て、入れる
    ~/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

このあと head で:

1. **ウェイトを入手**して `~/kimi31/source/` に置く（Hugging Face から。マップはこの一式から）。
2. **部品に切り分ける**: パネルの「ウェイト」の画面（`http://<head>:8141/panel`）か、`k31-weights make`。16 台で約 20 分。
3. **起動する**: パネルの [ LAUNCH ]（expert の部品を選ぶと、使う Pendant が決まる）か、`k31-launch start --check`。
4. **API を使う**: `http://<head>:8131/v1` の OpenAI 互換（モデル名 `kimi-k3.1-pro`）。

それぞれの手順、画面、コマンドは手引きにあります。

## ドキュメント

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| 手引きの全文（準備、入れる、ウェイト、切り分け、起動、API、困ったとき） | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |

日本語の手引きが元で、英語と中国語はその訳です。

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
M PLUS 1 Code は SIL Open Font License 1.1 です。ほかの第三者のソフトウェアは、一式に入れていません。runtime は
インストールのときに配布元から取ります。NVIDIA の CUDA のベースイメージ（NVIDIA Deep Learning Container License）、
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
- **M+ FONTS Project**: M PLUS 1 Code。

エンジンのコードは Fiore-lab が書いたものです。上のプロジェクトは読み、動かし、比べましたが、コードは写していません。

## 質問と不具合

このリポジトリの [Issues](https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues) へ。
