# K3.1 パッケージの手引き

Kimi K3.1-Pro を DGX Spark 16 台（または 12 台・8 台 TP8 単体・4 台 TP4 単体、ネイティブ Vision 画像入力対応）で動かすための一式です。初めて受け取った人が、準備・入れる・ウェイトを用意する・起動する・
API で使う、の順に進められるように書いています。上から順に進めてください。

| 節 | 中身 | かかる時間の目安 |
|---|---|---|
| 1 | これは何か | |
| 2 | 用意するもの（機械・配線・ソフト・ディスク） | |
| 3 | 事前の準備（全台） | 1〜2 時間 [推定] |
| 4 | トポロジーを書く | 30 分 [推定] |
| 5 | 入れる（bootstrap） | 数分〜十数分 [推定] |
| 6 | ウェイトの入手（構成ごとに要るもの） | ダウンロード 1.56 TB（1 Gbps で約 3.5 時間）。12 台の構成はさらに 1.02 TB、8 台は合計約 3.31 TB、4 台は合計約 3.65 TB |
| 7 | 切り分けとは何か、なぜ要るのか、切り分けたあと | |
| 8 | ウェイトの自動切り分けと CLI での事前切り分け（ストレージが足りないときは順番に） | 初回のみ 約 20 分 |
| 9 | 起動する（「推論」の画面 `[ LAUNCH ]`、またはコマンド `k31-launch`） | 約 3.5 分 |
| 10 | 使う（API） | |
| 11 | 日々の操作 | |
| 12 | 困ったとき | |
| 13 | コマンドの一覧 | |
| 14 | 用語 | |
| 15 | ライセンス | |

推定の数字には [推定] を付けています。

---

## 1. これは何か

Kimi K3.1-Pro（Moonshot AI。92 層、各層 896 個の expert をもつ MoE ＋ 27 層 MoonViT 画像エンコーダ。元のチェックポイントで 1.56 TB）を、
DGX Spark（NVIDIA GB10、1 台 128 GB の統合メモリ）16 台、12 台、8 台（TP8 単体・Slice-8）、または **4 台（TP4 単体・Dual-Half Slice-8 `1/2/3/4-bit` 100 % VRAM 常駐 ＋ ライブ切替 `高精度 2パス Decode`）** で動かします。

- **TP の 8 台**（4 台単体では 4 台）: エンジンの本体です。non-expert（attention、KDA など）を台数で分けて持ち、expert の一部（8 台単体と 4 台単体では全部）も持ちます。
  ランク 0 の台を **head** と呼びます。head は、API の窓口、操作パネル（ランチャー）、イメージの配布役（registry）も動かします。
- **Pendant の 8 台**（12 台の構成では 4 台、8 台単体と 4 台単体では 0 台。2〜8 台の任意選択も可）: expert の残りを持ち、その計算だけをします。各 Pendant は、TP のどれか 1 台とケーブルで直結します
  （TP 1 台に Pendant 1 台）。

**動かすまでの流れはシンプルです。**

1. 元のベースウェイトを **head（または指定した保存ノード）の `~/expertatlas/kimi31/source/`** に置く（§6。パネル上部の `使い方` タブにも一覧とコマンド例があります）。
2. パネルの `[ LAUNCH ]`（または `k31-launch`）で **① 使うノード** と **② 使いたいウェイト** を選び、任意で **`チェック`** を押して確認したあと **`起動`** を押す（§9）。
3. **初回起動時のみ**、未転送のエンジン本体コンテナの配布と、`source/` から各台の分（部品または Slice-8）への切り分け・転送・照合が自動で走ります（約 20 分。ストレージが足りないときだけ §8 の CLI で順番に切り分けます）。**2 回目以降の起動**では、各台に置かれたローカルファイルを読み取り専用で開くため、再配布ゼロ・ディスク書き込みゼロで約 3.5 分で起動します。

Pendant を 4 台にした **12 台の構成**では、expert を EXL3 3bit と MXFP4（元のままの 4bit）の 2 つの形で切り分けておきます。
よく使われる expert（全体の 21 %、17,192 個）を MXFP4 で、残りを EXL3 3bit で読みます（**3/4 bit の混成**、§7「3/4 bit の混成」）。
全部を EXL3 3bit で読むより精度が上がります。12 台では、これを勧めます。expert を全部 EXL3 3bit にしても動きます
（§7「expert を EXL3 にする」）。

一式の中身:

| ファイル | 中身 |
|---|---|
| `k31-<Version>.files.tar.zst` | Fiore-lab が書いたもの（エンジン、Pendant のデーモン（pexd）、窓口、パネル、ランチャー、起動スクリプト、ウェイトの道具）と、第三者のもの 2 つ（パネルのフォント、llguidance の `bin/libllguidance.so`。§15）。12 台の 3/4 bit の混成の作り手の記録（§7）も入っていて、入れるときに置き場に置かれる。bootstrap が head で、これと runtime から docker イメージ `k31:<Version>` を組み立てる（§5） |
| `k31-bootstrap.sh` | 最初に head で 1 回だけ走らせるスクリプト |
| `k31-install.sh` | 入れる・Version を替える・戻すなどのスクリプト（files の中のものと同じ。走らせる前に読める） |
| `topology.example.yaml` | トポロジーの見本（台の名前とアドレスは架空のもの）。自分の艦隊用に書き直す（§4） |
| `K31_GUIDE_ja.md` | この手引き（元の日本語） |
| `K31_GUIDE_en.md`、`K31_GUIDE_zh-CN.md` | この手引きの英語と中国語（簡体字）の訳 |
| `K31_WEIGHTS_FORMAT_ja.md`（`_en.md`、`_zh-CN.md` は訳） | ウェイトの部品の形式。元のファイルから部品への切り方、マップ・割り当て・配置の形、エンジンが確かめること。道具を使わずに切る・確かめるとき、AI に手伝ってもらうときに |
| `README.md`、`README.ja.md`、`README.zh-CN.md` | 入口のページ（英語・日本語・中国語）。GitHub で最初に出る |
| `MANIFEST.json` | files の中の全ファイルと sha256、設定の形式の番号、runtime |
| `standard-map.bin` | expert の置き方（マップ、83 KB）。Pendant 8 台用。§6 で `source/maps/` に置く |
| `pendant4-map.bin` | expert の置き方（マップ、83 KB）。Pendant 4 台用（expert は 3/4 bit の混成か EXL3 3bit）。§6 で `source/maps/` に置く |
| `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md` | ライセンス（§15） |
| `SHA256SUMS` | 上のファイルの sha256 |

一式にウェイトは入っていません。元のモデル（Moonshot AI）、DSpark（Inferact が Red Hat AI の speculators チームと作った下書き役）、
non-expert の EXL3 5bit（作り手がこのパッケージのために量子化したもの）は、Hugging Face から落とします（§6）。

**一式を落とす**: 作り手は Fiore-lab で、一式は GitHub の `fiore-labo/ExpertAtlas-Kimi-K3.1-Pro` のリリース
（Releases）に置いています。質問や不具合は、そのリポジトリの Issues へ。head で、リリースのファイルを全部 1 つのフォルダに落とします:

    v=<Version>; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                       # 全部 OK になること

## 2. 用意するもの

### 機械と配線

- DGX Spark 4 台・8 台・12 台・16 台のどれか（GB10）。1 台を head にします。元のウェイトを head にまとめて置くなら、16 台で約 1.71 TB、12 台で約 1.75〜2.85 TB、8 台で約 3.54 TB の空きが要るので、SSD が 4 TB の機種にします。4 台では 1 台に入りきらないので、複数の台に分けて置きます（下の「ディスク」）。
- **TP の台**（8 台。TP4 単体では 4 台）: CX7 の片方のポートを、200G のスイッチにつなぎます（TP 間の通信、NCCL）。
  4 台なら、スイッチを使わない直結リングでも動きます（§4.1）。
- **8 台単体・4 台単体**: Pendant を使わないので、TP のほかに要るケーブルはありません。
- **Pendant の 8 台**（16 台の構成）: CX7 のもう片方のポートで、TP のどれか 1 台と直結します。TP の 8 台それぞれに Pendant を 1 台ずつ。
  TP 側も、そのもう片方のポートを使います。
- **12 台の構成**（expert を 3/4 bit の混成か EXL3 3bit にして、Pendant 4 台）: Pendant は TP の 4 台に 1 台ずつ直結します。
  `pendant4-map.bin` は、Pendant が **TP のランク 2・5・6・7** の台につながっていることを前提にしています。
  どの台がどのランクになるかはトポロジーで決めるので（§4）、配線は自由です。Pendant をつないだ 4 台の TP を、
  `roles.tp_nodes` の 3・6・7・8 番目に書きます（1 番目は head で、ランク 0。head には Pendant をつなぎません）。
- **管理用のネットワーク**（ssh）で全台に届くこと。

見本の艦隊（`topology.example.yaml`）では、NCCL は `enp1s0f1np1`（RDMA のデバイス `rocep1s0f1`）、Pendant のリンクは
`enp1s0f0np0` と `enP2p1s0f0np0`（`rocep1s0f0` と `roceP2p1s0f0`。DGX Spark では 1 つのポートが 2 つの半分に見えます）です。

### ソフト（全台）

- DGX OS（ドライバ入り）。
- docker と NVIDIA Container Toolkit。GPU を使うコンテナが **sudo なしで** 動くこと（ユーザーを docker グループに入れる）。
- python3。head はさらに zstd。トポロジーの YAML はコンテナの中の Python で読むので、ホストに PyYAML は要りません。
- head からインターネットにつながること（入れるときに runtime を作る: Docker Hub、NVIDIA の CUDA のリポジトリ、Ubuntu、PyPI。
  ウェイトは Hugging Face）。一式に入れた第三者のソフトウェアは、パネルのフォントと、構造化出力（既定でオン）の文法エンジン
  llguidance（MIT、`bin/libllguidance.so`）だけなので、runtime は配布元から直接取ります。
- 全台に同じ名前・同じ uid のユーザー。そのユーザーで `sudo -n true` が通ること（パスワードなしの sudo。ページキャッシュを
  捨てる、`/run/k31` を作るのに使います）。
- あると便利: `ib_write_bw`（perftest。ケーブルの速さを測る。なくても動く）。

### ディスク

| 台 | 16 台の構成 | 12 台・3/4 bit の混成 | 12 台・EXL3 3bit だけ | 8 台・TP8 単体（`exl3-2+arq`） | 4 台・TP4 単体（`exl3-1+2+arq`） | 内訳 |
|---|---|---|---|---|---|---|
| 元のウェイトの合計 | 約 1.60 TB | 約 2.62 TB | 約 2.62 TB | 約 3.31 TB | 約 3.65 TB | `pull-weights` が落とす量（§6） |
| head（元のウェイトをまとめて置くとき） | 約 1.71 TB | 約 2.85 TB（順番に切り分ければ約 1.75 TB） | 約 2.7 TB（順番なら約 1.71 TB） | 約 3.54 TB | 約 4.19 TB（4 TB の機種にも入らない。分けて置く） | 元ウェイト（元のモデル 1.56 TB、DSpark 5 GB、non-expert の EXL3 5bit 34 GB。12 台の構成はさらに EXL3 3bit の expert 1.02 TB。8 台・4 台は EXL3 2bit 684 GB、ARQ R1 341 GB、ARQ R2 681 GB、4 台はさらに EXL3 1bit 344 GB）＋ head 自身の部品 |
| ほかの TP の台 | 約 110 GB | 約 215 GB | 約 110 GB | 約 230 GB | 約 540 GB | 部品（§7）または Slice-8 |
| Pendant の台 | 約 103 GB | 約 255 GB | 約 106 GB | — | — | 部品 |

- 16 台の構成で head に要るのは約 1.71 TB（= 1.56 TiB）です。`df -h` の T は TiB です（1 TB = 0.91 TiB）。head は `df -h` の Avail で
  **1.7T 以上**（少し余裕を見た値）を目安にしてください。
- 元ウェイトは、ふつうは head に置きます。head に入りきらないときは、**複数の台にフォルダ単位で分けて置けます**（`--source-nodes`、§6）。
  head も保存ノードを兼ねられます。8 台単体・4 台単体では、保存ノードは TP の台から選びます。
  - 分けられるのはフォルダ単位なので、元のモデル（1.56 TB）を置く台には、それに自分の Slice-8 を足した空きが要ります。
    4 台単体では約 2.1 TB で、**4 TB の機種が 1 台要ります**（残りの 3 台は 2 TB の機種で足ります）。8 台単体では約 1.8 TB で、
    2 TB の機種でも計算上は入りますが、余裕は約 0.1 TB しかありません。
- 切り分けたあと、元ウェイトは消してもかまいません（§7「切り分けたあと」）。ただし、構成を変えて切り分け直すときに、また要ります。
- 12 台の構成では、EXL3 の expert の元（1.02 TB）も head に置きます。元のモデルと同時に置くと上の値になり、1 つずつ置いて
  順番に切り分ければ、少なく済みます（§8「ストレージが足りないとき」）。
- 3/4 bit の混成では、各台に EXL3 3bit と MXFP4 の両方の expert の部品を置きます。起動で読むのは、割り当てで選ばれた分だけです。

## 3. 事前の準備（全台）

bootstrap はこれを確かめるだけで、直しはしません。足りないと、その台の名前と `NG:` の理由を出して止まります。

1. **置き場（root）を決める**。全台で同じ絶対パスにします（既定は `/home/<ユーザー>/expertatlas/kimi31`）。フォルダは bootstrap が
   全台に自動で作るので、手で作る必要はありません。そのユーザーが親のフォルダに書き込めることだけ確かめてください。

2. **docker を sudo なしで**: `sudo usermod -aG docker <ユーザー>` のあと、ログインし直します。
3. **パスワードなしの sudo**: `sudo -n true` が通ること（例: `/etc/sudoers.d/` に `<ユーザー> ALL=(ALL) NOPASSWD: ALL`）。
4. **ssh**: head から全台（head 自身も）へ、そのユーザーの鍵でパスワードなしに入れること。さらに、§4 のトポロジーに書く
   **管理用のアドレス（IP）で 1 回ずつ入って**、フィンガープリントを確かめておきます（head の `~/.ssh/known_hosts` に IP で載る）。
   ホスト名で入った記録は数えられません。

       for a in <全台の管理用アドレス>; do ssh $a hostname; done      # head で。初めての台は確かめて yes と答える

5. **CX7 のアドレス**: NCCL のアドレス（TP の台）と、Pendant があるときはケーブルの両端のアドレスを、netplan などで先に設定します。
   ケーブルごとに別のネットワークにします（見本では 10.2.<TP のランク>.1 と .2）。部品の配布もこのアドレスを通ります。
   スイッチにつなぐ TP の台の例です（2 行目の `enp1s0f0np0` は Pendant のケーブルがある台だけ。アドレスは台ごとに変えます。
   `mtu: 9000` は、スイッチのポートもジャンボフレームに対応しているときに書きます）:

       # /etc/netplan/60-k31-cx7.yaml
       network:
         version: 2
         ethernets:
           enp1s0f1np1: {addresses: [10.0.1.10/24], mtu: 9000}
           enp1s0f0np0: {addresses: [10.2.0.1/24], mtu: 9000}

       sudo chmod 600 /etc/netplan/60-k31-cx7.yaml && sudo netplan apply

6. **ポート**: head の 8131（API）、8141（パネル）、127.0.0.1:5000（registry）を空けておきます。推論がないときの GPU クロック（§11）を
   使うときは、各台の 8139 も（head からだけ受けます）。

## 4. トポロジーを書く

トポロジー（`topology.yaml`）は、艦隊の変わらない事実（台、アドレス、デバイス）です。一式の `topology.example.yaml` を写して書き直します。

    cp topology.example.yaml my-topology.yaml

項目の意味（コメントつきの見本。名前とアドレスは架空のもの）:

```yaml
schema: 1                         # 必ず 1
user: k31                         # 全台のユーザー名
host_root: /home/k31/expertatlas/kimi31       # 置き場。~ を使わず絶対パスで（bootstrap の --root と同じにする）
tz: UTC                           # ログの時刻のタイムゾーン（IANA の名前。下を参照）
head: 0                           # head の台の id（TP の 1 台。ランク 0 になる）
nccl: {hca: rocep1s0f1, socket_ifname: enp1s0f1np1}      # TP 間の RDMA デバイスとネットワークの名前
pendant_link: {devs: [rocep1s0f0, roceP2p1s0f0], ifnames: [enp1s0f0np0, enP2p1s0f0np0]}   # Pendant のリンク（同じ数を並べる）
registry_port: 5000               # head の registry（127.0.0.1 だけ）
roles: {tp_nodes: "0 1 2 3 4 5 6 7"}    # TP の 8 台の id をランクの順に。引用符で囲んだ空白区切りの文字列（先頭は head）
nodes:                            # 全 16 台
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: {addr: 10.0.1.10, gid: 3}, link: {addr: 10.2.0.1}}   # TP: NCCL のアドレスと GID の番号
  - {id: 8, name: node-8, addr: 10.0.0.18, link: {addr: 10.2.0.2, peer: 0}}     # Pendant: ケーブル上のアドレス、つながる TP の id
  # ……（残りの台）
```

- `id` は 0〜999 の整数、`name` は表示に使う名前、`addr` は管理用のアドレス（§3 の 4 で known_hosts に載せたもの）。
- `tz` は IANA のタイムゾーンの名前です（`Asia/Tokyo`、`UTC`、`America/New_York` など。一覧は `timedatectl list-timezones`）。
  エンジンとランチャーのログの時刻に使います。`JST` のような略号は書かないでください（UTC として扱われます）。
  省くと `Asia/Tokyo` になります。
- CX7 のポートは 2 つの半分に分かれていて、半分ごとにアドレスを持つことがあります（たとえば NCCL のポートの 2 つの
  半分に、別々のネットワークのアドレス）。`tp.addr` には `nccl.socket_ifname` のアドレスを、`link.addr` には `pendant_link.ifnames` の
  1 つ目のアドレスを書きます。
- TP の台は `tp: {addr, gid}`。`gid` は、NCCL のデバイスの RoCE v2 の GID のうち、IPv4 を写したものの番号です。台ごとに違うことがあるので
  （作り手の艦隊では 3 の台と 5 の台があります。見本は全部 3）、TP の 8 台それぞれで調べます:

      d=/sys/class/infiniband/rocep1s0f1/ports/1
      for i in $(ls $d/gids); do t=$(cat $d/gid_attrs/types/$i 2>/dev/null); g=$(cat $d/gids/$i); \
        case "$t $g" in "RoCE v2 0000:0000:0000:0000:0000:ffff:"*) echo "gid $i $g";; esac; done

- Pendant のケーブルがある台は `link`。Pendant 側は `peer`（つながる TP の台の id）を書き、TP 側は書きません。
- **TP のランク**は `roles.tp_nodes` に書いた順番です（1 番目がランク 0 = head）。マップは、Pendant をどのランクの TP に
  つなぐかを決めています（standard-map は全ランクに 1 台ずつ、`pendant4-map.bin` はランク 2・5・6・7）。
  12 台の構成では、Pendant をつないだ TP の 4 台を、3・6・7・8 番目に書きます。たとえば TP の id が 0〜7 で、
  Pendant が TP の 1・2・3・4 につながっているなら `tp_nodes: "0 5 1 6 7 2 3 4"` です。
  16 台の艦隊でも、`pendant4-map.bin` で起動すると、ランク 2・5・6・7 の Pendant だけを使います（ほかの 4 台は休み）。
- 見本に `roles.pendant_links` がある場合、それは前の形の名残です。今は使いません（消してかまいません）。
  どの Pendant を使うかは、起動のときに選ぶ expert の部品で決まります（§9）。

**8 台の TP8 単体・4 台の TP4 単体をスイッチでつなぐとき**は、Pendant を使わないので、`pendant_link` と各台の `link` は書きません。
各台に `tp: {addr, gid}` だけを書きます。

```yaml
# 8 台の TP8 単体（スイッチ接続）
schema: 1
user: k31
host_root: /home/k31/expertatlas/kimi31
tz: UTC
head: 0
nccl: {hca: rocep1s0f1, socket_ifname: enp1s0f1np1}
registry_port: 5000
roles: {tp_nodes: "0 1 2 3 4 5 6 7"}      # 4 台の TP4 単体なら "0 1 2 3" とし、nodes も 4 台分にする
nodes:
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: {addr: 10.0.1.10, gid: 3}}
  - {id: 1, name: node-1, addr: 10.0.0.11, tp: {addr: 10.0.1.11, gid: 3}}
  # ……（残りの台も同じ形で）
```

4 台でスイッチを使うときは、`topology: full` を 1 行足すと、直結リング（§4.1）かどうかの自動判定をせずにスイッチ接続として扱います。
元のウェイトを複数の台に分けて置くときは、`source_nodes: [0, 1, 2, 3]` のように保存ノードの id を書けます（bootstrap の `--source-nodes` や
`pull-weights` の `--source-nodes` で指定しても、同じ行が書き込まれます）。

### 4.1 スイッチなし・4 台の DGX Spark 直結リング（`TOPOLOGY=auto` / `ring4`）

4 台構成（TP4 単体・Slice-8）は、200GbE スイッチを使わずに **4 台の DGX Spark を 200 Gb/s 直結ケーブル 4 本でリング状につないだ構成**でもそのまま動きます（エンジン・重み・高精度 2パス Decode・Vision・パネルすべて共通。Decode の RoCE 集団通信と Prefill の all-to-all は、向かいのノード分を両隣が 2 ストライプで中継します）。

1. **交差配線と `/24` 番地**:
   - 各ノードの **ポート 0（`enp1s0f0np0` / `enP2p1s0f0np0`）を、次のノードのポート 1（`enp1s0f1np1` / `enP2p1s0f1np1`）** につなぎます（ポート 0 どうし・ポート 1 どうしでは NCCL の subnet-aware routing が解決できないため必ず交差させます）。
   - 線ごと・PCIe 半分ごとに独立した `/24`（計 4 本 × 2 半分 ＝ 8 個の `/24`、MTU 9000）を割り当て、全ノードに `lldpd`（`sudo apt install lldpd`）を入れます。待ち合わせと SSH は管理ネットワーク（`addr`）を通るため、向かいのノードどうしに線は要りません。
   - 番地の例（リングの順が `node-0 → node-1 → node-3 → node-2 → node-0` の場合）:
     - `node-0 (p0) – node-1 (p1)`: 半分 0 `172.16.88.0/24`、半分 1 `172.16.89.0/24`
     - `node-1 (p0) – node-3 (p1)`: 半分 0 `172.16.94.0/24`、半分 1 `172.16.95.0/24`
     - `node-3 (p0) – node-2 (p1)`: 半分 0 `172.16.90.0/24`、半分 1 `172.16.91.0/24`
     - `node-2 (p0) – node-0 (p1)`: 半分 0 `172.16.92.0/24`、半分 1 `172.16.93.0/24`
   - 上の例での `node-0` の netplan（ほかの台も同じ形で。線の両端で違うアドレスにします）:

     # /etc/netplan/60-k31-cx7.yaml (node-0)
     network:
       version: 2
       ethernets:
         enp1s0f0np0:   {addresses: [172.16.88.1/24], mtu: 9000}
         enP2p1s0f0np0: {addresses: [172.16.89.1/24], mtu: 9000}
         enp1s0f1np1:   {addresses: [172.16.92.2/24], mtu: 9000}
         enP2p1s0f1np1: {addresses: [172.16.93.2/24], mtu: 9000}

2. **リング用の `topology.yaml`**:
   - `topology: auto`（または `ring4`）とし、各ノードは `tp: true` と書くだけで、`nccl` や `pendant_link` は省略できます。`auto` では起動・`check`・`topology-check` のたびに LLDP と `/24` から配線を検証し、`head`（ランク 0）を固定したままリング順に自動で並べ替えます（`~/expertatlas/kimi31/bin/k31ctl topology` で判定を確認できます）。

```yaml
schema: 1
user: k31
host_root: /home/k31/expertatlas/kimi31
tz: Asia/Tokyo
head: 0
topology: auto
roles: {tp_nodes: "0 1 2 3"}
nodes:
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: true}
  - {id: 1, name: node-1, addr: 10.0.0.11, tp: true}
  - {id: 2, name: node-2, addr: 10.0.0.12, tp: true}
  - {id: 3, name: node-3, addr: 10.0.0.13, tp: true}
```

3. **Arm 送信 acquire fence 入り NCCL（推奨）**:
   - Arm（GB10）での NCCL リング通信における弱いメモリ順序の無言停止を防ぐ修正（`NVIDIA/nccl#2393`、commit `05d026f4` を `v2.30.7-1` に cherry-pick して `-gencode=arch=compute_121,code=sm_121` でビルドした `libnccl.so.2.30.7`）を各ノードの `~/fenced-nccl/libnccl.so.2.30.7` に置くと、リング構成のときに `k31ctl.sh` が自動でマウントして読み込みます。
   - 置かなくても runtime に入っている NCCL で起動します。長く動かすときの無言停止を防ぐため、リングでは入れることを強く勧めます（スイッチ接続では使いません）。
   - 作り方（DGX Spark 1 台で作り、4 台に写します。CUDA Toolkit と git が要ります）:

         git clone -b v2.30.7-1 https://github.com/NVIDIA/nccl.git && cd nccl
         git fetch origin 05d026f4685c1c15f53f8f76af91766e3e0eb4b6 && git cherry-pick -n FETCH_HEAD
         make -j src.build CUDA_HOME=/usr/local/cuda NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
         mkdir -p ~/fenced-nccl && cp build/lib/libnccl.so.2.30.7 ~/fenced-nccl/

## 5. 入れる（bootstrap）

head で、§3 のユーザーのまま（sudo を付けずに）走らせます。

    sha256sum -c SHA256SUMS                       # 全部 OK になること（1 つでも欠けていると失敗する）
    bash k31-bootstrap.sh k31-<Version>.files.tar.zst --topology my-topology.yaml      # 置き場を変えたときは --root <置き場>
    ~/expertatlas/kimi31/bin/k31-install.sh topology-check    # トポロジーを実際の台と照らす

置き場を `~/expertatlas/kimi31` から変えたときは、この手引きの `~/expertatlas/kimi31` をすべてその置き場に読み替えます（`<置き場>/bin/` のコマンドは
自分の置き場に効きます）。

bootstrap がすること:

1. head でイメージを組み立てる。runtime（`k31-runtime:r4`）を配布元から取って作り（数分。インターネットが要る）、その上に
   files の中身を置いて `k31:<Version>` にします。各ファイルは `MANIFEST.json` の sha256 と照らします
   （`ASSEMBLED k31:<Version>`）。runtime は 1 度作れば、次の Version からは作り直しません。
2. 全台の確かめ: docker、NVIDIA Container Toolkit、sudo、python3、置き場、uid。各台に `ok` と出れば合格です。
   このとき、置き場の下のフォルダ（`weights/parts`、`s8_cache`、`logs`、`dev`、保存ノードには `source/maps`）を全台に作ります。
   あわせて全台に `/etc/tmpfiles.d/k31.conf`（OS の起動のたびに `/run/k31` を作る設定）を sudo で置きます。
3. ランチャー専用の ssh の鍵を作り、全台の `~/.ssh/authorized_keys` に 1 行足します（`key added`、2 回目からは `key kept`。
   足す前のファイルは `authorized_keys.bak-<日付>-pre-k31launcher` に残ります）。
4. `<置き場>/conf/k31.conf`（起動の設定）を作る。`MIGRATED {"commented": {}, "set": {}, "already": 7}` は、設定の形式が
   すでにこの Version のもの（形式の番号 7）だという意味です（新しく入れたときはこう出ます）。番号は Version の名前とは別のもので、
   設定の形式が変わった Version で増えます。
5. head に registry を動かし（そのイメージは Docker Hub から取る）、イメージを全台に配って照合します（`VERIFIED <Version> on every node (16)`）。配っている数分の間は
   表示が止まり、終わってから各台の行がまとめて出ます。
   イメージがもう全台にあるとき（2 回目など）は、配らないのでこの行は出ません。
6. ランチャーを動かします（`LAUNCHER k31:<Version> on 8141: stopped`）。最後の `stopped` はエンジンの状態です（ランチャーは動いています）。
   あわせて、マップ（`standard-map.bin`、`pendant4-map.bin`）を head と保存ノードの `source/maps/` に置き、推論がないときの GPU クロックの
   常駐（`k31_clockd`、§11）を全台に入れます。

**新しく入れたときの最後は、次の 2 行の ERROR で終わります（終了コード 1）。これは正常です**（まだ部品がないため）:

    ERROR EXPERTS: expert の部品を選ぶ（起動画面）
    ERROR installed. Before the first start (normal on a new install): download weights onto designated storage node(s) with '…/k31-install.sh pull-weights --profile <tp4|tp8|tp8-pen4|tp8-pen8>' …

ERROR がこの 2 つだけなら成功です。ほかの ERROR は、そこに書かれた理由を直して、bootstrap をもう一度走らせてください。
やり直しても、鍵・設定・ウェイトは消えません。

**topology-check** は、各台のユーザー・置き場・NCCL のアドレス・GID・ケーブルのアドレスを確かめ、Pendant のケーブルに ping します。
最後に `TOPOLOGY OK` と出れば合格です。`NG:` の意味:

| 出力 | 意味 |
|---|---|
| `NG:user` | トポロジーの `user` と、その台のユーザーが違う |
| `NG:no-<置き場>` | その台に置き場がない、または作れない（§3 の 1） |
| `NG:tp-addr-not-<アドレス>` | NCCL のネットワークに、トポロジーのアドレスが付いていない |
| `NG:gid-<番号>-not-RoCEv2-IPv4` | その GID の番号が、RoCE v2 の IPv4 でない（§4 の調べ方で番号を直す） |
| `NG:link-<アドレス>-not-here` | ケーブルのアドレスがその台にない |
| `cable … NG:no-answer` | ケーブルの向こうに ping が届かない（配線、アドレス、`peer` を見直す） |
| `NG:ssh`、`NG:no-answer` | その台に ssh で入れない |

入れたあとでトポロジーを直すときは、`~/expertatlas/kimi31/conf/topology.yaml` を直接直して、topology-check をやり直します
（bootstrap に別の my-topology.yaml を渡すと、「is there and differs」と出て止まります）。

パネルは、ブラウザで `http://<head の管理用アドレス>:8141/panel` を開きます。上の切り替えで「推論」「構成」「接続」
「エンジン設定」「使い方」の画面を選びます。英語の表示は `http://<head>:8141/panel?lang=en` です。

**パネルと API には認証がありません**。信頼できる LAN の中だけで使い、インターネットに出さないでください。

## 6. ウェイトの入手

**構成ごとに要るウェイト**

| ウェイト | 16 台（TP 8 + Pendant 8、expert は MXFP4） | 12 台・3/4 bit の混成（TP 8 + Pendant 4。推奨） | 8 台・TP8 単体（`exl3-2+arq`） | 4 台・TP4 単体（`exl3-1+2+arq`） |
|---|---|---|---|---|
| 元のモデル（1.56 TB） | 要る（non-expert、出力層、ルーター、DSA、Vision、expert のすべて） | 要る（non-expert、出力層、ルーター、DSA、Vision と、MXFP4 の expert） | 要る（non-expert、出力層、ルーター、DSA、Vision をここから切る） | 要る（同じ） |
| DSpark（5 GB） | 要る（DSpark なしで動かすなら要らない） | 同じ | 同じ | 同じ |
| non-expert EXL3 5bit（34 GB） | 任意（decode が約 2 割速くなる） | 推奨 | 必須（メモリ収容のため） | 必須（メモリ収容のため） |
| EXL3 3bit expert（1.02 TB） | 要らない | 要る（[`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)） | 要らない（EXL3 3bit 単体構成を使うときのみ） | 要らない |
| EXL3 2bit expert（684 GB） | 要らない | 要らない | 要る（[`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit)） | 要る（同じ） |
| EXL3 1bit expert（344 GB） | 要らない | 要らない | 要らない | 要る（[`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit)） |
| ARQ R1 3bit 残差（341 GB） | 要らない | 要らない | 要る（[`fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit)） | 要る（同じ） |
| ARQ R2 4bit 残差（681 GB） | 要らない | 要らない | 要る（[`fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit)） | 要る（同じ） |
| マップ | `standard-map.bin`（この一式） | `pendant4-map.bin`（この一式） | 要らない（Slice-8 等分） | 要らない（Dual-Half Slice-8） |

- 12 台の構成でも、元のモデルは丸ごと要ります。元のモデルのファイルは、層ごとに expert と non-expert が 1 つのファイルに
  入っていて（96 個の safetensors のうち 92 個。1 つに expert 約 15.7 GB と non-expert 約 1.3 GB）、non-expert だけを選んで
  落とすことはできません。
- 元のモデルと EXL3 の expert を head に同時に置けないときは、1 つずつ置いて順番に切り分けます（§8「ストレージが足りないとき」）。

以下は 16 台の構成の置き方です。12 台の構成は、このあとの「12 台の構成で足すもの」も見てください。

§5 が通ってからダウンロードを始めると、艦隊の不備にあとで気づくことがありません（ダウンロードは長いので、ほかの作業と
並べてかまいません）。head の `<置き場>/source/` の下に、次のパスで置きます（3 つのフォルダと 1 つのファイル）。

| 置く場所 | 中身 | 入手先 |
|---|---|---|
| `source/original/Kimi-K3.1-Pro/` | 元のモデル（1.56 TB、111 ファイル。non-expert は BF16、expert は MXFP4） | Hugging Face [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e)、revision（commit）`d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| `source/dspark/Kimi-K3.1-Pro-DSpark/` | DSpark（下書き役の小さなモデル。Inferact が Red Hat AI の speculators チームと作ったもの。5 GB、5 ファイル。落とすと `.gitattributes` を含めて 6 ファイル） | Hugging Face [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark/tree/e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f)、revision（commit）`e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f`（前の `-preview` は別のモデルです。これより後の revision は README だけが変わっていて、一覧と合いません） |
| `source/ne-exl3-v3/` | non-expert の EXL3 5bit と出力層の EXL3 6bit（34 GB、188 ファイル）。このパッケージのために量子化したもの。non-expert と出力層を BF16 で使うなら要りません（下の「non-expert は BF16 か EXL3 5bit か」） | Hugging Face [`fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| `source/maps/standard-map.bin` | expert の置き方（マップ）。どの expert を TP と、どの Pendant に置くか | この一式の `standard-map.bin` |

**Hugging Face から落とす**（例。huggingface_hub の CLI `hf`）:

    sudo apt install pipx && pipx install huggingface_hub && pipx ensurepath   # DGX OS では素の pip install は使えない。hf が見つからなければログインし直す
    hf download moonshotai/Kimi-K3.1-Pro --revision d9e99b0792a5e93b78ea9bea62a68167e36ddd9e \
      --local-dir ~/expertatlas/kimi31/source/original/Kimi-K3.1-Pro
    hf download Inferact/Kimi-K3.1-Pro-DSpark --revision e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f \
      --local-dir ~/expertatlas/kimi31/source/dspark/Kimi-K3.1-Pro-DSpark
    # non-expert の EXL3 5bit（使うときだけ）: 別の場所に落として確かめ、ne-exl3-v3 を置き場へ移す
    hf download fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit --local-dir ~/k31-ne5
    (cd ~/k31-ne5 && sha256sum -c SHA256SUMS) && mv ~/k31-ne5/ne-exl3-v3 ~/expertatlas/kimi31/source/

- モデルのページで、ログイン（`hf auth login`）や利用条件への同意を求められたら、それに従ってください。
- 前から別の `hf` が入っている台では、pipx が `hf` のリンクを作らないことがあります（「symlink missing or pointing to
  unexpected location」と出る）。`hf version` で 2 系かを確かめ、違えば pipx の入れた
  `~/.local/share/pipx/venvs/huggingface-hub/bin/hf` を使ってください。
- EXL3 5bit の `mv` のあと `~/k31-ne5` に残る LICENSE・README.md・SHA256SUMS・`.cache/` は要りません（消してかまいません。
  LICENSE は元のモデルのフォルダの LICENSE と同じ文です）。
- ファイルの数は、`.gitattributes` など「.」で始まるファイルを除いた数です（元のモデルは落とすと 112 ファイル、DSpark は
  6 ファイル）。「.」で始まるものは確かめに使わないので、残っていてかまいません。
- `--local-dir` の中にできる `.cache/` も数えられません（残っていてかまいません）。
- head がインターネットにつながらないときは、別の機械で落とし、フォルダごと（ファイルの名前と大きさを変えずに）
  rsync などで head の同じパスへ運びます。

**マップ**（2 つとも）は、bootstrap が head と保存ノードの `source/maps/` に自動で置きます。手で置き直すときだけ、一式のフォルダで:

    mkdir -p ~/expertatlas/kimi31/source/maps && cp standard-map.bin pendant4-map.bin ~/expertatlas/kimi31/source/maps/

**12 台の構成で足すもの**（3/4 bit の混成、または expert を全部 EXL3 3bit にして、Pendant 4 台で動かす）:

    # EXL3 3bit の expert（1.02 TB）: 別の場所に落として確かめ、exl3-3-v3 を置き場へ移す
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit --local-dir ~/k31-x3
    (cd ~/k31-x3 && sha256sum -c SHA256SUMS) && mv ~/k31-x3/exl3-3-v3 ~/expertatlas/kimi31/source/

- 置く場所は `source/exl3-3-v3/`（1,472 ファイル）です。パッケージは名前と大きさの一覧を持っているので、置けば登録されます。
- マップは `pendant4-map.bin` を使います（上の「マップ」）。
- head に元のモデルと同時に置けないときは、§8「ストレージが足りないとき」の順番にします。

**8 台（TP8 単体 `exl3-2+arq`）・4 台（TP4 単体 `exl3-1+2+arq`）で足すもの（または `pull-weights` による一括取得）**:

`k31-install.sh pull-weights` を使うと、ホストへの `pipx` 導入なしで、指定したウェイト保存ノード（`--source-nodes`、複数ノードへのフォルダ単位分散可）の `<置き場>/source/` へ必要なウェイト一式を直接ダウンロードし SHA256 まで照合できます:

    ~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp8 --source-nodes "0"   # 8 台 TP8（ARQ なし 2bit 単体は tp8-exl3-2、4 台 TP4 は tp4、12 台は tp8-pen4）

複数の台に分けて置くときは、どのフォルダをどの台に置くかを `--on <キー>=<台の id>` で決めます（端末から `--on` なしで走らせると、1 つずつ聞かれます）。
4 台の TP4 で、0 番の台だけが 4 TB の機種のときの例:

    ~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp4 --source-nodes "0,1,2,3" \
      --on original=0 --on exl3-2=1 --on ne-exl3=1 --on dspark=1 --on arq-r2=2 --on exl3-1=3 --on arq-r1=3

- 落とす前に、`pull-weights --list` でキーと大きさの一覧を、同じコマンドに `--dry-run` を付けて置き場所と空きの確かめだけを見られます。
- 途中で切れたら、同じコマンドをもう一度走らせます。確かめ済みのファイルは飛ばして、続きから落とします。
- Hugging Face のトークンを使うときは、環境変数 `HF_TOKEN` に入れて走らせるか、`--hf-token-stdin` で標準入力から渡します
  （コマンドの行には出ません）。
- 初回の起動では、各保存ノードから直接切り分けて配ります。

手動で `hf download` する場合は、それぞれ検証後に `<置き場>/source/` の直下へ置きます（各 1,472 ファイル）:

    # 8 台 TP8 と 4 台 TP4 の共通: exl3-2-v3（684 GB）、arq-k2r1（341 GB）、arq-k2r2（681 GB）
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit --local-dir ~/k31-x2 && (cd ~/k31-x2 && sha256sum -c SHA256SUMS) && mv ~/k31-x2/exl3-2-v3 ~/expertatlas/kimi31/source/
    hf download fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit --local-dir ~/k31-r1 && (cd ~/k31-r1 && sha256sum -c SHA256SUMS) && mv ~/k31-r1/arq-k2r1 ~/expertatlas/kimi31/source/
    hf download fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit --local-dir ~/k31-r2 && (cd ~/k31-r2 && sha256sum -c SHA256SUMS) && mv ~/k31-r2/arq-k2r2 ~/expertatlas/kimi31/source/
    # 4 台 TP4 のみ追加: exl3-1-v3（344 GB）
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit --local-dir ~/k31-x1 && (cd ~/k31-x1 && sha256sum -c SHA256SUMS) && mv ~/k31-x1/exl3-1-v3 ~/expertatlas/kimi31/source/

作り手から追加ウェイトの一式（`k31-weights-extra-<日付>/`）を受け取ったときは、`sha256sum -c SHA256SUMS` のあと、
中の `ne-exl3-v3/` と `maps/standard-map.bin` を同じパスに置けば、EXL3 5bit を Hugging Face から落とす必要はありません。

**non-expert は BF16 か EXL3 5bit か**:

- non-expert は BF16（元のモデルのまま。追加のダウンロードは要りません）で動きます。
- Hugging Face の `fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`（34 GB）を落として EXL3 5bit を使うと、
  精度はほぼそのままで、出力の速さ（decode）が約 2 割上がります。使うメモリが少ないぶん、KV（文脈を覚えるメモリ）を
  多く持てます。読み込みの速さ（prefill）は、どちらもほぼ同じです。
- どちらも、新しく入れたときの既定（文脈の上限 1M、DCP 4）で起動します。KV の既定は BF16 が 1,048,576 位置、EXL3 5bit が
  1,310,720 位置です。

| | non-expert BF16 | non-expert EXL3 5bit |
|---|---|---|
| 入手 | 元のモデルに入っている | Hugging Face から 34 GB |
| 精度（BF16 との KL、自然文） | 基準 | 0.0017（同じ BF16 で計算の並べ方を変えただけの差が 0.0011） |
| 1 位のトークンの一致 | — | 99.1 %（並べ方を変えただけで 99.2 %） |
| prefill（32K） | 993 tok/s | 1,005 tok/s |
| decode（64K、DSpark あり） | 25〜28 tok/s | 32〜34 tok/s |
| 文脈の長さ（新しく入れたときの既定） | 1M（KV 1,048,576、DCP 4）。起動後の空きは TP の台で約 8 GB。13.4 万トークンの prompt の間もほぼ同じ | 1M（KV 1,310,720、DCP 4） |

数字は作り手の艦隊（TP 8 台 + Pendant 8 台、expert は MXFP4）で測ったものです。出力層（head）は、BF16 か EXL3 6bit かで
速さはほとんど変わりません。EXL3 6bit を使うときも ne-exl3-v3 が要ります。

**確かめ方**: パッケージは、この 4 つの名前と大きさの一覧を持っています。上のパスに置くと、ランチャーが裏で照らして
登録します（パネルを開かなくても、置いてから 1 分ほど）。結果は
`~/expertatlas/kimi31/bin/k31-weights status` で見られます（まだ 1 つも登録されていないと、status は何も出しません）。

- 一覧と一致するものは、読み直さずにすぐ「登録済み」になります。
- 上のパスにあって一致しないもの（写しの途中、別の revision）は「一覧と合わない」と出て、使われません。写しが終わっているか、
  Hugging Face のrevision（commit）が上と同じか（`--revision` を付けて落としたか）を確かめてください。
- 上のパス以外に置いたフォルダは、5 分のあいだ変化がなければ、新しい元として登録されます（その場合の品質は保証しません）。

## 7. 切り分けとは何か、なぜ要るのか、切り分けたあと

**切り分け**とは、元のウェイト（Hugging Face から落とした形のファイル）から、各台が受け持つ分だけを取り出し、エンジンが
そのまま読める形に並べ直して、その台の SSD に置くことです。head が元のウェイトを読んで切り、CX7 で各台に送ります。
受け取った台は、ファイルごとに sha256 を照らしてから置きます。切り分けたものを **部品** と呼びます。
起動の前に 1 回、この段が要ります（§8）。

なぜ要るのか:

- **1 台に入らない**: 元のモデルは 1.56 TB、1 台のメモリは 128 GB です。16 台で分けて持つしかありません。
- **台ごとに要る部分が違う**: TP のランク r は、non-expert の行列のうち r 番目の 1/8 と、自分が受け持つ expert だけを使います。
  Pendant は、マップで自分に割り当てられた expert だけを使います。元のファイルのままだと、起動のたびに全台が 1.56 TB を
  読むことになります。
- **起動を速くする**: 前もって 1 回だけ切り分けて各台に置いておけば、起動では各台が自分の分（100 GB 前後）を読むだけで済みます
  （起動は約 3.5 分）。
- **形式を選べる**: non-expert は BF16（元のまま）か EXL3 5bit（decode が約 2 割速く、メモリが少なく済み、その分を KV に回せる。§6）、
  出力層（lm_head）は BF16 か EXL3 6bit、expert は MXFP4（元のまま）。どれを使うかは起動のときに選びます。

切り分けたものを **部品** と呼びます。部品は種類ごとに作り、各台の `<置き場>/weights/parts/<部品>/` に置きます。
部品の記録（中身の一覧、各台の状態）は head の `<置き場>/weights/catalog/` にあります。
部品のファイルの中身（テンソルの切り方と並び、マップや割り当ての形、エンジンが起動のときに確かめること）は
`K31_WEIGHTS_FORMAT_ja.md` にあります。道具を使わずに切るときや、道具が対応しない構成に合わせるときに読んでください。

| 部品 | 中身 | 置く台 | 1 台の大きさ |
|---|---|---|---|
| `base` | non-expert BF16、出力層 BF16、DSA（長い文脈の索引）、モデルの設定ファイル | TP 8 台 | 20 GB |
| `ne5` | non-expert EXL3 5bit | TP 8 台 | 6 GB |
| `head6` | 出力層 EXL3 6bit | TP 8 台 | 0.1 GB |
| `dspark` | DSpark | TP 8 台 | 5 GB |
| `experts-<形式>-<割り当て ID>` | expert（TP の分と各 Pendant の分）とマップ | TP 8 台と、マップが使う Pendant | TP 78 GB、Pendant 103 GB |

- `base` はいつも要ります（EXL3 は BF16 の上に一部を置き換えて読むため）。
- expert の部品の名前の「割り当て ID」は、マップのうち Pendant の数と、どの expert をどこに置くかの表の sha256 の先頭 8 桁です
  （Pendant をつなぐランクは入りません。`K31_WEIGHTS_FORMAT_ja.md` §5）。
  standard-map は `58d9739e` で、部品の名前は `experts-mxfp4-58d9739e` になります。`pendant4-map.bin` は `957a2cfd` で、
  `experts-exl3-3-957a2cfd` になります。
- 部品は、作ったときのトポロジー（TP のランクの順番、どの Pendant がどの TP につながるか）に結びついています。
  台を入れ替えたり、ケーブルを付け替えたりしたら、部品を作り直してください。
- 部品は head が元から切り、CX7 で各台へ送ります。受け取った台で、ファイルごとに sha256 を照らしてから置きます。
- **expert を EXL3 にする**（12 台の構成）: expert は MXFP4 のほかに EXL3 3bit でも作れます。元は作り手が量子化した EXL3 の
  expert（Hugging Face の `fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`、§6）で、`source/exl3-3-v3/` に置くと登録されます。
  マップ `pendant4-map.bin` と組み合わせると、部品は `experts-exl3-3-957a2cfd`（TP 1 台に expert 約 77 GB、Pendant 1 台に
  約 106 GB）で、Pendant 4 台で動きます。
  - 品質の目安（作り手の艦隊。元のウェイトとの比べ）: 自然文で 1 位のトークンの一致 98.5 %（計算の順番だけを変えた下限は
    99.1 %）、KL 0.0043（下限 0.0011）。non-expert も EXL3 5bit にすると 98.3 %、0.0046 です。
- **MXFP4 の expert を `pendant4-map.bin` で作る**のは、3/4 bit の混成のためです（部品 `experts-mxfp4-957a2cfd`、TP 1 台に
  約 107 GB、Pendant 1 台に約 148 GB）。全部を MXFP4 で読むと Pendant のメモリ（128 GB）に入りません。この部品だけを
  expert に選んで起動しないでください。

### 3/4 bit の混成（12 台の推奨）

12 台の構成では、expert の部品を 2 つ作ります。どちらも `pendant4-map.bin` の置き方です。

- `experts-exl3-3-957a2cfd`: EXL3 3bit
- `experts-mxfp4-957a2cfd`: MXFP4（元のモデルの expert のまま）

起動のときは、**割り当て**の表に従って、expert ごとにどちらか一方を読みます。

- MXFP4 で読むのは全体の 21 %（17,192 個）で、残りは EXL3 3bit で読みます。
- MXFP4 にする expert は、よく使われるものから選びます。同梱の割り当てでは、MXFP4 にした分だけ TP は 1 台約 9.1 GB、Pendant は
  1 台約 3.1 GB メモリが増えます（道具で選び直すときの既定の上限は、TP 8.7 GB・Pendant 3.0 GB）。

使うことばは 3 つです。

| ことば | 意味 |
|---|---|
| **組み合わせ** | 同じマップの EXL3 3bit の部品と MXFP4 の部品に、名前を付けたもの |
| **割り当て** | どの expert を MXFP4 で読むかの表。1 つの組み合わせにいくつでも持てる |
| **配置** | expert を TP と Pendant のどちらで計算するかを、マップから動かしたもの |

一式には、作り手の記録が入っています。入れるとき（§5）と Version を替えるとき（§11）に、置き場にまだないものだけが
置かれます（置き場にあるファイルは上書きしません）。

| 記録 | 中身 |
|---|---|
| 組み合わせ `combo-2980f3d5`「EXL3-3/4 · Pendant 4」 | 上の 2 つの部品 |
| 割り当て `mix-17192-5c2a2313`（coding default） | この組み合わせの最初の割り当て |
| 割り当て `mix-17192-3805ab5f` | 配置 `place-p4-25` で使う割り当て |
| 割り当て `mix-17192-01e21cb9`（set A） | expert ごとの誤差の大きさで選んだもの。下の KL はこれで測った |
| 配置 `place-p4-25`（coding default） | Pendant が受け持つ計算を約 25 % にした配置。作り手の実測では、20〜25 % が最も速い |
| 回数 `seed-ops8` | 上の割り当てを選んだ、expert ごとの使われた回数。回数だけで、文は入っていない。起動時に読む学習データの既定 |
| 感度表 `arq_scores.bin` | ライブ入れ替え（Soft-Pin）が使う、expert ごとの初期スコアと KL 感度。イメージの中に同梱 |

- 部品の名前はマップで決まります。同じマップで作れば、どの艦隊でも同じ名前になります。2 つの部品ができれば（§8）、
  この組み合わせがそのまま使えます。
- 起動画面では、expert に組み合わせを、配置に `place-p4-25` を選びます（§9）。配置を選ぶと、初期の割り当てはその配置のもの
  （`3805ab5f`）になります。
- **稼働中のライブ入れ替え（既定でオン）**: 起動後は推論（decode）を一切止めずに、直近の使用頻度と KL 感度に応じて裏スレッドが
  NVMe から MXFP4 と EXL3 3bit をリアルタイムに昇格・降格します（§11）。回数ベースの実効ビット数は約 3.7〜3.8 bpw、
  ルーティング重み二乗・KL 感度重み付きの実質品質は約 4.0+ bpw になります。エンジン設定の「3/4bit ライブ入れ替え」（`LIVE_MIX`）を
  オフにすると、起動時の割り当てに固定され、[ BITS ] から手動で選び直せます（§11）。

品質と速さの目安です（作り手の艦隊。TP 8 + Pendant 4、non-expert EXL3 5bit、DSpark あり、配置 place-p4-25）。

| | 全部 EXL3 3bit | 3/4 bit の混成 |
|---|---|---|
| 元のモデルとの KL（コードと運用の文。計算の順番だけを変えた下限は約 0.011） | 0.0286 | 0.0146（固定割り当て時） |

- 1 ステップの時間（文脈 16K、1 / 2 / 4 / 8 行）: 59.7 / 70.7 / 92.2 / 121.65 ms。
- prefill（32K〜128K）: 925〜950 tok/s。
- 長めの decode: 25〜27 tok/s。
- 起動後の空き: TP 4.6〜5.1 GB、Pendant 4.4〜5.6 GB。

### 切り分けたあと

- **起動に使うのは部品だけです。** 元のウェイトは起動では読みません。部品を作り終えたら、元のウェイトは消してもかまいません。
  道具は「元がない」と記録を脇へ移すだけで（`SOURCE_GONE`）、作った部品はそのまま使えます。
- **構成を変えるときは、切り分け直します。** そのとき元のウェイトがまた要ります。

  | 変えるもの | 切り分け直す部品 | 要る元 |
  |---|---|---|
  | Pendant の台数（使うマップ）。16 台 ↔ 12 台など | expert の部品だけ（`base`、`ne5`、`head6`、`dspark` は、TP 8 台が同じならそのまま使える） | MXFP4 の expert は元のモデル、EXL3 の expert は EXL3 の元、とマップ |
  | 台の入れ替え、ケーブルの付け替え（TP のランクの順番、どの Pendant がどの TP につながるか） | 全部 | 元のモデル（と、使っていれば DSpark、EXL3 の元） |

- 元のウェイトを消したあとで切り分け直すときは、もう一度落とします（元のモデルは 1.56 TB、1 Gbps で約 3.5 時間）。
  ディスクに余裕があれば、元は残しておくと楽です。
- 構成ごとの expert の部品は、並べて持てます（たとえば `experts-mxfp4-58d9739e` と `experts-exl3-3-<ID>`）。各台のディスクに
  両方の分があれば、起動のときに選ぶだけで構成を切り替えられ、切り分け直しは要りません（§9）。

## 8. ウェイトの自動切り分けと CLI での事前切り分け

R3 からは、手動の「ウェイト」切り分けタブを開く必要はありません。§6 のとおり `head` の `~/expertatlas/kimi31/source/` に未切り出しの
ベースウェイトとマップを置いてあれば、**`[ LAUNCH ]` で `起動` を押したときに、選択ノード上にまだ配置されていない部品（または
8 台 TP8 単体の `s8_cache/`）だけを自動で切り出して転送・照合**します（16 台で約 1.6 TB・約 20 分、12 台の 3/4 bit 混成で約 2.7 TB。
最初の約 4 分は `head` が元のモデルの non-expert 約 114 GB を 8 ランク分に切るため進捗が `0/8` のままですが、止まってはいないので
そのまま待ちます）。

- 切り分け・照合・削除を CLI（`k31-weights`）から直接実行することもできます（**エンジン停止中のみ**。どれかの台でエンジンや他の
  GPU プロセスが動いている、または応答しない台がある場合は拒否されます。作成中は `head` で最大 96 GB のメモリを使います）。
- 一度各ノードへの分配が完了すれば、2 回目以降の起動では分配済みファイルを読み取り専用でそのまま使うため、再配布もディスク書き込みも
  発生しません。また、別の構成へ切り替えない限り `head` の `source/` を削除してもそのまま起動できます。

### ストレージが足りないとき（元を 1 つずつ置いて、順番に切り分ける）

部品は、元ごとに分けて作れます。`base` などは元のモデルだけから、EXL3 の expert の部品は EXL3 の元とマップだけから作ります。
そのため、head に元を同時に置けないとき（12 台の構成で約 2.7 TB）は、CLI で 1 つずつ置いて順番に切り分けます。

1. 元のモデル、DSpark（と EXL3 5bit）を置き（§6）、expert 以外の部品を作ります。
   `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark`（EXL3 5bit を落としていなければ `base,dspark`）。
   3/4 bit の混成にするときは、ここで MXFP4 の expert の部品も作ります
   （`~/expertatlas/kimi31/bin/k31-weights make experts --map pendant4-map --format mxfp4`）。
2. `~/expertatlas/kimi31/bin/k31-launch parts` で、作った部品が `verified` になったことを確かめます。
3. 元のモデルのフォルダ `~/expertatlas/kimi31/source/original/Kimi-K3.1-Pro/` を消します。DSpark と EXL3 5bit の元も消してかまいません。
4. EXL3 の expert の元とマップを `source/` に置き、登録されたら（`k31-weights status`）expert の部品を作ります。
   `~/expertatlas/kimi31/bin/k31-weights make experts --map pendant4-map --format exl3-3`
5. 作り終えたら、EXL3 の expert の元も消してかまいません（マップを変えて切り分け直すときに、また要ります）。
   3/4 bit の混成の組み合わせは一式の記録にあるので、2 つの部品ができればそのまま使えます（`k31-launch parts` で見る）。

順番にすると、head に要る空きは、いちばん多い 1 の段で約 1.71 TB です（3/4 bit の混成は MXFP4 の部品のぶん多く、約 1.75 TB）。16 台の構成（expert も元のモデルから切る）では、
元のモデルを丸ごと使うので、順番にしても約 1.71 TB は要ります。

## 9. 起動する（「推論」の画面）

「推論」の画面の `[ LAUNCH ]` カードで、**① 使うノード** → **② 使いたいウェイト** の順に選び、**③ `チェック` または `起動`** を押します
（上部の **`使い方`** タブからもディレクトリ構成・置くファイル・起動手順を確認できます）。

- **① 使うノード**: プリセット（`4台`＝TP4 単体 / `8台`＝TP8 単体、Pendant なし Slice-8 / `12台`＝Pendant 4 台推奨 / `16台`＝Pendant 8 台全台）または個別のチェックボックス（2〜8 台の任意構成に対応）で選びます。
- **② 使いたいウェイトと主要設定**:
  - **expert**: `EXL3 3bit + MXFP4（3/4bit 混成）`（12 台推奨）、`EXL3 3bit`、`MXFP4（4bit）`（15〜16 台向け）、`EXL3 3bit + ARQ`、`EXL3 2bit + ARQ（Slice-8）`（8 台単体専用）、`EXL3 1/2bit + ARQ`（4 台単体専用、`exl3-1+2+arq`）から選びます。
  - **non-expert**: `BF16` か `EXL3 5bit`（推奨: decode 約 2 割高速・既定 KV 1,310,720 token）。**head**（出力層）: `BF16` か `EXL3 6bit`。**DSpark**: `あり` / `なし`。
  - **SpecTree**: DSpark ありのときの木構造ドラフト検証モード（`自動判別`〔推奨・既定〕/ `構成連動` / `オン` / `オフ`。稼働中も `[ NODE ]` から即時切り替え可）。
  - **KV サイズ**・**同時推論**: 全会話で共有する KV プール総量（`自動` または明示指定）と同時推論レーン数（`1..8`）を直接選べます。
  - **昇格枠**: 高いビット数へ昇格して保持する expert の数を、構成ごとに起動前に指定できます。欄には、起動完了時の空きメモリ（`MemAvailable`）が約 3 GB になる既定の枠数が計算されて入っています（エンジン設定タブでは「自動 / 指定」ボタンで切り替え）。枠を増やすと高いビット数で保持できる expert が増え、その分だけ空きメモリが減ります（どれかの台の空きメモリが「メモリ残量がこれを下回ったらエンジン停止」（既定 2 GB）を下回ると全台が止まります）。設定の名前は、4 台が `PROMO_TP4_X2`（2bit）と `PROMO_TP4_ARQ`（3/4bit）、8 台単体が `PROMO_TP8_ARQ`（3/4bit）、12 台混成が `PROMO_MIX_TP`（TP 側の 4bit）と `PROMO_MIX_PEN`（Pendant 1 台あたりの 4bit）です。
  - **▸ 詳細**（折りたたみ）: **セット**（選び方の名前保存・呼び出し）、**配置**（12 台混成では `place-p4-25` 推奨）、**割り当て**、**3/4bit ライブ入れ替え**（既定 `オン`）、**使用頻度データ**（既定 `なし`）を選べます。
- **③ `チェック` ボタンと `起動` ボタン**:
  - **`チェック`**: **`起動` ボタンを押したときに行う起動前チェックを単独で実行**します（転送や起動は行いません）。設定・ポート・KV ルール、ノード×ウェイトの組み合わせと **128 GB メモリ収容見積もり**、および選択ノードへの並列 SSH チェック（約 0.2 秒: RoCE ケーブルリンク、GPU 応答と他プロセス占有の有無、空きメモリ、エンジン本体コンテナ照合、切り出し済みウェイトのファイルサイズ照合）を実行し、`チェック OK` / `チェック NG（起動不可）` と **`内訳`**（各ノードの配置容量・空き RAM・自動転送内容）を表示します。
  - **`起動`**: 誤操作防止のため **2 段押し** です（1 回目で赤い「起動する（確認）」に変わり、8 秒以内にもう一度押すと開始）。押すと最初に `チェック` とまったく同じ起動前チェックを実行し、`NG` なら理由を出して停止、`OK` なら未転送のエンジン本体コンテナ（`k31:<Version>`）の配布や未配置ウェイトの切り出し・転送（`distribute` 段）を自動で行ってからエンジンを起動します（すべて配置済みなら転送ゼロで即起動します）。

さらに細かい項目は上部の「エンジン設定」タブで変更できます（`<置き場>/conf/k31.conf` に保存されます。手で書き換えないでください）。

段（確認〔→ 未配置時のみ配布〕→ キャッシュ → Pendant → ウェイト → DSpark → 窓口 → 試し。HTTP の `phase` では `check`、〔`distribute`〕、`caches`、`pendant`、`engine`、`drafter`、`front`、`smoke`）が進み、配置済み構成なら約 3.5 分で `[ NODE ]` の札が「稼働中」になります。

`[ NODE ]` の「正常性確認」を押すと、短い推論を 1 回します。数秒で「推論正常」と出れば合格です（記録は `/run/k31/launcher.log` の `inference check: ok`）。

### コマンドで起動する（パネルを使わない）

`head` のコマンドだけでも、ノード選択・ウェイト選択・単独チェック・起動（未配置なら自動切り出し・転送を含む）まで同じように実行できます。`k31-launch` はパネルと同じ HTTP を呼ぶため、チェック・ロック・メモリ監視も同一です（2 段押しはありません）。

    # 例 1: 12 台推奨構成（TP8 + Pendant 4、3/4bit 混成・EXL3 5bit・SpecTree 自動判別・ライブ入れ替えオン）
    ~/expertatlas/kimi31/bin/k31-launch choose --pendants pen4 --format exl3-3+mxfp4 \
      --non-expert exl3-5 --head exl3-6 --dspark 1 --spec-tree auto --live-mix 1
    ~/expertatlas/kimi31/bin/k31-launch dist-check                  # 起動時チェックを単独実行（OK / 推定メモリ / 各台の配置状況）
    ~/expertatlas/kimi31/bin/k31-launch start --check               # 起動（未配置なら自動で切り出し・転送）→ RUNNING 後に正常性確認
    ~/expertatlas/kimi31/bin/k31-launch status                      # running (ready)

    # 例 2: ほかの構成への切り替え
    # 16 台 MXFP4（TP8 + Pendant 8）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants all --format mxfp4 --non-expert exl3-5
    # 8 台 TP8 単体・推奨（2/3/4-bit、Slice-8 + ARQ）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants none --format exl3-2+arq --non-expert exl3-5 --head exl3-6
    # 8 台 TP8 単体・EXL3 2bit のみ（ARQ 残差なし・自作 EXL3 2bit ウェイト等の単体起動）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants none --format exl3-2 --non-expert exl3-5 --head exl3-6
    # 4 台 TP4 単体・推奨（1/2/3/4-bit 全常駐、Slice-8 + ARQ）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 4 --pendants none --format exl3-1+2+arq --non-expert exl3-5 --head exl3-6
    # 4 台 TP4 の稼働中 1パス / 高精度 2パス Decode 即時切替（0 ms・再起動不要）:
    curl -X POST http://<head>:8131/v1/schedule -H 'Content-Type: application/json' -d '{"two_pass": true}'

- 事前に CLI で明示的に部品を切り分けておきたい場合は、`k31-weights plan` / `k31-weights make`（§8、§13）もそのまま使えます。
- 文脈の長さ・KV・DCP などは `k31-launch get` で見て、`k31-launch set CONTEXT_LENGTH=262144` のように変えます（「次の起動から」のものは `k31-launch restart` で効きます）。
- 止めるのは `k31-launch stop`、起動し直すのは `k31-launch restart`。`start` を Ctrl-C で抜けても起動は続きます（`k31-launch status` で確認）。

## 10. 使う（API）

OpenAI 互換の API です。head の 8131 番（窓口）に送ります。

    curl http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "kimi-k3.1-pro", "stream": true, "messages": [{"role": "user", "content": "こんにちは"}]}'

- モデル名は設定の「モデル名」（既定 `kimi-k3.1-pro`）。`curl http://<head>:8131/v1/models` で確かめられます。
  要求の `model` は読んでいないので、どの名前でも通ります。
- 答えの前に思考（reasoning）が出ます（`reasoning_content`）。思考を含めると最初の答えまで数十秒かかることがあるので、
  `"stream": true` を勧めます。思考の上限などは「推論」の画面の [ REASONING CONTROL ] で変えられます。
- 速さの目安（作り手の艦隊、12 台の 3/4 bit の混成）: 長い prompt の読み込み 約 930 tok/s（32K）、生成 1 本 約 25〜35 tok/s
  （コーディングで使うときの目安）。生成の速さは文で変わり、DSpark やコピーの下書きが当たりやすい文ほど速くなります（§14）。
  思考が多いと 25 寄り、前に出たコードをそのまま書く編集が多いと速くなります。測った例:
  - 日本語の小説（『こころ』）を読ませて日本語で論じさせる: 約 23〜25 tok/s（§7）
  - Python のコード（2.1〜2.7 万トークン）を読ませて日本語で説明させる: 思考 約 25 tok/s、答え 約 31 tok/s（要求の全体で約 26 tok/s）
  - コードや文書の書き直し（前に出た文をほぼそのまま書く）: 約 55〜58 tok/s
- 認証はありません。信頼できる LAN の中だけで使ってください。

### 窓口の道

| 道 | 中身 |
|---|---|
| `POST /v1/chat/completions` | 推論（stream あり・なし）。推論の道はこれだけです（`/v1/completions`、`/v1/responses`、`/v1/embeddings` はありません） |
| `GET /v1/models` | モデル名、文脈の長さ（`max_model_len`）、および画像入力の有効状態（`"vision": true/false`） |
| `GET /health` | エンジンとつながっていれば 200、いなければ 503。`vision` に画像エンコーダ（`MoonViT`）の状態、`structured` に構造化出力の状態、`clock` に GPU クロックの状態 |
| `GET /v1/clock` | 推論がないときの GPU クロック（§11）: 全台の状態とクロック、上げ下げの回数とかかった時間 |
| `POST /v1/tokenize` | トークンを数える。`{"prompt": "…"}`、または `messages` を持つ chat の本文（推論と同じ形に並べて数える）。答えは `count`、`max_model_len`、`tokens` |
| `GET /metrics` | Prometheus の形（vLLM と同じ名前。`vllm:num_requests_running` など） |

### 要求に書けるもの

| フィールド | 意味 |
|---|---|
| `messages` | 必須。role は `system`、`user`、`assistant`、`tool` の 4 つ（`developer` は 400。`system` で送る） |
| `stream` | SSE で少しずつ返す |
| `stream_options.include_usage` | 最後に `usage` だけの chunk を足す |
| `max_tokens` / `max_completion_tokens` | 思考と答えを合わせた上限（両方あれば `max_completion_tokens`）。省くと「エンジン設定の既定（196,608）と文脈の残りの小さい方」。prompt と合わせて文脈を超えると 400（code `context_length_exceeded`） |
| `temperature`、`top_p` | 既定 1.0、0.95 |
| `top_k`、`min_p` | vLLM と同じ意味。既定は 0（使わない） |
| `seed` | 整数。省くと毎回ランダム（ほかの要求と同時に走ると、同じ seed でも答えが変わることがある） |
| `stop` | 文字列か、その配列。答え（`content`）にだけ効き、思考とツールの引数には効かない |
| `n` | 1 だけ（ほかは 400。`"n": null` も 400） |
| `reasoning_effort`（`chat_template_kwargs.reasoning_effort` も可） | 思考の強さ。`none` で思考なし。`low`・`minimal` → low、`medium`・`high` → high、`xhigh`・`max` → max（既定） |
| `chat_template_kwargs.enable_thinking: false` | 思考なし（`chat_template_kwargs.thinking: false` も同じ） |
| `thinking_budget` | この要求だけの思考の上限（トークン）。[ REASONING CONTROL ] の上限の代わりに使う |
| `tools`、`tool_choice`、`parallel_tool_calls` | ツール呼び出し（下の「ツール呼び出し」） |
| `response_format`、`guided_json`、`structured_outputs` | 構造化出力（下の「構造化出力」） |
| `messages[].content` 内の `image_url` | マルチモーダル画像入力（`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`。複数画像・透過 RGBA・`json_schema` 併用可） |
| `k31_high_precision` | `true` / `false`。4 台 `TP4 1/2/3/4-bit` 稼働時に、この要求だけ高精度 2パス `Self-SpecTree` Decode を強制オン/オフ |

`presence_penalty`、`frequency_penalty`、`repetition_penalty`、`logprobs`、`logit_bias`、`user` などは読みません（送っても誤りには
なりません）。

### 画像入力（Vision / `MoonViT` + `PatchMergerV2`）

- エンジン設定の `VISION`（既定 `auto`）が有効なとき、`source/original` から BF16 原重み `weights/parts/vision/vision.safetensors`（`853.3 MiB`）が初回起動時に自動抽出・指定エンコーダランク（`TP Rank 1`）へ自動配置され、PyTorch 非依存のネイティブ C++/CUDA で実行されます（`head`・他 TP・Pendant の追加メモリは `0 MB`、テキスト推論速度への悪影響 `0.0 %`）。
- マルチターン会話では画像 SHA-256 由来の合成トークン ID により KV プレフィックスキャッシュが自動ヒットし、2 ターン目以降は **`MoonViT` を `0 ms` でスキップ** します（同解像度の別画像でも衝突しません）。パネルの `[ CHAT ]` でも **`画像` ボタン・ドラッグ＆ドロップ・`Ctrl+V` 貼り付け** がそのまま使えます。

    curl http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
            {"type": "text", "text": "この画像の内容を説明してください"}
          ]}]}'

### 返ってくる形

stream なしの答え:

    {"id": "chatcmpl-…", "object": "chat.completion", "created": …, "model": "kimi-k3.1-pro",
     "choices": [{"index": 0, "finish_reason": "stop",
                  "message": {"role": "assistant", "content": "…", "reasoning_content": "…", "tool_calls": […]}}],
     "usage": {"prompt_tokens": …, "completion_tokens": …, "total_tokens": …,
               "prompt_tokens_details": {"cached_tokens": …}, "completion_tokens_details": {"reasoning_tokens": …}}}

- `content` は答え。ツール呼び出しだけで文がないときは `null`。
- `reasoning_content` は思考（あるときだけ）。
- `finish_reason`: `stop`（答えの終わり、`stop` の文字列）、`length`（`max_tokens` か文脈が尽きた）、`tool_calls`（呼び出しが 1 つでも
  ある）。
- `usage.completion_tokens` は、思考・答え・[ REASONING CONTROL ] が入れた文の全部です。`max_tokens` が数えるのもこれです。
  `cached_tokens` は、前の会話からキャッシュで使い回した位置の数です。

stream のとき:

- 最初に `{"role": "assistant", "content": ""}`（答えがツール呼び出しで始まるときは `"content": null`）、そのあと `reasoning_content` と
  `content` の差分が来ます。
- 9 秒何も出ないと、つなぎを保つために SSE のコメント `: ping` を送ります（待ち行列、長い prompt の読み込み、呼び出しを書いている間）。
- ツール呼び出しは、モデルが閉じたときに丸ごと来ます（名前と空の `arguments` の chunk、続いて `arguments` 全部の chunk）。
  引数が少しずつ来ることはありません。
- 最後に `finish_reason` の chunk、`data: [DONE]` です。`include_usage` がないときは、finish の chunk に `usage` が付きます。
  `include_usage: true` のときは、finish の chunk には付かず、そのあとに `"choices": []` と `usage` だけの chunk が来ます。
- 途中で失敗したときは、`error` を持ち `finish_reason: "error"` の chunk のあとに `data: [DONE]` が来ます。

会話を続けるときは、前の答えの `reasoning_content` も assistant のメッセージに入れて送ってください（返ってきていれば
`reasoning_details` も）。Kimi K3.1-Pro の会話の書式は、思考ありのとき前の思考も含みます。

### ツール呼び出し

- `tools` は OpenAI の形です（`{"type": "function", "function": {"name": …, "description": …, "parameters": {JSON スキーマ}}}`）。
  一覧は会話の始めの system に JSON のまま入り、モデルが読みます。
- モデルが呼ぶと、`tool_calls` に `{"id": "call_…", "type": "function", "function": {"name": …, "arguments": "<JSON の文字列>"}}` が
  入り、`finish_reason` は `tool_calls` になります。1 つの答えに複数の呼び出しが入ることがあります（書かれた順）。呼び出しの前に
  短い文が `content` に入ることもあります。
- 結果は `{"role": "tool", "tool_call_id": "call_…", "content": "…"}` で返します。前の assistant のメッセージ（`tool_calls` を
  含むもの）もそのまま送ります。ツールの名前は `tool_call_id` から引きます。

`tool_choice` の効き方は、構造化出力（下）が入か切かで変わります。

| `tool_choice` | 構造化出力が切 | 構造化出力が入（既定） |
|---|---|---|
| 省く・`"auto"` | モデルが決める | 同じ（既定 `STRUCTURED_AUTO=1` で、呼んだときの名前と引数を宣言されたツールに縛る） |
| `"none"` | 呼ばないようにモデルに伝える | 同じ（伝えるだけ） |
| `"required"` | 呼ぶようにモデルに伝える（必ず呼ぶとは限らない） | 1〜16 個の呼び出しを必ず書く（`parallel_tool_calls: false` なら 1 個） |
| `{"type": "function", "function": {"name": "X"}}` | `"required"` と同じに伝える（名前は使わない） | X を 1 回だけ必ず呼ぶ |

- 構造化出力が入のとき、`tool_choice` の形が違う、`tools` にない名前、`tools` が空なのに `"required"` は 400 です
  （誤りの文は必ず `tool_choice` の語を含みます）。
- 「必ず書く」「必ず呼ぶ」は、構造化出力が使える状態（`/health` の `structured.state` が `ready`）のときです。使えない間と、
  文法を作れないツールの一覧、system のメッセージに `tools` を書いたとき（`{"role": "system", "tools": […]}`）は、縛らずに動きます（モデルへの指示だけ）。
- 縛った呼び出し（`"required"`・名前）の引数は、`parameters` のスキーマに沿わせます。縛り切れないところは緩めます。文字列の引数は
  モデルが引用符なしの生の文字列で書くので、`pattern`・`format` は守らず型だけです。文法のライブラリが受けない語も型だけ、
  `additionalProperties: true` や root の `anyOf` などは、呼び出しの形とツールの名前だけを守ります（引数のキーは自由）。`parameters` の root に `additionalProperties` がなければ、
  書いたキーだけの閉じた形とみなします。
  ツールのスキーマが原因で 400 になることはありません。

例（天気を聞いて、結果を返す 2 回の要求）:

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [{"role": "user", "content": "長野の天気は？"}],
      "tools": [{"type": "function", "function": {"name": "get_weather", "description": "都市の今の天気",
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    }'
    # → finish_reason "tool_calls"、tool_calls[0] = {"id": "call_abc…", "type": "function",
    #     "function": {"name": "get_weather", "arguments": "{\"city\": \"長野\"}"}}

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [
        {"role": "user", "content": "長野の天気は？"},
        {"role": "assistant", "content": null, "reasoning_content": "<返ってきた reasoning_content>",
         "tool_calls": [{"id": "call_abc…", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"長野\"}"}}]},
        {"role": "tool", "tool_call_id": "call_abc…", "content": "{\"temp_c\": -3, \"sky\": \"snow\"}"}],
      "tools": [ …同じ一覧… ]
    }'

### 構造化出力

答えを JSON スキーマに沿わせる機能です。文法のライブラリ llguidance（`bin/libllguidance.so`、1.9.1）で、答えのトークンを 1 つずつ
スキーマに合うものだけに絞ります。

**設定**: 既定でオン（入）です。切る場合はエンジン設定の「構造化出力」（`STRUCTURED`）をオフにして起動し直します（コマンドでは
`k31-launch set STRUCTURED=0` のあと `restart`）。`curl http://<head>:8131/health` の `structured.state` が `ready` なら使えます。

**切のとき**: `response_format` は、モデルへの指示（「JSON だけで答える」「このスキーマに合わせる」という system の文）になるだけで、
守られる保証はありません。`guided_json`・`structured_outputs` は読みません。どれも誤りにはなりません。

**入のとき、受け付ける形**:

| 書き方 | 縛り方 |
|---|---|
| `"response_format": {"type": "json_object"}` | どんな JSON object でも |
| `"response_format": {"type": "json_schema", "json_schema": {"schema": {…}}}` | そのスキーマ（`schema` は JSON の文字列でもよい。`name`・`strict`・`description` は読まず、いつも縛る） |
| `"guided_json": {…}`（vLLM の形） | そのスキーマ |
| `"structured_outputs": {"json": {…}}` / `{"json_object": true}` | そのスキーマ / どんな object でも |
| `"response_format": {"type": "text"}` か `null` | 縛らない |

複数あるときは `response_format`、`guided_json`、`structured_outputs` の順に 1 つだけを使います。

**組み合わせ**:

| 要求 | 答え |
|---|---|
| JSON の指定だけ | `content` にスキーマどおりの JSON |
| JSON の指定 + `tools`（`tool_choice` は省くか `auto`） | スキーマどおりの JSON（呼び出しなし）か、呼び出し（`content` は空）のどちらか |
| JSON の指定 + `tools` + `tool_choice: "none"` | スキーマどおりの JSON |
| `tool_choice: "required"` か名前 | 上の「ツール呼び出し」の表のとおり |
| JSON の指定 + `"required"` か名前 | `content` は空で、呼び出しだけ |

**思考との関係**: 思考は縛りません。縛るのは答えだけです。窓口が思考を閉じ、答えの最初のトークンから縛ります。

- 縛る答えの思考の上限は、[ REASONING CONTROL ] の上限（`thinking_budget` があればそれ）と、`max_tokens − 547` の小さい方です。
  547 は答えのために残す分です（答え 256、改行を待つ 256、思考を切る文と閉じのタグ 35）。
- `max_tokens` が 547 以下なら、その要求は思考なしで答えます。
- 答えの途中で `max_tokens` が尽きると、HTTP 200、`finish_reason: "length"` で、`content` は途中までの JSON（JSON としては
  不完全）です。思考の分と JSON の全部が入るだけの `max_tokens` を付けてください。

**返る JSON について**:

- 改行と字下げが入ることがあります。文字列として比べず、JSON として読んでください。
- `properties` を持ち `additionalProperties` も `patternProperties` もない object は、書いたキーだけの閉じた形にします
  （`additionalProperties: false` を足します。`allOf` の枝は除く）。`required` にないキーは省かれることがあります。
- 日本語などは `\u` を使わず、そのまま書きます。

**断る主なもの**（400、`invalid_request_error`。全部は `tools/k31_schema.py` にあります）:

- regex・choice・grammar の縛り（`guided_regex`、`guided_choice`、`guided_grammar`、`structured_outputs` の `regex`・`choice`・
  `grammar`）。
- `stop` と JSON の指定の組み合わせ（JSON を途中で切るため）。
- スキーマの誤りと、受けない書き方: `nullable`（`"type": [..., "null"]` と書く）、配列の `items`（`prefixItems` と書く）、
  `additionalItems`、`#`・`#/$defs/<名前>`・`#/definitions/<名前>` 以外の `$ref`、2^53 を超える整数（境界・`const`・`enum`）、
  NaN・Infinity、書けない `multipleOf`、開いた object の `minProperties`・`maxProperties`、2020-12 と古い草案（draft-04/06/07、
  2019-09）以外の `$schema`、`x-guidance`。スキーマの節の誤りは `<フィールド>: <語> at <JSON Pointer>: <理由>` の形で、どこが悪いかを
  示します。
- 文法のライブラリが受けないもの: `uniqueItems`、`not`、`if`/`then`/`else`、`contains`、`dependentRequired`、
  `unevaluatedProperties`、`$dynamicRef`、`propertyNames`（`true`・`{}`・`{"type": "string"}` 以外）、知らない `format`、先読み・後読み・
  後方参照を使う `pattern`、枝が重なる `oneOf`（`anyOf` を使う）。
- 大きすぎるもの: スキーマ 64 KiB（空白を除いた JSON）、入れ子 32 段、`$ref` の連なり 64 段、長さを数える文字列（`minLength`・
  `maxLength`、数える `pattern`）が全部で 4,096 文字、1 つの object の省ける property 64 個（`anyOf` の枝を合わせて 128 個）、1 か所の
  `enum`・`const` で選ぶ値のうち配列と object 256 個。文法を作るのに 1 秒を超えるものも断ります。

**入にしたときの注意**: `response_format` の形が違う、`tool_choice` の値が違う要求は、縛らない要求でも 400 になります（切のときは
何も言わずに通していたもの）。

**使えない間**: 構造化出力を入にしても、`/health` の `structured.state` が `ready` でない間（文法のライブラリがない、下の「休み」など）は、
JSON の指定は 400（`… structured output is not available on this server now …`）、`"required"`・名前の呼び出しは縛らずに動きます。起動の直後は、エンジンとの語彙の受け渡しが済むまで（最大 15 秒、設定 `STRUCTURED_WAIT_S`）要求が待ちます。

**速さ**（作り手の艦隊）:

- 縛らない要求は、入でも切でも同じです（1 トークン 43.81 / 43.72 ms。日本語の小説『こころ』の 8K〜128K）。
- 縛る答えは、ランク 0 の CPU の手間が 1 ステップあたり平均約 0.4 ms 増えます。`pattern` や 256 文字を超えて長さを数える文字列が
  あるスキーマは、答えの間 DSpark の下書きを使わないので遅くなります。
- 新しい文法は、作ってエンジンのキャッシュ（64 個、合わせて 256 KiB まで）に置きます。作る間はほかの要求も止まります（ツール
  100 個の一覧で 0.02 秒）。キャッシュに入らない大きな文法（たとえばツール 9,000 個の一覧、約 390 KB）は、要求のたびに作り直し
  ます（1 回 0.17 秒）。
- 試験 44 件（1 本ずつと、縛るもの・縛らないものを混ぜて 2〜4 本同時）は全部通りました。

**失敗したとき**:

- 文法が続けられなくなった: 400、code `structured_output_failed`（同じ要求は同じところで止まります）。stream では HTTP 200 のまま、
  この code の `error` を持つ chunk が来ます。
- エンジンの 1 ステップの失敗: 500 か stream の `server_error`（送り直せば通ることがあります）。3 回続くと 60 秒、縛る機能を休みます
  （その間は上の「使えない間」と同じ）。

例（スキーマで分類する。思考は少なめ、stream）:

    curl -sN http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "stream": true, "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [{"role": "user", "content": "次の問い合わせを分類して: 来週の火曜に 2 名で予約したいです。"}],
      "response_format": {"type": "json_schema", "json_schema": {"name": "label", "schema": {
        "type": "object",
        "properties": {"label": {"enum": ["billing", "booking", "complaint", "other"]},
                       "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
        "required": ["label", "confidence"]}}}
    }'

例（どんな JSON object でもよい。思考なし）:

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "none", "max_tokens": 400,
      "messages": [{"role": "user", "content": "長野市を、名前・人口・特徴の JSON で説明して"}],
      "response_format": {"type": "json_object"}
    }'

例（必ずどれかのツールを呼ぶ / 決めたツールを 1 回呼ぶ。上の天気の例の要求に、`tools` と並べて次のどちらかを足す）:

    "tool_choice": "required"
    "tool_choice": {"type": "function", "function": {"name": "get_weather"}}

### つまずきやすいこと

- 思考は既定で最大です。抜き出し・分類のような短い仕事は、`reasoning_effort` を `low` か `none` にすると速く返ります。
- `max_tokens` は思考も数えます。省くと大きな値（196,608 か文脈の残り）になります。
- role の `developer` は 400 です。`system` で送ってください。
- ツールの引数は少しずつは来ません。呼び出しが閉じたときに丸ごと来ます。
- 縛らない呼び出しが `max_tokens` で切れると、途中までの引数のまま `finish_reason: "tool_calls"` で返ることがあります。引数が JSON として
  読めるかを確かめてください。
- 構造化出力が切のままでは、`response_format` も `tool_choice: "required"` も「お願い」です。JSON を必ず受けたいときは入にします。

## 11. 日々の操作

- **止める・起動し直す**: [ NODE ] の「停止」「起動」（どちらも 2 段押し。1 回目で「〜する（確認）」に変わり、2 回目で動く）。
  コマンドでは `~/expertatlas/kimi31/bin/k31-launch stop`、`start`、`restart`。
- **設定を変える**: 「エンジン設定」の画面。「次の起動から」と書かれたものは、起動し直すと効きます。
- **Version（プログラム）の更新**（GitHub のリリースに新しい Versionが出たとき。§1 のとおりに落として確かめてから、head で）:

      ~/expertatlas/kimi31/bin/k31-install.sh assemble k31-<新しい Version>.files.tar.zst   # head で組み立てる
      ~/expertatlas/kimi31/bin/k31-install.sh push <新しい Version>              # 全台に配って照合
      ~/expertatlas/kimi31/bin/k31-install.sh upgrade <新しい Version>           # ランチャーを入れ替える（エンジンは次の起動から。--restart で今すぐ起動し直す）
      ~/expertatlas/kimi31/bin/k31-install.sh rollback                     # 1 つ前の Versionに戻す（--restart も付けられる）

  Version の名前は「最初に作った日付 - 中身の sha の先頭 8 桁」です。プログラムだけで、ウェイトは入っていません（Version を替えても部品は
  そのまま使えます）。upgrade は、その Version の 3/4 bit の混成の記録（§7）のうち、置き場にないものを置きます。置き場を既定から変えたときは、`<置き場>/bin/k31-install.sh` を使います（その置き場に効きます。ほかのパスから呼ぶときは `-r <置き場>`）。
- **3/4 bit のライブ入れ替えと割り当ての保存・選び直し**（12 台の混成）:
  - **ライブ入れ替え（既定、`LIVE_MIX=1`）**: 推論を一切止めずに、裏で直近の使用頻度と KL 感度から自動的に MXFP4（4bit）と
    EXL3 3bit を入れ替え続けます。サークル上では昇格（青、9 時方向へ反時計回り）と降格（橙、時計回り）の移動アニメーションが
    表示され、各層で常に 4bit と 3bit が分かれて整列します。[ BITS ] には `実効bpw`（回数ベース）・`実質品質bpw (KL)`・
    `動的入れ替え`（初期 4bit 枠のうち入れ替わった割合と累計回数）が表示されます。「保存」を押すと、その時点の 4bit 割り当てに
    名前を付けて保存でき、次の起動から初期割り当てとして選べます。
  - **固定割り当てと手動の選び直し（`LIVE_MIX=0`）**: エンジン設定の「3/4bit ライブ入れ替え」をオフにして起動すると、起動時の
    割り当てに固定されます。このときは [ BITS ] の「expert最適化」を押すと、起動してからの回数でよく使われる expert を MXFP4 にした
    見積もり（入れ替える数、変更対象層、推定 4bit 選択率、推定 bpw）を出し、ボタンが「最適化実行」に変わります。押すと推論が
    止まっている間に稼働中に入れ替えます（見積もりのあとに推論があって回数が変わったときは、見積もりを出し直して止まります）。
    気に入ったら「保存」で名前を付けて残せます。
- **パネルからの簡易チャット（[ CHAT ]）**: サークルと平均速度の下にある `[ CHAT ]` をクリックして開くと、そのままブラウザから
  モデルと会話できます。会話履歴はブラウザのメモリ（`localStorage`）に自動保存され、複数ターンの KV キャッシュ継続や思考ブロックの
  折りたたみに対応しています。「ローカル保存」で会話を Markdown（`.md`）ファイルとして手元に保存、「クリア」（2 段押し）で消去できます。
- **SpecTree（ツリー検証モードのライブ切り替え）**: DSpark ありで稼働中、`[ NODE ]` の `SpecTree` ラジオボタン（`自動判別` / `構成連動` /
  `オン` / `オフ`）または `POST /v1/schedule {"spec_tree": "auto"}` で無停止・即時（0 ms）に切り替えられます。既定の `自動判別` は構成・温度・
  思考状態・ドラフト確信度・採択トークン長からステップごとに複数枝の木構造検証と高速 Linear 経路を自動選択します。
- **使用頻度データ**（expert ごとの使われた回数）: 起動時に読むものを、起動画面の `▸ 詳細` 内の「使用頻度データ」で 1 つ選びます
  （既定は **`なし`**。`seed-ops8` も同梱されており選択可能。コマンドでは `k31-launch choose --usage <名前|none>`）。円の並び（使用順）と
  手動の「expert最適化」は、読んだ使用頻度データに今回の回数を足して使います。止めても自動保存はしません。残すときは `[ BITS ]` の
  「使用頻度データ保存」で、読んだデータと今回の回数の合計を新しい名前で `<置き場>/panel/usage/` に保存します（同じ名前には上書きしません）。
  `[ BITS ]` の「リセット」で、窓口を止めずに回数を 0 から数え直せます。「今回の回数だけ」は読んだ使用頻度データを残し、
  「使用頻度データも外す」は「なし」で起動したのと同じになります。ファイルは消しませんが、保存していない回数は戻せません。
- **構造化出力**（`response_format` の JSON スキーマ、強制のツール呼び出し）は既定でオン（入）です。切る場合は、エンジン設定の
  「構造化出力」（`STRUCTURED`）をオフにして起動し直します（コマンドでは `k31-launch set STRUCTURED=0` のあと `restart`）。
  受け付ける形と断るものは §10「構造化出力」。
- **GPUアイドリング**: 要求も expert の入れ替えもない時間が 30 秒続くと、窓口が全台の GPU を 300 MHz に下げます。
  次の要求が来たら、エンジンに渡す前に戻します（全台の返事を待つので、数 ms 遅れます）。[ NODE ] では、GPU が 300 MHz 以下の台の
  名前の前に月の印が出ます（エンジンを止めているときも、GPU が低いクロックで休んでいれば出ます）。
  各台の小さな常駐（`k31_clockd`、root で動く systemd のサービス）が受け持ちます。bootstrap と `upgrade` が自動で入れるので、手で入れるのは
  入れ直すときと、様子を見る・外すときだけです（各台の sudo がパスワードなしで使えることが要ります）:

      ~/expertatlas/kimi31/bin/k31-install.sh clockd install      # 全台に入れる（--nodes "番号 …" で一部だけ）
      ~/expertatlas/kimi31/bin/k31-install.sh clockd status       # 各台の状態とクロック
      ~/expertatlas/kimi31/bin/k31-install.sh clockd remove       # 外す（クロックを戻し、ファイルは各台の ~/trash/<日付>/ へ）

  戻すときのクロックは、その台に `gpu-clock-cap.service`（`nvidia-smi -lgc 下,上`）があればその値、なければ固定なしです
  （`--up 300,2200` のように指定もできます）。常駐は head からの指示だけを受けます。下げている間に GPU が使われたら（ほかの
  プログラムなど）、常駐が自分で戻します。常駐を入れていない台には何もしません。やめるときはエンジン設定の
  「GPUアイドリング」（`IDLE_CLOCK`）をオフに、下げるまでの秒数は `IDLE_CLOCK_S` です（どちらも次の起動から）。
  常駐はエンジンとは別のサービスで、各台の systemd が起動・停止します（台の起動で立ち上がり、落ちたら立ち上げ直す）。
  [ NODE ] の見出しの下の「クロック制御 ● 動いている台/全台」で様子が分かります（エンジンを止めていても出ます）。点は、全台で
  動いていれば緑、止まっている・答えない・入っていない・古い台があれば橙、どの台にも入っていないかオフなら灰です。問題のある台は
  名前の前に「!」が出て、行にカーソルを置くと理由が出ます。「古い版」はその台の `k31_clockd.py` がこの Version のものと違うこと
  です。`upgrade` のときに自動で新しくなりますが、残っていたら `clockd install` をもう一度実行します。
- **部品を消す**（パネルにはない。エンジンを止めて）: `~/expertatlas/kimi31/bin/k31-weights remove <部品> --confirm <部品>`。
  今の起動設定で使っている部品は消せません。消したものは各台の `~/trash/<日付>/` に移るだけなので、空きを作るにはそこを消します。

## 12. 困ったとき

| こと | 見るところ・すること |
|---|---|
| `チェック` または `起動` で「切り出し元ファイルが head の source/ にありません」 | 選択ノード上にまだ分配済みウェイトがなく、`head` の `~/expertatlas/kimi31/source/` にも元ファイルがない。§6（または `使い方` タブ）のパスにベースウェイトとマップを置いてからもう一度実行する |
| 起動画面に「ランク r は …」「ケーブルが topology.yaml と違う」 | 部品を作ったときと台・ケーブルが違う。元に戻すか、部品を作り直す |
| ① で「一覧と合わない」 | 写しが途中か、Hugging Face の revision が違う（§6） |
| `k31-weights plan` や `make` で `ERROR no source for ne` | EXL3 5bit の元（`source/ne-exl3-v3/`）がまだ登録されていない（§6）。落として置くか、ne5 と head6 を外して作る |
| 起動の記録の `NOTE free memory in blocks of 2 MB or more: … %` | 毎回出る情報。各台の空きメモリのうち、2 MB 以上のまとまりの割合。TP の台で 50 % を下回ると、次の行が出る |
| 起動の記録に `NOTE memory in small pieces on …` | その台のメモリが細かく割れていて、長い prompt の読み込みが約 2 割遅くなる。その台を再起動（OS）すると直る。重い作業のあとは、一度起動し直してから使う |
| 途中で全部止まった | どれかの台の空きメモリ（MemAvailable）が「メモリ残量がこれを下回ったらエンジン停止」（既定 2 GB）を下回った。KV や同時に推論する数を下げる |
| Pendant の台が壊れた | 替えの台を同じ配線（同じ TP の台につなぐ）で入れ、トポロジーを直し、expert の部品をもう一度作る |
| 推論が止まったように見える | [ NODE ] の「ダンプ」で状態を残し、作り手に渡す |
| パネルが開かない | `~/expertatlas/kimi31/bin/k31-install.sh status` で見る。`~/expertatlas/kimi31/bin/k31-install.sh launcher restart` で動かし直す。記録は `/run/k31/launcher.log` |

**ログ**: 既定ではメモリの上（各台の `/run/k31/<起動の時刻>/`。OS の再起動で消える）にあります。設定の「ログ」でディスクにもできます。

    ~/expertatlas/kimi31/bin/k31ctl logs <台の id>                    # その台の最新の起動のログの一覧
    ~/expertatlas/kimi31/bin/k31ctl logs <台の id> engine             # engine / pexd / front / launcher のログ

## 13. コマンドの一覧（head で）

| コマンド | すること |
|---|---|
| `~/expertatlas/kimi31/bin/k31-install.sh status` | Version、ランチャー、registry の状態 |
| `~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile <tp4\|tp8\|tp8-exl3-2\|tp8-pen4\|tp8-pen8> [--source-nodes "…"] [--on KEY=ID …] [--dry-run]`, `pull-weights --list` | 元のウェイトを Hugging Face から保存ノードの `source/` へ落とし、SHA256 で確かめる。`--list` は一覧、`--dry-run` は確かめだけ（§6） |
| `~/expertatlas/kimi31/bin/k31-install.sh topology-check` | トポロジーを実際の台と照らす |
| `~/expertatlas/kimi31/bin/k31-install.sh push <Version> [--nodes "番号 …"]` | Version を全台（または指定した台）に配って照合 |
| `~/expertatlas/kimi31/bin/k31-install.sh upgrade <Version> [--restart] [--nodes "番号 …"]` | Version を入れ替える |
| `~/expertatlas/kimi31/bin/k31-install.sh rollback [--restart]` | 1 つ前の Versionに戻す |
| `~/expertatlas/kimi31/bin/k31-install.sh launcher restart [<Version>]` | ランチャーを動かし直す |
| `~/expertatlas/kimi31/bin/k31-install.sh clockd install\|status\|remove` | 推論がないときの GPU クロックの常駐を全台に入れる・見る・外す（§11） |
| `~/expertatlas/kimi31/bin/k31-weights status` | 元ウェイト、部品、作業の一覧 |
| `~/expertatlas/kimi31/bin/k31-weights plan base,ne5,head6,dspark,experts --map standard-map` | 配置試算（画面と同じ） |
| `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map standard-map` | 部品を作る（画面と同じ） |
| `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map pendant4-map --format exl3-3+mxfp4` | 12 台の 3/4 bit の混成の部品を作る（EXL3 3bit と MXFP4 の expert の部品。組み合わせが記録になければ作る） |
| `~/expertatlas/kimi31/bin/k31-weights combo list` | expert の組み合わせの一覧 |
| `~/expertatlas/kimi31/bin/k31-weights place build <配置>`、`place check <配置>` | 配置のファイルを各台に作る・確かめる（起動のときに自動でもする） |
| `~/expertatlas/kimi31/bin/k31-weights verify <部品> [--quick]` | 各台のファイルを読み直して sha256 を照らす（--quick は名前と大きさだけ） |
| `~/expertatlas/kimi31/bin/k31-weights remove <部品> --confirm <部品>` | 部品を各台の trash に移す |
| `~/expertatlas/kimi31/bin/k31-launch status` | エンジンの状態、Version、選択中のノード・ウェイト設定（パネルの `[ LAUNCH ]` と `[ NODE ]` と同じ） |
| `~/expertatlas/kimi31/bin/k31-launch dist-check`（別名 `precheck`） | `起動` 押下時のチェック（構成・128 GB メモリ見積もり・各選択ノードの接続/GPU/空きメモリ・コンテナ/ウェイト配置）を単独で実行 |
| `~/expertatlas/kimi31/bin/k31-launch parts` | 部品（確認済みか）と、保存したウェイトセット |
| `~/expertatlas/kimi31/bin/k31-launch choose [--tp 4\|8] --pendants <pen4\|all\|none\|番号,…> --format <exl3-3+mxfp4\|exl3-3\|mxfp4\|exl3-3+arq\|exl3-2+arq\|exl3-2\|exl3-1+2+arq> [--non-expert bf16\|exl3-5] [--head bf16\|exl3-6] [--dspark 1\|0] [--spec-tree auto\|config\|on\|off] [--kv-size N] [--lanes 1..8] [--live-mix 1\|0]` | 使うノードと使いたいウェイト形式を選ぶ（`[ LAUNCH ]` と同じ） |
| `~/expertatlas/kimi31/bin/k31-launch choose --experts <部品\|only>` / `--combo <組み合わせ> [--placement <配置>\|none] [--mix <割り当て>]` | 個別の部品名や組み合わせ・配置・割り当てを直接選ぶ（`--set <名前>` で保存したセット） |
| `~/expertatlas/kimi31/bin/k31-launch choose --usage <使用頻度データ\|none>` | 起動時に読む使用頻度データを選ぶ（既定 `none`。`--learn` も互換） |
| `~/expertatlas/kimi31/bin/k31-launch save <名前>` | 今の選び方をウェイトセットとして保存（「名前を付けて保存」と同じ） |
| `~/expertatlas/kimi31/bin/k31-launch get [キー …]`、`set キー=値 …` | 設定を見る・変える（エンジン設定の画面と同じ確かめ。例 `set DCP=2`） |
| `~/expertatlas/kimi31/bin/k31-launch start [--check]` | 起動して、段を追って「稼働中」まで待つ（2 段押しは要らない。`--check` で続けて正常性確認。Ctrl-C で見るのをやめても起動は続く） |
| `~/expertatlas/kimi31/bin/k31-launch stop`、`restart [--check]` | 停止、起動し直し |
| `~/expertatlas/kimi31/bin/k31-launch check` | 正常性確認（短い推論を 1 回） |
| `~/expertatlas/kimi31/bin/k31ctl check` | 起動前のチェック（全台と部品） |
| `~/expertatlas/kimi31/bin/k31ctl nodes` | 各台のコンテナの様子 |
| `~/expertatlas/kimi31/bin/k31ctl down` | エンジンを止める（パネルの「停止」と同じ） |
| `~/expertatlas/kimi31/bin/k31ctl logs <台の id> [engine\|pexd\|front\|launcher]` | ログ |

- `k31-weights make` は約 20 分、終わるまで戻りません。ssh が切れても止まらないよう、tmux か `nohup` で走らせてください。
  進み具合は、別の端末で `k31-weights status`（`job` の行）で見られます。パネルから作るときは、この心配はありません。

**パネルと同じことをする HTTP**（`k31-launch` が呼ぶもの。ほかのプログラムから使うとき。head で
`curl http://127.0.0.1:8141/...`、POST は `-H 'Content-Type: application/json' -d '<本文>'`）:

| HTTP | 本文 | すること |
|---|---|---|
| `GET /v1/launch/status` | | 状態（`state`: stopped / starting / running、`phase`: 起動の段） |
| `POST /v1/launch/settings` | `{"values": {"PENDANTS": "12,13,14,15", "EXPERT_FMT": "exl3-3+mxfp4"}}` | 起動の設定を変える（起動画面・エンジン設定と同じ確かめを通る。キーは `GET /v1/launch/settings` で見られる） |
| `POST /v1/launch/dist-check` | `{"force": true}` | 起動時チェックを単独実行（`ok`、`errors`、`memory`、`actions`、ノード別 `nodes`） |
| `POST /v1/launch/start` | `{}` | 起動（パネルの 2 段押しは要らない。未配置のコンテナ・ウェイトがあれば自動配布） |
| `POST /v1/launch/stop` | `{}` | 停止 |
| `POST /v1/launch/inference-check` | `{}` | 正常性確認。結果は同じパスの `GET` |

## 14. 用語

| 用語 | 意味 |
|---|---|
| TP | エンジン本体の 8 台（TP4 単体では 4 台。テンソル並列）。ランク 0 の台が head |
| head（台） | TP のランク 0 の台。窓口、パネル、registry も動かす |
| 出力層（lm_head） | モデルの最後の層。画面の「head BF16 / EXL3 6bit」はこちら |
| Pendant | expert の一部だけを計算する台。TP の 1 台と直結 |
| expert / non-expert | MoE の expert（各層 896 個）と、それ以外（attention、KDA、共有の層など） |
| KDA | K3.1 の層の一部が使う、線形の attention |
| DSA | 長い文脈で、読む位置を選ぶための索引 |
| KV | 文脈を覚えておくメモリ。多いほど長い文脈・多くの同時推論を持てる |
| DCP | 長い文脈の KV を TP の台で分けて持つやり方 |
| BF16 / MXFP4 / EXL3 | ウェイトの数の形式。BF16 は元のまま、MXFP4 は元の expert の 4bit、EXL3 は小さくする量子化（5bit、6bit） |
| CX7 | DGX Spark の 200G のネットワーク（ConnectX-7） |
| GID | RDMA（RoCE v2）のアドレスの番号 |
| 窓口（front） | API を受けるプログラム（8131） |
| ランチャー | パネルを出し、起動・停止・部品作りを動かすプログラム（8141） |
| 試し（smoke） | 起動の最後の、短い推論の確かめ |
| 元ウェイト | Hugging Face などから入手した、切り分ける前のウェイト（`source/`） |
| 切り分け | 元ウェイトから各台の受け持ちの分を取り出し、エンジンが読む形にして各台に置くこと（§7）。起動の前に 1 回、構成を変えたときにもう一度 |
| 部品 | 切り分けて各台に置いたウェイトのまとまり（`weights/parts/`） |
| ウェイトセット | 起動画面で選ぶ部品の組み合わせ。名前を付けて保存できる |
| マップ | どの expert を TP と、どの Pendant に置くかの表 |
| 割り当て ID | マップのうち Pendant の数と、どの expert をどこに置くかの表の sha256 の先頭 8 桁。expert の部品の名前に入る |
| 3/4 bit の混成 | 12 台の構成で、expert ごとに EXL3 3bit か MXFP4（4bit）かを選んで読むこと（§7） |
| 組み合わせ | 同じマップの EXL3 3bit と MXFP4 の expert の部品に名前を付けたもの（`weights/combos/`） |
| 割り当て | 3/4 bit の混成で、どの expert を MXFP4 で読むかの表（`weights/mixes/`）。起動画面の「割り当て」の行（マップの「割り当て ID」とは別のもの） |
| 配置 | expert を TP と Pendant のどちらで計算するかを、マップから動かしたもの（`weights/placements/`）。起動画面の「配置」の行 |
| 学習データ | expert ごとの使われた回数（`panel/usage/`）。起動時に 1 つ読み、今回の回数を足して円の並びと「expert最適化」に使う。パネルの「学習データ保存」でだけ保存する |
| Version | プログラム一式（イメージ `k31:<Version>`）の名前。ウェイトは入っていない |
| DSpark | 下書き役の小さなモデル。投機デコードで生成を速くする |
| ウェイトサイクル | モデル全体（92 層）を 1 回通す計算。本体は 1 サイクルで、今のトークンと DSpark の下書き（最大 7）をまとめて確かめ、当たった分だけ一度に進む。エンジン設定の「Speculative decoding (DSpark)」の項目はこの言葉で書いている |
| コピーの下書き | 回答が会話の中の文章をもう一度書き出しているとき（ファイルや文書を少し変えて全体を出すなど）、その文章が前に出た所から下書きを取る仕組み。DSpark の下書きの代わりに同じウェイトサイクルで確かめる。そうした要求では 1 トークンの時間が 18〜33 % 短くなり、ほかの要求は変わらない。エンジン設定の「そのほかの環境変数」に `K31_SV_COPY=0` を足すと切れる |

## 15. ライセンス

Fiore-lab が書いたもの（エンジン k31 と Pendant のデーモン pexd、窓口、パネル、ランチャー、スクリプト、ウェイトの道具、
`standard-map.bin`、`pendant4-map.bin`）は Apache License 2.0 です（`LICENSE`、`NOTICE`）。パネルに埋め込んだフォント M PLUS 1 Code は
SIL Open Font License 1.1、構造化出力（既定でオン）の文法エンジン llguidance（`bin/libllguidance.so`）は MIT License です。
この 2 つのほかに第三者のソフトウェアは一式に入れていません。runtime（NVIDIA の CUDA のベースイメージ、
CUDA の runtime と cuBLAS、Ubuntu のパッケージ、NCCL と Python のパッケージ）と registry のイメージは、入れるときに配布元から
取り、それぞれのライセンスが入れる人に直接かかります（一覧は `THIRD_PARTY_NOTICES.md`）。

元のモデルと、そこから作ったすべてのウェイト（部品、non-expert の EXL3 5bit、expert の EXL3 3bit）は Kimi K3.1-Pro License（Moonshot AI、モデルのフォルダの
`LICENSE`）に従います。写しには著作権と許諾の表示を必ず付けてください。年 2,000 万米ドルを超える Model-as-a-Service の事業には
Moonshot AI との合意が要り、月 1 億人の利用者か月 2,000 万米ドルを超える製品は「Kimi K3.1-Pro」の表示が要ります（社内利用を除く）。
DSpark（Inferact）も同じライセンスです（DSpark のフォルダの `LICENSE`）。

Kimi は Moonshot AI の商標です。NVIDIA、CUDA、DGX Spark、ConnectX は NVIDIA Corporation の商標です。このプロジェクトは独立した
もので、Moonshot AI、NVIDIA、Inferact、Red Hat との提携・後援・推奨の関係はありません。お世話になったプロジェクトへの謝辞は
`README.ja.md` の「謝辞」にあります。
