# NCD 著者分類（青空文庫）

圧縮サイズのみから計算する類似度 **NCD（Normalized Compression Distance）** で、
青空文庫の作品を著者ごとに分類する。分類器は **kNN（k=1, 最近傍法）**、
評価は **Leave-One-Out Cross Validation（LOOCV）**。圧縮器 **gzip / bzip2** を比較する。

- 特徴量設計（形態素解析・単語頻度など）は一切しない
- 追加ライブラリ不要（Python 標準ライブラリのみ）
- 実行時間は 10 回計測して平均する（正解率は LOOCV で決定的なので毎回同じ）
- **原本（raw）は無加工で残し、データセット（texts）はスクリプトで生成する**

---

## リポジトリ構成

```
ncd-author-classification/
├── raw/                     # ダウンロードした元ファイル（無加工・触らない）
│   ├── 下村千秋/  *.zip      #   青空文庫から落としたまま入れる
│   ├── 堺利彦/   *.zip
│   └── 内田魯庵/ *.zip
├── texts/                   # build_dataset.py が raw から生成（命名規約・UTF-8）
│   ├── 下村千秋__045757.txt
│   └── ...
├── build_dataset.py         # raw/ → texts/ を生成（原本は読むだけ＝非破壊）
├── ncd_classify.py          # 分類本体（前処理→NCD→kNN→LOOCV→計時）
├── visualize.py             # 結果の可視化（figures/ に PNG を出力。任意）
├── README.md
└── .gitignore
```

データの流れ:

```
raw/（原本・無加工） ──build_dataset.py──▶ texts/（データセット） ──ncd_classify.py──▶ 結果
```

原本とデータセットを分けているので、**原本を壊さずに**何度でもデータセットを作り直せる。

---

## 1. 環境構築

1. **Python 3.x** をインストール（[python.org](https://www.python.org/)）。
   - 確認: `python --version`（Mac/Linux は `python3 --version`）
2. **VSCode** をインストールし、拡張機能 **「Python」（Microsoft 製）** を入れる。
3. プロジェクト用フォルダを作り、VSCode で開く（`ファイル > フォルダーを開く`）。
4. `build_dataset.py` と `ncd_classify.py` をフォルダ直下に置く。

> 追加の pip パッケージは不要。仮想環境を使う場合は
> `python -m venv .venv` → 有効化（Win: `.venv\Scripts\activate` / Mac: `source .venv/bin/activate`）。

---

## 2. 原本（raw）の準備

1. 青空文庫（https://www.aozora.gr.jp/ ）で各著者のページを開く。
2. 各作品の **「テキストファイル(ルビあり)」の zip** をダウンロードする。
3. ダウンロードした zip を、**著者ごとのサブフォルダ**に入れる（**ファイル名はそのままでよい**）。

```
raw/
├── 下村千秋/
│   ├── 45757_ruby_xxxxx.zip
│   └── ...
├── 堺利彦/
└── 内田魯庵/
```

- クラス（著者）は 2〜5、合計 20 作品以上、各著者複数作品にする。
- zip を自分で解凍して `.txt`（Shift-JIS のままでOK）を置いても動く。
- **サブフォルダ名がそのまま著者ラベルになる。**

> このリポジトリでは **下村千秋・堺利彦・内田魯庵 各10作品（計30作品）** を使用。
> 下村千秋・堺利彦は青空文庫の公開作がちょうど10作品、内田魯庵は公開26作中の10作品。

---

## 3. データセットの生成（raw → texts）

```bash
python build_dataset.py        # Mac/Linux は python3
```

- `raw/<著者名>/` 内の zip / txt を読み、`texts/<著者名>__<作品ID>.txt`（UTF-8）を生成する。
- **原本 `raw/` は読むだけで変更しない。** `texts/` は毎回作り直す（古い生成物は消える）。
- 作品IDはファイル名の先頭の数字（6桁ゼロ詰め）を使う。

出力例:

```
  下村千秋: 10 作品
  内田魯庵: 10 作品
  堺利彦: 10 作品
生成完了: texts/ に 30 作品（原本 raw/ は無変更）
```

---

## 4. 分類の実行

```bash
python ncd_classify.py         # Mac/Linux は python3
```

または `ncd_classify.py` を開いて右上の ▶ 実行ボタン。

### 出力（例）

```
================ 圧縮器: gzip ================
正解率 (LOOCV, k=1) = 83.3%  (25/30)  ※決定的（毎回同じ）
実行時間 = 2.735 秒（10回平均, 標準偏差 0.021, 最小 2.707, 最大 2.784）
  各回: 2.729, 2.725, ...
  （混同行列・誤分類一覧が続く）

================ 圧縮器: bzip2 ================
正解率 (LOOCV, k=1) = 86.7%  (26/30)  ...
```

注意点:

- **実行時間はマシン依存**（CPU・他プロセスの負荷で変動）。レポートには自分の環境で出た
  10 回平均±標準偏差を書く。
- **正解率は環境に依らず同じ**（k=1 の LOOCV は決定的）。10回平均が意味を持つのは時間だけ。
- 計測回数は `ncd_classify.py` 冒頭の `N_RUNS`（既定 10）で変更可。

---

## 5. 結果の可視化（任意）

`visualize.py` で結果を図にして `figures/` に保存する。**可視化のときだけ**追加ライブラリが要る
（分類本体 `ncd_classify.py` は標準ライブラリのみ）。

```bash
pip install matplotlib numpy scipy japanize-matplotlib
python visualize.py            # 既定 bzip2
python visualize.py gzip       # 圧縮器を指定
```

生成される図（`figures/`）:

- **distance_matrix_<comp>.png**：NCD距離行列のヒートマップ（著者順）。対角ブロックが暗い＝同一著者内で
  距離が小さい。明るい行/列は他作品と非類似な外れ値（長編など）。
- **mds_<comp>.png**：距離行列を2次元に落としたMDS散布図。同色がまとまるほど分類しやすく、誤分類点は赤×。
- **dendrogram_<comp>.png**：階層クラスタリング（average法）。同一著者がまとまるほど良い。
- **confusion_<comp>.png**：混同行列のヒートマップ。

> 日本語ラベルが□になる場合は `japanize-matplotlib` の導入を確認する。

---



> 青空文庫の収録作品は著作権満了（パブリックドメイン）。`raw/` をコミットして問題ない。
> 出典として青空文庫URLを README に明記しておくとよい。

既定の `.gitignore` は **`raw/`（原本）を追跡し、`texts/`（生成物）を無視**する。
クローンした人は `python build_dataset.py` で `texts/` を再生成できる（再現性が担保される）。
すぐ実行できる状態でコミットしたい場合は、`.gitignore` の `texts/` の行を消せばよい。

### 初回（ローカル初期化 → GitHub へ push）

```bash
git init
git add .
git commit -m "NCD author classification (raw->dataset, gzip/bzip2, kNN k=1, LOOCV)"

# GitHub で空リポジトリを作成し、その URL を origin に設定
git branch -M main
git remote add origin https://github.com/<ユーザー名>/<リポジトリ名>.git
git push -u origin main
```

### 2回目以降

```bash
git add .
git commit -m "変更内容"
git push
```

> VSCode の「ソース管理」タブから、ステージ→コミット→同期をボタン操作でも実行できる。

---

## 手法メモ

- **NCD**: `NCD(x, y) = ( C(xy) − min{C(x),C(y)} ) / max{C(x),C(y)}`
  （`C(*)` は圧縮後バイトサイズ、`xy` は連結）
- **前処理（ncd_classify.py 内）**: 奥付「底本：…」以降の除去 / 冒頭の凡例ブロック・題名著者名行の除去 /
  ルビ `《》`・ルビ記号 `｜`・入力者注 `［＃…］` の除去 / 空白正規化。
  共通の定型部を残すと著者に関係なく全作品が似てしまうため除去する。
- **計算量**: 距離行列構築で連結圧縮 `C(xy)` が `N(N−1)/2` 回 → O(N²)。
- **gzip と bzip2**: gzip は参照窓 32KB、bzip2 はブロック最大 900KB。
  長文では bzip2 の方が全体の冗長性を捉えやすい。
```

> 設計上のメモ: 前処理は `ncd_classify.py` の実行時に行い、`texts/` には原本を UTF-8 化した
> 「素のテキスト」を置く。こうすると前処理方針を変えてもデータセットを作り直さずに済む。
