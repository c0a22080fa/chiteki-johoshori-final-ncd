# -*- coding: utf-8 -*-
# NCD + kNN(k=1) + LOOCV で青空文庫の著者分類を行う。gzip / bzip2 を比較。
# 使い方: python3 ncd_classify.py
import os, re, glob, time, gzip, bz2, itertools, statistics
from collections import Counter

TEXT_DIR = "texts"
N_RUNS = 10          # 実行時間を平均する回数
TRUNC_CHARS = None   # 長さ正規化。文字数を指定すると前処理後その長さに切り詰める


def preprocess(text: str) -> str:
    text = text.replace("\r\n", "\n")

    # 奥付（底本以降）を除去
    m = re.search(r"底本[：:]", text)
    if m:
        text = text[: m.start()]

    # 冒頭の凡例ブロックを除去。2本目の罫線以降を本文とみなす
    lines = text.split("\n")
    dash = [i for i, l in enumerate(lines) if l.startswith("----")]
    if len(dash) >= 2:
        lines = lines[dash[1] + 1:]
    else:
        lines = lines[2:]
    text = "\n".join(lines)

    # ルビ・入力者注を除去
    text = re.sub(r"《[^》]*》", "", text)
    text = text.replace("｜", "")
    text = re.sub(r"［＃[^］]*］", "", text)
    text = text.replace("※", "")

    # 空白の正規化
    text = re.sub(r"[ \t　]+", "", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    return text


def read_text(path: str) -> str:
    raw = open(path, "rb").read()
    for enc in ("utf-8", "cp932", "shift_jis"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def compressed_size(data: bytes, compressor: str) -> int:
    if compressor == "gzip":
        return len(gzip.compress(data, compresslevel=9))
    elif compressor == "bzip2":
        return len(bz2.compress(data, compresslevel=9))
    raise ValueError(compressor)


def ncd(cx: int, cy: int, cxy: int) -> float:
    return (cxy - min(cx, cy)) / max(cx, cy)


def load_corpus():
    names, labels, blobs = [], [], []
    for fn in sorted(glob.glob(os.path.join(TEXT_DIR, "*.txt"))):
        base = os.path.basename(fn)[:-4]
        author = base.split("__")[0]
        body = preprocess(read_text(fn))
        if TRUNC_CHARS is not None:
            body = body[:TRUNC_CHARS]
        names.append(base)
        labels.append(author)
        blobs.append(body.encode("utf-8"))
    return names, labels, blobs


def classify_once(compressor, labels, blobs):
    n = len(blobs)
    t0 = time.perf_counter()

    C = [compressed_size(b, compressor) for b in blobs]
    D = [[0.0] * n for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        cxy = compressed_size(blobs[i] + blobs[j], compressor)
        D[i][j] = D[j][i] = ncd(C[i], C[j], cxy)

    preds = []
    for i in range(n):
        best_j = min((j for j in range(n) if j != i), key=lambda j: D[i][j])
        preds.append(labels[best_j])

    return preds, time.perf_counter() - t0


def report(compressor, names, labels, preds, times):
    classes = sorted(set(labels))
    correct = sum(p == t for p, t in zip(preds, labels))
    acc = correct / len(labels)
    mean = statistics.mean(times)
    std = statistics.pstdev(times) if len(times) > 1 else 0.0

    print(f"\n================ 圧縮器: {compressor} ================")
    print(f"作品数 N = {len(labels)} / クラス数 = {len(classes)}")
    print(f"正解率 (LOOCV, k=1) = {acc*100:.1f}%  ({correct}/{len(labels)})")
    print(f"実行時間 = {mean:.3f} 秒（{len(times)}回平均, 標準偏差 {std:.3f}, "
          f"最小 {min(times):.3f}, 最大 {max(times):.3f}）")
    print("  各回:", ", ".join(f"{t:.3f}" for t in times))

    idx = {c: i for i, c in enumerate(classes)}
    cm = [[0] * len(classes) for _ in classes]
    for t, p in zip(labels, preds):
        cm[idx[t]][idx[p]] += 1
    w = max(len(c) for c in classes)
    print("\n混同行列 (行:正解 / 列:予測)")
    print(" " * (w + 2) + "".join(f"{c:>{w+2}}" for c in classes))
    for c in classes:
        print(f"{c:>{w}}  " + "".join(f"{cm[idx[c]][idx[cc]]:>{w+2}}" for cc in classes))

    print("\n誤分類した作品:")
    errs = [(nm, t, p) for nm, t, p in zip(names, labels, preds) if t != p]
    if errs:
        for nm, t, p in errs:
            print(f"  {nm}  正解={t} → 予測={p}")
    else:
        print("  なし")


if __name__ == "__main__":
    names, labels, blobs = load_corpus()
    if not blobs:
        raise SystemExit(f"'{TEXT_DIR}/' に *.txt が見つかりません。")
    print("読み込み:", len(names), "作品")
    print("著者別作品数:", dict(Counter(labels)))

    for comp in ("gzip", "bzip2"):
        preds, times = None, []
        for _ in range(N_RUNS):
            preds, t = classify_once(comp, labels, blobs)
            times.append(t)
        report(comp, names, labels, preds, times)
