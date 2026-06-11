# -*- coding: utf-8 -*-
"""
visualize.py
  ncd_classify.py の結果を可視化する。figures/ に PNG を保存する。
    1) distance_matrix_<comp>.png : NCD距離行列ヒートマップ（著者ごとに並べ替え）
    2) mds_<comp>.png             : 距離行列の2次元MDS散布図（誤分類点に×印）
    3) dendrogram_<comp>.png      : 階層クラスタリングのデンドログラム
    4) confusion_<comp>.png       : 混同行列ヒートマップ

依存（可視化のみ。分類本体は標準ライブラリのみ）:
    pip install matplotlib numpy scipy japanize-matplotlib
使い方:
    python visualize.py            # 既定 bzip2。引数で圧縮器を指定可
    python visualize.py gzip
"""
import os, sys, itertools
import numpy as np
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # 日本語フォント（同梱）
except ImportError:
    print("※ japanize-matplotlib 未導入。日本語が□になる場合は pip install japanize-matplotlib")
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from ncd_classify import load_corpus, compressed_size, ncd

OUT = "figures"
COMP = sys.argv[1] if len(sys.argv) > 1 else "bzip2"


def build_matrix(compressor, blobs):
    n = len(blobs)
    C = [compressed_size(b, compressor) for b in blobs]
    D = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        cxy = compressed_size(blobs[i] + blobs[j], compressor)
        D[i, j] = D[j, i] = ncd(C[i], C[j], cxy)
    return D


def loocv_preds(D, labels):
    n = len(labels)
    preds = []
    for i in range(n):
        order = sorted((j for j in range(n) if j != i), key=lambda j: D[i, j])
        preds.append(labels[order[0]])
    return preds


def author_palette(classes):
    cmap = plt.get_cmap("tab10")
    return {c: cmap(i) for i, c in enumerate(classes)}


def fig_distance_matrix(D, labels, order, classes, pal):
    n = len(labels)
    Do = D[np.ix_(order, order)].copy()
    np.fill_diagonal(Do, np.nan)          # 自己距離0を除外（色スケールを支配しないように）
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")                 # 対角(NaN)は白
    vmin = np.nanpercentile(Do, 5)        # 非対角の分布に合わせてスケールを締める
    vmax = np.nanpercentile(Do, 95)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(Do, cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label="NCD（紫=小さい=類似 / 黄=大きい=非類似）")
    # 著者の境界に白線
    sizes = [sum(1 for k in order if labels[k] == c) for c in classes]
    bnd = np.cumsum(sizes)
    for b in bnd[:-1]:
        ax.axhline(b - 0.5, color="white", lw=1.5)
        ax.axvline(b - 0.5, color="white", lw=1.5)
    # 著者名を境界の中央に
    centers = [bnd[i] - sizes[i] / 2 - 0.5 for i in range(len(classes))]
    ax.set_xticks(centers); ax.set_xticklabels(classes)
    ax.set_yticks(centers); ax.set_yticklabels(classes)
    ax.set_title(f"NCD距離行列ヒートマップ（{COMP}, 著者順）\n対角ブロックが暗い＝同一著者内で距離が小")
    fig.tight_layout()
    p = os.path.join(OUT, f"distance_matrix_{COMP}.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


def classical_mds(D, dim=2):
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:dim]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0))


def fig_mds(D, labels, names, preds, classes, pal):
    XY = classical_mds(D, 2)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for c in classes:
        m = [i for i in range(len(labels)) if labels[i] == c]
        ax.scatter(XY[m, 0], XY[m, 1], color=pal[c], label=c, s=70, edgecolor="k", linewidth=0.4)
    # 誤分類に×
    miss = [i for i in range(len(labels)) if preds[i] != labels[i]]
    if miss:
        ax.scatter(XY[miss, 0], XY[miss, 1], marker="x", color="red", s=140, linewidth=2.2,
                   label="誤分類")
    ax.set_title(f"NCD距離のMDS 2次元布置（{COMP}）\n同色がまとまるほど分類しやすい")
    ax.set_xlabel("MDS-1"); ax.set_ylabel("MDS-2")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    p = os.path.join(OUT, f"mds_{COMP}.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


def fig_dendrogram(D, labels, names, classes, pal):
    Z = linkage(squareform(D, checks=False), method="average")
    leaf_labels = [n.replace("__", ":") for n in names]
    fig, ax = plt.subplots(figsize=(9, 7))
    dendrogram(Z, labels=leaf_labels, orientation="right", ax=ax,
               color_threshold=0, above_threshold_color="gray")
    # 葉ラベルを著者色に
    ymap = {t.get_text(): t for t in ax.get_yticklabels()}
    for nm, lab in zip(names, names):
        pass
    for t in ax.get_yticklabels():
        author = t.get_text().split(":")[0]
        if author in pal:
            t.set_color(pal[author])
    ax.set_title(f"階層クラスタリング（average法, {COMP}）\n同一著者がまとまるほど良い")
    ax.set_xlabel("NCD距離")
    fig.tight_layout()
    p = os.path.join(OUT, f"dendrogram_{COMP}.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


def fig_confusion(labels, preds, classes):
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(labels, preds):
        cm[idx[t], idx[p]] += 1
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("予測"); ax.set_ylabel("正解")
    acc = sum(p == t for p, t in zip(preds, labels)) / len(labels)
    ax.set_title(f"混同行列（{COMP}）  正解率 {acc*100:.1f}%")
    fig.tight_layout()
    p = os.path.join(OUT, f"confusion_{COMP}.png")
    fig.savefig(p, dpi=150); plt.close(fig); return p


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names, labels, blobs = load_corpus()
    classes = sorted(set(labels))
    pal = author_palette(classes)

    D = build_matrix(COMP, blobs)
    preds = loocv_preds(D, labels)
    # 著者ごとに並べた順序
    order = [i for c in classes for i in range(len(labels)) if labels[i] == c]

    paths = [
        fig_distance_matrix(D, labels, order, classes, pal),
        fig_mds(D, labels, names, preds, classes, pal),
        fig_dendrogram(D, labels, names, classes, pal),
        fig_confusion(labels, preds, classes),
    ]
    print("保存しました:")
    for p in paths:
        print("  ", p)
