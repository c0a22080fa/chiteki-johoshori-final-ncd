# -*- coding: utf-8 -*-
# raw/<著者名>/ の zip / txt から texts/<著者名>__<作品ID>.txt を生成する。
# raw/ は読むだけ。texts/ は毎回作り直す。
import os, re, glob, zipfile

RAW_DIR = "raw"
OUT_DIR = "texts"


def decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8", "cp932", "shift_jis"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def work_id(filename: str) -> str:
    # ファイル名先頭の数字列を作品ID（6桁ゼロ詰め）とする
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"(\d+)", stem)
    return m.group(1).zfill(6) if m else stem


def text_from_zip(path: str) -> str:
    with zipfile.ZipFile(path) as zf:
        inner = [n for n in zf.namelist() if n.lower().endswith(".txt")]
        if not inner:
            raise ValueError(f"{path} に .txt が入っていません")
        return decode_bytes(zf.read(inner[0]))


def build():
    if not os.path.isdir(RAW_DIR):
        raise SystemExit(f"'{RAW_DIR}/' がありません。raw/<著者名>/ に原本を置いてください。")

    if os.path.isdir(OUT_DIR):
        for f in glob.glob(os.path.join(OUT_DIR, "*.txt")):
            os.remove(f)
    else:
        os.makedirs(OUT_DIR)

    total = 0
    for author in sorted(os.listdir(RAW_DIR)):
        adir = os.path.join(RAW_DIR, author)
        if not os.path.isdir(adir):
            continue
        made = 0
        for fn in sorted(os.listdir(adir)):
            src = os.path.join(adir, fn)
            low = fn.lower()
            if low.endswith(".zip"):
                text = text_from_zip(src)
            elif low.endswith(".txt"):
                text = decode_bytes(open(src, "rb").read())
            else:
                continue

            wid = work_id(fn)
            out = os.path.join(OUT_DIR, f"{author}__{wid}.txt")
            k = 2
            while os.path.exists(out):  # ID衝突時は連番
                out = os.path.join(OUT_DIR, f"{author}__{wid}-{k}.txt")
                k += 1
            with open(out, "w", encoding="utf-8") as f:
                f.write(text)
            made += 1
            total += 1
        print(f"  {author}: {made} 作品")
    print(f"生成完了: {OUT_DIR}/ に {total} 作品")


if __name__ == "__main__":
    build()
