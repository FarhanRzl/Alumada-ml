"""Uji sel PATHS_IN notebook 02 APA ADANYA di beberapa layout Kaggle.

Yang diuji hanya sel INPUT & OUTPUT (bukan ekstraksi MediaPipe ~26 menit):
apakah `_cari_dir_clip()` menemukan folder clips yang benar, dan apakah
pesan gagalnya menyebut lokasi yang benar ketika tidak ada.

Layout yang diuji:
  1. 01  -> /kaggle/working/output/clips
  2. 01b -> /kaggle/working/output_batch/clips
  3. 01b diunggah sbg dataset -> <root>/output_batch/clips
  4. klip datar di <root>/clips
  5. tidak ada klip -> FileNotFoundError yang menyebut semua kandidat
"""
from __future__ import annotations

import ast
import json
import os
import shutil
import sys

AR = "/home/farharzl/Alumada/Machine Learning Project/action-recognition"
NB = os.path.join(AR, "kaggle", "02_extract_pose_landmarks.ipynb")
BASE = "/home/farharzl/.hermes/cache/scratch/uji02"

nb = json.load(open(NB))
sel = [c for c in nb["cells"] if c["cell_type"] == "code"]
pat = None
for c in sel:
    s = "".join(c["source"])
    if "def find_clips" in s:
        pat = s
        break
assert pat, "sel PATHS_IN tidak ketemu"
ast.parse(pat)
print("sel PATHS_IN ditemukan:", len(pat), "char")


def jalankan(root: str):
    """Jalankan sel dengan path Kaggle diarahkan ke root uji."""
    src = pat
    for a, b in {
        '"/kaggle/working/output/clips"': f'"{root}/working/output/clips"',
        '"/kaggle/working/output_batch/clips"': f'"{root}/working/output_batch/clips"',
        '"/kaggle/input/*/output_batch/clips"': f'"{root}/input/*/output_batch/clips"',
        '"/kaggle/input/*/output/clips"': f'"{root}/input/*/output/clips"',
        '"/kaggle/input/*/clips"': f'"{root}/input/*/clips"',
        '"/kaggle/input/*/*/clips"': f'"{root}/input/*/*/clips"',
        'OUT_DIR    = "/kaggle/working/out"': f'OUT_DIR    = "{root}/out"',
    }.items():
        src = src.replace(a, b)
    # Hanya baris kode yang harus bersih; komentar boleh menyebut path Kaggle.
    _kode = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    assert "/kaggle/" not in _kode, "masih ada path /kaggle di baris kode"
    g = {"__name__": "__main__"}
    exec(compile(src, "<sel INPUT>", "exec"), g)
    return g


def siapkan(nama, tipe):
    root = os.path.join(BASE, nama)
    shutil.rmtree(root, ignore_errors=True)
    if tipe == "01":
        d = os.path.join(root, "working", "output", "clips")
    elif tipe == "01b_working":
        d = os.path.join(root, "working", "output_batch", "clips")
    elif tipe == "01b_input":
        d = os.path.join(root, "input", "drill-tongkat-8lokasi", "output_batch", "clips")
    elif tipe == "datar":
        d = os.path.join(root, "input", "drill-tongkat-8lokasi", "clips")
    else:
        os.makedirs(os.path.join(root, "out"), exist_ok=True)
        return root
    os.makedirs(d, exist_ok=True)
    for i in range(1, 29):
        open(os.path.join(d, f"series_{i:02d}.mp4"), "wb").close()
    return root


cek = []
def c(n, ok, b=""):
    cek.append((n, ok, b)); print(f"  [{'OK ' if ok else 'GAGAL'}] {n:52s} {b}")


print("\n=== layout: klip ditemukan ===")
for nama, tipe, harap in (
        ("A_01", "01", "working/output/clips"),
        ("B_01b_working", "01b_working", "working/output_batch/clips"),
        ("C_01b_input", "01b_input", "output_batch/clips"),
        ("D_datar", "datar", "drill-tongkat-8lokasi/clips")):
    root = siapkan(nama, tipe)
    g = jalankan(root)
    got = g["CLIP_DIR"]
    n = len(g["CLIPS"])
    c(f"{nama}: {n} klip ditemukan", n == 28, f"{n} klip")
    c(f"{nama}: CLIP_DIR menunjuk {harap}", harap in got, got.replace(BASE, ""))

print("\n=== layout: tidak ada klip ===")
root = siapkan("E_kosong", "kosong")
try:
    jalankan(root)
    c("E_kosong: FileNotFoundError", False, "tidak ada exception")
except FileNotFoundError as exc:
    msg = str(exc)
    c("E_kosong: FileNotFoundError", True)
    c("E_kosong: pesan menyebut 01b", "01b" in msg, msg[:60])
    c("E_kosong: pesan menyebut kandidat", "output_batch" in msg)

bad = [x for x in cek if not x[1]]
print(f"\n{len(cek)-len(bad)}/{len(cek)} cek lulus")
sys.exit(1 if bad else 0)
