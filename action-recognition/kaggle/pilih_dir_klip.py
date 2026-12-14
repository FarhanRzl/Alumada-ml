#!/usr/bin/env python3
"""Cari folder klip hasil 01b di input Kaggle, untuk notebook 02.

Kenapa skrip ini ada:
  Notebook 02 menyimpan `_KANDIDAT_CLIP` sebagai daftar path yang ditulis tangan.
  Di Kaggle, folder hasil 01b mendarat di `/kaggle/input/<slug>/output_batch/clips`
  dan `<slug>` berasal dari nama Kaggle Dataset yang diunggah — nama yang tidak
  diketahui saat notebook ditulis. Menebak satu path berarti notebook gagal
  dengan pesan yang tidak menjelaskan apa pun.

  Runner ini memilih folder klip yang JUMLAHNYA PALING BANYAK, bukan yang pertama
  ditemukan. Alasannya: dataset lama (mis. 12 klip) bisa tetap ter-mount bersama
  dataset baru, dan "pertama menurut urutan abjad" akan memilih yang salah tanpa
  terlihat. Kalau ada dua kandidat dengan jumlah klip sama banyak, itu ambigu dan
  harus GAGAL — bukan diam-diam memilih satu.

Pakai (di Kaggle, sebelum sel PoseConfig):
    exec(open("/kaggle/working/src/action-recognition/kaggle/pilih_dir_klip.py").read())
    print(CLIP_DIR, len(CLIPS))
"""
from __future__ import annotations

import glob
import os


def kandidat_dir() -> list[str]:
    """Semua folder yang isinya file .mp4, dari yang paling banyak file."""
    pola = ["/kaggle/input/**/clips", "/kaggle/input/**/*.mp4",
             "/kaggle/working/**/clips"]
    folder: dict[str, int] = {}
    for p in pola:
        for hit in glob.glob(p, recursive=True):
            d = hit if (p.endswith("/clips") and os.path.isdir(hit)) else os.path.dirname(hit)
            if not os.path.isdir(d):
                continue
            mp4 = glob.glob(os.path.join(d, "*.mp4"))
            if mp4:
                folder[d] = len(mp4)
    return [d for d, _ in sorted(folder.items(), key=lambda kv: (-kv[1], kv[0]))]


def pilih() -> tuple[str, list[str]]:
    kand = kandidat_dir()
    if not kand:
        raise SystemExit(
            "\nTIDAK ADA folder klip di /kaggle/input.\n"
            "Upload hasil 01b (output_batch/clips) sebagai Kaggle Dataset, "
            "lalu Add Input ke notebook ini.")
    hitung = {d: len(glob.glob(os.path.join(d, "*.mp4"))) for d in kand}
    teratas = kand[0]
    sama = [d for d, n in hitung.items() if n == hitung[teratas]]
    print("kandidat folder klip:")
    for d in kand[:6]:
        print(f"  {hitung[d]:3d} klip  {d}")
    if len(sama) > 1:
        raise SystemExit(
            "\nAMBIGU: lebih dari satu folder punya jumlah klip yang sama banyak "
            f"({hitung[teratas]}):\n  " + "\n  ".join(sama) +
            "\nHapus salah satu input, atau setel CLIP_DIR manual.")
    return teratas, sorted(glob.glob(os.path.join(teratas, "*.mp4")))


CLIP_DIR, CLIPS = pilih()
print(f"\nCLIP_DIR = {CLIP_DIR}")
print(f"CLIPS    = {len(CLIPS)} berkas")
