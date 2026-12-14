#!/usr/bin/env python3
"""Susun folder unggah Kaggle dari daftar video 01c, lalu buat zip-nya.

Kenapa skrip ini ada:
  `path_glob` di 01c berbentuk `/kaggle/input/**/Drill tongkat N/nama.mp4`.
  Pola itu HANYA cocok kalau struktur folder saat unggah mempertahankan folder
  induk `Drill tongkat N`. Sepuluh lokasi punya berkas bernama sama
  (`Drill tongkat seri 1.mp4`); tanpa folder induk, glob mengembalikan 10
  kandidat untuk satu entri dan notebook berhenti karena ambigu.

  Skrip ini juga menutup satu kesalahan yang sudah terjadi: folder unggah dibuat
  sebelum salah ketik `serii 4` diperbaiki, sehingga isinya tidak lagi cocok
  dengan `path_glob` yang baru. Karena itu daftar disusun ULANG dari sel
  konfigurasi 01c — sumber yang sama yang menghasilkan `path_glob` — bukan dari
  isi folder lama.

  Verifikasi di akhir memastikan setiap `path_glob` resolve TEPAT SATU berkas
  dengan nama yang sama. Tanpa itu, kegagalan baru terlihat setelah unggahan
  selesai dan notebook berhenti di Kaggle.

Pakai:
    python siapkan_upload_kaggle.py [--zip] [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
NB_01C = os.path.join(HERE, "01c_dataset_40klip.ipynb")
TUJUAN_DEFAULT = "/home/farharzl/.hermes/cache/scratch/kaggle_upload"


def daftar_video() -> list[dict]:
    """Jalankan sel konfigurasi 01c dan kembalikan VIDEOS apa adanya."""
    with open(NB_01C, encoding="utf-8") as fh:
        nb = json.load(fh)
    src = "".join(nb["cells"][1]["source"]).replace(
        'OUTPUT_DIR = "/kaggle/working/output_batch"', 'OUTPUT_DIR = "/tmp/_staging"', 1)
    g: dict = {}
    exec(compile(src, "<01c-cfg>", "exec"), g)
    return g["VIDEOS"]


def susun(videos: list[dict], dest: str) -> tuple[int, int]:
    """Hardlink tiap berkas ke dest/<lokasi>/<nama>. Kembalikan (ok, gagal)."""
    ok = gagal = 0
    for v in videos:
        src = v.get("path")
        if not src or not os.path.isfile(src):
            print(f"  GAGAL (berkas tidak ada): {v['name']} -> {src}")
            gagal += 1
            continue
        lok = os.path.basename(os.path.dirname(src))
        tujuan = os.path.join(dest, lok, os.path.basename(src))
        os.makedirs(os.path.dirname(tujuan), exist_ok=True)
        if os.path.exists(tujuan):
            os.unlink(tujuan)
        try:
            os.link(src, tujuan)      # hardlink: 301 MB tidak dobel
        except OSError:
            shutil.copy2(src, tujuan)
        ok += 1
    return ok, gagal


def verifikasi(videos: list[dict], dest: str) -> list[str]:
    """Setiap path_glob harus resolve tepat 1 berkas, dengan nama yang sama."""
    masalah = []
    for v in videos:
        pg = v["path_glob"]
        if not pg.startswith("/kaggle/input/"):
            masalah.append(f"{v['name']}: path_glob tidak mulai /kaggle/input: {pg}")
            continue
        lokal = os.path.join(dest, pg[len("/kaggle/input/"):])
        hit = glob.glob(lokal, recursive=True)
        if len(hit) == 0:
            masalah.append(f"{v['name']}: 0 berkas cocok -> {lokal}")
        elif len(hit) > 1:
            masalah.append(f"{v['name']}: {len(hit)} berkas cocok (ambigu) -> {lokal}")
        elif os.path.basename(hit[0]) != os.path.basename(v["path"]):
            masalah.append(
                f"{v['name']}: glob memberi {os.path.basename(hit[0])}, "
                f"diharapkan {os.path.basename(v['path'])}")
    return masalah


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=TUJUAN_DEFAULT)
    ap.add_argument("--zip", action="store_true", help="buat zip setelah susun")
    args = ap.parse_args()

    videos = daftar_video()
    print(f"entri 01c: {len(videos)}")
    dest = os.path.join(args.out, "drill40")
    shutil.rmtree(dest, ignore_errors=True)
    ok, gagal = susun(videos, dest)
    print(f"tertaut: {ok} | gagal: {gagal}")

    masalah = verifikasi(videos, dest)
    if masalah:
        print(f"\nVERIFIKASI GAGAL ({len(masalah)}):")
        for m in masalah[:10]:
            print("  -", m)
        return 1
    print(f"verifikasi: {len(videos)}/{len(videos)} path_glob resolve tepat 1 berkas")

    lokasi = sorted(os.listdir(dest))
    n_mp4 = sum(len(glob.glob(os.path.join(dest, L, "*.mp4"))) for L in lokasi)
    ukuran = sum(os.path.getsize(f) for L in lokasi
                 for f in glob.glob(os.path.join(dest, L, "*.mp4")))
    print(f"lokasi: {len(lokasi)} | berkas: {n_mp4} | {ukuran/1e6:.0f} MB")
    print(f"folder: {dest}")

    if args.zip:
        zp = os.path.join(args.out, "drill40.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for L in lokasi:
                for f in sorted(glob.glob(os.path.join(dest, L, "*.mp4"))):
                    z.write(f, os.path.relpath(f, dest))
        print(f"zip   : {zp}  {os.path.getsize(zp)/1e6:.0f} MB")
        # isi zip harus sama banyaknya; zip tanpa folder induk = glob gagal
        with zipfile.ZipFile(zp) as z:
            nama = [n for n in z.namelist() if n.endswith(".mp4")]
        if len(nama) != n_mp4:
            print(f"VERIFIKASI ZIP GAGAL: {len(nama)} entri, diharapkan {n_mp4}")
            return 1
        tanpa_folder = [n for n in nama if "/" not in n]
        if tanpa_folder:
            print(f"VERIFIKASI ZIP GAGAL: {len(tanpa_folder)} entri tanpa folder induk")
            return 1
        print(f"zip   : {len(nama)} entri .mp4, semuanya berfolder induk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
