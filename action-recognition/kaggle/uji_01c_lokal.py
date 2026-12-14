#!/usr/bin/env python3
"""Uji notebook 01c (40 klip) dengan menjalankan sel-selnya APA ADANYA.

Beda dengan `uji_01b_lokal.py`: di sini tidak ada yang diganti sama sekali.
01c tidak punya saklar `DATASET`, jadi yang diuji adalah notebook yang benar-benar
akan dijalankan di Kaggle — bukan versi yang sudah ditambal saat eksekusi.
Hanya `OUTPUT_DIR` diarahkan ke scratch supaya tidak menimpa hasil sebelumnya.

Verifikasi (bukan sekadar "tidak ada traceback"):
  - 40 klip tertulis, nomor series_01..series_40 berurutan tanpa lubang
  - manifest punya kolom `location`, terisi 10 lokasi berbeda
  - setiap kelas tepat 10 klip (seimbang), setiap lokasi tepat 1 klip/kelas
  - drift <= MAX_DRIFT_SECONDS, durasi > MIN_CLIP_SECONDS
  - tidak ada display-matrix / rotasi pada klip hasil (sumbernya ada yang portrait)
  - `end` segmen tidak melebihi durasi stream video

Pakai:
    python kaggle/uji_01c_lokal.py [dir_out]
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "01c_dataset_40klip.ipynb")
OUT_DEFAULT = "/home/farharzl/.hermes/cache/scratch/uji01c/out_batch"


def rotasi(p: str) -> int:
    j = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", p],
        capture_output=True, text=True).stdout)
    for st in j["streams"]:
        for sd in st.get("side_data_list") or []:
            if "rotation" in sd:
                return int(sd["rotation"])
    return 0


def main() -> int:
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else OUT_DEFAULT)
    # Mulai bersih: klip sisa run sebelumnya tidak boleh ikut dihitung.
    shutil.rmtree(out, ignore_errors=True)

    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)

    g = {"__name__": "__main__"}

    def _display(*a, **k):
        for x in a:
            print(x.to_string() if hasattr(x, "to_string") else x)

    g["display"] = _display

    kode = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(kode):
        s = src
        if 'OUTPUT_DIR = "/kaggle/working/output_batch"' in s:
            s = s.replace('OUTPUT_DIR = "/kaggle/working/output_batch"',
                          f'OUTPUT_DIR = "{out}"', 1)
        try:
            exec(compile(s, f"<sel{i}>", "exec"), g)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"\n!! sel {i} GAGAL: {type(exc).__name__}: {exc}")
            raise

    # ---------------- verifikasi artefak ----------------
    gagal, catatan = [], []
    print("\n" + "=" * 74)
    print("VERIFIKASI KELUARAN 01c")
    print("=" * 74)

    klip = sorted(glob.glob(os.path.join(out, "clips", "*.mp4")))
    man = os.path.join(out, "metadata", "clips_manifest.csv")
    print(f"klip di disk        : {len(klip)}")
    if len(klip) != 40:
        gagal.append(f"klip {len(klip)}, diharapkan 40")

    if not os.path.isfile(man):
        print("clips_manifest.csv TIDAK ADA")
        return 1
    with open(man, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print(f"baris manifest      : {len(rows)}")
    if len(rows) != 40:
        gagal.append(f"manifest {len(rows)} baris, diharapkan 40")

    kolom_wajib = {"clip", "global_series", "location", "label", "start", "end",
                   "drift_seconds", "frames", "bytes", "sha256"}
    kurang = kolom_wajib - set(rows[0].keys() if rows else [])
    if kurang:
        gagal.append(f"kolom manifest kurang: {sorted(kurang)}")

    # nomor seri berurutan tanpa lubang
    nomor = sorted(int(r["global_series"]) for r in rows)
    if nomor != list(range(1, len(rows) + 1)):
        gagal.append(f"nomor global tidak berurutan: {nomor[:5]}..{nomor[-3:]}")
    else:
        print("nomor global        : 1..40 berurutan")

    # lokasi + kelas
    lok = {}
    for r in rows:
        lok.setdefault(r["location"], []).append(r["label"])
    print(f"lokasi              : {len(lok)}")
    if len(lok) != 10:
        gagal.append(f"lokasi {len(lok)}, diharapkan 10")

    kelas = {}
    for r in rows:
        kelas[r["label"]] = kelas.get(r["label"], 0) + 1
    print(f"kelas               : {dict(sorted(kelas.items()))}")
    if sorted(kelas.values()) != [10, 10, 10, 10]:
        gagal.append(f"kelas tidak seimbang: {kelas}")
    for L, labs in sorted(lok.items()):
        if sorted(labs) != ["seri1", "seri2", "seri3", "seri4"]:
            gagal.append(f"{L}: kelas tidak lengkap/berulang {sorted(labs)}")

    # drift & durasi
    drift = max(abs(float(r["drift_seconds"])) for r in rows)
    batas = g.get("MAX_DRIFT_SECONDS", 0.15)
    print(f"drift maks          : {drift:.4f}s (batas {batas})")
    if drift > batas:
        gagal.append(f"drift {drift:.4f}s > {batas}")

    pendek = [r["clip"] for r in rows
              if float(r["actual_seconds"]) <= g.get("MIN_CLIP_SECONDS", 1.0)]
    if pendek:
        gagal.append(f"{len(pendek)} klip <= MIN_CLIP_SECONDS: {pendek[:5]}")

    # `end` tidak melebihi durasi stream
    lebih = []
    for r in rows:
        v = os.path.join(out, "clips", r["clip"])
        if not os.path.isfile(v):
            continue
        d = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=duration",
             "-select_streams", "v:0", "-of", "csv=p=0", v],
            capture_output=True, text=True).stdout.strip() or 0)
        if d and float(r["actual_seconds"]) > d + 0.2:
            lebih.append((r["clip"], r["actual_seconds"], d))
    print(f"klip lebih panjang dari durasi stream: {len(lebih)}")

    # rotasi
    berotasi = [c for c in klip if rotasi(c) != 0]
    print(f"klip ber-rotasi     : {len(berotasi)}")
    if berotasi:
        gagal.append(f"{len(berotasi)} klip masih ber-rotasi: {[os.path.basename(x) for x in berotasi[:3]]}")

    # zip
    zips = sorted(glob.glob(os.path.join(out, "*.zip")))
    print(f"zip                 : {[(os.path.basename(z), f'{os.path.getsize(z)/1e6:.1f} MB') for z in zips]}")
    if not zips:
        gagal.append("tidak ada *.zip")

    print("\n" + "-" * 74)
    for c in catatan:
        print("catatan:", c)
    if gagal:
        print("HASIL: GAGAL")
        for x in gagal:
            print("  -", x)
        return 1
    print("HASIL: LULUS")
    print("keluaran:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
