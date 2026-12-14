#!/usr/bin/env python3
"""Jalankan sel-sel 01b APA ADANYA untuk dataset02b, di lokal.

Tujuan: membuktikan jalur dataset02b benar-benar memotong 40 klip (bukan hanya
lolos ast.parse). Yang diganti HANYA nilai lingkungan: DATASET dan OUTPUT_DIR.
Kode sel tidak ditulis ulang — kalau ditulis ulang, yang diuji adalah tulisannya
sendiri, bukan notebooknya.

Verifikasi keluaran (bukan hanya "tidak ada traceback"):
  - jumlah klip = jumlah segmen terdaftar
  - nomor seri global berurutan series_01..series_NN tanpa lubang
  - tiap klip punya drift <= MAX_DRIFT_SECONDS dan durasi > MIN_CLIP_SECONDS
  - klip TIDAK membawa display-matrix (01b memotong lewat ffmpeg yang
    menerapkannya; kalau rotasi masih menempel, 02/posecore akan mengabaikannya
    dan koordinat jadi tertranspos)
  - manifest punya kolom `location` dan label hanya dari CLASSES
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

PROJ = "/home/farharzl/Alumada/Machine Learning Project"
AR = os.path.join(PROJ, "action-recognition")
NB = os.path.join(AR, "kaggle", "01b_batch_videos.ipynb")
WORK = "/home/farharzl/.hermes/cache/scratch/uji01b"
OUT = os.path.join(WORK, "out_batch")
DATASET = sys.argv[1] if len(sys.argv) > 1 else "dataset02b"
# Folder unggah lokal untuk memetakan /kaggle/input saat uji lokal.
UPLOAD = ("/home/farharzl/.hermes/cache/scratch/kaggle_upload/%s"
          % ("ds03" if DATASET == "dataset03" else "drill40"))

shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(OUT, exist_ok=True)


def sel_kode(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def siapkan(src: str) -> str:
    """Hanya nilai lingkungan yang diganti.

    `path_glob` di notebook menunjuk /kaggle/input (tempat dataset itu nanti
    berada). Di mesin ini /kaggle/input tidak ada, jadi awalan itu dipetakan ke
    folder unggah lokal — substitusi literal, logika resolve tidak disentuh.
    Tanpa ini uji lokal selalu berhenti di "path tidak ditemukan" dan tidak
    menguji apa pun.
    """
    s = src.replace(f'DATASET = "dataset01"', f'DATASET = "{DATASET}"', 1)
    if 'OUTPUT_DIR = "/kaggle/working/output_batch"' not in s:
        raise SystemExit("konstanta OUTPUT_DIR tidak ditemukan di sel konfigurasi")
    s = s.replace('OUTPUT_DIR = "/kaggle/working/output_batch"',
                  f'OUTPUT_DIR = "{OUT}"', 1)
    if UPLOAD and os.path.isdir(UPLOAD):
        s = s.replace('"/kaggle/input/', '"%s/' % UPLOAD)
    return s


def rotasi(path: str) -> int:
    j = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_streams", path], capture_output=True, text=True).stdout)
    for st in j["streams"]:
        for sd in st.get("side_data_list", []) or []:
            if "rotation" in sd:
                return int(sd["rotation"])
    return 0


def main() -> int:
    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)

    g = {"__name__": "__main__",
         "display": lambda *a, **k: [print(x.to_string() if hasattr(x, "to_string") else x)
                                     for x in a]}
    sel = sel_kode(nb)
    for i, src in enumerate(sel):
        # hanya sel konfigurasi memuat jangkar DATASET/OUTPUT_DIR/path_glob;
        # sel lain dijalankan apa adanya.
        s = siapkan(src) if "KONFIGURASI" in src else src
        try:
            exec(compile(s, f"<sel{i}>", "exec"), g)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"\n!! sel {i} GAGAL: {type(exc).__name__}: {exc}")
            raise

    # ---------------- verifikasi artefak, bukan sekadar exit 0 -------------
    cuts = g.get("CUTS") or []
    qa = g.get("QA") or []
    plan = g.get("PLAN") or []
    classes = g.get("CLASSES") or []
    gagal = []

    print("\n" + "=" * 72)
    print("VERIFIKASI KELUARAN")
    print("=" * 72)
    print(f"segmen direncanakan : {len(plan)}")
    print(f"klip dipotong       : {len(cuts)}")
    print(f"klip lolos QA       : {sum(1 for q in qa if q.get('ok'))}/{len(qa)}")

    if len(cuts) != len(plan):
        gagal.append(f"klip {len(cuts)} != segmen {len(plan)}")

    nomor = sorted(c["global_series"] for c in cuts)
    if nomor != list(range(1, len(cuts) + 1)):
        gagal.append(f"nomor seri tidak berurutan: {nomor[:5]}..{nomor[-3:]}")

    nama = [c["clip"] for c in cuts]
    if len(set(nama)) != len(nama):
        gagal.append("nama klip duplikat")

    drift = max((abs(c["drift_seconds"]) for c in cuts), default=0.0)
    print(f"drift maksimum      : {drift:.3f}s (batas {g['MAX_DRIFT_SECONDS']})")
    if drift > g["MAX_DRIFT_SECONDS"]:
        gagal.append(f"drift {drift:.3f}s melebihi batas")

    pendek = [c["clip"] for c in cuts if c["actual_seconds"] < g["MIN_CLIP_SECONDS"]]
    if pendek:
        gagal.append(f"klip terlalu pendek: {pendek}")

    # display-matrix pada klip hasil potong = koordinat akan tertranspos
    clips_dir = os.path.join(OUT, "clips")
    berputar = []
    for c in cuts:
        p = os.path.join(clips_dir, c["clip"])
        if os.path.isfile(p) and rotasi(p) != 0:
            berputar.append((c["clip"], rotasi(p)))
    print(f"klip ber-rotasi     : {len(berputar)} (harus 0)")
    if berputar:
        gagal.append(f"klip masih membawa display-matrix: {berputar[:3]}")

    # manifest
    man = os.path.join(OUT, "metadata", "clips_manifest.csv")
    if not os.path.isfile(man):
        gagal.append("clips_manifest.csv tidak ada")
    else:
        import csv
        with open(man, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        kolom = list(rows[0]) if rows else []
        print(f"manifest baris      : {len(rows)}")
        print(f"kolom manifest      : {kolom}")
        if len(rows) != len(cuts):
            gagal.append(f"manifest {len(rows)} baris != {len(cuts)} klip")
        if "location" not in kolom:
            gagal.append("manifest tanpa kolom `location` -> LOVO akan salah")
        else:
            lokasi = sorted({r["location"] for r in rows})
            print(f"lokasi unik         : {len(lokasi)} -> {lokasi}")
            if len(lokasi) < 2:
                gagal.append("lokasi < 2 -> LOVO tidak bermakna")
        label_liar = sorted({r["label"] for r in rows} - set(classes))
        if label_liar:
            gagal.append(f"label di luar CLASSES: {label_liar}")
        per_kelas = {}
        for r in rows:
            per_kelas[r["label"]] = per_kelas.get(r["label"], 0) + 1
        print(f"klip per kelas      : {per_kelas}")

    # zip keluaran
    # Nama sebenarnya `batch_clips.zip` (ZIP seluruh OUTPUT_DIR). Menebak nama
    # lain membuat laporan GAGAL padahal notebooknya sukses — cari polanya,
    # jangan menuliskan satu nama.
    import glob as _glob
    zips = sorted(_glob.glob(os.path.join(OUT, "*.zip")))
    if zips:
        for z in zips:
            print(f"zip                 : {os.path.basename(z)} "
                  f"{os.path.getsize(z)/1e6:.1f} MB")
    else:
        print("zip                 : TIDAK ADA")
        gagal.append("tidak ada *.zip di OUTPUT_DIR")

    print("\n" + "-" * 72)
    if gagal:
        print("HASIL: GAGAL")
        for x in gagal:
            print("  -", x)
        return 1
    print("HASIL: LULUS — semua artefak terverifikasi")
    print(f"keluaran: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
