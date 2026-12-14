#!/usr/bin/env python3
"""Jalankan sel-sel `00_pipeline_dataset03.ipynb` APA ADANYA, di lokal.

Yang diganti HANYA nilai lingkungan, sama seperti `uji_01b_lokal.py`:

  /kaggle/input          -> folder unggah lokal (ds03)
  /kaggle/working        -> folder kerja lokal
  kandidat paket mpstick -> dist/mpstick-src

Kode sel tidak ditulis ulang: kalau ditulis ulang, yang diuji adalah tulisan
baru itu, bukan notebooknya. Setiap penggantian menyentuh tepat satu tempat
atau skrip berhenti.

Pemakaian:
  python implementation/09-kaggle/uji_lokal_pipeline.py --sesi 2      # cepat
  python implementation/09-kaggle/uji_lokal_pipeline.py               # 68 klip
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
NB = os.path.join(HERE, "00_pipeline_dataset03.ipynb")
UPLOAD = os.path.expanduser("~/.hermes/cache/scratch/kaggle_upload/ds03")
PAKET = os.path.join(PROJ, "dist", "mpstick-src")
WORK = os.path.expanduser("~/.hermes/cache/scratch/uji_pipeline")


def sel_kode(nb: dict) -> list[tuple[int, str]]:
    return [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"])
            if c["cell_type"] == "code"]


def ganti(s: str, lama: str, baru: str, nama: str, jumlah: int = 1) -> str:
    n = s.count(lama)
    if n != jumlah:
        raise SystemExit(f"[{nama}] {n} tempat (harus {jumlah}): {lama[:70]!r}")
    return s.replace(lama, baru)


def siapkan(src: str, n_sesi: int) -> str:
    if "# ============================== KONFIGURASI ==" in src and "VIDEOS_03" in src:
        # Satu penggantian cukup: OUTPUT_DIR/OUT_DIR diturunkan dari WORK lewat
        # os.path.join, jadi mengganti WORK memindahkan ketiganya sekaligus.
        src = ganti(src, 'WORK       = "/kaggle/working"',
                    f'WORK       = "{WORK}"', "WORK")
        # Batasi sesi kalau uji cepat diminta: potong daftar VIDEOS_03 dan
        # RUANGAN lewat kode, BUKAN dengan menyunting literal daftar itu.
        if n_sesi:
            src += f"\n\n# UJI CEPAT: batasi ke {n_sesi} sesi pertama\n"
            src += ("_sesi_urut = []\n"
                    "for _v in VIDEOS_03:\n"
                    "    if _v['location'] not in _sesi_urut:\n"
                    "        _sesi_urut.append(_v['location'])\n"
                    f"_pakai = set(_sesi_urut[:{n_sesi}])\n"
                    "VIDEOS_03 = [v for v in VIDEOS_03 if v['location'] in _pakai]\n"
                    "RUANGAN = {k: v for k, v in RUANGAN.items() if k in _pakai}\n"
                    # Sel diwarisi dari 01b membaca VIDEOS, bukan VIDEOS_03 --
                    # tanpa pengikatan ulang ini pemotongan tidak berpengaruh
                    # dan uji cepat tetap memotong 68 video.
                    "VIDEOS = VIDEOS_03\n"
                    "print(f\"UJI CEPAT: {len(VIDEOS_03)} klip, sesi {sorted(_pakai)}, \"\n"
                    "      f\"ruangan {sorted(set(RUANGAN.values()))}\")\n")
    # setup paket: kandidat pertama diarahkan ke dist lokal. HARUS sebelum
    # penggantian "/kaggle/input/" di bawah, karena penggantian itu juga
    # menyentuh kandidat paket dan membuat pencocokan di sini gagal.
    if "def _cari_paket" in src:
        src = ganti(src, 'for c in ("/kaggle/input/mpstick-src",',
                    'for c in ("%s",' % PAKET, "kandidat paket")
    # path_glob menunjuk /kaggle/input; di mesin ini tidak ada.
    src = src.replace('"/kaggle/input/', '"%s/' % UPLOAD)
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sesi", type=int, default=0,
                    help="batasi ke N sesi pertama (0 = semua 68 klip)")
    ap.add_argument("--dari", type=int, default=0,
                    help="mulai dari sel ke-N (untuk melanjutkan uji yang sudah lewat)")
    ap.add_argument("--simpan", action="store_true",
                    help="jangan hapus folder kerja (lanjutkan hasil sebelumnya)")
    a = ap.parse_args()

    if not os.path.isdir(UPLOAD):
        print(f"folder unggah tidak ada: {UPLOAD}")
        return 2
    if not os.path.isdir(PAKET):
        print(f"paket hasil siapkan_paket_kode.py tidak ada: {PAKET}")
        return 2

    if not a.simpan:
        shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "out"), exist_ok=True)

    nb = json.load(open(NB, encoding="utf-8"))
    g = {"__name__": "__main__",
         "display": lambda *x, **k: [print(v.to_string() if hasattr(v, "to_string") else v)
                                     for v in x]}

    # Notebook ini mengandalkan `plt.show()`; di luar IPython itu no-op dan
    # sudah ditangani matplotlib Agg.
    import matplotlib
    matplotlib.use("Agg")

    # --dari N melanjutkan tanpa mengulang sel 1..N-1. Caranya menyimpan namespace
    # antar-sel ke pickle, bukan mengulang tahap yang mahal (potong klip, 68 pose).
    #
    # Modul sengaja DIBUANG dari snapshot: modul tidak bisa di-pickle, dan yang
    # dibutuhkan sel lanjutan adalah nilai (POSE_CSV, MODE, feats, OUT_DIR), bukan
    # objek modulnya -- sel berikutnya mengimpor sendiri apa yang dipakainya.
    import pickle
    STATE = os.path.join(WORK, "_state.pkl")

    def _simpan(g: dict) -> None:
        import pickle as _pk
        import types
        # Modul dan fungsi/lambda lokal dibuang: keduanya tidak bisa di-pickle,
        # dan `display` di bawah dipasang ulang setiap kali skrip jalan.
        #
        # Nilai yang tetap gagal di-pickle dilewati satu per satu, bukan
        # menggagalkan seluruh snapshot: satu objek aneh (model torch yang
        # menyimpan lambda, misalnya) tidak boleh membuat lanjutan mustahil.
        aman = {}
        for k, v in g.items():
            if k.startswith("__") or isinstance(v, (types.ModuleType, types.FunctionType)):
                continue
            try:
                _pk.dumps(v, protocol=4)
            except Exception:
                continue
            aman[k] = v
        with open(STATE, "wb") as fh:
            pickle.dump(aman, fh, protocol=pickle.HIGHEST_PROTOCOL)

    if a.dari:
        # --dari melewati sel Tahap 0 yang menaruh paket di sys.path. Tanpa baris
        # ini unpickle gagal dengan ModuleNotFoundError: mpstick saat membaca
        # objek ClipFeatures/ClipSample dari snapshot.
        if PAKET not in sys.path:
            sys.path.insert(0, PAKET)
        if not os.path.isfile(STATE):
            print(f"tidak ada snapshot {STATE}; jalankan sekali tanpa --dari")
            return 2
        with open(STATE, "rb") as fh:
            g.update(pickle.load(fh))
        # Modul dibuang dari snapshot, padahal sel lanjutan memakainya tanpa
        # mengimpor ulang (di Kaggle, `os` dari sel awal masih ada di namespace).
        # Dipasang kembali di sini supaya keadaan namespace sama.
        import glob as _glob_mod
        import numpy as _np_mod
        import pandas as _pd_mod
        g.update({"os": os, "json": json, "glob": _glob_mod,
                  "_glob": _glob_mod, "np": _np_mod, "pd": _pd_mod})
        print(f"melanjutkan dari sel {a.dari}, snapshot: {len(g)} nama")

    t_total = time.time()
    for i, src in sel_kode(nb):
        if i < a.dari:
            continue
        s = siapkan(src, a.sesi)
        t0 = time.time()
        print(f"\n{'='*72}\nSEL {i} ({len(s)} karakter)\n{'='*72}", flush=True)
        try:
            exec(compile(s, f"<sel{i}>", "exec"), g)
        except SystemExit as exc:
            print(f"\n!! sel {i} SystemExit: {exc}", flush=True)
            raise
        except Exception as exc:
            print(f"\n!! sel {i} GAGAL: {type(exc).__name__}: {exc}", flush=True)
            raise
        print(f"-- sel {i} selesai dalam {time.time()-t0:.1f}s", flush=True)
        _simpan(g)

    print(f"\ntotal: {time.time()-t_total:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())