#!/usr/bin/env python3
"""Susun paket kode untuk diunggah sebagai Kaggle Dataset.

Kenapa perlu: notebook 02/03/04/05/06 dulu mencoba `git clone` repo GitHub
kalau paket `mpstick` tidak ditemukan. Repo itu BELUM di-push, jadi clone
selalu exit 128, dan karena `check=True` notebook mati dengan CalledProcessError
mentah. Paket ini menggantikan jalur git sepenuhnya.

Struktur hasil (sengaja datar, tanpa `action-recognition/` bersarang):

    dist/mpstick-src/
        mpstick/            <- paket, ~240 KB tanpa __pycache__
        arn/                <- paket, ~140 KB
        pyproject.toml
        VERSI.txt           <- sidik isi, untuk memastikan dataset yang
                               ter-attach adalah versi yang benar

Pemakaian:
    python action-recognition/kaggle/siapkan_paket_kode.py
    -> unggah folder dist/mpstick-src/ sebagai Kaggle Dataset (zip boleh)

Notebook mencari `/kaggle/input/**/mpstick`, dan folder ini memenuhi itu
di kedalaman berapa pun.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AR = os.path.join(PROJ, "action-recognition")
DST = os.path.join(PROJ, "dist", "mpstick-src")
PAKET = ("mpstick", "arn")


def sidik(folder: str) -> str:
    """SHA-256 gabungan semua .py, urut nama. Isi berubah -> sidik berubah."""
    h = hashlib.sha256()
    for dirpath, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, folder)
            h.update(rel.encode())
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def main() -> int:
    if not os.path.isdir(AR):
        raise SystemExit(f"tidak ada folder {AR}")

    if os.path.isdir(DST):
        shutil.rmtree(DST)
    os.makedirs(DST)

    total = 0
    for nama in PAKET:
        src = os.path.join(AR, nama)
        if not os.path.isdir(src):
            raise SystemExit(f"paket {nama} tidak ada di {AR}")
        dst = os.path.join(DST, nama)
        shutil.copytree(src, dst,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        n = sum(1 for r, _d, f in os.walk(dst) for x in f if x.endswith(".py"))
        total += n
        print(f"  {nama:8} {n:3d} berkas .py  sidik {sidik(dst)[:12]}")

    pyproj = os.path.join(AR, "pyproject.toml")
    if os.path.exists(pyproj):
        shutil.copy2(pyproj, os.path.join(DST, "pyproject.toml"))

    # versi paket dibaca dari __init__ supaya VERSI.txt tidak pernah bohong
    versi = []
    for nama in PAKET:
        p = os.path.join(DST, nama, "__init__.py")
        v = "?"
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip().startswith("__version__"):
                    v = ln.split("=", 1)[1].strip().strip('"\'')
                    break
        versi.append(f"{nama} {v}")

    verdir = os.path.join(DST, "VERSI.txt")
    with open(verdir, "w", encoding="utf-8") as f:
        f.write("\n".join(versi) + "\n")
        f.write(f"sidik_gabungan {sidik(os.path.join(AR, 'mpstick'))[:16]}\n")
        f.write(f"jumlah_py {total}\n")
        f.write("\nBerkas ini ditulis siapkan_paket_kode.py.\n")
        f.write("Kalau isi paket berubah, unggah ULANG dataset-nya -- kalau\n")
        f.write("tidak, Kaggle tetap memakai versi lama dan hasilnya tidak bisa\n")
        f.write("dibandingkan.\n")

    # uji mandiri: paket harus bisa diimpor dari folder hasil
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, %r);"
                        "import mpstick, arn;"
                        "print('import OK', mpstick.__version__, arn.__version__)"
                        % DST],
                       capture_output=True, text=True, cwd=PROJ)
    print("\nuji impor:", (r.stdout or r.stderr).strip()[:200])
    if r.returncode != 0:
        raise SystemExit("paket hasil TIDAK bisa diimpor -- periksa sebelum unggah")

    ukuran = sum(os.path.getsize(os.path.join(dr, f))
                 for dr, _d, fs in os.walk(DST) for f in fs)
    print(f"\npaket siap: {DST}")
    print(f"  {total} berkas .py, {ukuran/1024:.0f} KB")
    print(f"  isi: {sorted(os.listdir(DST))}")
    print("\nlangkah unggah:")
    print("  1. zip folder ini:  cd dist && zip -r mpstick-src.zip mpstick-src/")
    print("  2. kaggle.com/datasets -> New Dataset -> upload zip")
    print("  3. Add Input di tiap notebook -> pilih dataset itu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
