#!/usr/bin/env python3
"""Ganti `_cari_dir_clip()` di notebook 02 agar memilih folder klip TERBANYAK.

Kenapa skrip ini ada:
  Versi lama mengambil kandidat PERTAMA yang cocok menurut urutan abjad:

      for pat in _KANDIDAT_CLIP:
          for d in sorted(_glob.glob(pat)):
              if _glob.glob(...): return d

  Di Kaggle, dataset lama dan baru bisa ter-mount bersamaan. Kalau yang lama
  berisi 12 klip dan yang baru 40, urutan abjad menentukan pemenangnya — dan
  notebook lanjut memproses 12 klip tanpa satu pun peringatan. Angka akhirnya
  milik data yang salah, sedangkan seluruh laporan menyebut "40 klip".

  Versi baru: hitung klip setiap kandidat, ambil yang terbanyak, dan GAGAL bila
  ada dua kandidat dengan jumlah sama. Ambigu harus berisik, bukan diam.

Idempoten; `--check` hanya memeriksa.

Pakai:
    python patch_02_dir_klip.py [--check]
"""
from __future__ import annotations

import argparse
import ast
import json
import os

NB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "02_extract_pose_landmarks.ipynb")

LAMA = '''def _cari_dir_clip():
    """Folder clips pertama yang berisi minimal satu seri_*.mp4."""
    for pat in _KANDIDAT_CLIP:
        for d in sorted(_glob.glob(pat)):
            if _glob.glob(os.path.join(d, "series_*.mp4")):
                return d
    return _KANDIDAT_CLIP[0]'''

BARU = '''def _cari_dir_clip():
    """Folder clips dengan klip TERBANYAK; gagal bila ambigu.

    Versi lama mengambil kandidat pertama menurut urutan abjad. Di Kaggle,
    dataset lama (mis. 12 klip) bisa ter-mount bersama dataset baru (40 klip);
    urutan abjad lalu menentukan mana yang dipakai, dan notebook memproses
    jumlah yang salah tanpa peringatan. Karena itu: hitung semua kandidat,
    pilih yang terbanyak, dan berhenti bila ada seri.
    """
    _hit = {}
    for pat in _KANDIDAT_CLIP:
        for d in _glob.glob(pat):
            if not os.path.isdir(d):
                continue
            n = len(_glob.glob(os.path.join(d, "series_*.mp4")))
            if n:
                _hit[d] = n
    if not _hit:
        return _KANDIDAT_CLIP[0]
    _urut = sorted(_hit.items(), key=lambda kv: (-kv[1], kv[0]))
    print("kandidat folder klip:")
    for d, n in _urut[:6]:
        print(f"  {n:3d} klip  {d}")
    _n_teratas = _urut[0][1]
    _seri = [d for d, n in _urut if n == _n_teratas]
    if len(_seri) > 1:
        raise SystemExit(
            "\\nAMBIGU: lebih dari satu folder punya " + str(_n_teratas) +
            " klip:\\n  " + "\\n  ".join(_seri) +
            "\\nHapus salah satu input, atau setel CLIP_DIR manual.")
    return _seri[0]'''


def cari_sel(nb: dict) -> int:
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and "def _cari_dir_clip" in "".join(c["source"]):
            return i
    raise SystemExit("sel dengan _cari_dir_clip tidak ditemukan")


def validasi(nb: dict) -> None:
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        bersih = "\n".join(ln for ln in src.splitlines()
                           if not ln.startswith(("%", "!")))
        try:
            ast.parse(bersih)
        except SyntaxError as exc:
            raise SystemExit(f"sel {i} tidak sah: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)
    idx = cari_sel(nb)
    asal = "".join(nb["cells"][idx]["source"])

    if "kandidat yang terbanyak" in asal or "klip TERBANYAK" in asal:
        print(f"sel {idx}: _cari_dir_clip SUDAH versi baru — tidak ada yang ditulis")
        return 0
    if LAMA not in asal:
        raise SystemExit(
            f"bentuk _cari_dir_clip di sel {idx} tidak dikenal — periksa manual")

    baru = asal.replace(LAMA, BARU, 1)
    if args.check:
        print(f"sel {idx}: AKAN diganti ke versi 'terbanyak' (--check)")
        return 0

    nb["cells"][idx]["source"] = baru.splitlines(keepends=True)
    validasi(nb)
    with open(NB, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"sel {idx}: _cari_dir_clip diganti ke versi 'terbanyak'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
