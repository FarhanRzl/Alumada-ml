#!/usr/bin/env python3
"""Tambah kolom `rot` + peringatan orientasi di tabel A1 notebook 01c.

Kenapa skrip ini ada:
  Output A1 di Kaggle (run 40 klip) menampilkan lokasi 3 seri 1..3 sebagai
  `1024x576` — TAMPAK landscape — padahal ketiganya punya display-matrix
  rotation=-90 dan klip hasilnya benar 576x1024 (potret). A1 membaca
  info.width/info.height dari stream MENTAH, sedangkan ffmpeg menerapkan
  autorotate saat memotong.

  Tanpa kolom rot, mudah salah baca: "ada 3 klip landscape di lokasi 3, datanya
  campur arah" — padahal tidak. Guard orientasi (stage8) hanya memeriksa
  display-matrix, jadi tabel A1 adalah satu-satunya tempat salah baca ini bisa
  terjadi.

  Perubahan: satu kolom `rot` pada tabel + satu baris ringkasan orientasi.
  Idempoten, `--check` untuk memeriksa. PENTING: jalankan ini SETELAH
  build_01c.py, karena generator menulis ulang sel A1 dari 01b.

Pakai:
    python patch_01c_rotasi.py [--check]
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "01c_dataset_40klip.ipynb")

LAMA_BARIS = (
    '    print("%-4d %-20s %8.2fs %8.3f %11s  %6d  %s"\n'
    '          % (i + 1, v["name"], info.duration, info.fps,\n'
    '             "%dx%d" % (info.width, info.height),\n'
    '             len(v.get("segments") or []), cara))')

BARU_BARIS = (
    '    _rot = getattr(info, "rotation", 0) or 0\n'
    '    _tanda = ("" if _rot == 0\n'
    '              else "  <- POTRET (belum diputar)" if _rot in (-90, 90)\n'
    '              else "  <- rotasi %d" % _rot)\n'
    '    print("%-4d %-20s %8.2fs %8.3f %11s %4d  %6d  %s%s"\n'
    '          % (i + 1, v["name"], info.duration, info.fps,\n'
    '             "%dx%d" % (info.width, info.height), _rot,\n'
    '             len(v.get("segments") or []), cara, _tanda))')

LAMA_JUDUL = (
    'print("\\n%-4s %-20s %9s %8s %11s  %6s  %s"\n'
    '      % ("#", "nama", "durasi", "fps", "resolusi", "segmen", "cara"))')

BARU_JUDUL = (
    'print("\\n%-4s %-20s %9s %8s %11s %4s %6s  %s"\n'
    '      % ("#", "nama", "durasi", "fps", "resolusi", "rot",\n'
    '         "segmen", "cara"))')

LAMA_RINGKAS = 'print("\\n%d/%d video terbaca" % (len(siap), len(VIDEOS)))'

BARU_RINGKAS = (
    'print("\\n%d/%d video terbaca" % (len(siap), len(VIDEOS)))\n'
    '_potret = [v["name"] for v in siap\n'
    '           if (getattr(INFO[v["name"]], "rotation", 0) or 0) in (-90, 90)]\n'
    'print("orientasi: %d video bertanda rotasi (potret belum diputar). "\n'
    '      "ffmpeg MENERAPKANnya saat memotong." % len(_potret))\n'
    'if _potret:\n'
    '    print("  %s" % ", ".join(_potret))')

CATATAN = (
    "# ============ A1: resolusi path & baca properti ============\n"
    "# Kolom `rot` = display-matrix dari stream, NILAI ABSOLUT (probe() memakai\n"
    "# abs()). Resolusi yang ditampilkan adalah nilai MENTAH: 1024x576 + rot=90\n"
    "# = video POTRET yang belum diputar. ffmpeg menerapkan autorotate saat\n"
    "# memotong, jadi klipnya 576x1024.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)

    sel = next((i for i, c in enumerate(nb["cells"])
                if c["cell_type"] == "code"
                and "A1: resolusi path" in "".join(c["source"])), None)
    if sel is None:
        raise SystemExit("sel A1 tidak ditemukan")

    src = "".join(nb["cells"][sel]["source"])

    if '"rot",\n' in src or '_tanda = ' in src:
        print("sudah dipatch (kolom rot ada) — tidak ada perubahan")
        return 0

    for lama, baru, nama in ((LAMA_JUDUL, BARU_JUDUL, "judul tabel"),
                             (LAMA_BARIS, BARU_BARIS, "baris tabel"),
                             (LAMA_RINGKAS, BARU_RINGKAS, "ringkasan")):
        n = src.count(lama)
        if n != 1:
            raise SystemExit(f"pola {nama} muncul {n}x, diharapkan 1x — "
                             "notebook berubah, perbarui skrip")
        src = src.replace(lama, baru, 1)

    src = src.replace("# ============ A1: resolusi path & baca properti ============",
                      CATATAN, 1)

    if args.check:
        print(f"--check: pola cocok, sel A1 (indeks {sel}) siap dipatch")
        return 0

    nb["cells"][sel]["source"] = src.splitlines(keepends=True)
    with open(NB, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"dipatch: sel A1 (indeks {sel}), {len(src)} char")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
