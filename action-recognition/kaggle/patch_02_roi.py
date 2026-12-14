#!/usr/bin/env python3
"""Setel `roi_enabled=False` di PoseConfig notebook 02, secara idempoten.

Kenapa skrip ini ada:
  Notebook 02 memakai default `roi_enabled=True` dari PoseConfig. Untuk footage
  drill ini default itu merugikan dan sudah terukur dua kali:
    - `mpstick/pose.py` (docstring roi_enabled): 58% frame hanya berhasil lewat
      recheck frame-penuh, dan frame-penuh memberi 0.0% koordinat di luar
      bingkai vs 0.0-0.8% pada ROI.
    - Uji lokal 26 Nov (2 klip, 3436 baris): 53% recheck, 86.1s -> 70.8s setelah
      ROI dimatikan, dengan pose_all.csv yang identik (3436 baris, 49 kolom,
      detection 1.000).
  ROI memotong tongkat karena bbox hanya mengurung tubuh, sedangkan tongkat
  adalah bagian dari sinyal yang dicari. Recheck juga membayar inferensi dua
  kali per frame.

  Runner lokal `uji_02_lokal.py` sebelumnya menambal nilai ini saat eksekusi,
  artinya notebook yang diunggah ke Kaggle TETAP memakai ROI. Nilai yang
  mengubah hasil harus ada di notebook, bukan di pembungkus uji.

Idempoten: dijalankan dua kali menghasilkan berkas identik. `--check` hanya
memeriksa tanpa menulis.

Pakai:
    python patch_02_roi.py [--check]
"""
from __future__ import annotations

import argparse
import ast
import json
import os

NB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "02_extract_pose_landmarks.ipynb")
BARIS = '    roi_enabled=False,   # bbox tubuh memotong tongkat; lihat patch_02_roi.py'
ANCHOR = '    roi_anchor="hips",'


def sel_pose(nb: dict) -> int:
    """Indeks sel yang memuat PoseConfig."""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and "PoseConfig(" in "".join(c["source"]):
            return i
    raise SystemExit("sel dengan PoseConfig tidak ditemukan")


def validasi(nb: dict) -> None:
    """Semua sel kode harus tetap bisa di-parse."""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        # baris %%magic / !shell dibuang; sisanya wajib Python sah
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

    idx = sel_pose(nb)
    asal = "".join(nb["cells"][idx]["source"])

    if "roi_enabled=" in asal:
        print(f"sel {idx}: roi_enabled SUDAH disetel — tidak ada yang ditulis")
        # tampilkan nilainya supaya terlihat, bukan diasumsikan
        for ln in asal.splitlines():
            if "roi_enabled" in ln:
                print("  ", ln.strip())
        return 0

    if ANCHOR not in asal:
        raise SystemExit(f"anchor {ANCHOR!r} tidak ada di sel {idx} — struktur berubah")

    baru = asal.replace(ANCHOR, ANCHOR + "\n" + BARIS, 1)
    if args.check:
        print(f"sel {idx}: AKAN ditambahi roi_enabled=False (mode --check, tidak menulis)")
        return 0

    nb["cells"][idx]["source"] = baru.splitlines(keepends=True)
    validasi(nb)

    with open(NB, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")

    print(f"sel {idx}: roi_enabled=False ditulis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
