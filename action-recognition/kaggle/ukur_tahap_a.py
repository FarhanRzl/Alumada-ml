#!/usr/bin/env python3
"""Ukur waktu tiap sel Tahap A pada notebook 01c, tanpa memotong klip.

Kenapa skrip ini ada:
  A2 (panel judul), A3 (kandidat jeda), dan A4 (contact sheet) men-decode frame
  untuk SETIAP video. Ketiganya menetapkan `CARD_RUNS`, `PAUSES`, `MARK_COLORS`
  yang — pada dataset 40 klip ini — tidak dibaca oleh Tahap B maupun C, karena
  batas seri sudah ditetapkan di sel konfigurasi (satu segmen penuh per berkas).

  Klaim "mahal" harus berupa angka, bukan kesan. Skrip ini menjalankan
  cfg+helper+A1 lalu A2/A3/A4 dengan pengukur waktu per sel, dan TIDAK memotong
  klip (Tahap B dilewati) sehingga bisa diulang cepat.

Pakai:
    python ukur_tahap_a.py [--lewati-a234]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "01c_dataset_40klip.ipynb")
OUT = "/home/farharzl/.hermes/cache/scratch/ukur01c"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lewati-a234", action="store_true",
                    help="jalankan A1 saja, untuk membandingkan")
    args = ap.parse_args()

    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT, exist_ok=True)

    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)
    kode = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    nama = ["cfg", "helper", "A1", "A2", "A3", "A4", "B1", "B2", "C1", "C2", "C3"]

    g: dict = {"__name__": "__main__"}

    def _display(*a, **k):
        for x in a:
            print(x.to_string() if hasattr(x, "to_string") else x)

    g["display"] = _display

    batas = 3 if args.lewati_a234 else 6     # cfg, helper, A1 [, A2, A3, A4]
    hasil = {}
    for i in range(batas):
        s = kode[i]
        if 'OUTPUT_DIR = "/kaggle/working/output_batch"' in s:
            s = s.replace('OUTPUT_DIR = "/kaggle/working/output_batch"',
                          f'OUTPUT_DIR = "{OUT}"', 1)
        t0 = time.time()
        print(f"\n=== {nama[i]} mulai ===", flush=True)
        exec(compile(s, f"<{nama[i]}>", "exec"), g)
        dt = time.time() - t0
        hasil[nama[i]] = dt
        print(f"=== {nama[i]} selesai: {dt:.1f}s ===", flush=True)

    print("\n" + "=" * 60)
    print("WAKTU PER SEL")
    print("=" * 60)
    total = 0.0
    for k, v in hasil.items():
        print(f"  {k:8s} {v:8.1f}s")
        total += v
    print(f"  {'TOTAL':8s} {total:8.1f}s")
    if not args.lewati_a234:
        a234 = sum(v for k, v in hasil.items() if k in ("A2", "A3", "A4"))
        print(f"\n  A2+A3+A4 = {a234:.1f}s ({a234/total*100:.0f}% dari Tahap A)")
        siap = g.get("siap") or []
        print(f"  video diproses: {len(siap)}")
        if siap:
            print(f"  per video A2-A4: {a234/len(siap):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
