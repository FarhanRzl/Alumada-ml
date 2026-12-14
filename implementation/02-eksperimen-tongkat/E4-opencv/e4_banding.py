#!/usr/bin/env python3
"""E4 — kesepakatan antar metode dan kestabilan sudut, dari CSV per frame.

Kenapa ini ada padahal bukan pengganti MAE:

Tidak ada anotasi sudut di repo, jadi galat sebenarnya tidak bisa dihitung.
Tetapi dua hal masih bisa diukur dari data yang ada, dan keduanya membatasi
mutu sudut tanpa anotasi:

1. **Kesepakatan antar metode.** Pada frame di mana Hough dan dark-stick
   sama-sama mendeteksi, selisih sudutnya adalah batas atas galat salah satu
   dari keduanya: kalau selisihnya 39 derajat, paling sedikit satu dari dua
   angka itu salah >= 19.5 derajat. Ini TIDAK membuktikan mana yang benar, dan
   dua metode bisa sama-sama salah dengan cara yang sama — keterbatasan itu
   ditulis di keluaran, bukan disembunyikan.

2. **Kestabilan antar frame.** Median selisih sudut frame bertetangga
   (0.167 s pada stride 5). Detektor bisa sangat stabil dan tetap salah; angka
   ini menunjukkan derau, bukan akurasi.

Keluaran: hasil/E4_kesepakatan.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HASIL = os.path.join(HERE, "hasil")


def selisih(a, b):
    s = abs(a - b) % 180.0
    return min(s, 180.0 - s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HASIL, "E4_kondisi_per_frame.csv"))
    ap.add_argument("--out", default=HASIL)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))

    def f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    pasangan = []
    for r in rows:
        ha, da = f(r.get("hough_angle")), f(r.get("dark_angle"))
        if ha is not None and da is not None:
            pasangan.append((r["klip"], int(r["frame"]), ha, da, selisih(ha, da)))
    d = np.array([p[4] for p in pasangan], float)

    kesepakatan = {
        "n_frame_dua_metode": len(pasangan),
        "selisih_sudut_deg": {
            "median": round(float(np.median(d)), 2),
            "p25": round(float(np.percentile(d, 25)), 2),
            "p75": round(float(np.percentile(d, 75)), 2),
            "p90": round(float(np.percentile(d, 90)), 2),
            "fraksi_dalam_10deg": round(float((d <= 10).mean()), 4),
            "fraksi_dalam_15deg": round(float((d <= 15).mean()), 4),
            "fraksi_di_luar_45deg": round(float((d > 45).mean()), 4),
        },
        "batas_bawah_galat_salah_satu_deg": round(float(np.median(d)) / 2, 2),
        "cara_baca": (
            "Selisih dua metode adalah batas bawah galat MINIMAL SALAH SATU dari "
            "keduanya. Kalau selisih median 39 derajat, satu dari dua angka itu "
            "meleset >= 19.5 derajat dari yang lain, dan keduanya tidak bisa "
            "sama-sama benar. Ini bukan MAE: tidak ada acuan. Dua metode juga "
            "bisa sama-sama salah dengan cara sama (mis. keduanya mengambil "
            "tepi yang sama dari bayangan), sehingga kesepakatan tinggi bukan "
            "bukti akurasi."
        ),
        "contoh_pasangan": [
            {"klip": p[0], "frame": p[1], "hough_deg": round(p[2], 2),
             "dark_deg": round(p[3], 2), "selisih_deg": round(p[4], 2)}
            for p in sorted(pasangan, key=lambda x: -x[4])[:5]
        ],
    }

    stabilitas = {}
    for metode, kol in (("hough", "hough_angle"), ("dark", "dark_angle")):
        per = {}
        for r in rows:
            v = f(r.get(kol))
            if v is None:
                continue
            per.setdefault(r["klip"], []).append((int(r["frame"]), v))
        med = []
        for k, v in per.items():
            v.sort()
            dl = [selisih(b[1], a_[1]) for a_, b in zip(v, v[1:])]
            if dl:
                med.append(float(np.median(dl)))
        stabilitas[metode] = {
            "n_klip": len(med),
            "delta_median_per_klip": round(float(np.median(med)), 2) if med else None,
            "delta_iqr_per_klip": [round(float(np.percentile(med, 25)), 2),
                                   round(float(np.percentile(med, 75)), 2)] if med else None,
            "n_klip_delta_gt30deg": int(sum(1 for m in med if m > 30)),
            "catatan": "konsistensi antar frame (0.167 s), bukan akurasi",
        }

    doc = {
        "kesepakatan_antar_metode": kesepakatan,
        "kestabilan_antar_frame": stabilitas,
        "sumber": os.path.relpath(a.csv, ROOT),
    }
    with open(os.path.join(a.out, "E4_kesepakatan.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)

    k = kesepakatan["selisih_sudut_deg"]
    print(f"frame dua metode sama-sama deteksi: {kesepakatan['n_frame_dua_metode']}")
    print(f"selisih sudut median {k['median']} deg  IQR {k['p25']}-{k['p75']}  "
          f"<=15deg {k['fraksi_dalam_15deg']:.1%}  >45deg {k['fraksi_di_luar_45deg']:.1%}")
    for m, s in stabilitas.items():
        print(f"{m:6s} delta median {s['delta_median_per_klip']} deg  "
              f"klip>30deg {s['n_klip_delta_gt30deg']}/{s['n_klip']}")


if __name__ == "__main__":
    main()
