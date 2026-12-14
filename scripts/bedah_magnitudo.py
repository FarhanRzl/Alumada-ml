#!/usr/bin/env python3
"""Cari PENYEBAB magnitudo body_xy 2.94 torso, bukan labeli "beda versi".

`body_scale_ex` menormalkan koordinat dengan panjang torso per frame, lalu
memberi LANTAI: `TORSO_FLOOR_FRAC = 0.8 x median klip`. Frame yang panjang
torsonya di bawah lantai dipaksa ke lantai. Kalau banyak frame jatuh ke lantai
(misalnya torso mengecil karena jarak kamera jauh atau deteksi bahu-pinggul
gagal), skala mengecil dan koordinat ternormalisasi MEMBESAR.

Jadi hipotesis yang bisa diuji, bukan dikarang:
  magnitudo tinggi ~ klip yang punya banyak frame torso-dilantai (n_torso_floored)

Skrip ini melaporkan per klip: maks |body_xy|, n_torso_floored, porsi frame
pinggul terdeteksi, median torso px. Kalau klip bermagnitudo tertinggi memang
didominasi frame terlantai, penyebabnya skala -- dan perbaikannya pun jelas.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

from mpstick import schema                                     # noqa: E402
from mpstick.features import build_clip_features, load_clip  # noqa: E402

POSE = "/home/farharzl/kaggle-upload/Output/pose_all (3).csv"
MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
BATAS = 5.0


def main() -> int:
    labels = {}
    with open(MAN, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            labels[str(r["clip"]).replace(".mp4", "")] = str(r["label"])

    per: dict[str, list[dict]] = defaultdict(list)
    with open(POSE, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            per[r["clip"]].append(r)
    for rows in per.values():
        rows.sort(key=lambda r: int(r["frame"]))

    klip = sorted(set(labels) & set(per))
    baris = []
    for i, c in enumerate(klip):
        cf = load_clip(c, i, per[c], None, fps=30.0)
        f = build_clip_features(cf, smooth_window=5, gap_fill=10, despike=True)
        xy = np.asarray(f.blocks["body_xy"], dtype=np.float64)
        maks = float(np.nanmax(np.abs(xy)))
        rep = f.report
        baris.append({
            "clip": c, "label": labels[c],
            "maks_torso": round(maks, 3),
            "frames": rep.get("frames"),
            "torso_dilantai": rep.get("frames_torso_floored"),
            "pinggul": rep.get("frames_with_hip_scale"),
            "bahu": rep.get("frames_with_shoulder_scale"),
        })

    baris.sort(key=lambda r: -r["maks_torso"])
    semua = np.array([r["maks_torso"] for r in baris])
    print(f"{len(klip)} klip | body_xy maks: "
          f"median {np.median(semua):.2f} | p90 {np.percentile(semua, 90):.2f} "
          f"| tertinggi {semua.max():.2f} torso (batas {BATAS})\n")

    print(f"{'clip':26} {'maks':>6} {'torso':>6} {'lantai':>7} "
          f"{'pinggul':>8} {'bahu':>6}")
    print("-" * 66)
    for r in baris[:12]:
        print(f"{r['clip'][:26]:26} {r['maks_torso']:>6.2f} {r['frames']:>6} "
              f"{r['torso_dilantai']:>7} {r['pinggul']:>8} {r['bahu']:>6}")

    # korelasi: apakah magnitudo tinggi memang didorong frame terlantai?
    m = np.array([r["maks_torso"] for r in baris])
    l = np.array([r["torso_dilantai"] or 0 for r in baris], dtype=float)
    p = np.array([r["pinggul"] or 0 for r in baris], dtype=float)
    fr = np.array([r["frames"] or 1 for r in baris], dtype=float)
    print(f"\nkorelasi magnitudo vs porsi torso-dilantai : "
          f"{np.corrcoef(m, l/fr)[0,1]:+.2f}")
    print(f"korelasi magnitudo vs porsi pinggul hilang: "
          f"{np.corrcoef(m, 1-p/fr)[0,1]:+.2f}")

    total_lantai = int(l.sum())
    total_frame = int(fr.sum())
    print(f"\ntotal frame {total_frame}, frame torso-dilantai {total_lantai} "
          f"({100*total_lantai/total_frame:.2f}%)")

    print("\nPEMBACAAN")
    print("-" * 66)
    if np.corrcoef(m, l/fr)[0, 1] > 0.4:
        print("  Magnitudo tinggi memang dibawa klip dengan banyak frame")
        print("  torso-dilantai. Ini soal SKALA, bukan 'beda versi MediaPipe':")
        print("  torso mengecil (kamera jauh / bahu-pinggul gagal) -> lantai")
        print("  skala aktif -> koordinat ternormalisasi membesar.")
        print("  Tindakan: naikkan TORSO_FLOOR_FRAC, atau tolak klip yang porsi")
        print("  frame-terlantainya tinggi. Batas 5.0 torso tetap aman.")
    else:
        print("  Magnitudo tinggi TIDAK dijelaskan frame torso-dilantai.")
        print("  Perlu periksa landmark yang lompat antar-frame (despike).")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "hasil_magnitudo.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"n_klip": len(klip), "batas_torso": BATAS,
                   "median": round(float(np.median(semua)), 3),
                   "maks": round(float(semua.max()), 3),
                   "total_frame": total_frame,
                   "total_torso_dilantai": total_lantai,
                   "korelasi_lantai": round(float(np.corrcoef(m, l/fr)[0, 1]), 3),
                   "per_klip": baris}, fh, indent=2, ensure_ascii=False)
    print(f"\nditulis: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())