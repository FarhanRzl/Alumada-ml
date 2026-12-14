#!/usr/bin/env python3
"""Apakah magnitudo puncak body_xy berasal dari frame UJUNG klip?

Temuan pada `series_52`: maksimum 2.94 torso terjadi di frame 593 dari 600
(tujuh frame terakhir), dan landmark penyumbangnya `left_wrist` dengan y = 2.94
-- artinya pergelangan tangan terukur 2.94 panjang torso DI BAWAH pinggul.
Itu bukan gerakan; itu landmark yang lepas di ekor klip.

Kalau pola ini umum, maka "magnitudo 2.94 vs 2.39" bukan perbedaan mutu
deteksi antar-mesin, melainkan SELISIH LETAK SATU GLITCH di beberapa frame
ujung. Dan itu berarti tidak ada yang perlu diperbaiki pada pipeline --
hanya perlu dipastikan gerbang 5.0 torso tetap jauh di atas angka ini.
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
from mpstick.features import build_clip_features, load_clip    # noqa: E402

POSE = "/home/farharzl/kaggle-upload/Output/pose_all (3).csv"
MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
EKOR = 10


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

    baris = []
    for i, c in enumerate(sorted(set(labels) & set(per))):
        f = build_clip_features(load_clip(c, i, per[c], None, fps=30.0),
                                smooth_window=5, gap_fill=10, despike=True)
        xy = np.asarray(f.blocks["body_xy"], dtype=float)
        mag = np.nanmax(np.abs(xy), axis=1)          # (T,)
        T = len(mag)
        puncak = int(np.nanargmax(mag))
        di_ekor = puncak >= T - EKOR or puncak < EKOR
        row = xy[puncak].reshape(len(schema.BODY_POINTS), 2)
        j = int(np.nanargmax(np.abs(row)))
        baris.append({
            "clip": c, "frames": T,
            "maks": round(float(mag.max()), 3),
            "puncak_frame": puncak,
            "dari_ekor": bool(di_ekor),
            "landmark": schema.BODY_POINTS[j // 2],
            "frame_di_atas_2_4": int((mag > 2.4).sum()),
        })

    baris.sort(key=lambda r: -r["maks"])
    n_ekor = sum(1 for r in baris if r["dari_ekor"])
    print(f"{len(baris)} klip | puncak magnitudo berada di {EKOR} frame "
          f"ujung: {n_ekor}/{len(baris)} ({100*n_ekor/len(baris):.0f}%)\n")
    print(f"{'clip':26} {'maks':>6} {'frame':>6} {'dari ekor':>10} "
          f"{'landmark':>14} {'>2.4':>5}")
    print("-" * 72)
    for r in baris[:15]:
        print(f"{r['clip'][:26]:26} {r['maks']:>6.2f} "
              f"{r['puncak_frame']:>3}/{r['frames']:<3} "
              f"{'ya' if r['dari_ekor'] else 'tidak':>10} "
              f"{r['landmark']:>14} {r['frame_di_atas_2_4']:>5}")

    maks_semua = max(r["maks"] for r in baris)
    frame_tinggi = sum(1 for r in baris if r["frame_di_atas_2_4"] > 0)
    total_atas = sum(r["frame_di_atas_2_4"] for r in baris)
    print(f"\nmaksimum global {maks_semua:.2f} torso (batas 5.0)")
    print(f"klip yang punya frame >2.4 torso: {frame_tinggi}/{len(baris)}")
    print(f"total frame >2.4 torso: {total_atas} "
          f"dari {sum(r['frames'] for r in baris)} "
          f"({100*total_atas/max(sum(r['frames'] for r in baris),1):.3f}%)")

    print("\nPEMBACAAN")
    print("-" * 72)
    if n_ekor > 0.6 * len(baris):
        print("  Puncak magnitudo memang duduk di frame ujung klip: ini glitch")
        print("  landmark di batas potongan, bukan gerakan dan bukan beda versi.")
        print(f"  Jarak ke gerbang 5.0 torso masih {5.0/maks_semua:.1f}x lipat,")
        print("  jadi tidak ada yang perlu diperbaiki pada pipeline.")
    else:
        print("  Puncak tersebar, bukan khusus frame ujung. Periksa landmark")
        print("  yang benar-benar bergerak liar di tengah klip.")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "hasil_puncak_ekor.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"n_klip": len(baris), "ekor_frame": EKOR,
                   "puncak_di_ekor": n_ekor, "maks_global": maks_semua,
                   "batas": 5.0, "klip_frame_di_atas_2_4": frame_tinggi,
                   "total_frame_di_atas_2_4": total_atas, "per_klip": baris},
                  fh, indent=2, ensure_ascii=False)
    print(f"\nditulis: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())