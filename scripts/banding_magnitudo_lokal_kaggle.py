#!/usr/bin/env python3
"""Bandingkan magnitudo body_xy LOKAL vs KAGGLE pada klip yang sama.

Membuktikan atau membatalkan klaim "2.94 vs 2.39 = beda versi MediaPipe".
Kalau selisih itu benar-benar soal VERSI, ia harus muncul sebagai pergeseran
SISTEMATIS di banyak frame. Kalau selisihnya datang dari segelintir frame,
itu glitch landmark, dan versi tidak ada urusannya.

Kedua pose_all memakai clip id `series_01..series_68` yang sama, jadi bisa
dibandingkan langsung per frame.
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

from mpstick.features import build_clip_features, load_clip    # noqa: E402

KAG = "/home/farharzl/kaggle-upload/Output/pose_all (3).csv"
LOK = os.path.expanduser("~/.hermes/cache/scratch/uji_pipeline/out/pose_all.csv")


def muat(path):
    per: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            per[r["clip"]].append(r)
    for rows in per.values():
        rows.sort(key=lambda r: int(r["frame"]))
    return per


def maks(per):
    out = {}
    for c in per:
        f = build_clip_features(load_clip(c, 0, per[c], None, fps=30.0),
                                smooth_window=5, gap_fill=10, despike=True)
        xy = np.asarray(f.blocks["body_xy"], dtype=float)
        out[c] = np.nanmax(np.abs(xy), axis=1)     # (T,)
    return out


def main() -> int:
    if not os.path.isfile(LOK):
        print(f"pose lokal tidak ada: {LOK}", file=sys.stderr)
        return 2
    A, B = maks(muat(KAG)), maks(muat(LOK))
    klip = sorted(set(A) & set(B))
    print(f"{len(klip)} klip dibandingkan (Kaggle vs lokal)\n")

    baris = []
    for c in klip:
        a, b = A[c], B[c]
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        baris.append({
            "clip": c, "frames": n,
            "maks_kaggle": round(float(a.max()), 3),
            "maks_lokal": round(float(b.max()), 3),
            "selisih_maks": round(float(a.max() - b.max()), 3),
            "median_selisih": round(float(np.median(a - b)), 4),
            "p95_selisih": round(float(np.percentile(np.abs(a - b), 95)), 4),
        })
    baris.sort(key=lambda r: -abs(r["selisih_maks"]))

    print(f"{'clip':14} {'maks K':>7} {'maks L':>7} {'selisih':>8} "
          f"{'median':>8} {'p95 |d|':>8}")
    print("-" * 58)
    for r in baris[:12]:
        print(f"{r['clip']:14} {r['maks_kaggle']:>7.2f} {r['maks_lokal']:>7.2f} "
              f"{r['selisih_maks']:>+8.2f} {r['median_selisih']:>+8.3f} "
              f"{r['p95_selisih']:>8.3f}")

    gk = max(r["maks_kaggle"] for r in baris)
    gl = max(r["maks_lokal"] for r in baris)
    med = float(np.median([r["median_selisih"] for r in baris]))
    p95 = float(np.median([r["p95_selisih"] for r in baris]))
    print(f"\nglobal: Kaggle {gk:.2f} | lokal {gl:.2f}")
    print(f"median selisih per frame (semua klip): {med:+.3f} torso")
    print(f"p95 |selisih| per frame           : {p95:.3f} torso")

    print("\nPEMBACAAN")
    print("-" * 58)
    if abs(med) < 0.05 and p95 < 0.25:
        print("  Kedua mesin SEPAKAT di hampir semua frame (median mendekati 0,")
        print("  p95 kecil). Selisih puncak bukan perbedaan versi MediaPipe,")
        print("  melainkan satu-dua frame glitch yang berbeda di tiap mesin.")
        print("  Tidak ada yang perlu diperbaiki: keduanya jauh di bawah 5.0.")
    else:
        print("  Ada pergeseran SISTEMATIS antar mesin. Periksa versi MediaPipe")
        print("  dan resolusi masukan sebelum menyalahkan frame glitch.")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "hasil_banding_magnitudo.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"n_klip": len(klip), "maks_kaggle": gk, "maks_lokal": gl,
                   "median_selisih": med, "p95_selisih": p95,
                   "per_klip": baris}, fh, indent=2, ensure_ascii=False)
    print(f"\nditulis: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())