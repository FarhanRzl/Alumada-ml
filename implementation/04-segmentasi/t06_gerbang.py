#!/usr/bin/env python3
"""T06 — gerbang kelayakan segmentasi (CI gate).

Kenapa ada: laporan sebelumnya meloloskan segmentasi memakai IoU MEDIAN antar
varian parameter, yang selalu 1.000 karena sebagian besar varian tidak
mengubah batas sama sekali. Yang menyembunyikan masalah adalah IoU **minimum**
per klip: series_02 turun ke 0,241 pada varian `smooth 0.20s`.

Gerbang ini memeriksa tiga hal, semuanya gagal keras:

  G-IOU   IoU segmen minimum per klip >= --iou-min (default 0,70),
          diukur terhadap batas manual, BUKAN antar-varian parameter.
  G-F1    F1@14f median terhadap batas manual >= --f1-min (default 0,90).
  G-JUMLAH pangsa klip yang jumlah segmennya sama dengan manual >= --sama-min
          (default 0,80). F1 tinggi dari puncak berlebih tidak lolos di sini.

Kenapa terhadap batas manual, bukan antar-varian: kesepakatan antar-varian
mengukur STABILITAS, bukan KEBENARAN. Detektor yang selalu salah di tempat
yang sama mendapat IoU 1,000.

Keluar dengan kode 1 bila ada gerbang gagal, supaya CI berhenti.

Pemakaian:
    python implementation/04-segmentasi/t06_gerbang.py --json hasil_t06.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from uji_batas_manual import (  # noqa: E402
    BATAS, FPS, MANIFEST, POSE_DEF, baca_batas, f1_batas, peta_pose,
)
from t03_pemulusan import halus_ma, pilih_puncak, sinyal_mentah  # noqa: E402

TAU = 14


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batas", default=BATAS)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--pose", default=POSE_DEF)
    ap.add_argument("--iou-min", type=float, default=0.70)
    ap.add_argument("--f1-min", type=float, default=0.90)
    ap.add_argument("--sama-min", type=float, default=0.80)
    ap.add_argument("--jarak-min-f", type=int, default=30)
    ap.add_argument("--ambang-rel", type=float, default=0.30)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    import pandas as pd

    by = baca_batas(a.batas)
    man = {r["clip"]: r for r in csv.DictReader(
        open(a.manifest, newline="", encoding="utf-8")) if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(a.pose)
    c2p, _amb, n_pos = peta_pose(pose, man)

    per_klip, f1s, ious, sama = [], [], [], 0
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        seri = man[clip]["series"]
        pfx = "s" + seri[-1]
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        v = halus_ma(sinyal_mentah(g), 5)
        pk = pilih_puncak(v, a.jarak_min_f, a.ambang_rel)
        nf = len(g)
        det = [0] + [int(x) for x in pk] + [nf]
        ref = [int(round(float(r["mulai_s"]) * FPS)) for r in rs[1:]]
        f1 = f1_batas(det[1:-1], ref, TAU)
        f1s.append(f1)
        cocok = (len(det) == len(ref) + 1)
        sama += cocok
        # IoU per segmen MANUAL terhadap segmen detektor terbaik (yang sama)
        miou = None
        mv = [r for r in rs if r["label"].startswith(pfx + "_g")]
        for r in mv:
            bx = int(round(float(r["mulai_s"]) * FPS))
            ex = int(round(float(r["selesai_s"]) * FPS))
            best = 0.0
            for x, z in zip(det, det[1:]):
                un = max(ex, z) - min(bx, x)
                if un > 0:
                    best = max(best, (min(ex, z) - max(bx, x)) / un)
            ious.append(best)
            miou = best if miou is None else min(miou, best)
        per_klip.append({"klip": clip, "n_ref": len(ref), "n_det": len(pk),
                         "f1_14f": round(f1, 3), "iou_min_klip": round(miou or 0.0, 3)})

    f1_med = float(np.median(f1s)) if f1s else 0.0
    iou_med = float(np.median(ious)) if ious else 0.0
    iou_worst = min((p["iou_min_klip"] for p in per_klip), default=0.0)
    worst_klip = min(per_klip, key=lambda p: p["iou_min_klip"])["klip"] if per_klip else "-"
    pangsa_sama = sama / max(1, len(per_klip))

    gerbang = [
        ("G-IOU", iou_worst, a.iou_min, "IoU segmen minimum per klip"),
        ("G-F1", f1_med, a.f1_min, "F1@14f median"),
        ("G-JUMLAH", pangsa_sama, a.sama_min, "pangsa klip jumlah segmen sama"),
    ]
    print("=" * 78)
    print("T06 — GERBANG KELAYAKAN SEGMENTASI (terhadap batas manual)")
    print("=" * 78)
    print("klip dievaluasi: %d   pose terpetakan: %d/%d" % (len(per_klip), n_pos, len(man)))
    print()
    gagal = []
    for nama, nilai, amb, ket in gerbang:
        lulus = nilai >= amb
        print("  %-10s %-34s %7.3f  >= %.3f  %s" %
              (nama, ket, nilai, amb, "LULUS" if lulus else "GAGAL"))
        if not lulus:
            gagal.append(nama)
    print()
    print("  konteks: IoU segmen median %.3f (median tinggi tidak menolong bila minimum"
          % iou_med)
    print("           %.3f di %s)." % (iou_worst, worst_klip))
    print("           jumlah detektor median %.1f vs manual %.1f"
          % (np.median([p["n_det"] for p in per_klip]),
             np.median([p["n_ref"] for p in per_klip])))
    print()
    if gagal:
        print("PUTUSAN: GAGAL (%s). Segmentasi otomatis BELUM boleh menjadi sumber"
              % ", ".join(gagal))
        print("         segmen penilaian. Jalur yang sah: editor batas manual (T05).")
    else:
        print("PUTUSAN: LULUS. Segmentasi otomatis boleh dipakai, tetapi hasilnya tetap")
        print("         harus dapat dikoreksi di editor batas (T05).")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"putusan": "GAGAL" if gagal else "LULUS",
                       "gagal": gagal,
                       "gerbang": {n: {"nilai": round(v, 3), "ambang": amb, "keterangan": k}
                                   for n, v, amb, k in gerbang},
                       "iou_segmen_median": round(iou_med, 3),
                       "iou_min_terburuk": {"klip": worst_klip, "nilai": round(iou_worst, 3)},
                       "klip": per_klip}, f, indent=2, ensure_ascii=False)
        print("\nJSON:", a.json)
    return 1 if gagal else 0


if __name__ == "__main__":
    sys.exit(main())
