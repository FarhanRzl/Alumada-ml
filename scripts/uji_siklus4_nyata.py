#!/usr/bin/env python3
"""UJI KEPUTUSAN: apakah siklus 1-2-3-4 benar-benar ada di dalam klip?

Pengukuran sebelumnya (kecepatan, autokorelasi) hanya melihat IRAMA. Itu tidak
cukup: irama bisa ada tanpa siklus berlabel. Uji ini melihat ISI gerakannya.

Logika: kalau klip berisi pengulangan siklus [g1 g2 g3 g4][g1 g2 g3 g4]...,
maka segmen ke-i dan ke-(i+4) adalah GERAKAN YANG SAMA. Fiturnya harus lebih
mirip daripada segmen ke-i dan ke-(i+1), yang gerakan berbeda.

  mirip(i, i+4) > mirip(i, i+1)  ->  siklus 4 nyata
  mirip(i, i+4) <= mirip(i, i+1) ->  tidak ada struktur siklus 4

Ini tidak bergantung pada deteksi puncak yang sempurna: kalau puncak meleset
satu, kemiripan lag-4 akan turun -- dan itu justru bukti bahwa siklusnya tidak
konsisten, bukan bukti sebaliknya.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import zipfile

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

import pandas as pd  # noqa: E402
from mpstick import schema  # noqa: E402
from mpstick.features import build_clip_features, load_clip  # noqa: E402

ZIP = "/home/farharzl/Downloads/hasil_dataset03.zip"
MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
FPS = 30.0


def sinyal(d, halus=9):
    v = np.zeros(len(d))
    for j in ("left_wrist", "right_wrist"):
        for ax in ("x", "y"):
            a = pd.to_numeric(d[f"{j}_{ax}"], errors="coerce").to_numpy(float, copy=True)
            m = np.isfinite(a)
            a[~m] = np.nanmedian(a) if m.any() else 0.5
            if ax == "x":
                x = a
            else:
                y = a
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]),
                                   np.diff(y, prepend=y[0])))
    return np.convolve(v, np.ones(halus) / halus, mode="same")


def puncak(v, jmin=30, rel=0.45):
    lo, hi = np.nanpercentile(v, 10), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    amb = lo + rel * (hi - lo)
    out, last = [], -10**9
    for i in range(1, len(v) - 1):
        if v[i] < amb:
            continue
        if v[i] >= v[i - 1] and v[i] > v[i + 1] and i - last >= jmin:
            out.append(i)
            last = i
    return np.array(out, int)


def vektor(blocks):
    out = []
    for b in schema.FEATURE_SETS["body"]:
        A = blocks.get(b)
        if A is None:
            continue
        A = np.asarray(A, float)
        if A.ndim == 1:
            A = A[:, None]
        A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
        out.append(np.concatenate([np.median(A, 0), np.std(A, 0)]))
    return np.concatenate(out) if out else np.zeros(1)


def main() -> int:
    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    peta = {os.path.splitext(r["clip"])[0]: (r["label"], int(r["frames"]))
            for r in rows}
    tmp = tempfile.mkdtemp(prefix="siklus4_")
    with zipfile.ZipFile(ZIP) as z:
        z.extract("pose_all.csv", tmp)
    pose = pd.read_csv(os.path.join(tmp, "pose_all.csv"))

    print(f"{'klip':12} {'seri':7} {'seg':>4} {'m(i,i+1)':>9} {'m(i,i+4)':>9} "
          f"{'selisih':>8}")
    print("-" * 58)
    hasil = []
    for s in sorted(pose["clip"].unique()):
        lab, frm = peta[s]
        d = pose[pose["clip"] == s].sort_values("frame")
        recs = d.to_dict("records")
        pk = puncak(sinyal(d))
        if len(pk) < 9:
            continue
        # batas segmen: tengah antar-puncak
        batas = [(pk[i] + pk[i + 1]) // 2 for i in range(len(pk) - 1)]
        tepi = [0] + batas + [len(d)]
        V = []
        for i in range(len(tepi) - 1):
            a, b = tepi[i], tepi[i + 1]
            if b - a < 12:
                V.append(None)
                continue
            sub = d.iloc[a:b]
            feat = build_clip_features(
                load_clip(s, int(s.split("_")[1]), sub.to_dict("records"), None, FPS))
            V.append(vektor(feat.blocks))

        def mirip(i, j):
            if i < 0 or j >= len(V) or V[i] is None or V[j] is None:
                return np.nan
            a, b = V[i], V[j]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na == 0 or nb == 0:
                return np.nan
            return float(np.dot(a, b) / (na * nb))

        d1 = np.nanmean([mirip(i, i + 1) for i in range(len(V) - 1)])
        d4 = np.nanmean([mirip(i, i + 4) for i in range(len(V) - 4)])
        hasil.append(dict(clip=s, label=lab, n_seg=len(V),
                          mirip_1=float(d1), mirip_4=float(d4),
                          selisih=float(d4 - d1)))
        print(f"{s:12} {lab:7} {len(V):4d} {d1:9.3f} {d4:9.3f} {d4-d1:+8.3f}")

    a = pd.DataFrame(hasil)
    print("\nRINGKASAN")
    print("-" * 58)
    print(f"  klip teruji             : {len(a)}")
    print(f"  median mirip(i, i+1)    : {a['mirip_1'].median():.3f}")
    print(f"  median mirip(i, i+4)    : {a['mirip_4'].median():.3f}")
    print(f"  median selisih          : {a['selisih'].median():+.3f}")
    print(f"  klip dengan selisih > 0 : {int((a['selisih'] > 0).sum())}/{len(a)}")

    print("\n  per seri (median selisih):")
    for lab in ("seri1", "seri2", "seri3", "seri4"):
        g = a[a["label"] == lab]
        if len(g):
            print(f"    {lab}: n={len(g)} {g['selisih'].median():+.3f}")

    print("\nVERDICT")
    print("-" * 58)
    menang = int((a["selisih"] > 0).sum())
    if menang >= len(a) * 0.65 and a["selisih"].median() > 0.02:
        print("  SIKLUS 4 NYATA: gerakan ke-i lebih mirip ke-(i+4) daripada ke-(i+1).")
        print("  Segmen bisa dibangkitkan dengan pola label berulang 1-2-3-4.")
    else:
        print("  SIKLUS 4 TIDAK TERBUKTI. Kemiripan ke-(i+4) tidak lebih tinggi")
        print("  daripada ke-(i+1) pada mayoritas klip.")
        print("  -> Jangan bangkitkan label berulang 1-2-3-4 secara otomatis.")
        print("  -> Batas dan label harus dari pengamatan visual.")

    out = os.path.join(PROJ, "scripts/hasil_uji_siklus4.json")
    json.dump(hasil, open(out, "w"), indent=1)
    print(f"\n  detail -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())