#!/usr/bin/env python3
"""Deteksi siklus gerakan 1-2-3-4 di dalam tiap klip drill.

PDF Gada Pratama menyebut setiap seri berisi 4 gerakan dengan aba-aba hitungan,
dilakukan BERULANG. Jadi satu klip 36 detik berisi banyak siklus 1-2-3-4.

Kalau siklus itu terdeteksi dari data, pelabelan berubah dari "tandai manual
3,5 jam" menjadi "tinjau usulan batas". Kalau tidak terdeteksi, penandaan manual
memang tidak terhindarkan -- dan itu harus dikatakan apa adanya.

Dua sinyal diuji:
  A. kecepatan tangan (body_dxy) -> puncak = momen gerakan
  B. autokorelasi -> apakah ada perioda berulang, dan berapa panjangnya

Yang dicari: `n_siklus x 4` puncak dengan jarak relatif seragam.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

import pandas as pd  # noqa: E402

ZIP = "/home/farharzl/Downloads/hasil_dataset03.zip"
MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
SKEMA = os.path.join(PROJ, "annotasi/dataset03/skema_gerakan.json")


def autokorelasi(x, maks_lag=300):
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    denom = float(np.dot(x, x)) or 1.0
    out = []
    for lag in range(10, min(maks_lag, n - 10)):
        out.append(float(np.dot(x[:-lag], x[lag:]) / denom))
    return np.array(out), 10


def deteksi_puncak(v, jarak_min=12, ambang_rel=0.35):
    """Puncak lokal di atas ambang relatif -> indeks frame."""
    v = np.asarray(v, float)
    if v.size == 0 or not np.isfinite(v).any():
        return np.array([], int)
    lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    ambang = lo + ambang_rel * (hi - lo)
    puncak = []
    terakhir = -10**9
    for i in range(1, len(v) - 1):
        if v[i] < ambang:
            continue
        if v[i] >= v[i - 1] and v[i] > v[i + 1] and i - terakhir >= jarak_min:
            puncak.append(i)
            terakhir = i
    return np.array(puncak, int)


def main() -> int:
    import csv
    skema = json.load(open(SKEMA, encoding="utf-8"))
    per_seri = {k: len([g for g in skema["gerakan"] if g["seri"] == k])
                for k in ("seri1", "seri2", "seri3", "seri4")}
    print("gerakan per seri (dari PDF):", per_seri)

    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    peta = {os.path.splitext(r["clip"])[0]: (r["location"], r["label"], int(r["frames"]))
            for r in rows}

    tmp = tempfile.mkdtemp(prefix="siklus_")
    with zipfile.ZipFile(ZIP) as z:
        z.extract("pose_all.csv", tmp)
    pose = pd.read_csv(os.path.join(tmp, "pose_all.csv"))

    print(f"\n{'klip':12} {'sesi':8} {'seri':6} {'frm':>5} {'puncak':>6} "
          f"{'siklus':>6} {'sisa':>4} {'perioda':>7} {'ACF':>5}")
    print("-" * 78)

    hasil = []
    for s in sorted(pose["clip"].unique()):
        lok, lab, frames = peta[s]
        d = pose[pose["clip"] == s].sort_values("frame")
        # kecepatan tangan: selisih posisi per frame, kedua pergelangan
        v = np.zeros(len(d))
        for j in ("left_wrist", "right_wrist"):
            x = pd.to_numeric(d[f"{j}_x"], errors="coerce").to_numpy(float)
            y = pd.to_numeric(d[f"{j}_y"], errors="coerce").to_numpy(float)
            x = np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.5)
            y = np.nan_to_num(y, nan=np.nanmedian(y) if np.isfinite(y).any() else 0.5)
            v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]),
                                       np.diff(y, prepend=y[0])))
        # haluskan 5 frame
        if len(v) > 5:
            v = np.convolve(v, np.ones(5) / 5, mode="same")

        pk = deteksi_puncak(v)
        ac, lag0 = autokorelasi(v)
        perioda = int(ac.argmax() + lag0) if ac.size else 0
        acf = float(ac.max()) if ac.size else 0.0
        n4 = len(pk) // 4

        hasil.append(dict(clip=s, lok=lok, label=lab, frames=frames,
                          puncak=len(pk), siklus=n4, sisa=len(pk) % 4,
                          perioda=perioda, acf=acf))
        print(f"{s:12} {lok:8} {lab:6} {frames:5d} {len(pk):6d} "
              f"{n4:6d} {len(pk) % 4:4d} {perioda:7d} {acf:5.2f}")

    arr = pd.DataFrame(hasil)
    print("\nRINGKASAN")
    print("-" * 78)
    print(f"  klip dengan siklus 1-2-3-4 utuh (sisa==0): "
          f"{(arr['sisa'] == 0).sum()}/{len(arr)}")
    print(f"  median puncak per klip : {arr['puncak'].median():.0f}")
    print(f"  median siklus per klip : {arr['siklus'].median():.0f}")
    print(f"  median perioda         : {arr['perioda'].median():.0f} frame "
          f"({arr['perioda'].median()/30:.2f} s)")
    print(f"  median ACF             : {arr['acf'].median():.2f}")

    kuat = (arr["acf"] >= 0.5).sum()
    print(f"\n  klip dengan periodisitas kuat (ACF>=0.5): {kuat}/{len(arr)}")

    if arr["acf"].median() >= 0.5 and (arr["sisa"] == 0).mean() >= 0.5:
        print("\n  VERDICT: siklus terdeteksi otomatis. Pelabelan bisa berupa")
        print("  usulan batas + tinjau manual, bukan penandaan dari nol.")
        print("  Hitungan gerakan: puncak ke-i -> gerakan (i mod 4)+1.")
    else:
        print("\n  VERDICT: siklus TIDAK cukup konsisten untuk dipotong otomatis.")
        print("  Batas tetap harus ditandai manual lewat contact sheet.")
        print("  Jangan percaya puncak otomatis sebagai label.")

    out = os.path.join(PROJ, "scripts/hasil_deteksi_siklus.json")
    json.dump(hasil, open(out, "w"), indent=1)
    print(f"\n  detail -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())