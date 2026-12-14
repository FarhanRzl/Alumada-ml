#!/usr/bin/env python3
"""Cari perioda siklus 4 gerakan dengan benar.

Percobaan pertama gagal karena `autokorelasi()` mencari lag 10..300 frame dan
puncaknya jatuh di lag=10 -- yaitu BATAS BAWAH pencarian. Itu bukan perioda:
itu korelasi noise antar-frame bertetangga. Buktinya: 'median perioda 10 frame
(0.33 s)' untuk gerakan drill yang jelas jauh lebih lambat dari itu.

Rumusan ulang:
  - haluskan sinyal gerak lebih dulu (30 frame ~ 1 s) supaya yang tersisa adalah
    amplop gerakan, bukan getaran pose
  - cari lag 30..600 frame (1..20 s) -- perioda siklus 4 gerakan harus di sini
  - pilih puncak ACF TERTINGGI di dalam rentang itu, bukan global
  - tolak kalau puncak itu tidak menonjol dari latar ACF-nya

Yang dicari: satu perioda P sehingga 4 gerakan = P frame, dan P konsisten
antar-klip dalam satu seri. Kalau P konsisten, pemotongan otomatis masuk akal.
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

LAG_MIN, LAG_MAKS = 30, 600


def sinyal_gerak(d: pd.DataFrame, halus: int = 0) -> np.ndarray:
    """Amplop kecepatan tangan: maks kedua pergelangan.

    JANGAN menghaluskan dengan jendela yang sama dengan rentang lag yang dicari.
    Percobaan sebelumnya memakai `halus=30` sementara `LAG_MIN=30`; hasilnya
    autokorelasi selalu memuncak di lag 30 -- itu sinyal yang diciptakan oleh
    penghalusan itu sendiri, bukan perioda gerakan. Penghalusan dimatikan dan
    sinyal dipakai apa adanya; noise pose ditangani oleh pencarian puncak ACF
    yang menonjol, bukan oleh filter yang menyeragamkan skala.
    """
    v = np.zeros(len(d))
    for j in ("left_wrist", "right_wrist"):
        x = pd.to_numeric(d[f"{j}_x"], errors="coerce").to_numpy(float, copy=True)
        y = pd.to_numeric(d[f"{j}_y"], errors="coerce").to_numpy(float, copy=True)
        for a in (x, y):
            m = np.isfinite(a)
            a[~m] = np.nanmedian(a) if m.any() else 0.5
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]),
                                   np.diff(y, prepend=y[0])))
    if halus and len(v) > halus:
        v = np.convolve(v, np.ones(halus) / halus, mode="same")
    return v


def acf(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    x = x - x.mean()
    n = x.size
    den = float(np.dot(x, x)) or 1.0
    penuh = np.correlate(x, x, mode="full")[n - 1:]
    return penuh / den


def perioda(x: np.ndarray, paksa_min=120):
    """Puncak ACF di lag 30..600. Kembalikan (P, acf_puncak, menonjol)."""
    a = acf(x)
    if a.size <= LAG_MIN + 5:
        return 0, 0.0, False
    hi = min(LAG_MAKS, a.size - 1)
    seg = a[LAG_MIN:hi]
    if seg.size < 5:
        return 0, 0.0, False
    k = int(seg.argmax())
    P = LAG_MIN + k
    puncak = float(seg[k])
    latar = float(np.median(seg))
    # menonjol kalau puncak jelas di atas latar DAN di atas lag dasarnya
    menonjol = puncak > latar + 0.15 and puncak > 0.30
    return P, puncak, menonjol


def main() -> int:
    import csv
    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    peta = {os.path.splitext(r["clip"])[0]: (r["location"], r["label"])
            for r in rows}

    tmp = tempfile.mkdtemp(prefix="siklus2_")
    with zipfile.ZipFile(ZIP) as z:
        z.extract("pose_all.csv", tmp)
    pose = pd.read_csv(os.path.join(tmp, "pose_all.csv"))

    hasil = []
    print(f"{'klip':12} {'seri':6} {'frm':>5} {'P':>4} {'s':>5} {'ACF':>5} {'puncak':>7}")
    print("-" * 62)
    for s in sorted(pose["clip"].unique()):
        lok, lab = peta[s]
        d = pose[pose["clip"] == s].sort_values("frame")
        v = sinyal_gerak(d)
        P, ac, menonjol = perioda(v)
        hasil.append(dict(clip=s, lok=lok, label=lab, frames=len(d),
                          P=P, detik=P / 30.0, acf=ac, menonjol=menonjol))
        print(f"{s:12} {lab:6} {len(d):5d} {P:4d} {P/30.0:5.2f} {ac:5.2f} "
              f"{'ya' if menonjol else 'tidak':>7}")

    a = pd.DataFrame(hasil)
    print("\nRINGKASAN")
    print("-" * 62)
    print(f"  klip dengan perioda menonjol: {int(a['menonjol'].sum())}/{len(a)}")

    # Konsistensi P DI DALAM satu seri -- ini yang menentukan pemotongan otomatis.
    print("\n  Konsistensi perioda per seri (hanya klip menonjol):")
    for lab in ("seri1", "seri2", "seri3", "seri4"):
        g = a[(a["label"] == lab) & a["menonjol"]]
        if len(g) < 3:
            print(f"    {lab}: hanya {len(g)} klip menonjol -> tidak bisa diuji")
            continue
        cv = float(g["detik"].std() / g["detik"].mean())
        print(f"    {lab}: n={len(g)} P={g['detik'].mean():.2f}s "
              f"sd={g['detik'].std():.2f}s CV={cv:.2f} "
              f"[{g['detik'].min():.1f}..{g['detik'].max():.1f}]")
        if cv > 0.25:
            print(f"      -> CV {cv:.2f} > 0.25: perioda TIDAK konsisten dalam seri")


    g_all = a[a["menonjol"]]
    if len(g_all) >= 5:
        cv_all = float(g_all["detik"].std() / g_all["detik"].mean())
        print(f"\n  semua seri: n={len(g_all)} P={g_all['detik'].mean():.2f}s "
              f"CV={cv_all:.2f}")

    print("\nVERDICT")
    print("-" * 62)
    n_ok = int(a["menonjol"].sum())
    if n_ok < len(a) * 0.6:
        print(f"  Hanya {n_ok}/{len(a)} klip punya perioda menonjol.")
        print("  Siklus 1-2-3-4 TIDAK bisa dipotong otomatis.")
        print("  Penandaan manual lewat contact sheet tetap diperlukan.")
    else:
        cv_all = float(g_all["detik"].std() / g_all["detik"].mean())
        if cv_all > 0.3:
            print("  Perioda terdeteksi tetapi BERAGAM antar klip (CV>0.3).")
            print("  Jumlah pengulangan tiap klip berbeda-beda, jadi pemotongan")
            print("  otomatis akan salah pada sebagian klip. Tinjau manual.")
        else:
            print("  Perioda konsisten; pemotongan otomatis layak dipertimbangkan.")

    out = os.path.join(PROJ, "scripts/hasil_perioda_siklus.json")
    json.dump(hasil, open(out, "w"), indent=1)
    print(f"\n  detail -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())