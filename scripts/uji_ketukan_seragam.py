#!/usr/bin/env python3
"""Apakah gerakan drill berirama SERAGAM? Uji sebelum membuat usulan segmen.

Rencana "bagi 4 rata per klip" hanya sah kalau tiap gerakan berdurasi sama.
Tetapi PDF menyebut drill diulang dalam siklus 1-2-3-4 sebanyak berkali-kali.
Kalau 36 detik berisi ~6 siklus, membagi 4 rata menghasilkan 4 potongan yang
masing-masing berisi 1,5 siklus -- CAMPURAN gerakan, bukan pemisahan.

Yang diuji: jarak antar-puncak (inter-peak interval, IPI) kecepatan tangan.
  - IPI seragam dalam satu klip  -> model "ketukan seragam" sah, segmen bisa
    dibangkitkan dari 2 parameter per klip (t0, durasi ketukan)
  - IPI beragam                 -> segmen harus ditandai satu per satu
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

ZIP = "/home/farharzl/Downloads/hasil_dataset03.zip"
MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
FPS = 30.0


def sinyal(d):
    v = np.zeros(len(d))
    for j in ("left_wrist", "right_wrist"):
        x = pd.to_numeric(d[f"{j}_x"], errors="coerce").to_numpy(float, copy=True)
        y = pd.to_numeric(d[f"{j}_y"], errors="coerce").to_numpy(float, copy=True)
        for a in (x, y):
            m = np.isfinite(a)
            a[~m] = np.nanmedian(a) if m.any() else 0.5
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]),
                                   np.diff(y, prepend=y[0])))
    return v


def puncak(v, jarak_min=10, ambang_rel=0.30):
    lo, hi = np.nanpercentile(v, 10), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    amb = lo + ambang_rel * (hi - lo)
    out, last = [], -10**9
    for i in range(1, len(v) - 1):
        if v[i] < amb:
            continue
        if v[i] >= v[i - 1] and v[i] > v[i + 1] and i - last >= jarak_min:
            out.append(i)
            last = i
    return np.array(out, int)


def main() -> int:
    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    peta = {os.path.splitext(r["clip"])[0]: (r["location"], r["label"],
                                             int(r["frames"]), float(r["actual_seconds"]))
            for r in rows}
    tmp = tempfile.mkdtemp(prefix="ipi_")
    with zipfile.ZipFile(ZIP) as z:
        z.extract("pose_all.csv", tmp)
    pose = pd.read_csv(os.path.join(tmp, "pose_all.csv"))

    print(f"{'klip':12} {'seri':6} {'detik':>6} {'n_pk':>5} {'IPI':>6} "
          f"{'CV':>5} {'ketukan':>7} {'siklus':>6}")
    print("-" * 66)
    hasil = []
    for s in sorted(pose["clip"].unique()):
        lok, lab, frames, detik = peta[s]
        d = pose[pose["clip"] == s].sort_values("frame")
        v = sinyal(d)
        pk = puncak(v)
        if len(pk) < 5:
            hasil.append(dict(clip=s, label=lab, detik=detik, n_pk=len(pk),
                              ipi=np.nan, cv=np.nan, ketukan=0, siklus=0))
            print(f"{s:12} {lab:6} {detik:6.1f} {len(pk):5d} {'-':>6} {'-':>5} "
                  f"{'-':>7} {'-':>6}")
            continue
        ipi = float(np.median(np.diff(pk)))
        cv = float(np.std(np.diff(pk)) / ipi) if ipi else np.nan
        # ketukan = jumlah gerakan individual; siklus = ketukan/4
        ketukan = len(pk)
        hasil.append(dict(clip=s, label=lab, detik=detik, n_pk=len(pk),
                          ipi=ipi / FPS, cv=cv, ketukan=ketukan,
                          siklus=ketukan / 4))
        print(f"{s:12} {lab:6} {detik:6.1f} {len(pk):5d} {ipi/FPS:6.2f} "
              f"{cv:5.2f} {ketukan:7d} {ketukan/4:6.1f}")

    a = pd.DataFrame(hasil)
    g = a[a["n_pk"] >= 5]
    print("\nRINGKASAN")
    print("-" * 66)
    print(f"  klip terukur      : {len(g)}/{len(a)}")
    print(f"  median IPI        : {g['ipi'].median():.2f} s")
    print(f"  median CV IPI     : {g['cv'].median():.2f}")
    print(f"  klip CV<0.35      : {int((g['cv'] < 0.35).sum())}/{len(g)} "
          "(ketukan seragam)")
    print(f"  median ketukan    : {g['ketukan'].median():.0f}")
    print(f"  median siklus     : {g['siklus'].median():.1f}")
    print(f"  rentang ketukan   : {g['ketukan'].min():.0f}..{g['ketukan'].max():.0f}")

    seragam = int((g["cv"] < 0.35).sum())
    print("\nVERDICT")
    print("-" * 66)
    if seragam >= len(g) * 0.6:
        print("  Ketukan SERAGAM pada mayoritas klip.")
        print("  -> Segmen bisa dibangkitkan dari 2 parameter per klip:")
        print("     t0 (detik ketukan pertama) dan beat (detik per gerakan).")
        print("  -> Menyesuaikan = menggeser t0 / mengubah beat, bukan")
        print("     mengedit 24 batas satu per satu.")
    else:
        print("  Ketukan TIDAK seragam. Segmen harus ditandai satu per satu.")

    out = os.path.join(PROJ, "scripts/hasil_ipi_ketukan.json")
    json.dump(hasil, open(out, "w"), indent=1)
    print(f"\n  detail -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())