#!/usr/bin/env python3
"""Cari blok fitur mana yang membawa sidik RUANGAN pada dataset03.

Pertanyaan yang dijawab: uji Tahap 8 mengukur SEMUA blok (body_xy, body_vis,
body_dxy, body_angles) sekaligus, jadi angkanya 0.500. Kalau yang membawa
sidik ruangan sebenarnya hanya SATU blok, membuang seluruh mode `body` adalah
tindakan yang salah -- terlalu luas dan membuang sinyal gerakan.

Metode: vektor per klip = [median, std] per kolom, dinormalisasi sebelum
nearest-centroid LOO, persis seperti Tahap 8 di notebook (`_vektor_klip` +
`_loo_centroid`). Yang berubah hanya DAFTAR BLOK yang dimasukkan.

Batas bawah yang harus dibaca bersama: vektor termasuk posisi ternormalisasi
terhadap pinggul, jadi masih ada sisa orientasi kamera. Kalau kelima subset
mendekati peluang, berarti kebocoran BUKAN lewat blok fitur melainkan lewat
bentuk fitur (posisi relatif tubuh terhadap frame). Itu hasil yang berbeda,
dan diagnosanya juga berbeda.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

from mpstick import schema                                    # noqa: E402
from mpstick.features import (assemble_matrix, build_clip_features,   # noqa: E402
                              load_clip)

SUBSET = {
    "xy_only":      ("body_xy",),
    "dxy_only":     ("body_dxy",),
    "angles_only":  ("body_angles",),
    "vis_only":     ("body_vis",),
    "tanpa_xy":     ("body_vis", "body_dxy", "body_angles"),
    "lengkap":      tuple(schema.FEATURE_SETS["body"]),
}

# Varian yang MEMISAHKAN median (postur statis) dari std (dinamika gerak).
#
# Hipotesis yang diuji: sidik ruangan duduk di median, karena median
# menyimpan postur awal, jarak kamera, dan orientasi tubuh terhadap kamera --
# semuanya ditentukan ruangan. Kalau benar, memakai std saja harus menurunkan
# tebak-ruangan tanpa membunuh sinyal kelas.
BAGIAN = {
    "std_lengkap":      ("body_xy", "body_vis", "body_dxy", "body_angles"),
    "std_dxy_angles":   ("body_dxy", "body_angles"),
    "std_angles":       ("body_angles",),
    "median_lengkap":   ("body_xy", "body_vis", "body_dxy", "body_angles"),
}


def baca_pose(path: str) -> dict[str, list[dict]]:
    per: dict[str, list[dict]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            per.setdefault(r["clip"], []).append(r)
    for rows in per.values():
        rows.sort(key=lambda r: int(r["frame"]))
    return per


def baca_manifest(path: str) -> tuple[dict[str, str], dict[str, str]]:
    labels, lokasi = {}, {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = str(r["clip"]).replace(".mp4", "")
            labels[c] = str(r["label"])
            if r.get("location"):
                lokasi[c] = str(r["location"])
    return labels, lokasi


def baca_ruangan(path: str) -> dict[str, str]:
    """Ambil peta RUANGAN dari notebook (sel konfigurasi) atau berkas JSON.

    Peta ini HANYA ada di notebook gabungan: `videos_config.json` menyimpan
    `location` = sesi, bukan kelompok ruangan. Membacanya dari JSON diam-diam
    memberi 17 "ruangan", dan uji kebocoran dengan 17 grup menghasilkan angka
    yang berbeda artinya dari LOBO 14 fold.
    """
    if path.endswith(".json"):
        d = json.load(open(path, encoding="utf-8"))
        return {str(k): str(v) for k, v in (d.get("ruangan") or {}).items()}

    nb = json.load(open(path, encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "RUANGAN = {" not in s:
            continue
        isi = s.split("RUANGAN = {", 1)[1].split("}", 1)[0]
        return dict(re.findall(r'"([^"]+)":\s*"([^"]+)"', isi))
    return {}


def vektor(f, blok: tuple[str, ...], bagian: str = "both") -> np.ndarray:
    """Median + std sepanjang waktu, hanya untuk blok yang diminta.

    `bagian` memilih statistik: "both" (perilaku Tahap 8 sekarang), "std"
    saja, atau "median" saja.
    """
    bag = []
    for b in blok:
        if b not in f.blocks:
            continue
        raw = np.asarray(f.blocks[b], dtype=np.float64)
        a = np.nan_to_num(raw.reshape(len(raw), -1), nan=0.0)
        if bagian in ("both", "median"):
            bag.append(np.median(a, 0))
        if bagian in ("both", "std"):
            bag.append(a.std(0))
    return np.concatenate(bag) if bag else np.zeros(0)


def loo_centroid(X: np.ndarray, y: np.ndarray) -> float:
    kls = sorted(set(np.asarray(y).tolist()))
    benar = 0
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-6
        C = np.stack([((X[tr][y[tr] == c] - mu) / sd).mean(0) for c in kls])
        D = ((X[i:i + 1] - mu) / sd)[:, None, :] - C[None]
        benar += int(kls[int(np.argmin((D ** 2).sum(-1)[0]))] == y[i])
    return benar / len(y)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="/home/farharzl/kaggle-upload/Output/pose_all (3).csv")
    ap.add_argument("--manifest", default="/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv")
    ap.add_argument("--ruangan", default=os.path.join(
        PROJ, "implementation/09-kaggle/00_pipeline_dataset03.ipynb"),
        help="sumber peta RUANGAN (notebook gabungan, sel konfigurasi)")
    a = ap.parse_args()

    labels, sesi = baca_manifest(a.manifest)
    RUANGAN = baca_ruangan(a.ruangan)
    if not RUANGAN:
        raise SystemExit(f"peta RUANGAN tidak ditemukan di {a.ruangan}")

    per_pose = baca_pose(a.pose)
    klip = sorted(set(labels) & set(per_pose))
    print(f"klip: {len(klip)} | sesi: {len(set(sesi.values()))} | "
          f"ruangan: {len(set(RUANGAN.get(s, s) for s in sesi.values()))}")

    feats = []
    for i, c in enumerate(klip):
        fps = 30.0
        cf = load_clip(c, i, per_pose[c], None, fps=fps)
        feats.append(build_clip_features(cf, smooth_window=5, gap_fill=10, despike=True))
    byclip = {f.clip: f for f in feats}

    y_kelas = np.array([labels[c] for c in klip], dtype=object)
    y_ruang = np.array([RUANGAN.get(sesi.get(c, ""), "?") for c in klip], dtype=object)
    n_ruang = len(set(y_ruang))
    n_kelas = len(set(y_kelas))
    p_ruang, p_kelas = 1.0 / n_ruang, 1.0 / n_kelas

    print(f"\npeluang tebak: ruangan {p_ruang:.3f} ({n_ruang}), "
          f"kelas {p_kelas:.3f} ({n_kelas})\n")
    print(f"{'subset':14} {'dim':>5} {'ruangan':>8} {'lift':>6} "
          f"{'kelas':>7} {'lift':>6}")
    print("-" * 56)

    hasil = {}
    for nama, blok in SUBSET.items():
        X = np.stack([vektor(byclip[c], blok) for c in klip])
        acc_r = loo_centroid(X, y_ruang)
        acc_k = loo_centroid(X, y_kelas)
        hasil[nama] = {"blok": list(blok), "statistik": "median+std",
                       "dim": int(X.shape[1]),
                       "acc_ruangan": round(float(acc_r), 4),
                       "lift_ruangan": round(float(acc_r / p_ruang), 3),
                       "acc_kelas": round(float(acc_k), 4),
                       "lift_kelas": round(float(acc_k / p_kelas), 3)}
        print(f"{nama:14} {X.shape[1]:>5} {acc_r:>8.3f} {acc_r/p_ruang:>5.2f}x "
              f"{acc_k:>7.3f} {acc_k/p_kelas:>5.2f}x")

    print(f"\n{'statistik':14} {'dim':>5} {'ruangan':>8} {'lift':>6} "
          f"{'kelas':>7} {'lift':>6}")
    print("-" * 56)
    for nama, blok in BAGIAN.items():
        bagian = "median" if nama.startswith("median") else "std"
        X = np.stack([vektor(byclip[c], blok, bagian) for c in klip])
        acc_r = loo_centroid(X, y_ruang)
        acc_k = loo_centroid(X, y_kelas)
        hasil[nama] = {"blok": list(blok), "statistik": bagian,
                       "dim": int(X.shape[1]),
                       "acc_ruangan": round(float(acc_r), 4),
                       "lift_ruangan": round(float(acc_r / p_ruang), 3),
                       "acc_kelas": round(float(acc_k), 4),
                       "lift_kelas": round(float(acc_k / p_kelas), 3)}
        print(f"{nama:14} {X.shape[1]:>5} {acc_r:>8.3f} {acc_r/p_ruang:>5.2f}x "
              f"{acc_k:>7.3f} {acc_k/p_kelas:>5.2f}x")

    print()
    terburuk = max(hasil.items(), key=lambda kv: kv[1]["lift_ruangan"])
    print(f"paling banyak membawa sidik ruangan: {terburuk[0]} "
          f"({terburuk[1]['lift_ruangan']:.2f}x)")
    aman = [k for k, v in hasil.items() if v["lift_ruangan"] < 2.5]
    print("subset di bawah gerbang 2.5x:", aman or "TIDAK ADA")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "hasil_bedah_kebocoran.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"n_klip": len(klip), "n_ruangan": n_ruang, "n_kelas": n_kelas,
                   "peluang_ruangan": round(p_ruang, 4),
                   "peluang_kelas": round(p_kelas, 4), "subset": hasil},
                  fh, indent=2, ensure_ascii=False)
    print(f"\nditulis: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())