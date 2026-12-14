#!/usr/bin/env python3
"""Uji apakah `seri1` dan `seri3` benar-benar gerakan yang sama.

`docs/SKEMA-LABEL.md` mengklaim:
    seri1 = drill seri 1 (varian penangkis)
    seri3 = drill seri 3 (varian penangkis)
    seri2 = drill seri 2 (varian pemukul)
    seri4 = drill seri 4 (varian pemukul)

Klaim itu belum diuji. Kalau benar, model 4 kelas seharusnya TIDAK bisa
membedakan seri1 dari seri3. Kalau bisa jauh di atas peluang, ada yang salah:
entah klaimnya keliru, atau fitur memuat penanda non-gerakan (orang, kamera,
urutan rekam).

Pemetaan `series_NN` -> label diambil dari `clips_manifest.csv` (kolom
`clip,location,label,frames`), BUKAN dari urutan config: 01b menomori ulang
secara global dan urutan itu tidak dijamin sama. Setiap baris diverifikasi lewat
jumlah frame; satu ketidakcocokan = berhenti.

CATATAN: `clips_manifest.csv` tidak ikut di dalam `hasil_dataset03.zip` (Tahap 9
meng-zip OUT_DIR, manifest ditulis di OUTPUT_DIR). Jadi skrip ini membaca
salinan unduhan Kaggle. Tanpa manifest, uji ini tidak bisa dijalankan.
"""
from __future__ import annotations

import csv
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


def vektor(feat, mode="body"):
    """Rata-rata blok fitur -> satu vektor per klip.

    `ClipFeatures.blocks` adalah dict {nama_blok: ndarray(n_frame, n_kol)}.
    Median+std per kolom, sama seperti `_vektor_klip` di notebook.
    """
    out = []
    for b in schema.FEATURE_SETS[mode]:
        A = feat.blocks.get(b)
        if A is None:
            continue
        A = np.asarray(A, dtype=float)
        if A.ndim == 1:
            A = A[:, None]
        A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
        out.append(np.concatenate([np.median(A, axis=0), np.std(A, axis=0)]))
    return np.concatenate(out) if out else np.zeros(1)


def main() -> int:
    if not os.path.isfile(MAN):
        print(f"manifest tidak ada: {MAN}\n"
              "Tanpa pemetaan series_NN -> label, uji ini tidak sah.", file=sys.stderr)
        return 2

    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    peta = {}
    for r in rows:
        stem = os.path.splitext(r["clip"])[0]
        peta[stem] = (r["location"], r["label"], int(r["frames"]))
    print(f"manifest: {len(peta)} klip")

    tmp = tempfile.mkdtemp(prefix="seri_")
    with zipfile.ZipFile(ZIP) as z:
        z.extract("pose_all.csv", tmp)
    pose = pd.read_csv(os.path.join(tmp, "pose_all.csv"))

    X, y, sesi = [], [], []
    for s in sorted(pose["clip"].unique()):
        if s not in peta:
            print(f"GAGAL: {s} tidak ada di manifest", file=sys.stderr)
            return 2
        lok, lab, frames = peta[s]
        d = pose[pose["clip"] == s]
        if len(d) != frames:
            print(f"GAGAL: {s} punya {len(d)} frame, manifest bilang {frames}",
                  file=sys.stderr)
            return 2
        feat = build_clip_features(
            load_clip(s, int(s.split("_")[1]), d.to_dict("records"), None, 30.0))
        X.append(vektor(feat))
        y.append(lab)
        sesi.append(lok)

    X = np.asarray(X, float)
    y = np.asarray(y)
    sesi = np.asarray(sesi)
    print(f"pemetaan terverifikasi (frame cocok semua) | {len(X)} klip, "
          f"{X.shape[1]} dim\n")

    def cek(a, b):
        m = (y == a) | (y == b)
        Xs, ys, ss = X[m], y[m], sesi[m]
        ok = 0
        for s in sorted(set(ss)):
            te = ss == s
            tr = ~te
            if not te.any() or not (tr & (ys == a)).any() or not (tr & (ys == b)).any():
                continue
            c0 = Xs[tr & (ys == a)].mean(0)
            c1 = Xs[tr & (ys == b)].mean(0)
            d0 = np.linalg.norm(Xs[te] - c0, axis=1)
            d1 = np.linalg.norm(Xs[te] - c1, axis=1)
            ok += int((np.where(d0 <= d1, a, b) == ys[te]).sum())
        acc = ok / len(Xs)
        print(f"  {a} vs {b}: {ok}/{len(Xs)} = {acc:.3f}  (peluang 0.500)")
        return acc

    print("UJI A. Pasangan yang SKEMA-LABEL klaim SAMA variannya")
    sama = [cek("seri1", "seri3"), cek("seri2", "seri4")]

    print("\nUJI B. Pasangan yang diklaim BEDA")
    beda = [cek("seri1", "seri2"), cek("seri3", "seri4")]

    print("\nKESIMPULAN")
    print("-" * 70)
    ms, mb = float(np.mean(sama)), float(np.mean(beda))
    print(f"  rata-rata pasangan 'sama' : {ms:.3f}")
    print(f"  rata-rata pasangan 'beda' : {mb:.3f}")
    print(f"  selisih                   : {mb - ms:+.3f}")
    if ms >= 0.70:
        print("\n  Klaim 'varian sama' TIDAK terbukti dari fitur ini.")
        print("  Menggabungkan seri1+seri3 menjadi satu kelas tidak membuat")
        print("  label lebih benar -- model memang melihat beda di antara keduanya.")
    else:
        print("\n  Klaim sejalan: pasangan 'sama' sulit dipisahkan.")
    return 0


if __name__ == "__main__":
    sys.exit(main())