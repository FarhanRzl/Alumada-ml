#!/usr/bin/env python3
"""Kelompokkan rekaman berdasarkan LATAR (bukan gerakan).

Kenapa ini penting: skema split memakai leave-one-LOKASI-out (LOVO). LOVO hanya
mengukur generalisasi kalau setiap "lokasi" memang ruangan berbeda. Kalau dua
folder ternyata satu ruangan (rekam ulang di tempat sama), menggabungkannya
sebagai dua lokasi membuat LOVO menghitung kebocoran latar sebagai
generalisasi.

Metode: median frame (latar dominan karena peraga bergerak) -> 32x32 grayscale +
rata-rata HSV -> jarak kosinus antar rekaman -> pengelompokan ambang.

Keluaran: tabel pasangan terdekat + kelompok. Tidak menyimpulkan sendiri:
ambang dicetak supaya bisa diperiksa.
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

FFMPEG = "ffmpeg"
ROOT = "/home/farharzl/Downloads/Video/Drill tongkat dataset"
OUT = "/home/farharzl/.hermes/cache/scratch/latar_drill.json"
N_FRAME = 24
SISI = 32


def baca_frame(path: str, n: int = N_FRAME, sisi: int = SISI) -> np.ndarray:
    """n frame merata, dikecilkan ke sisi x sisi RGB. -> (n, sisi, sisi, 3)."""
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip())
    frames = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        r = subprocess.run(
            [FFMPEG, "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
             "-vf", f"scale={sisi}:{sisi}:flags=area", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"],
            capture_output=True)
        if len(r.stdout) != sisi * sisi * 3:
            raise RuntimeError(f"frame gagal @ {t:.2f}s: {path}")
        frames.append(np.frombuffer(r.stdout, np.uint8).reshape(sisi, sisi, 3))
    return np.stack(frames)


def deskriptor(latar: np.ndarray) -> dict:
    """Median frame sebagai latar, lalu dua representasi."""
    med = np.median(latar, axis=0)                       # (sisi,sisi,3) float
    abu = med.mean(axis=2)
    kecil = abu.reshape(8, SISI // 8, 8, SISI // 8).mean(axis=(1, 3))  # 8x8
    kecil = (kecil - kecil.mean()) / (kecil.std() + 1e-6)
    rgb = med.reshape(-1, 3).mean(axis=0)
    return {"abu8": kecil.reshape(-1), "rgb": rgb,
            "kecerahan": float(med.mean()),
            "kontras": float(abu.std())}


def main() -> int:
    berkas = sorted(glob.glob(os.path.join(ROOT, "*", "*.mp4")))
    if not berkas:
        print("tidak ada mp4 di", ROOT)
        return 1

    data = {}
    for p in berkas:
        folder = os.path.basename(os.path.dirname(p))
        try:
            d = deskriptor(baca_frame(p))
        except Exception as exc:
            print(f"  ! {folder}/{os.path.basename(p)}: {exc}")
            continue
        kunci = f"{folder}/{os.path.basename(p)}"
        data[kunci] = d
        print(f"  {kunci:52s} terang={d['kecerahan']:6.1f} kontras={d['kontras']:5.1f}")

    if not data:
        return 1

    kunci = list(data)
    X = np.stack([data[k]["abu8"] for k in kunci])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    S = X @ X.T                                    # kosinus, 1 = identik

    # --- pasangan paling mirip, dipisah dalam-folder vs antar-folder -------
    dalam, antar = [], []
    for i, j in itertools.combinations(range(len(kunci)), 2):
        f_i = kunci[i].split("/")[0]
        f_j = kunci[j].split("/")[0]
        (dalam if f_i == f_j else antar).append((S[i, j], kunci[i], kunci[j]))

    dalam.sort(reverse=True)
    antar.sort(reverse=True)

    print("\n--- latar dalam folder yang SAMA (harusnya tinggi) ---")
    for s, a, b in dalam[:6]:
        print(f"  {s:.4f}  {a.split('/')[1][:26]:28s} ~ {b.split('/')[1][:26]}")

    print("\n--- latar ANTAR folder, paling mirip ---")
    for s, a, b in antar[:12]:
        print(f"  {s:.4f}  {a:52s} ~ {b}")

    # --- kelompok per folder: rata-rata kemiripan antar-folder ------------
    folder = sorted({k.split("/")[0] for k in kunci},
                    key=lambda x: (len(x), x))
    posisi = {k: i for i, k in enumerate(kunci)}
    M = np.full((len(folder), len(folder)), np.nan)
    akum = defaultdict(list)
    for s, a, b in antar:
        akum[(a.split("/")[0], b.split("/")[0])].append(s)
        akum[(b.split("/")[0], a.split("/")[0])].append(s)   # simetris
    for i, fa in enumerate(folder):
        for j, fb in enumerate(folder):
            if i != j and akum.get((fa, fb)):
                M[i, j] = float(np.mean(akum[(fa, fb)]))

    print("\n--- rata-rata kemiripan latar antar folder (1.000 = identik) ---")
    print("            " + "".join(f"{f.replace('Drill tongkat ','f'):>7s}" for f in folder))
    for i, fa in enumerate(folder):
        baris = "".join("      ." if np.isnan(M[i, j]) else f"{M[i, j]:7.3f}"
                        for j in range(len(folder)))
        print(f"{fa.replace('Drill tongkat ','f'):>10s}  {baris}")

    # diagonal-blok: folder yang latarnya nyaris sama = kandidat ruangan sama
    ambang = float(os.environ.get("AMBANG_LATAR", "0.90"))
    print(f"\nambang 'ruangan sama' = {ambang:.2f} (rata-rata kosinus latar 8x8)")
    sama = [(folder[i], folder[j], M[i, j])
            for i, j in itertools.combinations(range(len(folder)), 2)
            if not np.isnan(M[i, j]) and M[i, j] >= ambang]
    if sama:
        print("  kandidat ruangan SAMA (jangan dihitung sebagai dua lokasi LOVO):")
        for a, b, s in sorted(sama, key=lambda x: -x[2]):
            print(f"    {s:.3f}  {a}  ~  {b}")
    else:
        print("  tidak ada pasangan folder di atas ambang -> semua lokasi terpisah")

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"berkas": kunci,
                   "kemiripan": S.round(5).tolist(),
                   "matriks_folder": [[None if np.isnan(v) else round(float(v), 5)
                                       for v in baris] for baris in M],
                   "folder": folder, "ambang": ambang}, fh, indent=1)
    print("\n->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
