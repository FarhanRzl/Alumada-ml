#!/usr/bin/env python3
"""Apakah klip-klip dalam satu folder = gerakan yang SAMA (digeser waktu/dipindah)?

Metrik: setelah menyelaraskan waktu (cari geser optimal) dan membuang translasi
konstan (rata-rata per landmark), sisa error kecepatan dibanding skala gerakan.
Kalau rasionya kecil -> lintasan identik, klip itu bukan sampel independen.
"""
import json, itertools
from pathlib import Path
import numpy as np

POSE = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def load(n):
    """NaN = frame tanpa deteksi. Wajib nan-safe: median biasa atas array ber-NaN
    mengembalikan NaN dan seluruh klip jadi NaN (bug yang pernah terjadi)."""
    z = np.load(POSE / f"{n}.npz", allow_pickle=True)
    xy = z["xy"].astype(np.float64)
    hp = (xy[:, 23] + xy[:, 24]) / 2; sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
    rel = (xy[:, BODY] - hp[:, None, :]) / sc
    # buang frame tanpa deteksi supaya tidak meracuni diff/mean
    ok = ~np.isnan(rel).any(axis=(1, 2))
    return rel[ok], np.diff(rel[ok], axis=0), float(sc)


def align_err(va, vb, max_shift=20, step=2):
    """cari geser waktu yang meminimalkan error kecepatan SETELAH membuang
    translasi rata-rata. Translasi konstan (mis. subjek bergeser di frame)
    harus dibuang, kalau tidak semua pasangan tampak jauh."""
    best = None
    for s in range(-max_shift, max_shift + 1, step):
        if s >= 0:
            a, b = va[s:], vb[:len(vb) - s] if s else vb
        else:
            a, b = va[:len(va) + s], vb[-s:]
        n = min(len(a), len(b))
        if n < 60:
            continue
        a, b = a[:n], b[:n]
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        d = a - b - (a - b).mean(axis=1, keepdims=True)
        e = float(np.sqrt((d ** 2).sum(axis=2)).mean())
        if best is None or e < best[0]:
            best = (e, s, n)
    return best


def main():
    names = sorted(p.stem for p in POSE.glob("*.npz"))
    data = {n: load(n) for n in names}
    # skala gerakan acuan: rms kecepatan
    mag = {n: float(np.sqrt((data[n][1] ** 2).sum(axis=2)).mean()) for n in names}
    ref = float(np.median(list(mag.values())))

    rows = []
    for a, b in itertools.combinations(names, 2):
        r = align_err(data[a][1], data[b][1], max_shift=20, step=2)
        if r is None:
            continue
        e, s, n = r
        fa, fb = a.split("__")[0], b.split("__")[0]
        sa, sb = a.split("__")[1], b.split("__")[1]
        rows.append(dict(a=a, b=b, err=e, ratio=e / ref, shift=s, n=n,
                         same_folder=fa == fb, same_seri=sa == sb))

    rows.sort(key=lambda r: r["ratio"])
    print(f"acuan skala gerakan (rms kecepatan ternormalisasi) = {ref:.4f}")
    print(f"pasangan diuji: {len(rows)}")
    print("\n--- 12 pasangan paling MIRIP (rasio error/skala) ---")
    for r in rows[:12]:
        tag = ("folder sama" if r["same_folder"] else "folder beda") + "/" + \
              ("seri sama" if r["same_seri"] else "seri beda")
        print(f"  {r['a']:6s} {r['b']:6s} ratio={r['ratio']:.3f} error={r['err']:.4f} "
              f"geser={r['shift']:+3d}f n={r['n']:4d}  {tag}")

    print("\n--- 6 pasangan paling BEDA ---")
    for r in rows[-6:]:
        print(f"  {r['a']:6s} {r['b']:6s} ratio={r['ratio']:.3f}  "
              f"{'folder sama' if r['same_folder'] else 'folder beda'}")

    import statistics as st
    grp = {
        "folder sama": [r["ratio"] for r in rows if r["same_folder"]],
        "folder beda": [r["ratio"] for r in rows if not r["same_folder"]],
        "seri sama": [r["ratio"] for r in rows if r["same_seri"]],
        "seri beda": [r["ratio"] for r in rows if not r["same_seri"]],
    }
    print("\n--- rata-rata rasio per kelompok (kecil = lebih mirip) ---")
    for k, v in grp.items():
        print(f"  {k:12s} n={len(v):3d} mean={st.mean(v):.3f} median={st.median(v):.3f} "
              f"min={min(v):.3f}")

    # hitung berapa pasangan yang bisa disebut "gerakan identik" (<0.35 rasio)
    thr = 0.35
    dup = [r for r in rows if r["ratio"] < thr]
    print(f"\npasangan dengan rasio < {thr} (diduga gerakan identik): {len(dup)}")
    for r in dup:
        print(f"  {r['a']:6s} {r['b']:6s} ratio={r['ratio']:.3f} geser={r['shift']:+3d}f")

    json.dump(dict(ref=ref, thr=thr, pairs=rows, n_dup=len(dup), dup=dup),
              open("/home/farharzl/.hermes/cache/scratch/drillds/align_dup.json", "w"), indent=1)


if __name__ == "__main__":
    main()
