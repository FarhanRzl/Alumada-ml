#!/usr/bin/env python3
"""Uji PEMISAH: apakah seri 1..4 di dataset baru itu 4 GERAKAN BERBEDA,
atau 2 gerakan yang diulang (1=3, 2=4) seperti video lama yang terverifikasi?

Video LAMA punya bukti keras: panel judul on-screen terbaca
  SERI 1 = PENANGKIS, SERI 2 = PEMUKUL, SERI 3 = PENANGKIS, SERI 4 = PEMUKUL
(SEGMEN-TERVERIFIKASI.md, 5 panel terdeteksi + verifikasi visual)

Dataset BARU: 1 video per seri, tanpa panel judul -> tidak ada label on-screen.
Pertanyaannya bisa dijawab tanpa melihat: kalau seri 1 dan seri 3 gerakan SAMA,
model yang dilatih membedakan keduanya harus GAGAL (akurasi ~peluang).
Kalau 4 seri gerakan BERBEDA, setiap pasangan harus terpisah.

Uji pairwise, semua 6 pasangan seri, fitur GERAKAN saja, leave-one-LOKASI-out:
  seri1 vs seri3 harus ~0.50 kalau keduanya penangkis (hipotesis paritas)
  seri2 vs seri4 harus ~0.50 kalau keduanya pemukul
  seri1 vs seri2 harus >0.50 kalau beda kelas

Pembanding: fitur STATIS saja (kalau statis lebih tinggi -> yang terpisah
adalah kondisi rekam, bukan gerakan).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

W = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
TRI = [(11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
       (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]

clips = {}
for p in sorted(W.glob("*.npz")):
    z = np.load(p, allow_pickle=True)
    clips[p.stem] = (z["xy"].astype(np.float64), z["vis"].astype(np.float64),
                     json.loads(str(z["meta"][0])))
keys = sorted(clips)
loc = np.array([int(k.split("__")[0]) for k in keys])
ser = np.array([int(k.split("__")[1]) for k in keys])


def nrm(xy):
    hp = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    return (xy - hp[:, None, :]) / sc, sc


def angles(n):
    out = []
    for a, b, c in TRI:
        v1, v2 = n[:, b] - n[:, a], n[:, c] - n[:, a]
        cs = np.clip((v1 * v2).sum(1) / np.maximum(
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-9), -1, 1)
        out.append(np.degrees(np.arccos(cs)) / 180.0)
    return np.stack(out, 1)


def motion_feat(xy, vis, meta):
    """MURNI gerakan: tidak ada skala tubuh, tidak ada posisi di frame."""
    n, sc = nrm(xy)
    vel = np.diff(n, axis=0, prepend=n[:1])
    vmag = np.linalg.norm(vel[:, BODY], axis=2)
    ang = angles(n)
    v = vmag[np.isfinite(vmag)]
    a = ang[np.isfinite(ang)]
    if v.size == 0 or a.size == 0:
        return np.zeros(30)
    # bandingkan BENTUK distribusi, bukan besaran
    q = np.percentile(v, [10, 25, 50, 75, 90, 99])
    return np.concatenate([
        q / max(q[-1], 1e-9),                      # profil kecepatan ternormalisasi
        np.percentile(a, [5, 25, 50, 75, 95], axis=0).ravel() / 180.0,
        np.percentile(a, 95, axis=0).ravel() - np.percentile(a, 5, axis=0).ravel(),
        (v > 3 * np.median(v)).mean().reshape(1),   # fraksi frame gerak cepat
    ])


def static_feat(xy, vis, meta):
    n, sc = nrm(xy)
    sh = (xy[:, 11] + xy[:, 12]) / 2
    cx, cy = meta["scale_w"] / 2, meta["scale_h"] / 2
    axi = (xy[:, 23] + xy[:, 24]) / 2 - sh
    return np.array([
        sc / meta["scale_h"],
        np.nanmedian(np.linalg.norm(xy[:, 11] - xy[:, 12], axis=1)) / sc,
        np.nanmedian(np.hypot(sh[:, 0] - cx, sh[:, 1] - cy)) / sc,
        np.nanmedian(np.abs(axi[:, 0]) / np.maximum(np.abs(axi[:, 1]), 1e-6)),
        np.nanmedian(np.maximum(xy[:, 27, 1], xy[:, 28, 1])) / meta["scale_h"],
        np.nanmedian(vis[:, BODY].mean(1)),
    ])


M = np.nan_to_num(np.stack([motion_feat(*clips[k]) for k in keys]))
S = np.nan_to_num(np.stack([static_feat(*clips[k]) for k in keys]))
print(f"klip={len(keys)}  dim gerakan={M.shape[1]}  dim statis={S.shape[1]}")


def pairwise(X, a, b, seed=0):
    """LOVO 2 kelas untuk seri a vs b. Kembalikan akurasi + n."""
    m = (ser == a) | (ser == b)
    Xs, ys, ls = X[m], (ser[m] == b).astype(int), loc[m]
    hit = tot = 0
    for L in sorted(set(ls)):
        tr, te = ls != L, ls == L
        if te.sum() == 0 or tr.sum() == 0:
            continue
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
        Ztr, Zte = (Xs[tr] - mu) / sd, (Xs[te] - mu) / sd
        cent = []
        for c in (0, 1):
            cent.append(Ztr[ys[tr] == c].mean(0) if (ys[tr] == c).any()
                        else np.full(X.shape[1], 1e6))
        pred = np.argmin(((Zte[:, None, :] - np.stack(cent)[None]) ** 2).sum(-1), 1)
        hit += (pred == ys[te]).sum(); tot += te.sum()
    return hit / max(tot, 1), tot


print("\n" + "=" * 74)
print("UJI PAIRWISE: 6 pasangan seri, leave-one-LOKASI-out, peluang=0.500")
print("=" * 74)
print(f"{'pasangan':>12} {'GERAKAN':>10} {'STATIS':>10}   {'n':>4}   tafsir")
pairs = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
res = {}
for a, b in pairs:
    am, nm = pairwise(M, a, b)
    as_, _ = pairwise(S, a, b)
    res[(a, b)] = (am, as_)
    if am < 0.60:
        t = "TIDAK terpisah -> gerakan SAMA"
    elif am >= 0.75:
        t = "terpisah -> gerakan BEDA"
    else:
        t = "lemah"
    print(f"  seri{a}vs{b:<6} {am:>10.3f} {as_:>10.3f}   {nm:>4}   {t}")

print("\n" + "=" * 74)
print("UJI 2-KELAS: mana partisi yang paling masuk akal?")
print("=" * 74)
parts = {"(1,3) vs (2,4)  <- paritas video lama": ([1, 3], [2, 4]),
         "(1,2) vs (3,4)": ([1, 2], [3, 4]),
         "(1,4) vs (2,3)": ([1, 4], [2, 3])}
for name, (g0, g1) in parts.items():
    y = np.isin(ser, g1).astype(int)
    out = []
    for X, tag in ((M, "gerakan"), (S, "statis")):
        hit = tot = 0
        for L in sorted(set(loc)):
            tr, te = loc != L, loc == L
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            cent = [Ztr[y[tr] == c].mean(0) if (y[tr] == c).any() else np.full(X.shape[1], 1e6)
                    for c in (0, 1)]
            pred = np.argmin(((Zte[:, None, :] - np.stack(cent)[None]) ** 2).sum(-1), 1)
            hit += (pred == y[te]).sum(); tot += te.sum()
        out.append((hit / max(tot, 1), tot))
    print(f"  {name:38s} gerakan={out[0][0]:.3f}  statis={out[1][0]:.3f}  (n={out[0][1]})")

print("\n" + "=" * 74)
print("VERDICT")
print("=" * 74)
s13 = res[(1, 3)][0]
s24 = res[(2, 4)][0]
sep = [k for k, v in res.items() if v[0] >= 0.75]
same = [k for k, v in res.items() if v[0] < 0.60]
print(f"  seri1 vs seri3 = {s13:.3f}   seri2 vs seri4 = {s24:.3f}  (peluang 0.500)")
print(f"  pasangan terpisah (>=0.75): {sep if sep else 'TIDAK ADA'}")
print(f"  pasangan tak terpisah (<0.60): {same if same else 'TIDAK ADA'}")
print()
if s13 < 0.65 and s24 < 0.65:
    print("  -> seri1~seri3 dan seri2~seri4 TIDAK bisa dibedakan.")
    print("     Konsisten dengan video lama: 4 seri = 2 gerakan diulang.")
    print("     Skema 'seri1..4 = 4 kelas' TIDAK didukung data.")
elif not same:
    print("  -> semua pasangan terpisah: 4 seri memang 4 gerakan berbeda.")
else:
    print("  -> sebagian terpisah. Perlu pengamatan visual untuk memastikan.")
print(f"\n  Pembanding penting: kalau STATIS >= GERAKAN pada pasangan yang")
print("  'terpisah', pemisahnya kondisi rekam, bukan gerakan.")
for a, b in pairs:
    am, as_ = res[(a, b)]
    if am >= 0.75 and as_ >= am - 0.05:
        print(f"    PERINGATAN seri{a}vs{b}: gerakan={am:.3f} statis={as_:.3f} -> confound latar")
