#!/usr/bin/env python3
"""Uji kelayakan skema 4 KELAS pada dataset drill tongkat baru.

Empat kelas (penangkis, pemukul, borgol, lalulintas) hanya masuk akal kalau
4 seri di dataset baru memang 4 GERAKAN BERBEDA. Kalau seri 1-4 hanya berisi
2 gerakan yang diulang (1=3, 2=4), maka 4 kelas tidak bisa dilabeli dari data
ini dan klaim akurasi 4 kelas akan menyesatkan.

Uji:
  K1. GERAKAN saja  -> SERI (4 kelas), leave-one-LOKASI-out
  K2. STATIS saja   -> SERI (4 kelas), leave-one-LOKASI-out   <- confound latar
  K3. label acak    -> kontrol (harus ~0.25)
  K4. pasangan seri: berapa persen window seri A terkecoh jadi seri B
  K5. matriks kemiripan gerakan antar seri (apakah 1~3 dan 2~4?)

Kalau K1 jelas > K2, gerakan memang membedakan seri.
Kalau K2 juga tinggi, seri terpisah karena kondisi rekam, bukan gerakan.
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
print(f"klip={len(keys)}  lokasi={sorted(set(loc))}  seri={sorted(set(ser))}")
print(f"klip per seri: {[(s, int((ser == s).sum())) for s in sorted(set(ser))]}")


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
    n, sc = nrm(xy)
    vel = np.diff(n, axis=0, prepend=n[:1])
    vmag = np.linalg.norm(vel[:, BODY], axis=2)
    ang = angles(n)
    # bandingkan distribusi gerak, BUKAN skala/posisi
    return np.array([
        np.nanmean(vmag), np.nanmax(vmag), np.nanstd(vmag),
        np.nanpercentile(vmag, 50), np.nanpercentile(vmag, 90), np.nanpercentile(vmag, 99),
        np.nanstd(ang), np.nanmax(ang) - np.nanmin(ang),
        *np.nanpercentile(ang, 10, axis=0), *np.nanpercentile(ang, 90, axis=0),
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
print(f"dimensi: gerakan={M.shape[1]} statis={S.shape[1]}")


def lovo(X, y, folds, k, seed=0):
    rng = np.random.default_rng(seed)
    hit = tot = 0
    cm = np.zeros((k, k), int)
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        if te.sum() == 0 or tr.sum() == 0:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        cent = np.stack([Ztr[y[tr] == c].mean(0) if (y[tr] == c).any() else np.full(X.shape[1], 1e6)
                         for c in range(k)])
        pred = np.argmin(((Zte[:, None, :] - cent[None]) ** 2).sum(-1), 1)
        hit += (pred == y[te]).sum(); tot += te.sum()
        for t, p in zip(y[te], pred):
            cm[t, p] += 1
    return hit / max(tot, 1), tot, cm


y4 = ser - 1
print("\n=== K1. GERAKAN saja -> SERI (4 kelas), leave-one-LOKASI-out ===")
a1, n1, cm1 = lovo(M, y4, loc, 4)
print(f"  acc={a1:.3f}  n={n1}  peluang=0.250  lift={a1/0.25:.2f}x")

print("\n=== K2. STATIS saja -> SERI (4 kelas), leave-one-LOKASI-out ===")
a2, n2, cm2 = lovo(S, y4, loc, 4)
print(f"  acc={a2:.3f}  n={n2}  peluang=0.250  lift={a2/0.25:.2f}x")

print("\n=== K3. kontrol label ACAK (20x) ===")
rng = np.random.default_rng(7)
accs = [lovo(M, rng.permutation(y4), loc, 4)[0] for _ in range(20)]
print(f"  rata2={np.mean(accs):.3f}  min={min(accs):.3f}  maks={max(accs):.3f}")

print("\n=== K4. matriks kebingungan (K1, GERAKAN) ===")
print("        " + " ".join(f"pred{s+1:>2}" for s in range(4)))
for i in range(4):
    row = cm1[i]
    print(f"  seri{i+1} " + " ".join(f"{v:>6d}" for v in row) + f"   (n={row.sum()})")

print("\n=== K5. kemiripan gerakan antar seri (rata2 fitur per seri) ===")
Zs = (M - M.mean(0)) / (M.std(0) + 1e-9)
prof = np.stack([Zs[y4 == s].mean(0) for s in range(4)])   # (4, D) profil per seri
C = np.corrcoef(prof)
print("        " + " ".join(f"seri{s+1:>2}" for s in range(4)))
for i in range(4):
    print(f"  seri{i+1} " + " ".join(f"{C[i, j]:>6.2f}" for j in range(4)))
off = C[~np.eye(4, dtype=bool)]
print(f"\n  korelasi antar-seri: min={off.min():.2f} maks={off.max():.2f} rata2={off.mean():.2f}")
print(f"  1~3={C[0,2]:.2f}  2~4={C[1,3]:.2f}  (kalau ~1.0 -> dua pasang = 2 gerakan, bukan 4)")

print("\n=== K6. seberapa besar confound statis? (jarak centroid per seri) ===")
Zs2 = (S - S.mean(0)) / (S.std(0) + 1e-9)
profS = np.stack([Zs2[y4 == s].mean(0) for s in range(4)])
for i in range(4):
    for j in range(i + 1, 4):
        d = np.linalg.norm(profS[i] - profS[j])
        print(f"  statis seri{i+1}~seri{j+1}: jarak centroid = {d:.2f}")

print("\n=== VERDICT ===")
if a1 >= 0.60 and a1 > a2 + 0.15:
    print("  4 seri TERPISAH oleh GERAKAN -> skema 4 kelas layak DIUJI.")
    print("  Tapi label yang benar per seri HARUS dari pengamatan visual, bukan diasumsikan.")
elif a2 >= a1:
    print("  4 seri terpisah terutama oleh KONDISI REKAM, bukan gerakan.")
    print("  Akurasi 4 kelas akan mengukur 'mengenali lokasi/kamera'. TIDAK SAH.")
else:
    print("  4 seri TIDAK terpisah jelas -> 4 kelas tidak bisa dilabeli dari data ini.")
print(f"\n  angka: gerakan={a1:.3f}  statis={a2:.3f}  acak={np.mean(accs):.3f}")
