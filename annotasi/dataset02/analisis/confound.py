#!/usr/bin/env python3
"""Dua uji cepat yang menentukan apakah dataset ini bisa dipakai menguji model.

UJI A — latar bisa menebak LOKASI tanpa pose?
  Fitur: warna median latar + kecerahan + variansi (TANPA gerakan apa pun).
  Klasifikasi folder dengan leave-one-clip-out (nearest centroid).
  Kalau akurasinya tinggi, maka setiap kelas yang tumpang-tindih dengan lokasi
  akan bisa ditebak model dari latar, bukan dari gerakan.

UJI B — berapa banyak SUBJEK berbeda?
  Proxy proporsi tubuh (bahu/torso, pinggul/torso) — tidak terpengaruh jarak
  kamera karena ternormalisasi. Klaster per folder.
"""
from __future__ import annotations
import itertools, json
from pathlib import Path

import numpy as np

POSE = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
rows = json.load(open("/home/farharzl/.hermes/cache/scratch/drillds/feasibility.json"))

# ---- UJI A -----------------------------------------------------------------
X, y = [], []
for r in rows:
    X.append(r["bg_rgb"] + [r["lum"], r["bg_var"]])
    y.append(r["folder"])
X = np.array(X); y = np.array(y)
Xz = (X - X.mean(0)) / X.std(0)
folders = sorted(set(y))
correct = 0
pred_all = []
for i in range(len(Xz)):
    tr = np.arange(len(Xz)) != i
    cent = {f: Xz[tr & (y == f)].mean(0) for f in folders if (tr & (y == f)).any()}
    d = {f: np.linalg.norm(Xz[i] - c) for f, c in cent.items()}
    p = min(d, key=d.get)
    pred_all.append(p)
    correct += (p == y[i])
print("=== UJI A: tebak LOKASI dari warna latar saja (tanpa pose) ===")
print(f"  leave-one-clip-out akurasi = {correct}/{len(X)} = {correct/len(X):.3f}")
print(f"  peluang tebak (7 lokasi)   = {1/len(folders):.3f}  -> lift {correct/len(X)*len(folders):.1f}x")
# bingung matriks
print("  prediksi salah:")
for i in range(len(X)):
    if pred_all[i] != y[i]:
        print(f"    {rows[i]['clip']}  asli={y[i]}  tebak={pred_all[i]}")
# berapa folder yang latarnya benar-benar berbeda? jarak warna antar folder
cent_raw = {f: np.array([r["bg_rgb"] for r in rows if r["folder"] == f]).mean(0) for f in folders}
print("  jarak warna latar antar folder (0-441):")
for a, b in itertools.combinations(folders, 2):
    d = np.linalg.norm(cent_raw[a] - cent_raw[b])
    tag = "  <-- MIRIP" if d < 15 else ""
    if d < 30:
        print(f"    {a.replace('Drill tongkat ','L')} vs {b.replace('Drill tongkat ','L')}: {d:6.1f}{tag}")

# ---- UJI B -----------------------------------------------------------------
print("\n=== UJI B: proxy proporsi tubuh per folder (indikasi subjek/jarak) ===")
feat = {}
for f in sorted(POSE.glob("*.npz")):
    z = np.load(f, allow_pickle=True)
    xy = z["xy"]
    sh = np.linalg.norm(xy[:, 11] - xy[:, 12], axis=1)
    hip = np.linalg.norm(xy[:, 23] - xy[:, 24], axis=1)
    torso = np.linalg.norm((xy[:, 11] + xy[:, 12]) / 2 - (xy[:, 23] + xy[:, 24]) / 2, axis=1)
    ok = np.isfinite(torso) & (torso > 1)
    feat[f.stem] = (np.median(sh[ok] / torso[ok]), np.median(hip[ok] / torso[ok]))
print(f"  {'clip':8s} {'bahu/torso':>11s} {'pinggul/torso':>14s}")
byf = {}
for k, v in sorted(feat.items()):
    print(f"  {k:8s} {v[0]:11.3f} {v[1]:14.3f}")
    byf.setdefault(k.split('__')[0], []).append(v)
print(f"\n  {'folder':20s} {'bahu/torso':>11s} {'sd':>6s} {'pinggul/torso':>14s} {'sd':>6s}")
for k in sorted(byf, key=lambda s: int(s)):
    a = np.array(byf[k])
    print(f"  {'L'+k:20s} {a[:,0].mean():11.3f} {a[:,0].std():6.3f} {a[:,1].mean():14.3f} {a[:,1].std():6.3f}")
# sebaran seluruh klip: berapa kelompok?
a = np.array(list(feat.values()))
print(f"\n  bahu/torso seluruh 28 klip: min={a[:,0].min():.3f} p25={np.percentile(a[:,0],25):.3f} "
      f"p50={np.percentile(a[:,0],50):.3f} p75={np.percentile(a[:,0],75):.3f} max={a[:,0].max():.3f}")
