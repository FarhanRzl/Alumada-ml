#!/usr/bin/env python3
"""Uji permutasi: berapa akurasi yang muncul dari LABEL ACAK?

Kontrol T5 sebelumnya memberi 0.589 dengan label diacak, jauh di atas 0.500.
Dengan n=28 klip, variansi besar; tanpa distribusi null yang benar, angka 0.839
tidak bisa ditafsirkan. Skrip ini menjalankan LOVO yang SAMA pada label acak
berkali-kali untuk membangun null, lalu menghitung p-value angka asli.

Sekaligus: uji permutasi untuk 4 kelas seri.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

W = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
TRI = [(11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
       (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]
SEQ, STR = 48, 8
N_PERM = 15

clips = {}
for p in sorted(W.glob("*.npz")):
    z = np.load(p, allow_pickle=True)
    clips[p.stem] = (z["xy"].astype(np.float64), z["vis"].astype(np.float64))
keys = sorted(clips)
loc = np.array([int(k.split("__")[0]) for k in keys])
ser = np.array([int(k.split("__")[1]) for k in keys])


def feats(xy, vis):
    hp = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    r = (xy - hp[:, None, :]) / sc
    ang = []
    for a, b, c in TRI:
        v1, v2 = r[:, b] - r[:, a], r[:, c] - r[:, a]
        cs = np.clip((v1 * v2).sum(1) / np.maximum(
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-9), -1, 1)
        ang.append(np.degrees(np.arccos(cs)) / 180.0)
    out = np.concatenate([
        r[:, BODY].reshape(len(xy), -1),
        np.diff(r[:, BODY], axis=0, prepend=r[:1, BODY]).reshape(len(xy), -1),
        np.stack(ang, 1), vis[:, BODY]], 1)
    return np.nan_to_num(out).astype(np.float32)


F = {k: feats(*clips[k]) for k in keys}


def win(X):
    return [X[s:s + SEQ] for s in range(0, max(len(X) - SEQ + 1, 0), STR)]


class Net(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.l = nn.LSTM(d, 64, 1, batch_first=True)
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, k))

    def forward(self, x):
        o, _ = self.l(x)
        return self.h(o[:, -1])


def run_lovo(label_map, k, seed=0, epochs=32):
    """Satu lintasan LOVO penuh. Kembalikan akurasi per klip."""
    hit = tot = 0
    torch.manual_seed(seed)
    for L in sorted(set(loc)):
        tr = [keys[i] for i in range(len(keys)) if loc[i] != L]
        te = [keys[i] for i in range(len(keys)) if loc[i] == L]
        Xs, ys = [], []
        for c in tr:
            w = win(F[c]); Xs += w; ys += [label_map[c]] * len(w)
        X = np.stack(Xs); y = np.array(ys)
        net = Net(X.shape[-1], k)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lf = nn.CrossEntropyLoss()
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
        for _ in range(epochs):
            net.train()
            pm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 64):
                ix = pm[i:i + 64]
                opt.zero_grad(); lf(net(Xt[ix]), yt[ix]).backward(); opt.step()
        net.eval()
        for c in te:
            w = win(F[c])
            with torch.no_grad():
                p = torch.softmax(net(torch.from_numpy(np.stack(w))), 1).numpy()
            hit += int(p.mean(0).argmax()) == label_map[c]; tot += 1
    return hit / tot


LAB2 = {k: (0 if int(k.split("__")[1]) % 2 == 1 else 1) for k in keys}
LAB4 = {k: int(k.split("__")[1]) - 1 for k in keys}

print(f"klip={len(keys)}  permutasi={N_PERM}", flush=True)
print("\n=== angka ASLI ===", flush=True)
obs2 = run_lovo(LAB2, 2)
print(f"  2 kelas label : {obs2:.3f}  (peluang 0.500)", flush=True)
obs4 = run_lovo(LAB4, 4)
print(f"  4 kelas seri  : {obs4:.3f}  (peluang 0.250)", flush=True)

rng = np.random.default_rng(2026)
print(f"\n=== NULL: {N_PERM} permutasi label 2 kelas (sebaran tetap 14/14) ===", flush=True)
null2 = []
for i in range(N_PERM):
    perm = list(keys); rng.shuffle(perm)
    vals = [LAB2[k] for k in perm]
    rnd = {k: vals[j] for j, k in enumerate(keys)}
    a = run_lovo(rnd, 2)
    null2.append(a)
    print(f"  perm {i+1:2d}: {a:.3f}", flush=True)

print(f"\n=== NULL: {N_PERM} permutasi label 4 kelas (sebaran tetap 7/7/7/7) ===", flush=True)
null4 = []
for i in range(N_PERM):
    perm = list(keys); rng.shuffle(perm)
    vals = [LAB4[k] for k in perm]
    rnd = {k: vals[j] for j, k in enumerate(keys)}
    a = run_lovo(rnd, 4)
    null4.append(a)
    print(f"  perm {i+1:2d}: {a:.3f}", flush=True)

null2 = np.array(null2); null4 = np.array(null4)
p2 = (null2 >= obs2).sum() / len(null2)
p4 = (null4 >= obs4).sum() / len(null4)

print("\n" + "=" * 66)
print("RINGKASAN UJI PERMUTASI")
print("=" * 66)
print(f"  2 kelas: asli={obs2:.3f}  null mean={null2.mean():.3f} SD={null2.std():.3f} "
      f"maks={null2.max():.3f}   p={p2:.3f}  ({N_PERM} perm)")
print(f"  4 kelas: asli={obs4:.3f}  null mean={null4.mean():.3f} SD={null4.std():.3f} "
      f"maks={null4.max():.3f}   p={p4:.3f}  ({N_PERM} perm)")
print(f"\n  lift di atas null: 2 kelas = {obs2-null2.mean():+.3f}  4 kelas = {obs4-null4.mean():+.3f}")
z2 = (obs2 - null2.mean()) / (null2.std() + 1e-9)
z4 = (obs4 - null4.mean()) / (null4.std() + 1e-9)
print(f"  z-score: 2 kelas = {z2:.2f}   4 kelas = {z4:.2f}")
print(f"\n  p terkecil yang bisa dicapai dengan {N_PERM} perm = {1/(N_PERM+1):.3f}")

json.dump(dict(obs2=float(obs2), obs4=float(obs4),
               null2=null2.tolist(), null4=null4.tolist(),
               p2=float(p2), p4=float(p4), z2=float(z2), z4=float(z4),
               n_perm=N_PERM),
          open("/home/farharzl/.hermes/cache/scratch/drillds/perm_test.json", "w"), indent=1)
print("\n-> perm_test.json")
