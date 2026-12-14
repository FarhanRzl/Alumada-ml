#!/usr/bin/env python3
"""Uji ulang setelah koreksi: label != gerakan.

KOREKSI DARI USER:
  seri 1 dan seri 3 = gerakan BERBEDA, keduanya BERLABEL "penangkis"
  seri 2 dan seri 4 = gerakan BERBEDA, keduanya BERLABEL "pemukul"

Konsekuensi: dataset drill punya 4 GERAKAN berbeda tapi 2 LABEL.
Ini bukan "2 gerakan diulang" seperti yang saya simpulkan dari pemisahan
lemah (0.643) -- pemisahan lemah itu wajar kalau variasi antar-serinya
lebih kecil dari jarak antar-label.

Uji yang benar sekarang:
  T1. 2 kelas LABEL (penangkis={s1,s3} vs pemukul={s2,s4}), LSTM, LOVO
  T2. 4 kelas SERI (s1,s2,s3,s4), LSTM, LOVO  <- apakah 4 gerakan terpisah?
  T3. TRANSFER LINTAS-VARIASI: latih di s1+s2 -> uji di s3+s4 (dan sebaliknya)
      Ini uji paling penting: kalau label benar-benar diabstraksi, model yang
      hanya melihat varian A harus bisa menebak label varian B.
  T4. kontrol fitur STATIS (confound latar)
  T5. label acak (kontrol)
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

clips, META = {}, {}
for p in sorted(W.glob("*.npz")):
    z = np.load(p, allow_pickle=True)
    clips[p.stem] = (z["xy"].astype(np.float64), z["vis"].astype(np.float64))
    META[p.stem] = json.loads(str(z["meta"][0]))
keys = sorted(clips)
loc = np.array([int(k.split("__")[0]) for k in keys])
ser = np.array([int(k.split("__")[1]) for k in keys])
# label: seri ganjil = penangkis(0), genap = pemukil(1)
lab = np.where(ser % 2 == 1, 0, 1)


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


def static_of(k):
    xy, vis = clips[k]
    hp = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    m = META[k]
    cx, cy = m["scale_w"] / 2, m["scale_h"] / 2
    axi = (xy[:, 23] + xy[:, 24]) / 2 - sh
    return np.nan_to_num([
        sc / m["scale_h"],
        np.nanmedian(np.linalg.norm(xy[:, 11] - xy[:, 12], axis=1)) / sc,
        np.nanmedian(np.hypot(sh[:, 0] - cx, sh[:, 1] - cy)) / sc,
        np.nanmedian(np.abs(axi[:, 0]) / np.maximum(np.abs(axi[:, 1]), 1e-6)),
        np.nanmedian(np.maximum(xy[:, 27, 1], xy[:, 28, 1])) / m["scale_h"],
        np.nanmedian(vis[:, BODY].mean(1)),
    ])


F = {k: feats(*clips[k]) for k in keys}
S = {k: static_of(k) for k in keys}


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


def fit(clip_keys, label_fn, k, epochs=40, seed=0):
    Xs, ys = [], []
    for c in clip_keys:
        w = win(F[c])
        Xs += w; ys += [label_fn(c)] * len(w)
    X = np.stack(Xs); y = np.array(ys)
    torch.manual_seed(seed)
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
    return net


def pred(net, c):
    w = win(F[c])
    with torch.no_grad():
        p = torch.softmax(net(torch.from_numpy(np.stack(w))), 1).numpy()
    return int(p.mean(0).argmax())


def lovo(label_fn, k, seeds=(0, 1)):
    best = []
    for seed in seeds:
        hit = tot = 0
        for L in sorted(set(loc)):
            tr = [keys[i] for i in range(len(keys)) if loc[i] != L]
            te = [keys[i] for i in range(len(keys)) if loc[i] == L]
            net = fit(tr, label_fn, k, seed=seed)
            for c in te:
                hit += pred(net, c) == label_fn(c); tot += 1
        best.append(hit / tot)
    return float(np.mean(best))


print(f"klip={len(keys)}  seri={sorted(set(ser))}  lokasi={sorted(set(loc))}")
print(f"klip/label: penangkis={int((lab==0).sum())} pemukul={int((lab==1).sum())}")
print(f"klip/seri:  " + "  ".join(f"s{s}={int((ser==s).sum())}" for s in sorted(set(ser))))

L2 = lambda c: 0 if int(c.split("__")[1]) % 2 == 1 else 1     # label
L4 = lambda c: int(c.split("__")[1]) - 1                       # seri

print("\n=== T1. 2 kelas LABEL (penangkis vs pemukul), LSTM LOVO ===")
a1 = lovo(L2, 2)
print(f"  acc={a1:.3f}  peluang=0.500  lift={a1/0.5:.2f}x")

print("\n=== T2. 4 kelas SERI, LSTM LOVO ===")
a2 = lovo(L4, 4)
print(f"  acc={a2:.3f}  peluang=0.250  lift={a2/0.25:.2f}x")

print("\n=== T3. TRANSFER LINTAS-VARIASI (uji paling penting) ===")
print("  latih hanya varian A (seri 1,2) -> uji varian B (seri 3,4), dan sebaliknya")
for tr_seri, te_seri, nm in [((1, 2), (3, 4), "A(1,2) -> B(3,4)"),
                             ((3, 4), (1, 2), "B(3,4) -> A(1,2)")]:
    hit = tot = 0
    for seed in (0, 1):
        tr = [k for k in keys if int(k.split("__")[1]) in tr_seri]
        net = fit(tr, L2, 2, epochs=40, seed=seed)
        for k in keys:
            if int(k.split("__")[1]) in te_seri:
                hit += pred(net, k) == L2(k); tot += 1
    print(f"  {nm}: {hit}/{tot} = {hit/tot:.3f}  (2 seed digabung, peluang 0.500)")

print("\n=== T4. kontrol: fitur STATIS saja -> LABEL, LOVO ===")


def fit_static(clip_keys, label_fn, k, seed=0):
    X = np.stack([S[c] for c in clip_keys])
    y = np.array([label_fn(c) for c in clip_keys])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    cent = np.stack([Z[y == c].mean(0) if (y == c).any() else np.full(X.shape[1], 1e6)
                     for c in range(k)])
    return cent


hit = tot = 0
for L in sorted(set(loc)):
    tr = [keys[i] for i in range(len(keys)) if loc[i] != L]
    te = [keys[i] for i in range(len(keys)) if loc[i] == L]
    cent = fit_static(tr, L2, 2)
    mu = np.stack([S[c] for c in tr]).mean(0)
    sd = np.stack([S[c] for c in tr]).std(0) + 1e-9
    for c in te:
        z = (S[c] - mu) / sd
        p = int(np.argmin(((z[None] - cent) ** 2).sum(-1)))
        hit += p == L2(c); tot += 1
print(f"  statis -> label: acc={hit/tot:.3f} (n={tot}, peluang 0.500)")

print("\n=== T5. kontrol label ACAK ===")
rng = np.random.default_rng(3)
perm = list(keys); rng.shuffle(perm)
rnd = {k: L2(perm[i]) for i, k in enumerate(keys)}
accs = []
for seed in (0, 1):
    h = t = 0
    for L in sorted(set(loc)):
        tr = [keys[i] for i in range(len(keys)) if loc[i] != L]
        te = [keys[i] for i in range(len(keys)) if loc[i] == L]
        net = fit(tr, lambda c: rnd[c], 2, seed=seed)
        for c in te:
            h += pred(net, c) == rnd[c]; t += 1
    accs.append(h / t)
print(f"  label acak: acc={np.mean(accs):.3f}")

print("\n" + "=" * 70)
print("BACAAN")
print("=" * 70)
print(f"  2 kelas LABEL        : {a1:.3f}  (peluang 0.500)")
print(f"  4 kelas SERI         : {a2:.3f}  (peluang 0.250)")
print(f"  statis -> label      : {hit/tot:.3f}")
print(f"  label acak           : {np.mean(accs):.3f}")
print()
if a1 > 0.70:
    print("  Label penangkis/pemukul DIKENALI model lintas lokasi.")
elif a1 > 0.58:
    print("  Sinyal label lemah tapi ada. Perlu lebih banyak data.")
else:
    print("  Label TIDAK dikenali dari gerakan pada data ini.")
if a2 > 0.40:
    print("  4 SERI terpisah jelas -> 4 kelas berbasis seri LAYAK.")
elif a2 > 0.31:
    print("  4 SERI terpisah lemah -> 4 kelas berbasis seri berisiko.")
else:
    print("  4 SERI tidak terpisah -> jangan pakai 4 kelas berbasis seri.")
