#!/usr/bin/env python3
"""Hipotesis yang belum diuji: apakah pemetaan label video LAMA berlaku di data BARU?

Video lama (SEGMEN-TERVERIFIKASI.md):
    SERI 1 -> penangkis      SERI 3 -> penangkis
    SERI 2 -> pemukul        SERI 4 -> pemukul
Pola: seri GANJIL = penangkis, seri GENAP = pemukul.

Uji sebelumnya hanya membandingkan "seri sama" vs "seri beda" dan menemukan
selisih 0%. Pengelompokan yang benar menurut hipotesis itu adalah PARITAS
(1&3 lawan 2&4), bukan kesamaan seri. Belum pernah diuji.

Tiga uji:
  H1  korelasi histogram sudut  : paritas vs kesamaan-seri
  H2  jarak lintasan ternormalisasi (dengan penyelarasan waktu)
  H3  LSTM 2 kelas paritas, leave-one-LOKASI-out  (label tak pernah dilihat
      per lokasi -> kalau menang, pemetaan lama memang berlaku)
"""
from __future__ import annotations
import itertools, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

POSE = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
TRI = [(11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
       (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]
SEQ, STR = 48, 8


def load_raw(n):
    z = np.load(POSE / f"{n}.npz", allow_pickle=True)
    return z["xy"].astype(np.float64), z["vis"].astype(np.float64)


def rel_body(xy):
    hp = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
    r = (xy[:, BODY] - hp[:, None, :]) / sc
    ok = ~np.isnan(r).any(axis=(1, 2))
    return r[ok], np.diff(r[ok], axis=0)


def angles(xy):
    hp = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))  # skalar
    r = (xy - hp[:, None, :]) / sc
    out = []
    for a, b, c in TRI:
        v1, v2 = r[:, b] - r[:, a], r[:, c] - r[:, a]
        n1 = np.linalg.norm(v1, axis=1); n2 = np.linalg.norm(v2, axis=1)
        cs = np.clip((v1 * v2).sum(1) / np.maximum(n1 * n2, 1e-9), -1, 1)
        out.append(np.degrees(np.arccos(cs)) / 180.0)
    return np.stack(out, 1)


def hist_of(a, nb=12):
    H = []
    for j in range(a.shape[1]):
        h, _ = np.histogram(a[:, j], bins=nb, range=(0, 1))
        H.append(h / max(h.sum(), 1))
    return np.concatenate(H)


def main():
    files = sorted(POSE.glob("*.npz"))
    names = [f.stem for f in files]
    raw = {n: load_raw(n) for n in names}
    ang = {n: angles(raw[n][0]) for n in names}
    hist = {n: hist_of(ang[n]) for n in names}
    seri = {n: int(n.split("__")[1]) for n in names}
    fold = {n: n.split("__")[0] for n in names}
    # hipotesis: ganjil = penangkis (0), genap = pemukul (1)
    par = {n: (seri[n] % 2 == 0) for n in names}

    print("=== H1: korelasi histogram sudut, 3 pengelompokan ===")
    for label, fn in [
        ("paritas (1,3)vs(2,4)", lambda a, b: par[a] == par[b]),
        ("seri sama", lambda a, b: seri[a] == seri[b]),
        ("folder sama", lambda a, b: fold[a] == fold[b]),
    ]:
        yes, no = [], []
        for a, b in itertools.combinations(names, 2):
            r = float(np.corrcoef(hist[a], hist[b])[0, 1])
            (yes if fn(a, b) else no).append(r)
        d = np.mean(yes) - np.mean(no)
        print(f"  {label:22s} dalam={np.mean(yes):.4f} (n={len(yes):3d})  "
              f"luar={np.mean(no):.4f} (n={len(no):3d})  selisih={d:+.4f}")

    print("\n=== H2: jarak lintasan (selaras waktu, buang translasi) ===")
    rel = {n: rel_body(raw[n][0]) for n in names}
    mag = {n: float(np.sqrt((rel[n][1] ** 2).sum(axis=2)).mean()) for n in names}
    ref = float(np.median(list(mag.values())))

    def aerr(va, vb, mx=20, st=2):
        best = None
        for s in range(-mx, mx + 1, st):
            if s >= 0:
                a, b = va[s:], vb[:len(vb) - s] if s else vb
            else:
                a, b = va[:len(va) + s], vb[-s:]
            k = min(len(a), len(b))
            if k < 60:
                continue
            a, b = a[:k], b[:k]
            if np.isnan(a).any() or np.isnan(b).any():
                continue
            d = a - b - (a - b).mean(axis=1, keepdims=True)
            e = float(np.sqrt((d ** 2).sum(axis=2)).mean())
            if best is None or e < best:
                best = e
        return best

    pairs = []
    for a, b in itertools.combinations(names, 2):
        e = aerr(rel[a][1], rel[b][1])
        if e:
            pairs.append((a, b, e / ref))
    for label, fn in [
        ("paritas sama", lambda a, b: par[a] == par[b]),
        ("seri sama", lambda a, b: seri[a] == seri[b]),
        ("folder sama", lambda a, b: fold[a] == fold[b]),
    ]:
        yes = [r for a, b, r in pairs if fn(a, b)]
        no = [r for a, b, r in pairs if not fn(a, b)]
        d = np.mean(yes) - np.mean(no)
        print(f"  {label:22s} dalam={np.mean(yes):.3f} (n={len(yes):3d})  "
              f"luar={np.mean(no):.3f} (n={len(no):3d})  selisih={d:+.3f}"
              f"   {'<- lebih MIRIP' if d < 0 else '<- lebih BEDA'}")

    print("\n=== H3: LSTM 2 kelas paritas, leave-one-LOKASI-out (7 fold) ===")
    feats = {}
    for n in names:
        xy, vis = raw[n]
        hp = (xy[:, 23] + xy[:, 24]) / 2; sh = (xy[:, 11] + xy[:, 12]) / 2
        sc = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
        r = (xy - hp[:, None, :]) / sc
        f = np.concatenate([r[:, BODY].reshape(len(xy), -1),
                            np.diff(r[:, BODY], axis=0, prepend=r[:1, BODY]).reshape(len(r), -1),
                            ang[n], vis[:, BODY]], 1)
        feats[n] = np.nan_to_num(f).astype(np.float32)

    class Net(nn.Module):
        def __init__(self, d, k, hid=64):
            super().__init__()
            self.l = nn.LSTM(d, hid, 1, batch_first=True)
            self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid, k))

        def forward(self, x):
            o, _ = self.l(x)
            return self.h(o[:, -1])

    def win(X):
        return [X[s:s + SEQ] for s in range(0, max(len(X) - SEQ + 1, 0), STR)]

    def run(n_cls, lab, tag):
        allhit = []
        for g in sorted(set(fold.values())):
            tr = [n for n in names if fold[n] != g]
            te = [n for n in names if fold[n] == g]
            W, y = [], []
            for n in tr:
                w = win(feats[n]); W += w; y += [int(lab[n])] * len(w)
            Wt, cid = [], []
            for n in te:
                w = win(feats[n]); Wt += w; cid += [n] * len(w)
            torch.manual_seed(0)
            net = Net(W[0].shape[-1], n_cls)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
            lf = nn.CrossEntropyLoss()
            Xt, yt = torch.from_numpy(np.stack(W)), torch.from_numpy(np.array(y)).long()
            for _ in range(25):
                net.train()
                p = torch.randperm(len(Xt))
                for i in range(0, len(Xt), 64):
                    idx = p[i:i + 64]
                    opt.zero_grad(); lf(net(Xt[idx]), yt[idx]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                pr = torch.softmax(net(torch.from_numpy(np.stack(Wt))), 1).numpy()
            cid = np.array(cid)
            for n in te:
                if (cid == n).any():
                    allhit.append(int(pr[cid == n].mean(0).argmax() == int(lab[n])))
        acc = float(np.mean(allhit))
        # interval Wilson 95%
        k, N = int(round(acc * len(allhit))), len(allhit)
        z, ph = 1.96, k / N
        dd = 1 + z * z / N
        lo = (ph + z * z / (2 * N)) / dd - z * np.sqrt(ph * (1 - ph) / N + z * z / (4 * N * N)) / dd
        hi = (ph + z * z / (2 * N)) / dd + z * np.sqrt(ph * (1 - ph) / N + z * z / (4 * N * N)) / dd
        ch = 1 / n_cls
        print(f"  {tag:26s} acc_clip={acc:.3f} ({k}/{N})  peluang={ch:.3f}  "
              f"lift={acc/ch:.2f}x  CI95=[{lo:.2f};{hi:.2f}]")

    run(2, {n: par[n] for n in names}, "paritas ganjil/genap")
    run(4, {n: seri[n] - 1 for n in names}, "4 kelas seri (pembanding)")

    print("\n=== H3b: kontrol label paritas DIACAK ===")
    rng = np.random.default_rng(0)
    for s in range(3):
        perm = rng.permutation(names)
        sh = {n: par[p] for n, p in zip(names, perm)}
        run(2, sh, f"permutasi {s+1}")

    print("\n=== komposisi klip per kelas ===")
    c = {}
    for n in names:
        c[("pemukul" if par[n] else "penangkis")] = c.get(("pemukul" if par[n] else "penangkis"), 0) + 1
    print(" ", c)
    perd = {}
    for n in names:
        k = ("pemukul" if par[n] else "penangkis")
        perd.setdefault(k, set()).add(fold[n])
    for k, v in perd.items():
        print(f"  {k:10s}: {len(v)} lokasi berbeda -> {sorted(v)}")


if __name__ == "__main__":
    main()
