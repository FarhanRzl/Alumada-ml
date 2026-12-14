#!/usr/bin/env python3
"""Kontrol untuk T1 (4 kelas seri) — apakah 0,82 itu benar-benar gerakan?

  C1 — label seri diacak (permutasi). Kalau akurasi tetap tinggi, pipa
       evaluasi bocor; kalau jatuh ke peluang, evaluasinya sah.
  C2 — T1 hanya memakai 5 statistik TINGKAT KLIP (tanpa urutan frame):
       durasi, median kecepatan ternormalisasi, fraksi jeda, torso px,
       bahu/torso. Kalau akurasi tinggal-1-lokasi tinggi, "seri" terkunci
       pada artefak rekaman (durasi/intensitas), bukan pola gerakan.
  C3 — pembanding: tebak kelas terbanyak (dua model: seri & lokasi).
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

POSE = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
SEQ, STR = 48, 8
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
TRI = [(11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
       (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]


def feats(z):
    xy = z["xy"].astype(np.float64); vis = z["vis"].astype(np.float64)
    hp = (xy[:, 23] + xy[:, 24]) / 2; sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = np.maximum(np.linalg.norm(sh - hp, axis=1), 1e-3)
    rel = (xy - hp[:, None, :]) / sc[:, None, None]
    parts = [rel[:, BODY].reshape(len(xy), -1)]
    parts.append(np.diff(rel[:, BODY], axis=0, prepend=rel[:1, BODY]).reshape(len(xy), -1))
    ang = []
    for a, b, c in TRI:
        v1, v2 = rel[:, b] - rel[:, a], rel[:, c] - rel[:, a]
        n1 = np.linalg.norm(v1, axis=1); n2 = np.linalg.norm(v2, axis=1)
        cs = np.clip((v1 * v2).sum(1) / np.maximum(n1 * n2, 1e-9), -1, 1)
        ang.append(np.degrees(np.arccos(cs)) / 180.0)
    parts.append(np.stack(ang, axis=1))
    parts.append(vis[:, BODY])
    return np.nan_to_num(np.concatenate(parts, axis=1)).astype(np.float32), sc


def windows(X):
    return [X[s:s + SEQ] for s in range(0, max(len(X) - SEQ + 1, 0), STR)]


class Net(nn.Module):
    def __init__(self, dim, n_cls, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(dim, hid, 1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid, n_cls))

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1])


def train_predict(Xtr, ytr, Xte, n_cls, epochs=25, seed=0):
    torch.manual_seed(seed)
    net = Net(Xtr.shape[-1], n_cls)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            idx = perm[i:i + 64]
            opt.zero_grad(); lossf(net(Xt[idx]), yt[idx]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.from_numpy(Xte)), 1).numpy()


def loose_cv(data, lab, folds, n_cls, epochs=25, seed=0, Xkey="X"):
    rows = []
    for g in folds:
        tr = [c for c in data if data[c]["folder"] != g]
        te = [c for c in data if data[c]["folder"] == g]
        if not tr or not te:
            continue
        if Xkey == "X":
            Wtr, ytr = [], []
            for c in tr:
                w = windows(data[c]["X"]); Wtr += w; ytr += [lab[c]] * len(w)
            Wte, cid = [], []
            for c in te:
                w = windows(data[c]["X"]); Wte += w; cid += [c] * len(w)
            p = train_predict(np.stack(Wtr), np.array(ytr), np.stack(Wte), n_cls, epochs, seed)
        else:
            Xtr = np.stack([data[c][Xkey] for c in tr]); ytr = np.array([lab[c] for c in tr])
            Xte = np.stack([data[c][Xkey] for c in te])
            p = train_predict(Xtr.reshape(len(Xtr), 1, -1), ytr,
                              Xte.reshape(len(Xte), 1, -1), n_cls, epochs, seed)
            cid = list(te)
        cid = np.array(cid)
        hit = [int(p[cid == c].mean(0).argmax() == lab[c]) for c in te if (cid == c).any()]
        rows.append(float(np.mean(hit)))
    return float(np.mean(rows)), rows


def main():
    data = {}
    for f in sorted(POSE.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"][0]))
        X, sc = feats(z)
        T = len(X)
        sp = np.linalg.norm(np.diff(X[:, :24].reshape(T, 12, 2), axis=0), axis=2).mean(1)
        m = np.median(sp)
        data[f.stem] = dict(X=X, folder=meta["folder"], seri=meta["seri"], fps=meta["fps"],
                            torso=float(np.median(sc)), T=T,
                            sec=T / meta["fps"],
                            med_speed=float(m), idle=float((sp < 0.25 * m).mean()),
                            sh_torso=float(np.median(np.linalg.norm(z["xy"][:, 11] - z["xy"][:, 12], axis=1) / np.maximum(sc, 1e-6))))
    folds = [f"Drill tongkat {i}" for i in [1, 2, 3, 4, 5, 7, 8]]
    lab_seri = {c: data[c]["seri"] - 1 for c in data}
    fo = sorted({v["folder"] for v in data.values()})
    lab_loc = {c: fo.index(data[c]["folder"]) for c in data}

    print("=== C1: T1 dengan label seri DIACAK (kontrol kebocoran) ===")
    rng = np.random.default_rng(0)
    for s in range(3):
        perm = rng.permutation(list(data))
        lab_shuf = {c: lab_seri[p] for c, p in zip(data, perm)}
        acc, rows = loose_cv(data, lab_shuf, folds, 4, seed=s)
        print(f"  permutasi {s+1}: acc_clip={acc:.3f}  per-fold={[round(x,2) for x in rows]}")

    print("\n=== C2: T1 hanya dari 5 statistik TINGKAT KLIP (tanpa urutan) ===")
    for c in data:
        data[c]["S"] = np.array([data[c]["sec"] / 100, data[c]["med_speed"] * 10,
                                 data[c]["idle"], data[c]["torso"] / 100, data[c]["sh_torso"]],
                                dtype=np.float32)
    acc, rows = loose_cv(data, lab_seri, folds, 4, Xkey="S")
    print(f"  acc_clip={acc:.3f}  per-fold={[round(x,2) for x in rows]}")
    print("  (peluang 0.25; kalau tinggi -> durasi/intensitas sudah memisahkan seri)")

    print("\n=== C3: kelas terbanyak ===")
    from collections import Counter
    cs = Counter(lab_seri.values())
    print(f"  seri: terbanyak = {cs.most_common(1)[0][1]}/{len(data)} = {cs.most_common(1)[0][1]/len(data):.3f}")
    cl = Counter(lab_loc.values())
    print(f"  lokasi: terbanyak = {cl.most_common(1)[0][1]}/{len(data)} = {cl.most_common(1)[0][1]/len(data):.3f}")

    print("\n=== C4: sebaran statistik tingkat klip menurut seri ===")
    print(f"  {'seri':6s} {'n':>3s} {'detik':>16s} {'med_speed':>18s} {'idle':>14s} {'torso':>14s}")
    for s in sorted(set(lab_seri.values())):
        v = [data[c] for c in data if lab_seri[c] == s]
        f = lambda k: f"{np.mean([x[k] for x in v]):.3f}±{np.std([x[k] for x in v]):.3f}"
        print(f"  {s+1:<6d} {len(v):3d} {f('sec'):>16s} {f('med_speed'):>18s} {f('idle'):>14s} {f('torso'):>14s}"
              f"  durasi={sorted(round(x['sec'],1) for x in v)}")


if __name__ == "__main__":
    main()
