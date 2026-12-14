#!/usr/bin/env python3
"""Uji penentu: apakah 'seri 1..4' terbaca dari KINEMATIKA saja (tanpa posisi
absolut, tanpa visibility, tanpa latar)?

  V1 angles-only  : 8 sudut sendi + kecepatannya -> 16 dim
  V2 full         : 68 dim (posisi relatif + visibilitas) sebagai pembanding
Keduanya leave-one-LOKASI-out (7 fold), plus kontrol label diacak,
plus matriks kebingungan kelas.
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


def features(z):
    xy = z["xy"].astype(np.float64); vis = z["vis"].astype(np.float64)
    hp = (xy[:, 23] + xy[:, 24]) / 2; sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = np.maximum(np.linalg.norm(sh - hp, axis=1), 1e-3)
    rel = (xy - hp[:, None, :]) / sc[:, None, None]
    ang = []
    for a, b, c in TRI:
        v1, v2 = rel[:, b] - rel[:, a], rel[:, c] - rel[:, a]
        n1 = np.linalg.norm(v1, axis=1); n2 = np.linalg.norm(v2, axis=1)
        cs = np.clip((v1 * v2).sum(1) / np.maximum(n1 * n2, 1e-9), -1, 1)
        ang.append(np.degrees(np.arccos(cs)) / 180.0)
    ang = np.stack(ang, axis=1)
    ang_v = np.diff(ang, axis=0, prepend=ang[:1])
    full = np.concatenate([rel[:, BODY].reshape(len(xy), -1),
                           np.diff(rel[:, BODY], axis=0, prepend=rel[:1, BODY]).reshape(len(xy), -1),
                           ang, vis[:, BODY]], axis=1)
    return (np.nan_to_num(ang).astype(np.float32),
            np.nan_to_num(ang_v).astype(np.float32),
            np.nan_to_num(full).astype(np.float32))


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


def cv(data, lab, key, folds, n_cls, epochs=25, seed=0):
    conf = np.zeros((n_cls, n_cls), int)
    hit_all = []
    for g in folds:
        tr = [c for c in data if data[c]["folder"] != g]
        te = [c for c in data if data[c]["folder"] == g]
        Wtr, ytr = [], []
        for c in tr:
            w = windows(data[c][key]); Wtr += w; ytr += [lab[c]] * len(w)
        Wte, cid = [], []
        for c in te:
            w = windows(data[c][key]); Wte += w; cid += [c] * len(w)
        if not Wte:
            continue
        p = train_predict(np.stack(Wtr), np.array(ytr), np.stack(Wte), n_cls, epochs, seed)
        cid = np.array(cid)
        for c in te:
            if (cid == c).any():
                pr = int(p[cid == c].mean(0).argmax())
                conf[lab[c], pr] += 1
                hit_all.append(pr == lab[c])
    return float(np.mean(hit_all)), conf, hit_all


def main():
    data = {}
    for f in sorted(POSE.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"][0]))
        a, av, full = features(z)
        data[f.stem] = dict(A=a, AV=av, F=full, folder=meta["folder"], seri=meta["seri"])
    folds = [f"Drill tongkat {i}" for i in [1, 2, 3, 4, 5, 7, 8]]
    lab = {c: data[c]["seri"] - 1 for c in data}

    print("=== V1: sudut sendi saja (8 dim, tanpa kecepatan) ===")
    for k, nm in [("A", "sudut"), ("AV", "sudut+kecepatannya")]:
        for s in range(2):
            acc, conf, _ = cv(data, lab, k, folds, 4, seed=s)
            print(f"  {nm:18s} seed{s}: acc_clip={acc:.3f}")
    accA, confA, _ = cv(data, lab, "A", folds, 4, seed=0)
    print("  matriks kebingungan (baris=seri asli, kolom=tebakan):")
    print("      " + " ".join(f"s{j+1:>3d}" for j in range(4)))
    for i in range(4):
        print(f"    s{i+1} " + " ".join(f"{confA[i,j]:4d}" for j in range(4)))
    print("  (uji ini memakai 8 sudut sendi saja -- tidak ada posisi, latar, pakaian, atau visibility)")

    print("\n=== V2: fitur penuh (68 dim) ===")
    accF, confF, _ = cv(data, lab, "F", folds, 4, seed=0)
    print(f"  acc_clip={accF:.3f}")

    print("\n=== V3: kontrol label diacak pada sudut-saja ===")
    rng = np.random.default_rng(0)
    for s in range(3):
        perm = rng.permutation(list(data))
        sh = {c: lab[p] for c, p in zip(data, perm)}
        a, _, _ = cv(data, sh, "A", folds, 4, seed=s)
        print(f"  permutasi {s+1}: acc_clip={a:.3f}")

    print("\n=== V4: bisakah LOKASI ditebak dari sudut sendi saja? (28 fold) ===")
    fo = sorted({v["folder"] for v in data.values()})
    labl = {c: fo.index(data[c]["folder"]) for c in data}
    hits = []
    for c in data:
        tr = [x for x in data if x != c]
        Wtr, ytr = [], []
        for x in tr:
            w = windows(data[x]["A"]); Wtr += w; ytr += [labl[x]] * len(w)
        Wt = windows(data[c]["A"])
        p = train_predict(np.stack(Wtr), np.array(ytr), np.stack(Wt), 7)
        hits.append(int(p.mean(0).argmax() == labl[c]))
    print(f"  acc_clip={np.mean(hits):.3f} (peluang 0.143, lift {np.mean(hits)/0.143:.2f}x)")

    json.dump({"acc_angles_seri": accA, "acc_full_seri": accF, "conf": confA.tolist()},
              open("/home/farharzl/.hermes/cache/scratch/drillds/kinematics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
