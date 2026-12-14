#!/usr/bin/env python3
"""Tabel ablasi penentu: blok fitur mana yang membawa informasi apa?

Dua tugas, dua protokol evaluasi:
  T1  label = SERI (4 kelas)    leave-one-LOKASI-out (7 fold)  <- lokasi tak pernah dilihat
  T2  label = LOKASI (7 kelas)  leave-one-KLIP-out (28 fold)   <- uji kebocoran shortcut

Blok fitur:
  A  = 8 sudut sendi (kinematika murni, invarian posisi/skala/pencahayaan)
  P  = 24 posisi relatif pinggul / skala torso
  V  = 12 nilai visibility (oklusi, cahaya, jarak kamera -> proksi LOKASI)
  F  = gabungan penuh 68 dim
"""
from __future__ import annotations
import json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

POSE = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
SEQ, STR = 48, 8
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
TRI = [(11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
       (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]


def blocks(z):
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
    f = lambda x: np.nan_to_num(x).astype(np.float32)
    A = np.stack(ang, 1)
    P = rel[:, BODY].reshape(len(xy), -1)
    V = vis[:, BODY]
    return dict(A=f(A), P=f(P), V=f(V), F=f(np.concatenate([P, A, V], 1)))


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


def cv(data, lab, key, folds, n_cls, seeds=(0,)):
    """folds = list of (name, predicate). predicate(clip)->bool masuk test."""
    out = []
    for sd in seeds:
        hit = []
        for _, pred in folds:
            tr = [c for c in data if not pred(c)]
            te = [c for c in data if pred(c)]
            Wtr, ytr = [], []
            for c in tr:
                w = windows(data[c][key]); Wtr += w; ytr += [lab[c]] * len(w)
            Wte, cid = [], []
            for c in te:
                w = windows(data[c][key]); Wte += w; cid += [c] * len(w)
            if not Wte:
                continue
            p = train_predict(np.stack(Wtr), np.array(ytr), np.stack(Wte), n_cls, seed=sd)
            cid = np.array(cid)
            for c in te:
                if (cid == c).any():
                    hit.append(int(p[cid == c].mean(0).argmax() == lab[c]))
        out.append(float(np.mean(hit)))
    return float(np.mean(out)), out


def main():
    data = {}
    for f in sorted(POSE.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"][0]))
        data[f.stem] = dict(**blocks(z), folder=meta["folder"], seri=meta["seri"])
    folders = [f"Drill tongkat {i}" for i in [1, 2, 3, 4, 5, 7, 8]]
    lab_seri = {c: data[c]["seri"] - 1 for c in data}
    fo = sorted({v["folder"] for v in data.values()})
    lab_loc = {c: fo.index(data[c]["folder"]) for c in data}

    folds_seri = [(f, (lambda g: (lambda c: data[c]["folder"] == g))(g)) for g in folders]
    folds_loc = [(c, (lambda n: (lambda x: x == n))(c)) for c in data]

    res = {}
    print("=== TABEL ABLASI ===", flush=True)
    print(f"  {'blok':22s} {'dim':>4s} | {'T1 seri (LOVO)':>16s} | {'T2 lokasi (LOCO)':>18s}", flush=True)
    for key, nm in [("A", "sudut sendi"), ("P", "posisi relatif"), ("V", "visibility"), ("F", "penuh")]:
        t0 = time.time()
        a1, s1 = cv(data, lab_seri, key, folds_seri, 4, seeds=(0, 1))
        a2, s2 = cv(data, lab_loc, key, folds_loc, 7, seeds=(0,))
        res[key] = dict(name=nm, dim=int(data[list(data)[0]][key].shape[1]),
                        t1=a1, t1_seeds=s1, t2=a2, t2_seeds=s2)
        print(f"  {nm:22s} {res[key]['dim']:4d} | {a1:16.3f} | {a2:18.3f}   ({time.time()-t0:.0f}s)", flush=True)

    print("\n  peluang: T1=0.250  T2=0.143", flush=True)
    json.dump(res, open("/home/farharzl/.hermes/cache/scratch/drillds/ablation_table.json", "w"), indent=1)


if __name__ == "__main__":
    main()
