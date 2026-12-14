#!/usr/bin/env python3
"""Uji transfer DUA ARAH + apakah domain-shift bisa menjelaskan hasil peluang.

Hasil sebelumnya: TRAIN data lama (4 klip, label terverifikasi) -> TEST data baru
= 0,50-0,57 (peluang). Dua penjelasan yang harus dipisahkan:
  (a) label lama TIDAK berlaku di data baru        -> masalah pelabelan
  (b) domain-shift (kamera/latar/resolusi beda)    -> masalah generalisasi

Cara memisahkan:
  R1. train LAMA -> test BARU          (sudah: ~peluang)
  R2. train BARU  -> test LAMA         (kalau ~peluang juga -> simetris, bukan
                                        sekadar satu arah yang jelek)
  R3. train BARU  -> test BARU (LOVO)  (in-domain, batas atas yang bisa dicapai)
  R4. train LAMA  -> test LAMA (LOVO)  (in-domain pada data lama)

Kalau R3 tinggi tapi R1/R2 rendah -> sinyal ADA di data baru tapi TIDAK
kompatibel dengan data lama (label/domain tidak nyambung).
"""
from __future__ import annotations
import csv, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OLD = Path("/home/farharzl/Alumada/Machine Learning Project/annotasi/exp/stage7_final")
NEW = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
IDX = {"left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
       "left_wrist": 15, "right_wrist": 16, "left_hip": 23, "right_hip": 24,
       "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28}
BODY = list(IDX.values())
TRI = [(11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
       (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]
SEQ, STR = 48, 8
LAB_OLD = {"series_01": 0, "series_02": 1, "series_03": 0, "series_04": 1}


def feats(xy, vis):
    xy = np.asarray(xy, np.float64); vis = np.asarray(vis, np.float64)
    hp = (xy[:, 23] + xy[:, 24]) / 2; sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    r = (xy - hp[:, None, :]) / sc
    ang = []
    for a, b, c in TRI:
        v1, v2 = r[:, b] - r[:, a], r[:, c] - r[:, a]
        n1 = np.linalg.norm(v1, axis=1); n2 = np.linalg.norm(v2, axis=1)
        cs = np.clip((v1 * v2).sum(1) / np.maximum(n1 * n2, 1e-9), -1, 1)
        ang.append(np.degrees(np.arccos(cs)) / 180.0)
    return np.nan_to_num(np.concatenate([
        r[:, BODY].reshape(len(xy), -1),
        np.diff(r[:, BODY], axis=0, prepend=r[:1, BODY]).reshape(len(xy), -1),
        np.stack(ang, 1), vis[:, BODY]], 1)).astype(np.float32)


def load_old():
    out = {}
    for p in sorted(OLD.glob("pose_series_*.csv")):
        rows = list(csv.DictReader(open(p)))
        xy = np.full((len(rows), 33, 2), np.nan); vis = np.zeros((len(rows), 33))
        for i, r in enumerate(rows):
            for nm, j in IDX.items():
                xy[i, j, 0] = float(r[f"{nm}_x"]); xy[i, j, 1] = float(r[f"{nm}_y"])
                vis[i, j] = float(r[f"{nm}_v"])
        out[p.stem.replace("pose_", "")] = feats(xy, vis)
    return out


def load_new():
    out = {}
    for p in sorted(NEW.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        out[p.stem] = feats(z["xy"], z["vis"])
    return out


def win(X):
    return [X[s:s + SEQ] for s in range(0, max(len(X) - SEQ + 1, 0), STR)]


class Net(nn.Module):
    def __init__(self, d, hid=64):
        super().__init__()
        self.l = nn.LSTM(d, hid, 1, batch_first=True)
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid, 2))

    def forward(self, x):
        o, _ = self.l(x)
        return self.h(o[:, -1])


def train_on(feats_by_clip, label_of, epochs=40, seed=0):
    W, y = [], []
    for k, X in feats_by_clip.items():
        w = win(X)
        W += w; y += [label_of(k)] * len(w)
    X = np.stack(W); y = np.array(y)
    torch.manual_seed(seed)
    net = Net(X.shape[-1])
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
    return net, len(W)


def predict_clipwise(net, feats_by_clip):
    out = {}
    for k, X in feats_by_clip.items():
        w = win(X)
        if not w:
            continue
        with torch.no_grad():
            p = torch.softmax(net(torch.from_numpy(np.stack(w))), 1).numpy()
        out[k] = int(p.mean(0).argmax())
    return out


def main():
    old, new = load_old(), load_new()
    lab_old = {k: LAB_OLD[k] for k in old}
    lab_new = {k: (0 if int(k.split("__")[1]) % 2 == 1 else 1) for k in new}  # paritas

    print(f"lama {len(old)} klip / {sum(len(v) for v in old.values())} frame")
    print(f"baru {len(new)} klip / {sum(len(v) for v in new.values())} frame\n")

    print("=== R1. train LAMA -> test BARU (label paritas lama) ===")
    accs = []
    for seed in (0, 1, 2):
        net, ntr = train_on(old, lambda k: lab_old[k], seed=seed)
        pr = predict_clipwise(net, new)
        hit = sum(pr[k] == lab_new[k] for k in pr)
        accs.append(hit / len(pr))
        print(f"  seed{seed}: {hit}/{len(pr)} = {hit/len(pr):.3f}   (train {ntr} window)")
    print(f"  rata-rata R1 = {np.mean(accs):.3f}")

    print("\n=== R2. train BARU -> test LAMA (arah balik) ===")
    accs2 = []
    for seed in (0, 1, 2):
        net, ntr = train_on(new, lambda k: lab_new[k], seed=seed)
        pr = predict_clipwise(net, old)
        hit = sum(pr[k] == lab_old[k] for k in pr)
        accs2.append(hit / len(pr))
        print(f"  seed{seed}: {hit}/{len(pr)} = {hit/len(pr):.3f}   (train {ntr} window)")
    print(f"  rata-rata R2 = {np.mean(accs2):.3f}")

    print("\n=== R3. train BARU -> test BARU, leave-one-LOKASI-out (in-domain) ===")
    hits = tot = 0
    locs = sorted({int(k.split("__")[0]) for k in new})
    for L in locs:
        tr = {k: v for k, v in new.items() if int(k.split("__")[0]) != L}
        te = {k: v for k, v in new.items() if int(k.split("__")[0]) == L}
        net, _ = train_on(tr, lambda k: lab_new[k], epochs=30)
        pr = predict_clipwise(net, te)
        h = sum(pr[k] == lab_new[k] for k in pr)
        hits += h; tot += len(pr)
        print(f"  lokasi {L}: {h}/{len(pr)}")
    r3 = hits / tot
    print(f"  R3 total = {hits}/{tot} = {r3:.3f}  (peluang 0.500)")

    print("\n=== R4. train LAMA -> test LAMA, leave-one-CLIP-out (in-domain lama) ===")
    hits = tot = 0
    for c in sorted(old):
        tr = {k: v for k, v in old.items() if k != c}
        net, _ = train_on(tr, lambda k: lab_old[k], epochs=30)
        pr = predict_clipwise(net, {c: old[c]})
        h = sum(pr[k] == lab_old[k] for k in pr)
        hits += h; tot += len(pr)
        print(f"  {c}: {h}/{len(pr)}")
    print(f"  R4 total = {hits}/{tot} = {hits/tot:.3f}  (peluang 0.500)")

    print("\n=== RINGKASAN ===")
    print(f"  R1 train-lama->test-baru : {np.mean(accs):.3f}")
    print(f"  R2 train-baru->test-lama : {np.mean(accs2):.3f}")
    print(f"  R3 in-domain baru (LOVO): {r3:.3f}")
    print("  Baca: kalau R1~R2~0.5 sementara R3 jelas >0.5, sinyal ada di data baru")
    print("  tetapi TIDAK kompatibel dengan data lama -> pemetaan label lama tidak sah.")
    json.dump(dict(R1=float(np.mean(accs)), R2=float(np.mean(accs2)), R3=float(r3)),
              open("/home/farharzl/.hermes/cache/scratch/drillds/transfer2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
