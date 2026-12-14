#!/usr/bin/env python3
"""Dua kontrol biner: seri1 vs seri3, dan g4 vs g1..g3.

Keduanya dipakai di dokumen sebagai bukti bahwa label memang bisa dipelajari
(ceiling check), bukan sebagai angka utama. Versi lama (0,783 / 0,895) dihitung
sebelum bug `segs` diperbaiki dan sebelum seri4 masuk, jadi diukur ulang di sini
dengan protokol yang sama seperti kontrol_knn.py (LO-sesi, fitur lintasan, z).
"""
import collections
import csv
import json
import os

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POSE = os.environ.get("DS03_POSE", "/home/farharzl/.hermes/cache/scratch/ds03_pose.csv")
FPS = 30.0
K = 24


def baca(p):
    by = collections.OrderedDict()
    for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
        by.setdefault(r["clip"], []).append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["index"]))
    return by


def lintasan(seg, K=K):
    if len(seg) < 6:
        return np.zeros(4 * K)
    lsx = pd.to_numeric(seg["left_shoulder_x"], errors="coerce").to_numpy(float)
    rsx = pd.to_numeric(seg["right_shoulder_x"], errors="coerce").to_numpy(float)
    lsy = pd.to_numeric(seg["left_shoulder_y"], errors="coerce").to_numpy(float)
    rsy = pd.to_numeric(seg["right_shoulder_y"], errors="coerce").to_numpy(float)
    cx, cy = (lsx + rsx) / 2, (lsy + rsy) / 2
    sc = np.nanmedian(np.hypot(lsx - rsx, lsy - rsy))
    sc = sc if np.isfinite(sc) and sc > 1e-6 else 1.0
    t, tk, out = np.linspace(0, 1, len(seg)), np.linspace(0, 1, K), []
    for side in ("left", "right"):
        x = (pd.to_numeric(seg[side + "_wrist_x"], errors="coerce").to_numpy(float) - cx) / sc
        y = (pd.to_numeric(seg[side + "_wrist_y"], errors="coerce").to_numpy(float) - cy) / sc
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 4:
            out += [np.zeros(K), np.zeros(K)]
            continue
        out += [np.interp(tk, t[ok], x[ok]) - np.interp(0, t[ok], x[ok]),
                np.interp(tk, t[ok], y[ok]) - np.interp(0, t[ok], y[ok])]
    arr = np.array(out)
    return np.nan_to_num(np.concatenate([arr.ravel(), np.gradient(arr, axis=1).ravel()]))


def lo(F, yv, grp):
    pred = [None] * len(yv)
    for g in sorted(set(grp)):
        te = np.where(grp == g)[0]
        tr = np.where(grp != g)[0]
        for i in te:
            d = np.linalg.norm(F[tr] - F[i], axis=1)
            pred[i] = yv[tr[np.argmin(d)]]
    return sum(a == b for a, b in zip(yv, pred)) / len(yv)


def uji(nama, F, yv, grp, seed=2, nnull=200):
    acc = lo(F, yv, grp)
    nc = len(set(yv))
    rng = np.random.default_rng(seed)
    null = [lo(F, rng.permutation(yv), grp) for _ in range(nnull)]
    out = {"n": int(len(yv)), "kelas": nc, "acc": round(acc, 3),
           "peluang": round(1 / nc, 3), "null_p95": round(float(np.percentile(null, 95)), 3)}
    print("  %-24s n %3d kelas %d acc %.3f (1/%d %.3f) null_p95 %.3f"
          % (nama, len(yv), nc, acc, nc, 1 / nc, out["null_p95"]))
    return out


def main():
    by = baca(os.path.join(PROJ, "segment_out", "batas.csv"))
    man = {r["clip"]: r for r in csv.DictReader(
        open(os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv"),
             newline="", encoding="utf-8")) if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(POSE)
    dur = ((pose.groupby("clip")["frame"].max() + 1) / FPS).to_dict()
    c2p = {}
    for i, c in enumerate(sorted(man), 1):
        k = "series_%02d" % i
        if k in dur and abs(dur[k] - float(man[c]["durasi_s"])) < 0.02:
            c2p[c] = k

    X, lab, sesi = [], [], []
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        for r in rs:
            if "_g" not in r["label"]:
                continue
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            X.append(lintasan(g.iloc[a:e]))
            lab.append(r["label"])
            sesi.append(clip.split("_seri")[0])
    X, lab, sesi = np.array(X), np.array(lab), np.array(sesi)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1e-9
    Z = (X - mu) / sd

    seri = np.array([l.split("_")[0] for l in lab])
    idx = np.array([l.split("_")[1] for l in lab])

    print("kontrol biner, LO-sesi:")
    hasil = {}
    m = np.isin(seri, ["s1", "s3"])
    hasil["seri1_vs_seri3"] = uji("seri1 vs seri3", Z[m], seri[m], sesi[m])
    biner = np.where(idx == "g4", "g4", "lain")
    hasil["g4_vs_lain"] = uji("g4 vs g1..g3", Z, biner, sesi)
    m3 = np.isin(seri, ["s1", "s2", "s3"])
    hasil["g4_vs_lain_s1_3"] = uji("g4 vs lain (seri1-3)", Z[m3], biner[m3], sesi[m3])

    out = os.path.join(PROJ, "implementation", "04-segmentasi", "kontrol_biner.json")
    json.dump(hasil, open(out, "w"), indent=1, ensure_ascii=False)
    print("json: %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())