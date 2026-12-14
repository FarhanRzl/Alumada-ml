#!/usr/bin/env python3
"""Kontrol keterpisahan kelas dengan baseline STRUKTURAL.

Kenapa perlu: label gerakan berurut `g1..g4` berulang, jadi indeks gerakan di
dalam klip SUDAH menentukan nomor `g`. Klasifikasi 16 gerakan (`s1_g1`..`s4_g4`)
karena itu punya baseline 0,25 (nomor g gratis, seri tinggal ditebak 1/4), bukan
1/16 = 0,0625. Lift terhadap peluang menyesatkan di sini; baseline indeks yang
harus dipakai sebagai pembanding.

Skrip ini mengukur, dengan fitur dan protokol yang sama:
  1. 16 gerakan (semua), LO-clip & LO-sesi, tanpa pembuangan drift
  2. 12 gerakan (tanpa g4), LO-sesi
  3. 4 indeks, LO-sesi
  4. baseline indeks -> label (tanpa pose sama sekali)
  5. 16 & 12 gerakan setelah rata-rata klip dibuang (drift dihapus)
  6. baseline indeks pada set yang sama (5)
  7. seri saja setelah drift dihapus
"""
from __future__ import annotations

import collections
import csv
import json
import os

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BATAS = os.path.join(PROJ, "segment_out", "batas.csv")
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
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


def lo(F, yv, grp, k=1):
    pred = [None] * len(yv)
    for g in sorted(set(grp)):
        te = np.where(grp == g)[0]
        tr = np.where(grp != g)[0]
        if not len(tr):
            continue
        for i in te:
            d = np.linalg.norm(F[tr] - F[i], axis=1)
            nn = tr[np.argsort(d)[:k]]
            pred[i] = collections.Counter(yv[nn]).most_common(1)[0][0]
    return sum(a == b for a, b in zip(yv, pred)) / len(yv)


def uji(nama, F, yv, grp, seed=2, nnull=25):
    acc = lo(F, yv, grp)
    nc = len(set(yv))
    rng = np.random.default_rng(seed)
    null = [lo(F, rng.permutation(yv), grp) for _ in range(nnull)]
    print("  %-36s kelas %2d n %3d acc %.3f  (1/%d = %.3f)  null_p95 %.3f"
          % (nama, nc, len(yv), acc, nc, 1 / nc, np.percentile(null, 95)))
    return {"kelas": nc, "n": int(len(yv)), "acc": round(acc, 3),
            "peluang": round(1 / nc, 3), "lift": round(acc * nc, 2),
            "null_p95": round(float(np.percentile(null, 95)), 3)}


def main() -> int:
    by = baca(BATAS)
    man = {r["clip"]: r for r in csv.DictReader(
        open(MANIFEST, newline="", encoding="utf-8")) if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(POSE)
    dframe = (pose.groupby("clip")["frame"].max() + 1).to_dict()
    c2p = {}
    for i, c in enumerate(sorted(man), 1):
        k = "series_%02d" % i
        if k in dframe and abs(dframe[k] / FPS - float(man[c]["durasi_s"])) < 0.02:
            c2p[c] = k

    X, y, idx, seri, clipv, sesiv = [], [], [], [], [], []
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        mv = [r for r in rs if "_g" in r["label"]]
        loc = [lintasan(g.iloc[int(round(float(r["mulai_s"]) * FPS)):
                              int(round(float(r["selesai_s"]) * FPS))]) for r in mv]
        for r, v in zip(mv, loc):
            X.append(v)
            y.append(r["label"])
            idx.append(int(r["index"]))
            seri.append("s" + r["label"].split("_")[0][1])
            clipv.append(clip)
            sesiv.append(clip.split("_seri")[0])

    X = np.array(X, float)
    y, idx = np.array(y), np.array(idx)
    seri, clipv, sesiv = np.array(seri), np.array(clipv), np.array(sesiv)

    # z per fitur (sama seperti skrip utama), lalu drift klip dihapus
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1e-9
    Z = (X - mu) / sd
    Zd = np.zeros_like(Z)
    for c in set(clipv):
        m = clipv == c
        mm = Z[m].mean(0)
        ss = Z[m].std(0)
        ss[ss < 1e-9] = 1e-9
        Zd[m] = (Z[m] - mm) / ss

    idxf = idx[:, None].astype(float)
    idxf = (idxf - idxf.mean()) / idxf.std()

    hasil = {}
    print("A. tanpa pembuangan drift, LO-sesi:")
    hasil["16_gerakan_lo_sesi"] = uji("16 gerakan", Z, y, sesiv)
    hasil["4_indeks_lo_sesi"] = uji("4 indeks", Z, np.array([l.split("_")[1] for l in y]), sesiv)
    hasil["4_seri_lo_sesi"] = uji("4 seri", Z, seri, sesiv)
    print("B. tanpa pembuangan drift, LO-clip:")
    hasil["16_gerakan_lo_clip"] = uji("16 gerakan", Z, y, clipv)

    tanpa4 = np.array([not l.endswith("g4") for l in y])
    print("C. tanpa g4 (12 gerakan), LO-sesi:")
    hasil["12_gerakan_lo_sesi"] = uji("12 gerakan", Z[tanpa4], y[tanpa4], sesiv[tanpa4])

    print("D. baseline STRUKTURAL - hanya indeks dalam klip:")
    hasil["baseline_indeks_16"] = uji("indeks -> 16 gerakan", idxf, y, sesiv)
    hasil["baseline_indeks_12"] = uji("indeks -> 12 gerakan", idxf[tanpa4], y[tanpa4], sesiv[tanpa4])
    hasil["baseline_indeks_seri"] = uji("indeks -> 4 seri", idxf, seri, sesiv)

    print("E. drift klip dihapus, LO-sesi:")
    hasil["16_drift_lo_sesi"] = uji("16 gerakan", Zd, y, sesiv)
    hasil["12_drift_lo_sesi"] = uji("12 gerakan tanpa g4", Zd[tanpa4], y[tanpa4], sesiv[tanpa4])
    hasil["seri_drift_lo_sesi"] = uji("4 seri", Zd, seri, sesiv)
    print("F. baseline struktural pada set drift-dihapus:")
    hasil["baseline_indeks_16_drift"] = uji("indeks -> 16 gerakan (drift)", idxf, y, sesiv)
    hasil["baseline_indeks_12_drift"] = uji("indeks -> 12 gerakan (drift)",
                                            idxf[tanpa4], y[tanpa4], sesiv[tanpa4])

    out = os.path.join(PROJ, "implementation", "04-segmentasi", "kontrol_knn.json")
    json.dump(hasil, open(out, "w"), indent=1, ensure_ascii=False)
    print("json: %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())