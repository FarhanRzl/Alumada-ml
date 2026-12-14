#!/usr/bin/env python3
"""Kontrol DRIFT: setelah tiap segmen dikurangi rata-rata klipnya sendiri,
apakah identitas gerakan masih terbaca?

Kenapa penting: akurasi k-NN 16 gerakan (0,497 LO-sesi) bisa berasal dari
konteks klip (kamera, lokasi, posisi tubuh) kalau fitur tidak pernah dibuat
relatif. Uji ini membuang konteks itu: tiap fitur dikurangi rata-rata klip,
jadi satu-satunya informasi yang tersisa adalah BENTUK gerakan relatif
terhadap gerakan lain di klip yang sama.

Pembanding: fitur "posisi gerakan di dalam klip" saja (indeks fasa), yang
mengukur berapa besar informasi bisa diambil hanya dari urutan.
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


def baca_batas(p):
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


def lo(Feat, yv, grp, k=1):
    pred = [None] * len(yv)
    for g in sorted(set(grp)):
        te = np.where(grp == g)[0]
        tr = np.where(grp != g)[0]
        if not len(tr):
            continue
        for i in te:
            d = np.linalg.norm(Feat[tr] - Feat[i], axis=1)
            nn = tr[np.argsort(d)[:k]]
            pred[i] = collections.Counter(yv[nn]).most_common(1)[0][0]
    return sum(a == b for a, b in zip(yv, pred)) / len(yv)


def uji(nama, F, yv, grp, seed=2, nnull=25):
    acc = lo(F, yv, grp)
    nc = len(set(yv))
    rng = np.random.default_rng(seed)
    null = [lo(F, rng.permutation(yv), grp) for _ in range(nnull)]
    out = {"kelas": nc, "n": int(len(yv)), "acc": round(acc, 3),
           "peluang": round(1 / nc, 3), "lift": round(acc * nc, 2),
           "null_p95": round(float(np.percentile(null, 95)), 3)}
    print("  %-34s kelas %2d n %3d acc %.3f lift %.2fx null_p95 %.3f"
          % (nama, nc, len(yv), acc, acc * nc, out["null_p95"]))
    return out


def main():
    by = baca_batas(os.path.join(PROJ, "segment_out", "batas.csv"))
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

    X, y, clipv, sesiv, fase = [], [], [], [], []
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        mv = [r for r in rs if "_g" in r["label"]]
        loc = []
        for r in mv:
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            loc.append(lintasan(g.iloc[a:e]))
        if not loc:
            continue
        M = np.mean(loc, 0)
        SD = np.std(loc, 0)
        SD[SD < 1e-9] = 1e-9
        for r, v in zip(mv, loc):
            X.append((v - M) / SD)          # drift klip DIHAPUS
            y.append(r["label"])
            clipv.append(clip)
            sesiv.append(clip.split("_seri")[0])
            fase.append(int(r["index"]))

    X = np.array(X, float)
    y = np.array(y)
    clipv, sesiv = np.array(clipv), np.array(sesiv)
    fase = np.array(fase)
    n_ger = len(set(y))

    print("drift dihapus (segmen - rata-rata klip, /std klip), n=%d, %d kelas"
          % (len(y), n_ger))
    hasil = {"n": int(len(y)), "kelas": n_ger, "fitur": "lintasan rel-bahu K=24 + kecepatan, z per klip"}
    hasil["loo_sesi"] = uji("%d gerakan | LO-sesi" % n_ger, X, y, sesiv)
    hasil["loo_clip"] = uji("%d gerakan | LO-clip" % n_ger, X, y, clipv)
    tanpa4 = np.array([not l.endswith("g4") for l in y])
    hasil["loo_sesi_tanpa_g4"] = uji("%d gerakan tanpa g4 | LO-sesi" % len(set(y[tanpa4])),
                                     X[tanpa4], y[tanpa4], sesiv[tanpa4])

    # pembanding: hanya fasa (posisi dalam klip)
    P = fase[:, None].astype(float)
    P = (P - P.mean()) / P.std()
    print("pembanding — hanya posisi gerakan di dalam klip:")
    hasil["baseline_fasa"] = uji("%d gerakan | LO-sesi" % n_ger, P, y, sesiv)

    json.dump(hasil, open(os.path.join(PROJ, "implementation", "04-segmentasi",
                                       "knn_drift.json"), "w"),
              indent=1, ensure_ascii=False)
    print("json: implementation/04-segmentasi/knn_drift.json")


if __name__ == "__main__":
    main()