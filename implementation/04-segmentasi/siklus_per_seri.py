#!/usr/bin/env python3
"""Siklus-4 dipisah per seri: apakah efek -3,8% dibawa seri1-3 saja?

Dengan masuknya seri4, efek siklus turun -5,6% -> -3,8% dan p 0,004 -> 0,035.
Pertanyaan: seri mana yang menyumbang efek, dan apakah seri4 punya efek sendiri.

Normalisasi HARUS sama dengan uji_batas_manual.py: tiap klip di-z-score
SENDIRI (mean/std dihitung atas 8 gerakan klip itu, per fitur). Tanpa itu,
perbedaan posisi tubuh antar-klip masuk ke jarak dan efeknya bukan siklus.
Jarak dihitung antar-GERAKAN (VV[i] vs VV[j] di dalam klip), bukan antar-klip.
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
    """Sama persis dengan lintasan() di uji_batas_manual.py."""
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


def zz(V):
    V = np.array(V, float)
    s = V.std(0)
    s[s < 1e-9] = 1e-9
    return (V - V.mean(0)) / s


def efek(V8map):
    d4, dc = [], []
    for clip, VV in V8map.items():
        D = np.linalg.norm(VV[:, None, :] - VV[None, :, :], axis=2)
        n = len(VV)
        for i in range(n):
            for j in range(i + 1, n):
                k = j - i
                if k == 4:
                    d4.append(D[i, j])
                elif k in (2, 3, 5, 6, 7):
                    dc.append(D[i, j])
    if not d4 or not dc:
        return float("nan")
    return float(np.median(d4) / np.median(dc) - 1)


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

    V = {}
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        mv = [r for r in rs if "_g" in r["label"]]
        if len(mv) != 8:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        row = []
        for r in mv:
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            row.append(lintasan(g.iloc[a:e]))
        V[clip] = (zz(row), man[clip]["series"])

    print("klip 8 gerakan berpose: %d %s"
          % (len(V), dict(collections.Counter(s for _, s in V.values()))))
    semua = efek({c: v for c, (v, _) in V.items()})
    print("semua seri: n=%d efek %+.1f%%" % (len(V), 100 * semua))

    hasil = {"n_klip_8": len(V), "semua": round(100 * semua, 1)}
    for s in ("seri1", "seri2", "seri3", "seri4"):
        sub = {c: v for c, (v, s2) in V.items() if s2 == s}
        e = efek(sub)
        print("%-6s %d klip efek %+.1f%%" % (s, len(sub), 100 * e))
        hasil[s] = {"klip": len(sub), "efek_persen": round(100 * e, 1)}

    tanpa4 = {c: v for c, (v, s) in V.items() if s != "seri4"}
    e4 = efek(tanpa4)
    print("tanpa seri4: %d klip efek %+.1f%%" % (len(tanpa4), 100 * e4))
    hasil["tanpa_seri4"] = {"klip": len(tanpa4), "efek_persen": round(100 * e4, 1)}

    # Permutasi: acak urutan 8 gerakan DI DALAM tiap klip (sama seperti skrip utama),
    # terpisah per seri, untuk melihat apakah efek seri4 melebihi derau urutannya.
    rng = np.random.default_rng(11)
    N = 2000
    for s in ("seri1", "seri2", "seri3", "seri4"):
        sub = {c: v for c, (v, s2) in V.items() if s2 == s}
        obs = efek(sub)
        null = np.array([efek({c: v[rng.permutation(len(v))] for c, v in sub.items()})
                         for _ in range(N)])
        p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (N + 1)
        print("%-6s efek %+.1f%% | null p5 %+.1f%% p50 %+.1f%% p95 %+.1f%% p %.3f"
              % (s, 100 * obs, 100 * np.percentile(null, 5), 100 * np.median(null),
                 100 * np.percentile(null, 95), p))
        hasil[s]["null_p5_persen"] = round(100 * float(np.percentile(null, 5)), 1)
        hasil[s]["null_p95_persen"] = round(100 * float(np.percentile(null, 95)), 1)
        hasil[s]["p_value"] = round(float(p), 3)

    json.dump(hasil, open(os.path.join(PROJ, "implementation", "04-segmentasi",
                                       "siklus_per_seri.json"), "w"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()