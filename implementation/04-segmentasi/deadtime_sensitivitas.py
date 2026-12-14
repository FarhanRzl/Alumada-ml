#!/usr/bin/env python3
"""Dead-head `g1`/`g2`: SENSITIVITAS terhadap ambang.

Dua skrip lama memberi angka berbeda untuk hal yang sama:
  - scratch/deadtime.py          : thr = max(p90(seg)*0.35, 1.0) -> g1 0,22 / g2 0,21
  - uji_batas_manual.py §4b      : thr = max(p85(seg)*0.35, 0.5) -> g1 0,05 / g2 0,11

Selisih 4x itu bukan salah satu pihak: dead-head memang fungsi ambang. Karena
angka 0,22 dipakai di dokumen sebagai klaim ("seperlima isinya bersiap"), di sini
ambang disapu supaya angka yang dikutip punya definisi eksplisit.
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


def main():
    by = collections.OrderedDict()
    for r in csv.DictReader(open(os.path.join(PROJ, "segment_out", "batas.csv"),
                                 newline="", encoding="utf-8")):
        by.setdefault(r["clip"], []).append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["index"]))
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

    def kecepatan(g):
        v = np.zeros(len(g))
        for j in ("left_wrist", "right_wrist"):
            x = pd.to_numeric(g[j + "_x"], errors="coerce").to_numpy(float)
            y = pd.to_numeric(g[j + "_y"], errors="coerce").to_numpy(float)
            x = np.nan_to_num(x, nan=np.nanmedian(x))
            y = np.nan_to_num(y, nan=np.nanmedian(y))
            v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])))
        return np.convolve(v, np.ones(9) / 9, mode="same")

    segs = []
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        v = kecepatan(g)
        for r in rs:
            if "_g" not in r["label"]:
                continue
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            if e - a < 15:
                continue
            segs.append((r["label"].split("_")[1], v[a:e]))

    print("n=%d segmen gerakan" % len(segs))
    print("%-28s %8s %8s %8s %8s" % ("ambang", "g1 head", "g2 head", "g3 head", "g4 head"))
    tabel = []
    for nama, fn in (
        ("p85*0.35, floor 0.5", lambda s: max(np.percentile(s, 85) * 0.35, 0.5)),
        ("p90*0.35, floor 1.0", lambda s: max(np.percentile(s, 90) * 0.35, 1.0)),
        ("p95*0.35, floor 1.0", lambda s: max(np.percentile(s, 95) * 0.35, 1.0)),
        ("p85*0.25, floor 0.5", lambda s: max(np.percentile(s, 85) * 0.25, 0.5)),
    ):
        d = collections.defaultdict(list)
        for k, s in segs:
            on = np.where(s > fn(s))[0]
            if not len(on):
                continue
            d[k].append(on[0] / len(s))
        row = {k: round(float(np.median(v)), 2) for k, v in d.items()}
        tabel.append({"ambang": nama, **row})
        print("%-28s %8.2f %8.2f %8.2f %8.2f"
              % (nama, row["g1"], row["g2"], row["g3"], row["g4"]))

    json.dump({"n": len(segs), "tabel": tabel},
              open(os.path.join(PROJ, "implementation", "04-segmentasi",
                                "dead_time_sensitivitas.json"), "w"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()