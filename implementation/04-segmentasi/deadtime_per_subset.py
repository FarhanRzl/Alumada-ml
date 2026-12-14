#!/usr/bin/env python3
"""Dead-head disapu per SUBSET (seri1-4 / seri1-3 / seri4) dan per ambang.

Dipakai untuk menguji klaim dokumen lama "seperlima isi g1 adalah ancang-ancang"
(0,22 / 0,21). Ternyata angka itu hanya muncul pada seri1-3; seri4 nol pada semua
ambang, sehingga angka pooled turun ke 0,05-0,17. Tanpa sapuan subset, selisih itu
akan dikira efek ambang.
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
    for r in csv.DictReader(open(os.path.join(PROJ, "segment_out", "batas.csv"))):
        by.setdefault(r["clip"], []).append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["index"]))
    man = {r["clip"]: r for r in csv.DictReader(
        open(os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")))
        if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(POSE)
    dur = ((pose.groupby("clip")["frame"].max() + 1) / FPS).to_dict()
    c2p = {}
    for i, c in enumerate(sorted(man), 1):
        k = "series_%02d" % i
        if k in dur and abs(dur[k] - float(man[c]["durasi_s"])) < 0.02:
            c2p[c] = k

    def kec(g):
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
        v = kec(g)
        for r in rs:
            if "_g" not in r["label"]:
                continue
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            if e - a < 15:
                continue
            segs.append(("s" + r["label"].split("_")[0][1], r["label"].split("_")[1], v[a:e]))

    tabel = []
    for nama, fn in (
        ("p85*0.35 f0.5", lambda x: max(np.percentile(x, 85) * 0.35, 0.5)),
        ("p90*0.35 f1.0", lambda x: max(np.percentile(x, 90) * 0.35, 1.0)),
        ("p95*0.35 f1.0", lambda x: max(np.percentile(x, 95) * 0.35, 1.0)),
    ):
        for subset in ("s1-s4", "s1-s3", "s4"):
            d = collections.defaultdict(list)
            for s, k, v in segs:
                if subset == "s1-s3" and s == "s4":
                    continue
                if subset == "s4" and s != "s4":
                    continue
                on = np.where(v > fn(v))[0]
                if not len(on):
                    continue
                d[k].append(on[0] / len(v))
            row = {k: round(float(np.median(x)), 2) for k, x in sorted(d.items())}
            tabel.append({"ambang": nama, "subset": subset,
                          "n": sum(len(x) for x in d.values()), **row})
            print("%-14s %-6s %s n=%d" % (nama, subset, row, row and sum(len(x) for x in d.values())))


    json.dump({"tabel": tabel},
              open(os.path.join(PROJ, "implementation", "04-segmentasi",
                                "deadtime_per_subset.json"), "w"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()