#!/usr/bin/env python3
"""Periode siklus-4 untuk 24 klip 8 gerakan (seri1-4), dari batas manual."""
import collections
import csv
import json
import os
import statistics

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FPS = 30.0


def main():
    by = collections.OrderedDict()
    for r in csv.DictReader(open(os.path.join(PROJ, "segment_out", "batas.csv"),
                                 newline="", encoding="utf-8")):
        by.setdefault(r["clip"], []).append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["index"]))

    per, per_seri = [], collections.defaultdict(list)
    n_klip8 = 0
    for clip, rs in by.items():
        mv = [r for r in rs if "_g" in r["label"]]
        if len(mv) != 8:
            continue
        n_klip8 += 1
        # periode = jarak mulai gerakan i ke i+4, 4 fase
        for i in range(4):
            p = float(mv[i + 4]["mulai_s"]) - float(mv[i]["mulai_s"])
            per.append(p)
            per_seri["seri" + clip.split("_seri")[1]].append(p)
    per = np.array(per)
    print("klip 8 gerakan: %d; pengukuran periode: %d" % (n_klip8, len(per)))
    print("periode: median %.2f s p10 %.2f p90 %.2f min %.2f max %.2f"
          % (np.median(per), np.percentile(per, 10), np.percentile(per, 90), per.min(), per.max()))
    for s in ("seri1", "seri2", "seri3", "seri4"):
        v = np.array(per_seri[s])
        print("  %s n %d median %.2f s (%.0f f)" % (s, len(v), np.median(v), np.median(v) * FPS))
    json.dump({"n_klip8": n_klip8, "n_periode": len(per),
               "median_s": round(float(np.median(per)), 2),
               "p10_s": round(float(np.percentile(per, 10)), 2),
               "p90_s": round(float(np.percentile(per, 90)), 2),
               "per_seri": {s: round(float(np.median(v)), 2) for s, v in per_seri.items()}},
              open(os.path.join(PROJ, "implementation", "04-segmentasi", "periode_siklus.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()