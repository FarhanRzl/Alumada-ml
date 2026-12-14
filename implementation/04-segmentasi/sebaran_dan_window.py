#!/usr/bin/env python3
"""Sebaran panjang gerakan & tabel window untuk 68 klip (seri1-4).

Kenapa ada:
  `uji_batas_manual.py` hanya mengukur window pada L=48/S=8 (kondisi sekarang).
  Untuk memutuskan panjang window, dibutuhkan tabel: berapa persen gerakan muat
  utuh pada berbagai L, berapa window per klip pada grid stride S, dan berapa
  cakupan median. Semua dihitung dari batas manual yang sama.

Definisi yang dipakai konsisten dengan `uji_batas_manual.py`:
  - durasi berkas = jumlah frame pose / 30 (bukan `selesai_s` anotasi), supaya
    ujung window dan ujung berkas tidak bercampur;
  - "muat penuh" = ada window pada grid stride yang menutup >=99,9% segmen.

Pemakaian:
    python implementation/04-segmentasi/sebaran_dan_window.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import statistics

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BATAS = os.path.join(PROJ, "segment_out", "batas.csv")
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
POSE = os.environ.get("DS03_POSE", "/home/farharzl/.hermes/cache/scratch/ds03_pose.csv")
FPS = 30.0
NON_GERAK = ("persiapan", "transisi", "penutupan")


def baca(p):
    by = collections.OrderedDict()
    for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
        by.setdefault(r["clip"], []).append(r)
    for k in by:
        by[k].sort(key=lambda r: int(r["index"]))
    return by


def main() -> int:
    by = baca(BATAS)
    man = {r["clip"]: r for r in csv.DictReader(
        open(MANIFEST, newline="", encoding="utf-8")) if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(POSE, usecols=["clip", "frame"])
    dframe = (pose.groupby("clip")["frame"].max() + 1).to_dict()
    # clip manifest -> series_NN: nama pose diberikan dalam urutan abjad nama klip
    # (diverifikasi di uji_batas_manual.peta_pose; dua klip 20,0 s jatuh tepat di
    # posisi 52/64). Durasi tetap dicek supaya salah urutan tidak lolos diam-diam.
    nf = {}
    for i, c in enumerate(sorted(man), 1):
        k = "series_%02d" % i
        if k in dframe and abs(dframe[k] / FPS - float(man[c]["durasi_s"])) < 0.02:
            nf[c] = int(dframe[k])

    # ---- panjang ---------------------------------------------------------
    L = []
    per_kelas = collections.defaultdict(list)
    per_seri = collections.defaultdict(list)
    for clip, rs in by.items():
        for r in rs:
            if "_g" not in r["label"]:
                continue
            n = round((float(r["selesai_s"]) - float(r["mulai_s"])) * FPS)
            L.append(n)
            per_kelas[r["label"]].append(n)
            per_seri["s" + r["label"].split("_")[0][1]].append(n)
    L = np.array(sorted(L))
    q = {p: int(np.percentile(L, p)) for p in (0, 10, 50, 90, 95, 99, 100)}
    print("panjang gerakan: n=%d min %d p10 %d p50 %d p90 %d p95 %d p99 %d max %d f"
          % (len(L), q[0], q[10], q[50], q[90], q[95], q[99], q[100]))
    print("  lebih panjang dari 48 f: %.1f%%" % (100 * np.mean(L > 48)))

    print("\nper seri: klip / gerak / durasi / gerak_s / duty / median_f")
    for s in ("s1", "s2", "s3", "s4"):
        klip = [c for c in by if "s" + c.split("_seri")[1][-1] == s]
        gerak_s = sum((float(r["selesai_s"]) - float(r["mulai_s"]))
                      for c in klip for r in by[c] if "_g" in r["label"])
        dur = sum(float(by[c][-1]["selesai_s"]) for c in klip)
        ger = sum(1 for c in klip for r in by[c] if "_g" in r["label"])
        m4 = sum(1 for c in klip if sum(1 for r in by[c] if "_g" in r["label"]) == 4)
        m8 = sum(1 for c in klip if sum(1 for r in by[c] if "_g" in r["label"]) == 8)
        print("  %s %3d klip / %3d gerak (4g %d, 8g %d) / %.1f s / %.1f s / %.1f%% / %.0f f"
              % (s, len(klip), ger, m4, m8, dur, gerak_s, 100 * gerak_s / dur,
                 statistics.median(per_seri[s])))

    print("\nsebaran median per indeks antar-seri (f):")
    for idx in ("g1", "g2", "g3", "g4"):
        m = {s: statistics.median(per_kelas[s + "_" + idx]) for s in ("s1", "s2", "s3", "s4")}
        print("  %-3s %s  rentang %.0f f" % (idx, "  ".join("%s %.0f" % kv for kv in m.items()),
                                             max(m.values()) - min(m.values())))

    # ---- tabel window ----------------------------------------------------
    tabel = []
    for Lw, S in ((48, 8), (96, 16), (128, 16), (150, 25), (160, 16), (128, 32), (150, 30)):
        covs, full, nwin = [], 0, 0
        for clip, rs in by.items():
            n = int(nf.get(clip, 0) or 0)
            if not n:
                continue
            starts = list(range(0, max(1, n - Lw + 1), S))
            nwin += len(starts)
            for r in rs:
                if "_g" not in r["label"]:
                    continue
                a = int(round(float(r["mulai_s"]) * FPS))
                e = int(round(float(r["selesai_s"]) * FPS))
                best = 0.0
                for s0 in starts:
                    best = max(best, max(0, min(s0 + Lw, e) - max(s0, a)) / max(e - a, 1))
                covs.append(best)
                if e - a <= Lw and best >= 0.999:
                    full += 1
        tabel.append({"L": Lw, "stride": S, "muat_penuh": round(full / len(covs), 3),
                      "cakupan_median": round(float(np.median(covs)), 3),
                      "n_window": nwin, "window_per_klip": round(nwin / len(by))})
        print("L=%3d S=%2d: muat penuh %.1f%%  cakupan %.3f  %d window (%.0f/klip)"
              % (Lw, S, 100 * full / len(covs), np.median(covs), nwin, nwin / len(by)))

    # geser bebas (tanpa grid): cakupan terbaik yang mungkin, untuk pembanding
    print()
    bebas = []
    for Lw in (48, 64, 81, 96, 112, 128, 150, 160, 210):
        covs, full = [], 0
        for clip, rs in by.items():
            n = int(nf.get(clip, 0) or 0)
            if not n:
                continue
            for r in rs:
                if "_g" not in r["label"]:
                    continue
                a = float(r["mulai_s"])
                e = float(r["selesai_s"])
                d = e - a
                if d <= Lw / FPS:
                    full += 1
                best = 0.0
                for s0 in np.arange(0, max(1e-3, n / FPS - Lw / FPS), 0.05):
                    best = max(best, max(0.0, min(e, s0 + Lw / FPS) - max(a, s0)) / d)
                covs.append(best)
        bebas.append({"L": Lw, "cakupan_median": round(float(np.median(covs)), 3),
                      "muat_penuh": round(full / len(covs), 3)})
        print("geser bebas L=%3d: cakupan %.3f  muat penuh %.1f%%"
              % (Lw, np.median(covs), 100 * full / len(covs)))

    # window L=48 yang menyentuh satu gerakan (per gerakan, bukan per klip)
    sentuh = []
    for clip, rs in by.items():
        n = int(nf.get(clip, 0) or 0)
        starts = list(range(0, max(1, n - 48 + 1), 8))
        for r in rs:
            if "_g" not in r["label"]:
                continue
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            sentuh.append(sum(1 for s0 in starts if min(s0 + 48, e) > max(s0, a)))
    print("\nwindow L=48 menyentuh satu gerakan: median %.1f (min %d, max %d), %.1f/gerakan"
          % (np.median(sentuh), min(sentuh), max(sentuh), np.mean(sentuh)))

    out = os.path.join(PROJ, "implementation", "04-segmentasi", "sebaran_dan_window.json")
    json.dump({"panjang_f": {str(k): v for k, v in q.items()}, "n_gerak": len(L),
               "lebih_48f": round(float(np.mean(L > 48)), 3),
               "tabel_window": tabel, "geser_bebas": bebas,
               "window_sentuh_gerakan": {"median": float(np.median(sentuh)),
                                         "min": min(sentuh), "max": max(sentuh),
                                         "per_gerakan": round(float(np.mean(sentuh)), 1)}},
              open(out, "w"), indent=1)
    print("json: %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())