#!/usr/bin/env python3
"""T03c — apakah puncaknya SALAH TEMPAT, atau BENAR tapi GESER?

Plafon di t03b (0,200) lebih rendah daripada baseline detektor (0,327). Itu
tidak boleh dibaca sebagai "baseline lebih baik": baseline menghasilkan 16
puncak untuk 5 batas manual, jadi F1-nya naik dari recall berlebih, bukan dari
lokasi yang benar. Untuk memisahkan dua penjelasan yang tersisa:

  A. puncak tepat, tetapi meleset beberapa frame  -> naikkan toleransi
  B. puncak memang tidak menandai batas gerakan   -> toleransi tidak menolong

Yang diukur: F1 plafon pada toleransi 14, 30, 60, 120 frame (0,47 s s.d.
4,0 s) dan pada jarak minimum 1 f (tanpa batasan), serta jarak tiap batas
manual ke PUNCAK TERDEKAT apa pun (tanpa memaksa jumlah). Kalau puncak
terdekat pun jauh, penjelasan B yang berlaku.

Pemakaian:
    python implementation/04-segmentasi/t03c_plafon.py \\
        --json implementation/04-segmentasi/hasil_t03c.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from uji_batas_manual import (  # noqa: E402
    BATAS, FPS, MANIFEST, POSE_DEF, baca_batas, f1_batas, peta_pose,
)
from t03_pemulusan import halus_gauss, halus_ma, prominence, sinyal_mentah  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batas", default=BATAS)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--pose", default=POSE_DEF)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    import pandas as pd

    by = baca_batas(a.batas)
    man = {r["clip"]: r for r in csv.DictReader(
        open(a.manifest, newline="", encoding="utf-8")) if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(a.pose)
    c2p, _amb, n_pos = peta_pose(pose, man)
    print("peta pose: %d/%d klip" % (n_pos, len(man)))

    # Simpan sinyal & referensi sekali; semua uji memakai sinyal identik.
    data = []
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        raw = sinyal_mentah(g)
        data.append({
            "klip": clip,
            "v": halus_ma(raw, 5),
            "vg": halus_gauss(raw, 5.0),
            "ref": [int(round(float(r["mulai_s"]) * FPS)) for r in rs[1:]],
            "nf": len(g),
        })

    def oracle(v, n_target, jm):
        _, kand = prominence(v)
        if len(kand) == 0:
            return []
        urut = kand[np.argsort(-v[kand])]
        out = []
        for i in urut:
            if all(abs(int(i) - p) >= jm for p in out):
                out.append(int(i))
            if len(out) >= n_target:
                break
        return sorted(out)

    print()
    print("=" * 86)
    print("A. PLAFON PADA BERBAGAI TOLERANSI (jumlah batas dipaksa = jumlah manual)")
    print("=" * 86)
    print("%-10s %-10s %8s %8s %8s %8s" %
          ("sinyal", "jarak_min", "tau14", "tau30", "tau60", "tau120"))
    hasil_a = {}
    for nama_sig in ("v", "vg"):
        for jm in (1, 15, 30, 60):
            row = {}
            for tau in (14, 30, 60, 120):
                f1s = [f1_batas(oracle(d[nama_sig], max(1, len(d["ref"])), jm),
                                d["ref"], tau) for d in data if d["ref"]]
                row["tau%d" % tau] = round(float(np.median(f1s)), 3)
            key = "%s_jm%d" % ("ma5" if nama_sig == "v" else "gauss5", jm)
            hasil_a[key] = row
            print("%-10s %-10d %8.3f %8.3f %8.3f %8.3f" %
                  ("MA5" if nama_sig == "v" else "gauss5", jm,
                   row["tau14"], row["tau30"], row["tau60"], row["tau120"]))

    print()
    print("=" * 86)
    print("B. JARAK BATAS MANUAL KE PUNCAK KUAT TERDEKAT")
    print("   (puncak difilter prominence >= 0.30*(q95-q5); tanpa filter ini")
    print("    lokal-maks muncul di hampir setiap frame dan acuan acak jadi identik)")
    print("=" * 86)
    jarak, acak, n_kand = [], [], []
    for d in data:
        v = d["v"]
        prom, kand = prominence(v)
        if len(kand) == 0:
            continue
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        kuat = kand[prom[kand] >= 0.30 * (hi - lo)] if hi > lo else kand
        n_kand.append(len(kuat))
        if len(kuat) == 0:
            continue
        for b in d["ref"]:
            jarak.append(int(np.min(np.abs(kuat - b))))
        rr = np.random.default_rng(0).uniform(0, d["nf"], max(1, len(d["ref"])))
        acak += [int(np.min(np.abs(kuat - b))) for b in rr]
    j = np.array(jarak) if jarak else np.array([9999])
    acak = np.array(acak) if acak else np.array([9999])
    print("  puncak kuat per klip: median %d" % int(np.median(n_kand)))
    print("  n batas: %d" % len(j))
    print("  jarak ke puncak kuat terdekat (frame): median %d  p25 %d  p75 %d  p90 %d  maks %d"
          % (np.median(j), np.percentile(j, 25), np.percentile(j, 75),
             np.percentile(j, 90), j.max()))
    print("  pangsa <= 14 f: %.1f%%   <= 30 f: %.1f%%   <= 60 f: %.1f%%"
          % (100 * np.mean(j <= 14), 100 * np.mean(j <= 30), 100 * np.mean(j <= 60)))
    print("  acuan acak     : median %d  pangsa <= 30 f: %.1f%%"
          % (np.median(acak), 100 * np.mean(acak <= 30)))

    print()
    print("=" * 86)
    print("PUTUSAN")
    print("=" * 86)
    plafon14 = max(v["tau14"] for v in hasil_a.values())
    plafon120 = max(v["tau120"] for v in hasil_a.values())
    print("  Plafon terbaik @14f : %.3f" % plafon14)
    print("  Plafon terbaik @120f: %.3f  (toleransi 4,0 s)" % plafon120)
    if plafon120 < 0.60:
        print("  Menaikkan toleransi sampai 120 f TIDAK menolong.")
        print("  Jadi puncak kecepatan pergelangan bukan penanda batas gerakan yang")
        print("  hanya bergeser — puncaknya memang di tempat lain. Penjelasan B.")
    else:
        print("  Toleransi lebar menolong: puncaknya benar, hanya bergeser.")
    rasio_j = np.median(j) / max(1.0, np.median(acak))
    print("  Jarak batas ke puncak terdekat %.1fx jarak acak -> %s"
          % (rasio_j, "sedikit lebih dekat dari acak, praktis tak informatif"
             if rasio_j < 1.5 else "lebih dekat dari acak"))

    if a.json:
        out = {
            "plafon_per_toleransi": hasil_a,
            "plafon_terbaik_tau14": plafon14,
            "plafon_terbaik_tau120": plafon120,
            "jarak_ke_puncak_kuat": {
                "n": len(j), "median_f": int(np.median(j)),
                "p25_f": int(np.percentile(j, 25)), "p75_f": int(np.percentile(j, 75)),
                "p90_f": int(np.percentile(j, 90)), "maks_f": int(j.max()),
                "pangsa_le_14f": round(float(np.mean(j <= 14)), 3),
                "pangsa_le_30f": round(float(np.mean(j <= 30)), 3),
                "pangsa_le_60f": round(float(np.mean(j <= 60)), 3),
                "acak_median_f": int(np.median(acak)),
                "acak_pangsa_le_30f": round(float(np.mean(acak <= 30)), 3),
                "puncak_kuat_per_klip_median": int(np.median(n_kand)),
            },
            "putusan": ("puncak kecepatan bukan penanda batas gerakan"
                        if plafon120 < 0.60 else "puncak benar tetapi bergeser"),
        }
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("\nJSON:", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
