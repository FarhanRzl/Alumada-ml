#!/usr/bin/env python3
"""T03b — diagnosa: mengapa pemulusan gagal, dan apa plafonnya.

Tiga pertanyaan yang dijawab, masing-masing dengan angka:

  1. PLAFON. Kalau jumlah batas DIPAKSA sama dengan jumlah batas manual
     (pilih N puncak terkuat), berapa F1 yang bisa dicapai? Kalau plafon ini
     masih rendah, penyebabnya bukan pemulusan/ambang, melainkan lokasi
     puncak sinyal tidak berimpit dengan batas gerakan.

  2. POSISI. Di persentil berapa sinyal kecepatan pergelangan berada pada
     frame batas manual? Kalau batas manual banyak jatuh di persentil rendah,
     detektor yang mencari MAKSIMUM mencari hal yang salah — dan itu
     menjelaskan mengapa 46 konfigurasi pemulusan tidak menolong.

  3. SEPARABILITAS. Ambil sinyal apa adanya, latih ambang tunggal terbaik
     (dicari di dalam data) dan bandingkan F1-nya dengan plafon. Selisih
     keduanya memisahkan "penyeleksian puncak buruk" dari "sinyal tidak
     informatif".

Pemakaian:
    python implementation/04-segmentasi/t03b_diagnosa.py \\
        --json implementation/04-segmentasi/hasil_t03b.json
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
from t03_pemulusan import (  # noqa: E402
    halus_gauss, halus_ma, prominence, sinyal_mentah,
)

TAU = 14


def ref_batas(rs, fps):
    return [int(round(float(r["mulai_s"]) * fps)) for r in rs[1:]]


def plafon_oracle(v, n_target, jm):
    """F1 maksimum yang bisa dicapai dengan memilih tepat `n_target` puncak.

    Pilih puncak dengan nilai sinyal tertinggi (sambil menghormati jarak
    minimum). Ini batas atas bagi setiap penyeleksian puncak berbasis
    ketinggian — termasuk semua konfigurasi di t03_pemulusan.py.
    """
    _, kand = prominence(v)
    if len(kand) == 0:
        return np.array([], int)
    urut = kand[np.argsort(-v[kand])]
    out = []
    for i in urut:
        if all(abs(int(i) - p) >= jm for p in out):
            out.append(int(i))
        if len(out) >= n_target:
            break
    return np.array(sorted(out), int)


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

    # ---------------------------------------------------------- 1. plafon ---
    f1_oracle, f1_oracle5, persen_batas = [], [], []
    jm = 30
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        v = halus_ma(sinyal_mentah(g), 5)
        ref = ref_batas(rs, FPS)
        if not ref:
            continue
        pk = plafon_oracle(v, len(ref), jm)
        f1_oracle.append(f1_batas(list(pk), ref, TAU))
        # plafon yang sama pada sinyal yang dihaluskan lebih kuat
        v5 = halus_gauss(sinyal_mentah(g), 5.0)
        f1_oracle5.append(f1_batas(list(plafon_oracle(v5, len(ref), jm)), ref, TAU))
        # posisi relatif sinyal di tiap batas manual
        r = np.argsort(np.argsort(v)) / max(1, len(v) - 1)   # persentil 0..1
        persen_batas += [float(r[min(b, len(r) - 1)]) for b in ref]

    pb = np.array(persen_batas)
    print()
    print("=" * 78)
    print("1. PLAFON SELEKSI PUNCAK (jumlah batas dipaksa = jumlah manual)")
    print("=" * 78)
    print("  F1@14f plafon, sinyal MA5        : median %.3f  mean %.3f"
          % (np.median(f1_oracle), np.mean(f1_oracle)))
    print("  F1@14f plafon, sinyal gauss sigma5: median %.3f  mean %.3f"
          % (np.median(f1_oracle5), np.mean(f1_oracle5)))

    # -------------------------------------------------------- 2. posisi ----
    print()
    print("=" * 78)
    print("2. POSISI BATAS MANUAL DI DALAM SINYAL KECEPATAN PERGELANGAN")
    print("=" * 78)
    print("  n batas diuji: %d" % len(pb))
    for q in (10, 25, 50, 75, 90):
        print("  persentil %2d dari sebaran batas: %.2f" % (q, np.percentile(pb, q)))
    print("  pangsa batas di persentil >= 0.90 (puncak kuat): %.1f%%"
          % (100 * np.mean(pb >= 0.90)))
    print("  pangsa batas di persentil <= 0.50 (bawah median) : %.1f%%"
          % (100 * np.mean(pb <= 0.50)))
    print("  pangsa batas di persentil <= 0.25 (lembah)       : %.1f%%"
          % (100 * np.mean(pb <= 0.25)))
    print("  acuan acak: >=0.90 = 10%%, <=0.50 = 50%%, <=0.25 = 25%")

    # -------------------------------------------------- 3. separabilitas ---
    # Detektor ambang tunggal, ambang disapu pada seluruh data (ini pun
    # optimistis karena memakai label untuk memilih ambang; dilaporkan
    # sebagai batas atas, bukan hasil yang boleh dikutip).
    print()
    print("=" * 78)
    print("3. DETEKTOR AMBANG TUNGGAL (ambang dicari memakai label = optimistis)")
    print("=" * 78)
    terbaik, terbaik_rel = (-1.0, None), (-1.0, None)
    for rel in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        f1s = []
        for clip, rs in by.items():
            if clip not in c2p:
                continue
            g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
            v = halus_ma(sinyal_mentah(g), 5)
            lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
            if hi <= lo:
                continue
            amb = lo + rel * (hi - lo)
            idx = np.where(v >= amb)[0]
            if len(idx) == 0:
                f1s.append(0.0)
                continue
            # satu puncak per segmen kontigu di atas ambang
            grup = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            pk = [int(gk[np.argmax(v[gk])]) for gk in grup]
            f1s.append(f1_batas(pk, ref_batas(rs, FPS), TAU))
        m = float(np.median(f1s))
        print("  ambang rel %.2f : F1@14f median %.3f" % (rel, m))
        if m > terbaik[0]:
            terbaik = (m, rel)
    print("  terbaik: rel %.2f -> F1@14f median %.3f" % (terbaik[1], terbaik[0]))

    print()
    print("=" * 78)
    print("PUTUSAN")
    print("=" * 78)
    plafon_med = float(np.median(f1_oracle))
    if plafon_med < 0.90:
        print("  Plafon seleksi puncak = %.3f, di bawah gerbang 0.90." % plafon_med)
        print("  Bahkan bila jumlah batas dan pemilihan puncak sempurna, sinyal")
        print("  kecepatan pergelangan tidak menempatkan batas gerakan pada puncak.")
        print("  Karena itu pemulusan (T03) tidak akan pernah menutup jarak:")
        print("  yang salah adalah ASUMSI bahwa batas gerakan = puncak kecepatan.")
    else:
        print("  Plafon %.3f >= 0.90: penyeleksian puncak masih punya ruang." % plafon_med)
    gate = terbaik[0] >= 0.90
    print("  Detektor ambang tunggal terbaik %.3f -> %s"
          % (terbaik[0], "LULUS" if gate else "GAGAL"))
    print("  Selisih plafon - ambang tunggal: %+.3f"
          % (plafon_med - terbaik[0]))

    if a.json:
        out = {
            "plafon_F1_median_ma5": round(plafon_med, 3),
            "plafon_F1_median_gauss5": round(float(np.median(f1_oracle5)), 3),
            "posisi_batas_persentil": {
                "n": len(pb),
                "p10": round(float(np.percentile(pb, 10)), 3),
                "p25": round(float(np.percentile(pb, 25)), 3),
                "p50": round(float(np.percentile(pb, 50)), 3),
                "p75": round(float(np.percentile(pb, 75)), 3),
                "p90": round(float(np.percentile(pb, 90)), 3),
                "pangsa_ge_090": round(float(np.mean(pb >= 0.90)), 3),
                "pangsa_le_050": round(float(np.mean(pb <= 0.50)), 3),
                "pangsa_le_025": round(float(np.mean(pb <= 0.25)), 3),
                "acak_ge_090": 0.10, "acak_le_050": 0.50, "acak_le_025": 0.25,
            },
            "ambang_tunggal_terbaik": {"rel": terbaik[1], "F1": round(terbaik[0], 3)},
            "putusan": ("PLAFON DI BAWAH GERBANG: asumsi batas= puncak kecepatan salah"
                        if plafon_med < 0.90 else "plafon masih di atas gerbang"),
        }
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("\nJSON:", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
