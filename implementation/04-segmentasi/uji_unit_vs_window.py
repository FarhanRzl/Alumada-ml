#!/usr/bin/env python3
"""Ukur tabrakan antara unit gerakan dan panjang window LSTM, dengan detektor
yang KALIBRASI terhadap jumlah puncak anotasi manifest.

Kenapa skrip ini ada (pelajaran dari versi pertama):
  Versi pertama memakai jarak-minimum 12 frame (0,40 s) dan menghasilkan 2.240
  puncak untuk 68 klip. Anotasi manifest menyebut 950 puncak untuk klip yang
  sama, dan onset audio pada D01 memberi 30 onset untuk 28 puncak anotasi.
  Artinya 12 frame memecah SATU gerakan menjadi ~2,4 puncak: yang terdeteksi
  adalah lecutan pergelangan di dalam satu gerakan, bukan batas gerakan.
  Dokumen yang memakai 2.240 tanpa menyebut parameter detektornya salah.

Kalibrasi: parameter detektor disapu terhadap `puncak_gerak` di manifest, lalu
dipilih yang MAE-nya terkecil. Hasil sapuan disimpan di JSON supaya bisa diaudit.

Pemakaian:
    python implementation/04-segmentasi/uji_unit_vs_window.py \
        --json implementation/04-segmentasi/hasil_unit_vs_window_ds03.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
FPS = 30.0
SEQ_LEN = 48
STRIDE = 8


def sinyal(d: pd.DataFrame, halus: int = 5) -> np.ndarray:
    """Kecepatan pergelangan ternormalisasi? Tidak: piksel per frame."""
    v = np.zeros(len(d))
    for j in ("left_wrist", "right_wrist"):
        x = pd.to_numeric(d.get(f"{j}_x"), errors="coerce").to_numpy(float)
        y = pd.to_numeric(d.get(f"{j}_y"), errors="coerce").to_numpy(float)
        if not np.isfinite(x).any():
            continue
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        y = np.nan_to_num(y, nan=np.nanmedian(y))
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])))
    if halus:
        v = np.convolve(v, np.ones(halus) / halus, mode="same")
    return v


def puncak(v: np.ndarray, jarak_min: int, ambang_rel: float) -> np.ndarray:
    lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    amb = lo + ambang_rel * (hi - lo)
    out, last = [], -10 ** 9
    for i in range(1, len(v) - 1):
        if v[i] < amb:
            continue
        if v[i] >= v[i - 1] and v[i] > v[i + 1] and i - last >= jarak_min:
            out.append(i)
            last = i
    return np.array(out, int)


def pasangan_tahan(pose: pd.DataFrame, man: pd.DataFrame) -> list[tuple[str, str, int, float]]:
    """Cocokkan clip pose (`series_NN`) ke baris manifest lewat durasi.

    Nama clip di pose bukan nama berkas, jadi durasi dipakai sebagai kunci.
    Pasangan hanya diterima bila selisih durasi < 0,5 s.
    """
    dur = (pose.groupby("clip")["frame"].max() / FPS).to_dict()
    keluar = []
    for _, r in man.iterrows():
        d_ref = float(r["durasi_s"])
        best = min(dur, key=lambda c: abs(dur[c] - d_ref))
        if abs(dur[best] - d_ref) < 0.5:
            keluar.append((best, r["clip"], int(r["puncak_gerak"]), d_ref))
    return keluar


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="/home/farharzl/.hermes/cache/scratch/ds03_pose.csv",
                    help="pose_all.csv dataset03 (68 klip)")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.pose):
        print("pose tidak ada: %s" % args.pose)
        return 2
    pose = pd.read_csv(args.pose)
    man = pd.read_csv(args.manifest)
    man = man[man["dipakai"].astype(str).str.strip() == "ya"].reset_index(drop=True)
    pasang = pasangan_tahan(pose, man)
    print("pasangan pose<->manifest: %d / %d klip" % (len(pasang), len(man)))

    # ---- 1. kalibrasi parameter detektor terhadap anotasi -------------------
    sapu = []
    for jm in (12, 20, 30, 38, 45, 52, 60, 75):
        for rel in (0.30, 0.40, 0.50, 0.60):
            galat, total = [], 0
            for c, _, ann, _ in pasang:
                d = pose[pose["clip"] == c].sort_values("frame")
                n = len(puncak(sinyal(d), jm, rel))
                total += n
                galat.append(n - ann)
            galat = np.array(galat)
            sapu.append({"jarak_min": jm, "ambang_rel": rel,
                         "total": int(total),
                         "median_galat": float(np.median(galat)),
                         "mae": float(np.mean(np.abs(galat)))})
    sapu.sort(key=lambda r: r["mae"])
    terbaik = sapu[0]
    jm, rel = terbaik["jarak_min"], terbaik["ambang_rel"]
    print("kalibrasi terbaik: jarak_min=%d, ambang_rel=%.2f -> total %d (anotasi %d), MAE %.1f"
          % (jm, rel, terbaik["total"], sum(p[2] for p in pasang), terbaik["mae"]))

    # ---- 2. panjang unit + tabrakan window, dengan detektor terkalibrasi ----
    panjang_unit, frac_1, frac_2, purity_list, purity_p10, p90 = [], [], [], [], [], []
    n_win = 0
    for c, _, ann, _ in pasang:
        d = pose[pose["clip"] == c].sort_values("frame")
        n = len(d)
        pk = puncak(sinyal(d), jm, rel)
        if len(pk) >= 2:
            panjang_unit.extend(np.diff(pk).tolist())
        batas = (pk[:-1] + pk[1:]) // 2 if len(pk) >= 2 else np.array([], int)
        starts = list(range(0, max(1, n - SEQ_LEN + 1), STRIDE))
        n_win += len(starts)
        if len(batas) == 0:
            continue
        pu, c1, c2 = [], [], []
        for s0 in starts:
            e = min(s0 + SEQ_LEN, n)
            dalam = batas[(batas > s0) & (batas < e)]
            potong = np.concatenate(([s0], dalam, [e]))
            seg = np.diff(potong)
            pu.append(seg.max() / (e - s0) if e > s0 else 1.0)
            c1.append(len(dalam) >= 1)
            c2.append(len(dalam) >= 2)
        pu = np.array(pu)
        purity_list.append(float(np.median(pu)))
        purity_p10.append(float(np.percentile(pu, 10)))
        p90.append(float(np.mean(pu >= 0.90)))
        frac_1.append(float(np.mean(c1)))
        frac_2.append(float(np.mean(c2)))

    pu_all = np.array(panjang_unit)
    ringkas = {
        "n_klip": len(pasang),
        "n_window": n_win,
        "detektor": {"jarak_min": jm, "ambang_rel": rel, "halus": 5, "fps": FPS},
        "anotasi_total": int(sum(p[2] for p in pasang)),
        "anotasi_median": float(np.median([p[2] for p in pasang])),
        "detektor_total": int(terbaik["total"]),
        "detektor_mae": float(terbaik["mae"]),
        "segmen_antar_puncak": int(terbaik["total"] - len(pasang)),
        "unit_median_frame": float(np.median(pu_all)),
        "unit_p10_frame": float(np.percentile(pu_all, 10)),
        "unit_p90_frame": float(np.percentile(pu_all, 90)),
        "unit_median_detik": float(np.median(pu_all) / FPS),
        "unit_lebin_window": float(np.mean(pu_all < SEQ_LEN)),
        "window_kotor_1batas": float(np.median(frac_1)),
        "window_kotor_2batas": float(np.median(frac_2)),
        "purity_median": float(np.median(purity_list)),
        "purity_p10": float(np.median(purity_p10)),
        "purity_ge_090": float(np.median(p90)),
    }
    print("anotasi %d puncak (median %.0f/klip); detektor %d puncak, MAE %.1f"
          % (ringkas["anotasi_total"], ringkas["anotasi_median"],
             ringkas["detektor_total"], ringkas["detektor_mae"]))
    print("unit median %.1f f (%.2f s), p10 %.1f p90 %.1f"
          % (ringkas["unit_median_frame"], ringkas["unit_median_detik"],
             ringkas["unit_p10_frame"], ringkas["unit_p90_frame"]))
    print("window >=1 batas %.1f%%, >=2 batas %.1f%%"
          % (100 * ringkas["window_kotor_1batas"], 100 * ringkas["window_kotor_2batas"]))
    print("purity median %.3f, p10 %.3f, >=0.90 pada %.1f%% window"
          % (ringkas["purity_median"], ringkas["purity_p10"], 100 * ringkas["purity_ge_090"]))

    # ---- 3. model analitik: U vs L=48 --------------------------------------
    rng = np.random.default_rng(1)
    N = 300000
    analitik = {}
    for U in (16, 30, 48, 64, 72, 79, 96, 128, 255):
        a = rng.uniform(0, U, N)
        p = np.ceil(a / U) * U - a
        dalam = p < SEQ_LEN
        pur = np.where(dalam, np.maximum(p, SEQ_LEN - p) / SEQ_LEN, 1.0)
        analitik[str(U)] = {"kotor": float(dalam.mean()), "purity": float(pur.mean())}

    hasil = {"pose": args.pose, "seq_len": SEQ_LEN, "stride": STRIDE,
             "ringkas": ringkas, "sapuan_parameter": sapu, "analitik": analitik}
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(hasil, fh, indent=1, ensure_ascii=False)
        print("json: %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())