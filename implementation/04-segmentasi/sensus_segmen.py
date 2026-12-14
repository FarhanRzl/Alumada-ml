#!/usr/bin/env python3
"""Sensus segmen gerakan DS03: panjang, cakupan window, dan biaya.

Kenapa terpisah dari `uji_unit_vs_window.py`:
  Skrip itu menjawab "apakah window 48 f mewakili satu gerakan" (purity, tabrakan
  batas). Skrip ini menjawab "kalau kita potong per gerakan, berapa segmen dan
  seberapa besar yang bisa dilihat satu window". Dua pertanyaan berbeda; mencampur
  keduanya membuat angka di dokumen saling bertentangan (mis. 834 vs 970 segmen
  karena yang satu membuang ekor klip dan yang lain tidak).

Definisi yang dipakai (dan HARUS sama dengan dokumen):
  - batas  = [0] + puncak terkalibrasi + [n]  -> segmen mencakup lead-in dan ekor
    klip. Segmen ekor sengaja dihitung karena ia tetap harus diberi label atau
    dibuang secara sadar, bukan hilang dari hitungan.
  - puncak dari detektor terkalibrasi: jarak_min=45, ambang_rel=0,30, halus=5.
    Parameter ini hasil kalibrasi terhadap `puncak_gerak` di manifest; lihat
    `uji_unit_vs_window.py` untuk sapuan 32 kombinasinya.

Pemakaian:
    python implementation/04-segmentasi/sensus_segmen.py \
        --json implementation/04-segmentasi/hasil_sensus_segmen_ds03.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
FPS = 30.0
SEQ_LEN = 48
STRIDE = 8
JARAK_MIN = 45
AMBANG_REL = 0.30
HALUS = 5


def sinyal(d: pd.DataFrame, halus: int = HALUS) -> np.ndarray:
    v = np.zeros(len(d))
    for j in ("left_wrist", "right_wrist"):
        x = pd.to_numeric(d.get(f"{j}_x"), errors="coerce").to_numpy(float)
        y = pd.to_numeric(d.get(f"{j}_y"), errors="coerce").to_numpy(float)
        if not np.isfinite(x).any():
            continue
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        y = np.nan_to_num(y, nan=np.nanmedian(y))
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])))
    return np.convolve(v, np.ones(halus) / halus, mode="same")


def puncak(v: np.ndarray, jarak_min: int = JARAK_MIN, ambang_rel: float = AMBANG_REL) -> np.ndarray:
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="/home/farharzl/.hermes/cache/scratch/ds03_pose.csv")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.pose):
        print("pose tidak ada: %s" % args.pose)
        return 2
    pose = pd.read_csv(args.pose)
    man = pd.read_csv(args.manifest)
    man = man[man["dipakai"].astype(str).str.strip() == "ya"].reset_index(drop=True)

    dur = (pose.groupby("clip")["frame"].max() / FPS).to_dict()
    pasang = []
    for _, r in man.iterrows():
        d_ref = float(r["durasi_s"])
        best = min(dur.items(), key=lambda kv: abs(kv[1] - d_ref))[0]
        if abs(dur[best] - d_ref) < 0.5:
            pasang.append((best, r["clip"], int(r["puncak_gerak"])))

    t0 = time.perf_counter()
    t_det = 0.0
    panjang, cakupan, win_per_seg, duty, puncak_per_klip = [], [], [], [], []
    inti, ekor = [], []
    n_win = 0
    for c, _, _ in pasang:
        d = pose[pose["clip"] == c].sort_values("frame").reset_index(drop=True)
        n = len(d)
        ta = time.perf_counter()
        pk = puncak(sinyal(d))
        t_det += time.perf_counter() - ta
        puncak_per_klip.append(len(pk))
        edges = np.concatenate(([0], pk, [n]))
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            u = int(b - a)
            if u <= 0:
                continue
            panjang.append(u)
            # inti = antar-puncak (gerakan yang benar-benar dihitung anotator)
            # ekor = lead-in dan ekor klip: bukan gerakan, tetapi tetap okupansi
            (ekor if k in (0, len(edges) - 2) else inti).append(u)
            cakupan.append(min(SEQ_LEN, u) / u)
            sentuh = sum(1 for s0 in range(0, max(1, n - SEQ_LEN + 1), STRIDE)
                         if s0 < b and s0 + SEQ_LEN > a)
            win_per_seg.append(sentuh)
        n_win += len(range(0, max(1, n - SEQ_LEN + 1), STRIDE))
        if len(pk) >= 2:
            duty.append(float((pk[-1] - pk[0]) / n))
    dt = time.perf_counter() - t0

    P = np.array(panjang)
    C = np.array(cakupan)
    W = np.array(win_per_seg)
    I = np.array(inti) if inti else np.array([0])
    E = np.array(ekor) if ekor else np.array([0])
    ringkas = {
        "n_klip": len(pasang),
        "n_segmen": int(len(P)),
        "n_segmen_inti": int(len(I)),
        "n_segmen_ekor": int(len(E)),
        "segmen_per_klip_median": float(len(P) / len(pasang)),
        "panjang_median_frame": float(np.median(P)),
        "panjang_p10_frame": float(np.percentile(P, 10)),
        "panjang_p90_frame": float(np.percentile(P, 90)),
        "panjang_min_frame": int(P.min()),
        "panjang_max_frame": int(P.max()),
        "inti_median_frame": float(np.median(I)),
        "inti_p10_frame": float(np.percentile(I, 10)),
        "inti_p90_frame": float(np.percentile(I, 90)),
        "inti_max_frame": int(I.max()),
        "ekor_median_frame": float(np.median(E)),
        "ekor_max_frame": int(E.max()),
        "panjang_median_detik": round(float(np.median(P)) / FPS, 3),
        "inti_median_detik": round(float(np.median(I)) / FPS, 3),
        "inti_p90_detik": round(float(np.percentile(I, 90)) / FPS, 3),
        "porsi_lt8f": float(np.mean(P < 8)),
        "porsi_lt16f": float(np.mean(P < 16)),
        "porsi_lt24f": float(np.mean(P < 24)),
        "porsi_gt48f": float(np.mean(P > SEQ_LEN)),
        "inti_gt48f": float(np.mean(I > SEQ_LEN)),
        "cakupan_median": float(np.median(C)),
        "cakupan_p10": float(np.percentile(C, 10)),
        "cakupan_penuh": float(np.mean(C >= 0.999)),
        "window_per_segmen_median": float(np.median(W)),
        "window_per_segmen_min": int(W.min()),
        "window_per_segmen_max": int(W.max()),
        "n_window": int(n_win),
        "window_per_segmen_rasio": float(n_win / len(P)),
        "duty_median": float(np.median(duty)),
        "puncak_detektor_total": int(sum(puncak_per_klip)),
        "puncak_detektor_median": float(np.median(puncak_per_klip)),
        "biaya_detik": round(t_det, 3),
        "biaya_ms_per_klip": round(1000 * t_det / len(pasang), 1),
        "biaya_total_detik": round(dt, 3),
    }
    for k, v in ringkas.items():
        print("%-28s %s" % (k, round(v, 4) if isinstance(v, float) else v))

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"pose": args.pose, "seq_len": SEQ_LEN, "stride": STRIDE,
                       "detektor": {"jarak_min": JARAK_MIN, "ambang_rel": AMBANG_REL,
                                    "halus": HALUS, "fps": FPS},
                       "ringkas": ringkas}, fh, indent=1, ensure_ascii=False)
        print("json: %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())