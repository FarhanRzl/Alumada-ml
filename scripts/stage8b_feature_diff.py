#!/usr/bin/env python
"""Stage 8B — bedah fitur RAW vs FLAG_MASK, per komponen.

Pertanyaan: masking itu MENGUBAH APA, dan perubahan mana yang sah?

Empat komponen diukur terpisah karena tidak semuanya boleh berubah:

  1. KOORDINAT (`body_xy`)
     Harus TETAP: masking hanya menolkan visibility. Kalau berubah, ada jalur
     kebocoran — normalisasi memakai hip_mid + skala torso yang dihitung dari
     visibility, jadi kalau landmark pinggul/bahu ikut ter-flag, skala bisa
     ikut bergeser. Skrip ini melaporkan itu sebagai RISIKO, bukan bug diam.

  2. VISIBILITY (`body_vis`)
     Harus BERUBAH tepat sebanyak (klip, landmark, frame) yang ter-flag.
     Angka ini adalah kontrol: kalau nol, masking tidak jalan sama sekali.

  3. SUDUT (`body_angles`, sin+cos)
     Berubah karena `joint_angles` memberi NaN kalau visibility < 0.5.
     NaN lalu diganti 0 oleh features.py — dan 0 juga sudut yang sah.
     Karena itu dihitung SEL KEHILANGAN INFORMASI: sudut yang tadinya ada
     menjadi 0 karena masking, bukan karena memang tidak terlihat.

  4. INDIKATOR KETERSEDIAAN (`angle_available`)
     Kanal yang BELUM ADA di mpstick. Skrip ini menghitung matriks
     ketersediaan dari data, supaya bisa diputuskan apakah LSTM butuh kanal
     itu. Tanpa itu, model tidak bisa membedakan "sudut 0 derajat" dari
     "sudut tidak diketahui".

Pemakaian:
  python stage8b_feature_diff.py \
      --csvs pose_*.csv --flags quality_flags.csv --out out/stage8b \
      [--fps 30]

Keluaran:
  feature_diff_summary.csv     satu baris per klip
  feature_diff_per_landmark.csv
  angle_availability.csv       ketersediaan sudut RAW vs MASK
  feature_diff.json            ringkasan + daftar risiko
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE),
          os.path.join(os.path.dirname(HERE), "action-recognition")):
    if p not in sys.path:
        sys.path.insert(0, p)

from mpstick.schema import BODY_POINTS  # noqa: E402
from mpstick import features as F  # noqa: E402

IDX = {n: i for i, n in enumerate(BODY_POINTS)}
SCALE_LANDMARKS = ("left_hip", "right_hip", "left_shoulder", "right_shoulder")


def fps_of(df: pd.DataFrame) -> float:
    t = pd.to_numeric(df["t"], errors="coerce").to_numpy(float)
    dt = np.diff(t[np.isfinite(t)])
    med = float(np.median(dt)) if dt.size else 0.0
    return 1.0 / med if med > 0 else 30.0


def load_flag_map(path: str) -> dict:
    fl = pd.read_csv(path)
    fl["klip"] = fl["klip"].astype(str)
    sel = fl[(fl["flag_anomali"] == 1) | (fl["flag_vis_rendah"] == 1)]
    m: dict = {}
    for (clip, lm), g in sel.groupby(["klip", "landmark"]):
        m.setdefault(clip, {})[str(lm)] = set(
            int(f) for f in pd.to_numeric(g["frame"], errors="coerce").dropna())
    return m


def make_features(rows: list[dict], clip: str, fps: float,
                  lm_flags: dict | None):
    cf = F.load_clip(clip, 0, rows, None, fps)
    raw_vis = cf.body_vis.copy()
    if lm_flags:
        T = cf.T
        for lm, frames in lm_flags.items():
            i = IDX.get(lm)
            if i is None:
                continue
            fr = np.fromiter((f for f in frames if f < T), dtype=int)
            if fr.size:
                cf.body_vis[fr, i] = 0.0
    feats = F.build_clip_features(cf)
    return feats, raw_vis, cf.body_vis.copy()


def angle_available(norm_xy: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """(T, n_angle) bool — sudut benar-benar terhitung, bukan hasil imputasi.

    Dihitung dengan aturan yang SAMA dengan `F.joint_angles`: sudut tersedia
    kalau ketiga landmark-nya punya visibilitas >= MIN_VISIBILITY dan vektor
    tidak nol. Jadi ini bukan tebakan; ia mereproduksi syaratnya.
    """
    T = norm_xy.shape[0]
    out = np.zeros((T, len(F.JOINT_ANGLES)), dtype=bool)
    for k, (_name, a, b, c) in enumerate(F.JOINT_ANGLES):
        ia, ib, ic = IDX[a], IDX[b], IDX[c]
        va = norm_xy[:, ia] - norm_xy[:, ib]
        vc = norm_xy[:, ic] - norm_xy[:, ib]
        ok = ((np.linalg.norm(va, axis=1) > 1e-6)
              & (np.linalg.norm(vc, axis=1) > 1e-6))
        low = ((vis[:, ia] < F.MIN_VISIBILITY)
               | (vis[:, ib] < F.MIN_VISIBILITY)
               | (vis[:, ic] < F.MIN_VISIBILITY))
        out[:, k] = ok & ~low
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    flag_map = load_flag_map(args.flags)

    sums, per_lm_rows, avail_rows = [], [], []
    for path in args.csvs:
        df = pd.read_csv(path)
        df["clip"] = df["clip"].astype(str)
        for clip, g in df.groupby("clip", sort=True):
            g = g.sort_values("frame")
            rows = g.to_dict("records")
            fps = args.fps or fps_of(g)
            lm_flags = flag_map.get(clip, {})

            f_raw, vis_raw, _ = make_features(rows, clip, fps, None)
            f_msk, _, vis_msk = make_features(rows, clip, fps, lm_flags)

            T = int(f_raw.blocks["body_xy"].shape[0])
            xy_raw = f_raw.blocks["body_xy"]
            xy_msk = f_msk.blocks["body_xy"]
            ang_raw = f_raw.blocks["body_angles"]
            ang_msk = f_msk.blocks["body_angles"]

            n_vis_changed = int(np.sum(vis_raw != vis_msk))
            n_vis_flagged = int(sum(len(fr) for fr in lm_flags.values()))
            d_xy = np.abs(xy_raw - xy_msk)
            n_xy_changed = int(np.sum(d_xy > 1e-6))

            # sudut: sel yang menjadi 0 KARENA masking
            a_raw_ok = angle_available(xy_raw.reshape(T, -1, 2), vis_raw)
            a_msk_ok = angle_available(xy_msk.reshape(T, -1, 2), vis_msk)
            lost = a_raw_ok & ~a_msk_ok          # dulu ada, sekarang hilang
            zero_msk = (ang_msk == 0.0) & (ang_raw != 0.0)

            # risiko: apakah landmark skala ikut ter-flag?
            hit_scale = sorted(set(lm_flags) & set(SCALE_LANDMARKS))

            sums.append({
                "klip": clip, "T": T,
                "n_sel_flag": n_vis_flagged,
                "n_vis_berubah": n_vis_changed,
                "vis_masking_aktif": n_vis_changed == n_vis_flagged,
                "xy_sel_berubah": n_xy_changed,
                "xy_maks_delta": round(float(np.nanmax(d_xy)) if d_xy.size else 0.0, 6),
                "sudut_sel_hilang": int(lost.sum()),
                "sudut_sel_total": int(a_raw_ok.size),
                "pct_sudut_hilang": round(100.0 * lost.sum() / max(a_raw_ok.size, 1), 3),
                "sudut_nol_baru": int(zero_msk.sum()),
                "sudut_tersedia_raw": round(float(a_raw_ok.mean()), 4),
                "sudut_tersedia_mask": round(float(a_msk_ok.mean()), 4),
                "landmark_skala_ter_flag": ",".join(hit_scale) or "-",
            })

            for lm, frames in lm_flags.items():
                i = IDX.get(lm)
                if i is None:
                    continue
                fr = np.array([f for f in frames if f < T], dtype=int)
                if not fr.size:
                    continue
                per_lm_rows.append({
                    "klip": clip, "landmark": lm, "n_frame_flag": int(fr.size),
                    "vis_raw_median": round(float(np.median(vis_raw[fr, i])), 4),
                    "pct_sudut_hilang_lm": round(
                        100.0 * float(lost[fr].any(axis=1).mean()), 2),
                    "xy_delta_maks_lm": round(float(np.nanmax(
                        np.abs(xy_raw[fr] - xy_msk[fr]).reshape(len(fr), -1))), 6),
                })

            for k, (name, _a, _b, _c) in enumerate(F.JOINT_ANGLES):
                avail_rows.append({
                    "klip": clip, "sudut": name,
                    "tersedia_raw": int(a_raw_ok[:, k].sum()),
                    "tersedia_mask": int(a_msk_ok[:, k].sum()),
                    "hilang": int(lost[:, k].sum()),
                    "pct_hilang": round(
                        100.0 * lost[:, k].sum() / max(T, 1), 2),
                })

    d = pd.DataFrame(sums)
    lm = pd.DataFrame(per_lm_rows)
    av = pd.DataFrame(avail_rows)
    d.to_csv(os.path.join(args.out, "feature_diff_summary.csv"), index=False)
    lm.to_csv(os.path.join(args.out, "feature_diff_per_landmark.csv"), index=False)
    av.to_csv(os.path.join(args.out, "angle_availability.csv"), index=False)

    risiko = []
    bad_xy = d[d["xy_sel_berubah"] > 0]
    if len(bad_xy):
        risiko.append({
            "tingkat": "SEDANG",
            "temuan": "koordinat berubah karena masking",
            "klip": bad_xy["klip"].tolist(),
            "detail": ("normalisasi memakai hip_mid + skala torso yang dihitung "
                       "dari visibility; kalau landmark skala ikut ter-flag, "
                       "skala bergeser dan SELURUH koordinat klip ikut bergeser"),
        })
    if not d["vis_masking_aktif"].all():
        risiko.append({
            "tingkat": "TINGGI",
            "temuan": "jumlah sel visibility yang berubah != jumlah sel ter-flag",
            "detail": "masking tidak diterapkan konsisten; periksa pemetaan landmark",
        })
    if d["pct_sudut_hilang"].max() > 5.0:
        risiko.append({
            "tingkat": "SEDANG",
            "temuan": "lebih dari 5% sel sudut kehilangan informasi",
            "klip": d.loc[d["pct_sudut_hilang"] > 5.0, "klip"].tolist(),
            "detail": ("body_angles mengubah NaN menjadi 0, dan 0 juga sudut "
                       "yang sah. Tanpa kanal angle_available, model tidak bisa "
                       "membedakan keduanya"),
        })

    laporan = {
        "n_klip": int(len(d)),
        "komponen": {
            "koordinat": "harus TETAP",
            "visibility": "harus berubah tepat sebanyak sel ter-flag",
            "sudut": "berubah bila landmark penyusun sudut ter-flag",
            "angle_available": "kanal yang BELUM ADA di mpstick",
        },
        "ringkas": {
            "total_sel_vis_berubah": int(d["n_vis_berubah"].sum()),
            "total_xy_sel_berubah": int(d["xy_sel_berubah"].sum()),
            "total_sudut_hilang": int(d["sudut_sel_hilang"].sum()),
            "pct_sudut_hilang_maks": float(d["pct_sudut_hilang"].max()),
        },
        "per_klip": d.to_dict("records"),
        "risiko": risiko,
        "catatan": ("Hasil ini mengukur PERUBAHAN DATA, bukan kualitas model. "
                    "Masking yang mengubah lebih banyak sel belum tentu lebih "
                    "baik; ia hanya lebih agresif."),
    }
    with open(os.path.join(args.out, "feature_diff.json"), "w") as f:
        json.dump(laporan, f, indent=2, ensure_ascii=False)

    print(d[["klip", "T", "n_vis_berubah", "n_sel_flag", "xy_sel_berubah",
             "sudut_sel_hilang", "pct_sudut_hilang",
             "sudut_tersedia_raw", "sudut_tersedia_mask"]].to_string(index=False))
    print("\n== risiko ==")
    if not risiko:
        print("  tidak ada")
    for r in risiko:
        print(f"  [{r['tingkat']}] {r['temuan']}")
    print(f"\nditulis: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
