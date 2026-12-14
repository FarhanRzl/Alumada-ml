#!/usr/bin/env python
"""Stage 6 — evaluasi kualitas pose: apakah quality flag MENOLONG fitur?

Bukan laporan statistik tambahan. Pertanyaan yang diuji: kalau frame yang
di-flag Stage 5 dibuang/ditandai dari pipeline fitur nyata (`mpstick.features`),
apakah fitur jadi lebih andal?

METRIK "KEANDALAN" — diukur di sisi PENGAMAT, bukan lewat kode masking
--------------------------------------------------------------------
Uji utama: **panjang tulang** (jarak antar landmark yang tersambung). Panjang
tulang orang TIDAK berubah selama drill, jadi di ruang body-centered dan
ternormalisasi-torso panjangnya harus konstan. Ini invarian anatomi yang tidak
dipakai pipeline mana pun (features.py hanya memakai koordinat + sudut), jadi
bebas dari sirkularitas: aksinya nyata.

  bone_p99_z   persentil 99 panjang tulang dibagi sigma-MAD-nya (>5 = ada
               tulang yang melar/menghilang sesaat)
  bone_viol    jumlah tulang-frame melampaui ambang p99.5 BASELINE klip itu
  nan_frames   frame dengan NaN di fitur badan

`spine_z` (bahu->pinggul) sebagai kontrol-negatif: itu titik jangkar skala,
hampir tidak pernah di-flag; kalau ikut membaik, perbaikan bukan efek flag.

KONTROL PLASEBO — supaya "membuang frame" tidak menang gratis
------------------------------------------------------------
Varian flag dibandingkan dengan plasebo yang membuang JUMLAH frame, klip, dan
landmark, serta distribusi panjang run yang SAMA, tapi di posisi acak. Kalau
plasebo memberi perbaikan setara, flag tidak punya bukti nilai.

Varian yang diuji:
  B0_baseline       semua landmark, tanpa penanganan
  B1_buang_anomali  frame flag_anomali diisi interpolasi lokal
  B2_buang_anomali_vis  + frame flag_vis_rendah
  B3_buang_union    semua flag (anomali|vis_rendah|kandidat)
  B4_tandai_vis     koordinat TIDAK diubah; visibility landmark yang di-flag
                    di-set 0 -> mekanisme asli pipeline (joint_angles mem-Buang
                    sudut yang menyentuh landmark low-vis)
  P1_plasebo_posisi jumlah/klip/landmark/panjang-run SAMA, posisi acak
  P2_plasebo_shuffle panjang tulang diacak (kontrol negatif: metrik harus
                    jatuh, membuktikan metrik mampu mendeteksi kerusakan)

Pemakaian:
  python scripts/stage6_quality_eval.py \
    --flags annotasi/exp/stage5_flags/quality_flags.csv \
    --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
           annotasi/exp/stage1_mode/s01/pose_full_video.csv \
           annotasi/exp/stage1_mode/s03/pose_full_video.csv \
           annotasi/exp/stage1_mode/s04/pose_full_video.csv \
    --out annotasi/exp/stage6_quality
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, os.path.join(_ROOT, "action-recognition")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mpstick import features as F  # noqa: E402
from mpstick.schema import BODY_POINTS  # noqa: E402
from stage4_filter_bench import savgol  # noqa: E402

IDX = {n: i for i, n in enumerate(BODY_POINTS)}

# Tulang = pasangan landmark yang tersambung secara anatomis.
# Referensi p99.5 diambil dari BASELINE klip itu sendiri (bukan antar-klip),
# karena skala torso berbeda antar klip.
BONES: tuple[tuple[str, str], ...] = (
    ("upper_arm_L", "left_shoulder", "left_elbow"),
    ("forearm_L", "left_elbow", "left_wrist"),
    ("upper_arm_R", "right_shoulder", "right_elbow"),
    ("forearm_R", "right_elbow", "right_wrist"),
    ("torso_L", "left_shoulder", "left_hip"),
    ("torso_R", "right_shoulder", "right_hip"),
    ("thigh_L", "left_hip", "left_knee"),
    ("thigh_R", "right_hip", "right_knee"),
    ("shin_L", "left_knee", "left_ankle"),
    ("shin_R", "right_knee", "right_ankle"),
)
SPINE_IDX = [b[0] for b in BONES].index("torso_L")  # kontrol-negatif

ISO = ("iso_L", "left_hip", "left_shoulder", "left_wrist")
ISO_R = ("iso_R", "right_hip", "right_shoulder", "right_wrist")


def read_pose(csvs) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    df["clip"] = df["clip"].astype(str)
    return df


def to_clipframes(g: pd.DataFrame, clip: str) -> F.ClipFrames:
    """DataFrame satu klip -> ClipFrames, memakai fungsi loader resmi."""
    g = g.sort_values("frame")
    rows = g.to_dict("records")
    series = int(g["series"].iloc[0]) if "series" in g.columns else 0
    t = pd.to_numeric(g["t"], errors="coerce").to_numpy(float)
    dt = np.diff(t)
    fps = 1.0 / float(np.median(dt)) if len(dt) and np.median(dt) > 0 else 30.0
    return F.load_clip(clip, series, rows, None, fps)


def bones(norm_xy: np.ndarray) -> np.ndarray:
    out = np.full((norm_xy.shape[0], len(BONES)), np.nan, dtype=np.float32)
    for k, (_n, a, b) in enumerate(BONES):
        va = norm_xy[:, IDX[a]]
        vb = norm_xy[:, IDX[b]]
        out[:, k] = np.linalg.norm(va - vb, axis=1)
    return out


def iso_dist(norm_xy: np.ndarray, spec) -> np.ndarray:
    _n, a, b, c = spec
    return np.linalg.norm(norm_xy[:, IDX[c]] - norm_xy[:, IDX[a]], axis=1)


def robust_z(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    if v.size < 8:
        return float("nan")
    s = 1.4826 * np.median(np.abs(v - np.median(v)))
    return float(np.percentile(v, 99) / s) if s > 1e-9 else float("nan")


def median_fill(X: np.ndarray, frames: np.ndarray, group_of_col=None) -> np.ndarray:
    """Isi baris `frames` dengan median lokal kolom (bukan nol, bukan NaN).

    Median diambil dari baris sah terdekat (<=20 frame) supaya gerakan lambat
    tidak dirata-ratakan menjadi satu nilai global.
    """
    X = X.copy()
    T = X.shape[0]
    good = np.setdiff1d(np.arange(T), frames)
    if good.size == 0:
        return X
    for f in frames:
        if not (0 <= f < T):
            continue
        lo, hi = max(0, f - 20), min(T, f + 21)
        near = good[(good >= lo) & (good < hi)]
        pool = near if near.size else good
        X[f] = np.nanmedian(X[pool], axis=0)
    return X


def build_X(cf: F.ClipFrames) -> np.ndarray:
    return F.build_clip_features(cf).blocks["body_xy"]


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    fl = pd.read_csv(args.flags)
    df = read_pose(args.csvs)
    rng = np.random.default_rng(args.seed)

    rows = []
    per_clip_blocks = {}

    for clip, g in df.groupby("clip", sort=False):
        g = g.sort_values("frame").reset_index(drop=True)
        frames = g["frame"].to_numpy(int)
        pos = {int(f): i for i, f in enumerate(frames)}
        cf = to_clipframes(g, clip)

        f_clip = fl[fl["klip"] == clip]
        # mask per frame = ada landmark mana pun yang kena flag
        fa = f_clip.groupby("frame")["flag_anomali"].max()
        fv = f_clip.groupby("frame")["flag_vis_rendah"].max()
        fk = f_clip.groupby("frame")["flag_kandidat"].max()

        def idx_of(series_flag):
            ff = series_flag[series_flag == 1].index.to_numpy(int)
            return np.array(sorted(pos[f] for f in ff if int(f) in pos), dtype=int)

        A = idx_of(fa)
        V = idx_of(fv)
        K = idx_of(fk)
        AV = np.union1d(A, V)
        UNION = np.union1d(AV, K)

        # --- plasebo posisi: sama klip, sama landmark, sama rentang panjang run
        anom_runs = (f_clip[f_clip["flag_anomali"] == 1]
                     .groupby(["landmark", "run_id"])["frame"]
                     .apply(lambda s: (int(s.min()), int(s.max()))))
        pl_mask = np.zeros(len(frames), dtype=bool)
        for (lm, _rid), (f0, f1) in anom_runs.items():
            L = f1 - f0 + 1
            lm_flags = f_clip[(f_clip["landmark"] == lm)
                              & (f_clip["flag_anomali"] == 0)]["frame"].to_numpy(int)
            if lm_flags.size < L:
                continue
            start = int(rng.integers(0, max(1, lm_flags.size - L + 1)))
            for ff in lm_flags[start:start + L]:
                if int(ff) in pos:
                    pl_mask[pos[int(ff)]] = True
        PLACEBO = np.flatnonzero(pl_mask)

        X0 = build_X(cf)
        T = X0.shape[0]
        P = len(BODY_POINTS)
        norm0 = X0.reshape(T, P, 2)

        variants = {
            "B0_baseline": X0,
            "B1_buang_anomali": median_fill(X0, A),
            "B2_buang_anomali_vis": median_fill(X0, AV),
            "B3_buang_union": median_fill(X0, UNION),
            "P1_plasebo_posisi": median_fill(X0, PLACEBO),
        }
        # B4: koordinat TIDAK diubah; visibility landmark yang di-flag di-set 0.
        # Ini satu-satunya varian yang memakai mekanisme pipeline asli
        # (joint_angles mem-Buang sudut yang menyentuh landmark low-vis), jadi
        # ia tidak bisa "menang" dengan mengisi nilai apa pun.
        body_vis4 = cf.body_vis.copy()
        for lm in f_clip["landmark"].unique():
            fr = f_clip[(f_clip["landmark"] == lm)
                        & ((f_clip["flag_anomali"] == 1)
                           | (f_clip["flag_vis_rendah"] == 1))]["frame"].to_numpy(int)
            ii = [pos[int(f)] for f in fr if int(f) in pos]
            if ii:
                body_vis4[ii, IDX[lm]] = 0.0
        cf4 = F.ClipFrames(clip=cf.clip, series=cf.series, frames=cf.frames, fps=cf.fps,
                           frame_w=cf.frame_w, frame_h=cf.frame_h, body_xy=cf.body_xy,
                           body_vis=body_vis4, stick_ab=None, stick_conf=None,
                           stick_source=None)
        feats4 = F.build_clip_features(cf4)
        variants["B4_tandai_vis"] = feats4.blocks["body_xy"]
        vis_variant = {"B4_tandai_vis": body_vis4}
        # P2: kontrol negatif — panjang tulang diacak.
        X2 = X0.reshape(T, P, 2).copy()
        for t in range(T):
            for _n, a, b in BONES:
                if rng.random() < 0.15:
                    d = np.linalg.norm(X2[t, IDX[b]] - X2[t, IDX[a]])
                    dirn = rng.normal(size=2)
                    dirn = dirn / (np.linalg.norm(dirn) + 1e-9)
                    X2[t, IDX[b]] = X2[t, IDX[a]] + dirn * d * float(rng.uniform(0.4, 2.2))
        variants["P2_plasebo_shuffle"] = X2.reshape(T, -1).astype(np.float32)

        # --- referensi: ambang p99.5 dari BASELINE, frame bersih saja
        clean = np.setdiff1d(np.arange(T), UNION)
        b0 = bones(norm0)
        with np.errstate(invalid="ignore", all="ignore"):
            ref = np.nanpercentile(b0[clean], 99.5, axis=0)

        # --- UJI TAK BIAS: laju pelanggaran DI DALAM frame ter-flag vs bersih.
        # Perbandingan total bone_viol menyesatkan: mengisi frame dengan median
        # membuat panjang tulang = median sehingga mustahil melanggar ambang
        # yang diturunkan dari median (self-fulfilling). Yang bermakna adalah
        # apakah frame ter-flag MEMANG rusak sebelum diperbaiki.
        flagged = np.zeros(T, dtype=bool)
        flagged[UNION] = True

        for name, X in variants.items():
            nm = X.reshape(T, P, 2)
            bb = bones(nm)
            with np.errstate(invalid="ignore", all="ignore"):
                viol = int(np.nansum(bb > ref[None, :]))
            nan_fr = int(np.sum(~np.isfinite(nm).all(axis=(1, 2))))
            # visibility yang DIPAKAI varian ini (bukan selalu cf.body_vis)
            vis_used = vis_variant.get(name, cf.body_vis)
            ang = F.joint_angles(nm, vis_used)
            # sudut yang benar-benar tersedia (bukan NaN krn vis rendah/NaN)
            ang_avail = int(np.isfinite(ang).sum())
            with np.errstate(invalid="ignore", all="ignore"):
                vb_flag = int(np.nansum(bb[flagged] > ref[None, :]))
                vb_clean = int(np.nansum(bb[~flagged] > ref[None, :]))
            rows.append({
                "klip": clip, "varian": name,
                "bone_p99_z": round(robust_z(bb.ravel()), 3),
                "bone_viol": viol,
                "bone_viol_bersih": int(np.nansum(bb[clean] > ref[None, :])),
                "viol_in_flagged": vb_flag,
                "viol_in_flagged_per_frame": round(
                    vb_flag / max(int(flagged.sum()), 1), 3),
                "viol_in_clean_per_frame": round(
                    vb_clean / max(int((~flagged).sum()), 1), 3),
                "spine_z": round(robust_z(bb[:, SPINE_IDX]), 3),
                "nan_frames": nan_fr,
                "sudut_tersedia": ang_avail,
                "sudut_nan": int(np.sum(~np.isfinite(ang))),
                "iso_L_p99_z": round(robust_z(iso_dist(nm, ISO)), 3),
                "iso_R_p99_z": round(robust_z(iso_dist(nm, ISO_R)), 3),
                "selisih_dari_baseline": round(float(
                    np.nanmedian(np.abs(X - X0))), 4),
            })
        per_clip_blocks[clip] = dict(T=T, n_anomali=int(A.size),
                                     n_vis=int(V.size), n_union=int(UNION.size),
                                     n_placebo=int(PLACEBO.size))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out, "quality_eval_per_clip.csv"), index=False)

    agg = (out.groupby("varian")
              .agg(bone_p99_z=("bone_p99_z", "mean"),
                   bone_viol=("bone_viol", "sum"),
                   bone_viol_bersih=("bone_viol_bersih", "sum"),
                   viol_flag_per_frame=("viol_in_flagged_per_frame", "mean"),
                   viol_clean_per_frame=("viol_in_clean_per_frame", "mean"),
                   spine_z=("spine_z", "mean"),
                   nan_frames=("nan_frames", "sum"),
                   sudut_tersedia=("sudut_tersedia", "sum"),
                   iso_L=("iso_L_p99_z", "mean"),
                   iso_R=("iso_R_p99_z", "mean"))
              .round(3))
    agg.to_csv(os.path.join(args.out, "quality_eval_summary.csv"))

    print("== ringkasan per varian (rata-rata 4 klip) ==")
    print(agg.to_string())
    print("\nblok per klip:", json.dumps(per_clip_blocks, indent=2))

    with open(os.path.join(args.out, "quality_eval.json"), "w") as f:
        json.dump({"per_klip": per_clip_blocks,
                   "ringkasan": agg.reset_index().to_dict("records"),
                   "catatan": [
                       "metrik diukur di sisi pengamat (panjang tulang), bukan kode masking",
                       "spine_z = kontrol-negatif (titik jangkar skala)",
                       "P1_plasebo_posisi = jumlah/klip/landmark/panjang-run sama, posisi acak",
                       "P2_plasebo_shuffle = kontrol negatif kemampuan metrik",
                   ]}, f, indent=2, ensure_ascii=False)
    print("\nditulis:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
