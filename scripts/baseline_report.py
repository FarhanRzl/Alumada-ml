#!/usr/bin/env python
"""Stage 0 — Baseline Audit: laporan kondisi pose dari CSV hasil ekstraksi.

Membaca satu atau beberapa `pose_all.csv` (skema 49 kolom posecore/mpstick)
dan menulis:

  baseline_pose_report.json        ringkasan konfigurasi + metrik per klip + global
  baseline_landmark_analysis.csv   metrik per landmark (13 titik tubuh)

Metrik: detection rate, visibility per landmark (>= ambang), missing cells,
monoton timestamp, rentang t, resolusi, backend campuran, ROI campuran.

Tanpa torch, tanpa mediapipe — hanya numpy/pandas. Data dibaca, tidak diubah.

Pakai:
    python scripts/baseline_report.py <pose_all.csv> [<pose_all2.csv> ...] \
        --out <dir_laporan> [--vis-threshold 0.5]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import pandas as pd

# 13 titik tubuh — kontrak posecore.BODY_POINTS (disalin agar skrip berdiri sendiri)
BODY_POINTS = (
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

VIS_COL = "_v"


def audit_frame_columns(df: pd.DataFrame) -> dict:
    """Pemeriksaan struktur yang tidak bergantung pada pose terdeteksi."""
    t_ok = all(g["t"].is_monotonic_increasing for _, g in df.groupby("clip", sort=False))
    frame_ok = all(g["frame"].is_monotonic_increasing for _, g in df.groupby("clip", sort=False))
    gaps_t = float((df.groupby("clip", sort=False)["t"].diff().dropna() <= 0).sum())
    return {
        "timestamp_monoton_per_klip": bool(t_ok),
        "frame_monoton_per_klip": bool(frame_ok),
        "n_langkah_t_tidak_naik": int(gaps_t),
        "resolusi": sorted({(int(w), int(h)) for w, h in zip(df.frame_w, df.frame_h)}),
        "backend": sorted(df.backend.dropna().astype(str).unique()),
        "roi_crop": sorted(df.roi_crop.dropna().unique().tolist()) if "roi_crop" in df else [],
    }


def per_landmark(df: pd.DataFrame, vis_threshold: float) -> list[dict]:
    rows = []
    for name in BODY_POINTS:
        x, y, v = df[f"{name}_x"], df[f"{name}_y"], df[f"{name}{VIS_COL}"]
        koordinat_ada = x.notna() & y.notna()
        rows.append({
            "landmark": name,
            "koordinat_ada": round(float(koordinat_ada.mean()), 4),
            f"vis_ge_{vis_threshold}": round(float((v >= vis_threshold).mean()), 4),
            "vis_median": round(float(v.median()), 4) if v.notna().any() else None,
            "koordinat_kosong_pada_frame_terdeteksi": round(
                float(df.loc[df.pose_detected == 1, [f"{name}_x", f"{name}_y"]].isna().mean().mean()), 6),
        })
    return rows


def per_clip(df: pd.DataFrame, vis_threshold: float) -> list[dict]:
    out = []
    for clip, g in df.groupby("clip", sort=False):
        wrist = (g.left_wrist_v >= vis_threshold).mean() + (g.right_wrist_v >= vis_threshold).mean()
        elbow = (g.left_elbow_v >= vis_threshold).mean() + (g.right_elbow_v >= vis_threshold).mean()
        out.append({
            "clip": str(clip),
            "n_frame": int(len(g)),
            "n_terdeteksi": int(g.pose_detected.sum()),
            "detection_rate": round(float(g.pose_detected.mean()), 4),
            "vis_wrist_rata2": round(float(wrist / 2), 4),
            "vis_elbow_rata2": round(float(elbow / 2), 4),
            "t_min": round(float(g.t.min()), 3),
            "t_max": round(float(g.t.max()), 3),
            "monoton": bool(g.t.is_monotonic_increasing),
        })
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csvs", nargs="+", help="pose_all.csv hasil ekstraksi")
    ap.add_argument("--out", required=True, help="direktori laporan keluaran")
    ap.add_argument("--vis-threshold", type=float, default=0.5)
    args = ap.parse_args(argv)

    frames = [pd.read_csv(p) for p in args.csvs]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        print("ERROR: tidak ada baris", file=sys.stderr)
        return 1

    th = args.vis_threshold
    struktur = audit_frame_columns(df)
    landmark_rows = per_landmark(df, th)
    clip_rows = per_clip(df, th)

    det = df.pose_detected == 1
    xy_cols = [f"{n}_{a}" for n in BODY_POINTS for a in ("x", "y")]
    report = {
        "sumber": [os.path.abspath(p) for p in args.csvs],
        "n_klip": int(df["clip"].nunique()),
        "n_frame": int(len(df)),
        "n_frame_terdeteksi": int(det.sum()),
        "detection_rate": round(float(det.mean()), 4),
        "ambang_visibility": th,
        "missing_cells_pada_frame_terdeteksi": round(
            float(df.loc[det, xy_cols].isna().mean().mean()), 6),
        "struktur": struktur,
        "catatan": [
            "detection_rate TIDAK sama dengan akurasi posisi landmark",
            "klaim akurasi posisi memerlukan anotasi landmark manual pada sampel frame",
            "koordinat piksel frame asli; frame tanpa pose = NaN semua kolom",
        ],
        "per_klip": clip_rows,
    }

    os.makedirs(args.out, exist_ok=True)
    jpath = os.path.join(args.out, "baseline_pose_report.json")
    with open(jpath, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    cpath = os.path.join(args.out, "baseline_landmark_analysis.csv")
    with open(cpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(landmark_rows[0]))
        w.writeheader()
        w.writerows(landmark_rows)

    print(f"frame {report['n_frame']} | terdeteksi {report['n_frame_terdeteksi']} "
          f"| detection_rate {report['detection_rate']}")
    print(f"missing cells (frame terdeteksi): {report['missing_cells_pada_frame_terdeteksi']}")
    print(f"timestamp monoton: {struktur['timestamp_monoton_per_klip']}")
    for r in landmark_rows:
        print(f"  {r['landmark']:16s} koord={r['koordinat_ada']:.3f} "
              f"vis>={th}: {r[f'vis_ge_{th}']:.3f}")
    print("ditulis:", jpath)
    print("ditulis:", cpath)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
