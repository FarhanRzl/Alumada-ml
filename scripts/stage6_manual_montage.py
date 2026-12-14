#!/usr/bin/env python
"""Stage 6 — montase validasi manual: frame ter-flag vs kontrol.

Menyusun strip gambar (frame penuh + zoom landmark) untuk sampel frame
`anomali` dan `vis_rendah`, plus frame kontrol acak sebagai pembanding.
Tujuannya pemeriksaan mata: apakah titik benar-benar salah tempat?

Pemakaian:
  python scripts/stage6_manual_montage.py \
    --flags annotasi/exp/stage5_flags/quality_flags.csv \
    --clips-dir annotasi/dataset01/clips \
    --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
           annotasi/exp/stage1_mode/s01/pose_full_video.csv \
           annotasi/exp/stage1_mode/s03/pose_full_video.csv \
           annotasi/exp/stage1_mode/s04/pose_full_video.csv \
    --out annotasi/exp/stage6_quality/montase --per-kelas 4
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import pandas as pd

JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
          "right_knee", "left_ankle", "right_ankle")
RADIUS = 340


def find_video(d, clip):
    for p in sorted(os.listdir(d)):
        if p.startswith(clip) and p.lower().endswith((".mp4", ".mov", ".mkv")):
            return os.path.join(d, p)
    return None


def panel(cap, g, i, lm, radius=RADIUS):
    """Satu frame: gambar penuh (sketsa) + zoom di sekitar landmark."""
    f = int(g["frame"].iloc[i])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    if not ok:
        return None
    img = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for j in JOINTS:
        jx, jy = g[f"{j}_x"].iloc[i], g[f"{j}_y"].iloc[i]
        if not (np.isfinite(jx) and np.isfinite(jy)):
            continue
        col = (0, 0, 255) if j == lm else (180, 180, 180)
        cv2.circle(img, (int(jx), int(jy)), 6 if j == lm else 2, col, -1)
    # jejak 8 frame landmark
    for k in range(max(0, i - 8), i):
        x1, y1 = g[f"{lm}_x"].iloc[k], g[f"{lm}_y"].iloc[k]
        x2, y2 = g[f"{lm}_x"].iloc[k + 1], g[f"{lm}_y"].iloc[k + 1]
        if np.all(np.isfinite([x1, y1, x2, y2])):
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 1)
    cx, cy = int(g[f"{lm}_x"].iloc[i]), int(g[f"{lm}_y"].iloc[i])
    h, w = img.shape[:2]
    x0 = int(np.clip(cx - radius // 2, 0, max(0, w - radius)))
    y0 = int(np.clip(cy - radius // 2, 0, max(0, h - radius)))
    z = img[y0:y0 + radius, x0:x0 + radius].copy()
    tag = f"f={f} {lm} v={g[f'{lm}_v'].iloc[i]:.2f}"
    cv2.putText(img, tag, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(z, tag, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    return img, z


def strip(imgs, w=320):
    imgs = [cv2.resize(im, (w, max(1, int(im.shape[0] * w / im.shape[1]))))
            for im in imgs]
    return np.hstack(imgs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-kelas", type=int, default=4)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    fl = pd.read_csv(args.flags)
    df = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    df["clip"] = df["clip"].astype(str)
    rng = np.random.default_rng(0)

    made = []
    for clip, gg in df.groupby("clip", sort=False):
        gg = gg.sort_values("frame").reset_index(drop=True)
        path = find_video(args.clips_dir, clip)
        if path is None:
            continue
        cap = cv2.VideoCapture(path)
        pos = {int(f): i for i, f in enumerate(gg["frame"].to_numpy())}
        f_clip = fl[fl.klip == clip]

        for kelas in ("anomali", "vis_rendah", "ok"):
            if kelas == "ok":
                sub = f_clip[f_clip.quality_flag == "ok"]
                pick = sub.iloc[rng.choice(len(sub), size=args.per_kelas,
                                           replace=False)]
            else:
                sub = f_clip[f_clip.quality_flag == kelas]
                # pilih merata antar landmark
                pick = sub.groupby("landmark").head(1).head(args.per_kelas)
            tops, bots = [], []
            for _, r in pick.iterrows():
                i = pos.get(int(r.frame))
                if i is None or i < 8:
                    continue
                p = panel(cap, gg, i, r.landmark)
                if p is None:
                    continue
                tops.append(p[0])
                bots.append(p[1])
            if not tops:
                continue
            mont = np.vstack([strip(tops), strip(bots)])
            name = f"{clip}_{kelas}.jpg"
            cv2.imwrite(os.path.join(args.out, name), mont,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            made.append(name)
            print("montase:", name)
        cap.release()
    print(f"\n{len(made)} montase di {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
