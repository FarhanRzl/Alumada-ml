#!/usr/bin/env python
"""Stage 5 — verifikasi INDEPENDEN flag terhadap piksel.

Tidak memakai keluaran Stage 3 sebagai bukti (itu akan sirkular). Skrip ini
membangun ulang model latar dari video dan mengukur sendiri: berapa fraksi
frame di DALAM wilayah yang di-flag yang landmark-nya jatuh di luar siluet,
dibanding wilayah kontrol (frame sama, klip lain, atau frame sekitar).

Jika flag benar, laju off-body di wilayah flag harus jauh lebih tinggi
daripada baseline. Kalau tidak, flag-nya kosong.

Pemakaian:
  python scripts/stage5_verify_flags.py \
    --flags annotasi/exp/stage5_flags/quality_flags.csv \
    --clips-dir annotasi/dataset01/clips \
    --csvs <pose csv...> --out annotasi/exp/stage5_flags
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

R = 12          # radius uji dalam tubuh (sama dgn stage3_validate_frames)
BODY_FRAC = 0.35


def find_video(d, clip):
    for p in sorted(os.listdir(d)):
        if p.startswith(clip) and p.lower().endswith((".mp4", ".mov", ".mkv")):
            return os.path.join(d, p)
    return None


def build_background(path, n=150):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    idxs = np.linspace(0, total - 1, min(n, total)).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        if ok:
            frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.median(np.stack(frames), axis=0).astype(np.uint8) if frames else None


def foreground(gray, bg):
    m = (cv2.absdiff(gray, bg) > 25).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m


def on_body(mask, x, y, r=R):
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return False
    p = mask[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    return bool(p.size and p.mean() / 255.0 >= BODY_FRAC)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if cv2 is None:
        print("cv2 tidak tersedia")
        return 2

    fl = pd.read_csv(args.flags)
    df = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    df["clip"] = df["clip"].astype(str)

    out = {}
    for clip, gg in df.groupby("clip", sort=False):
        gg = gg.sort_values("frame").reset_index(drop=True)
        path = find_video(args.clips_dir, clip)
        if path is None:
            continue
        bg = build_background(path)
        cap = cv2.VideoCapture(path)
        f = fl[fl.klip == clip]

        # cache mask per frame (dipakai bersama semua landmark)
        cache = {}

        def mask(frame):
            if frame not in cache:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, im = cap.read()
                cache[frame] = (foreground(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), bg)
                                if ok else None)
            return cache[frame]

        rec = {}
        for lm in f.landmark.unique():
            sub = f[f.landmark == lm]
            c = gg[["frame", f"{lm}_x", f"{lm}_y"]].copy()
            c.columns = ["frame", "x", "y"]
            col = c.merge(sub[["frame", "quality_flag", "flag_anomali"]],
                          on="frame", how="left")
            stats = {}
            for key, mask_rows in [("di_flag", col.quality_flag == "anomali"),
                                   ("kontrol", ~col.quality_flag.isin(["anomali"]))]:
                n = off = 0
                for r in col[mask_rows].itertuples():
                    if not (np.isfinite(r.x) and np.isfinite(r.y)):
                        continue
                    m = mask(int(r.frame))
                    if m is None:
                        continue
                    n += 1
                    off += 0 if on_body(m, int(r.x), int(r.y)) else 1
                stats[key] = {"n": n, "off": off,
                              "pct": round(100 * off / n, 2) if n else None}
            rec[lm] = stats
        cap.release()
        out[clip] = rec
        print(f"[{clip}]")
        for lm, s in rec.items():
            a, k = s["di_flag"], s["kontrol"]
            print(f"  {lm:15s} di_flag {a['off']:3d}/{a['n']:3d} = {a['pct']}%  |  "
                  f"kontrol {k['off']:3d}/{k['n']:3d} = {k['pct']}%")

    with open(os.path.join(args.out, "flag_pixel_verification.json"), "w") as fh:
        json.dump({"radius": R, "body_frac": BODY_FRAC, "hasil": out},
                  fh, indent=2, ensure_ascii=False)
    print("\nditulis:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
