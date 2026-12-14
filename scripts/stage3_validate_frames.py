#!/usr/bin/env python
"""Stage 3 — validasi kandidat terhadap PIKsel video asli (bukan mata).

Stage 3 hanya menghasilkan KANDIDAT. Skrip ini menutup celah terakhir:
membuktikan, dengan piksel, apakah kandidat itu gerakan asli atau artefak
tracking. Tiga uji independen, semuanya mengasumsikan kamera relatif statis:

  1. SILUET (uji utama)
     Latar = median seluruh klip. Foreground = piksel berbeda dari median.
     Landmark yang benar harus berada DI DALAM foreground (tubuh). Kandidat
     yang jatuh di luar siluet = titik menempel di latar -> artefak.
     Dasar pembanding: frame ACAK (baseline), bukan asumsi.

  2. JARAK KE PIKsel TERDEKAT
     Untuk tiap kandidat di luar siluet, ukur jarak ke piksel tubuh terdekat.
     Beberapa px di tepi = anomali tepi (lemah); puluhan px = titik lepas.

  3. ALIRAN OPTIK (uji pembanding, JANGAN dipakai sebagai vonis)
     Lucas-Kanade di patch sekitar landmark. Peringatan: LK SATURASI pada
     perpindahan besar (terukur: korelasi hanya r≈0.72 vs CSV, dan gagal total
     pada lompatan >40 px), sehingga aliran kecil BUKAN bukti artefak.
     Karena itu hasil aliran dilaporkan sebagai informasi, bukan filter.

Juga menulis montase gambar (frame penuh + crop zoom) per kandidat supaya bisa
diperiksa manual.

Pemakaian:
  python scripts/stage3_validate_frames.py \
      --csvs <pose csv...> --clips-dir annotasi/dataset01/clips \
      --candidates annotasi/exp/stage3_temporal/spike_analysis.csv \
      --out annotasi/exp/stage3_temporal [--overlays N] [--no-flow]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

WATCH = ("left_wrist", "right_wrist", "left_elbow", "right_elbow",
         "left_shoulder", "right_shoulder")
JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
          "right_knee", "left_ankle", "right_ankle")


def find_video(clips_dir, clip):
    for p in sorted(os.listdir(clips_dir)):
        if p.startswith(clip) and p.lower().endswith((".mp4", ".mov", ".mkv")):
            return os.path.join(clips_dir, p)
    return None


def build_background(path, n=150):
    """Median seluruh klip = model latar (kamera statis)."""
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


def read_gray(cap, frame_idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, im = cap.read()
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if ok else None


def foreground(gray, bg):
    m = (cv2.absdiff(gray, bg) > 25).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m


def body_fraction(mask, x, y, r):
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return 0.0
    p = mask[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    return float(p.mean() / 255.0) if p.size else 0.0


def dist_to_body(mask, x, y):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return float("nan")
    return float(np.sqrt(((xs - x) ** 2 + (ys - y) ** 2).min()))


def lk_flow(g0, g1, x, y, patch=28, step=6):
    pts = [[x + dx, y + dy] for dx in range(-patch, patch + 1, step)
           for dy in range(-patch, patch + 1, step)
           if 0 <= x + dx < g0.shape[1] and 0 <= y + dy < g0.shape[0]]
    if len(pts) < 6:
        return None
    p0 = np.array(pts, np.float32).reshape(-1, 1, 2)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
    good = st.reshape(-1) == 1
    if good.sum() < 4:
        return None
    return np.median(p1.reshape(-1, 2)[good] - p0.reshape(-1, 2)[good], axis=0)


def write_overlay(cap, g, i, lm, frame, outdir, ctx=3, radius=340):
    panels_top, panels_bot = [], []
    for k in range(max(0, i - ctx), min(len(g), i + ctx + 1)):
        gray = read_gray(cap, int(g["frame"].iloc[k]))
        if gray is None:
            continue
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for j in JOINTS:
            if f"{j}_x" not in g.columns:
                continue
            jx, jy = g[f"{j}_x"].iloc[k], g[f"{j}_y"].iloc[k]
            if not (np.isfinite(jx) and np.isfinite(jy)):
                continue
            col = (0, 0, 255) if j == lm else (170, 170, 170)
            cv2.circle(img, (int(jx), int(jy)), 5 if j == lm else 2, col, -1)
        # jejak 6 frame
        for kk in range(max(0, k - 6), k):
            x1, y1 = g[f"{lm}_x"].iloc[kk], g[f"{lm}_y"].iloc[kk]
            x2, y2 = g[f"{lm}_x"].iloc[kk + 1], g[f"{lm}_y"].iloc[kk + 1]
            if np.all(np.isfinite([x1, y1, x2, y2])):
                cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 1)
        cv2.putText(img, f"f={int(g['frame'].iloc[k])}", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        # crop di sekitar landmark
        cx, cy = int(g[f"{lm}_x"].iloc[k]), int(g[f"{lm}_y"].iloc[k])
        h, w = img.shape[:2]
        x0 = int(np.clip(cx - radius // 2, 0, max(0, w - radius)))
        y0 = int(np.clip(cy - radius // 2, 0, max(0, h - radius)))
        z = img[y0:y0 + radius, x0:x0 + radius].copy()
        cv2.putText(z, f"f={int(g['frame'].iloc[k])}", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        panels_top.append(img)
        panels_bot.append(z)

    if not panels_top:
        return None

    def strip(imgs, w):
        imgs = [cv2.resize(im, (w, max(1, int(im.shape[0] * w / im.shape[1])))) for im in imgs]
        return np.hstack(imgs)

    top, bot = strip(panels_top, 300), strip(panels_bot, 300)
    hh = min(top.shape[0], bot.shape[0])
    mont = np.vstack([top[:hh], bot[:hh]])
    name = f"{frame['klip']}_{lm}_f{int(frame['frame']):04d}.jpg"
    cv2.imwrite(os.path.join(outdir, name), mont, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r", type=int, default=12, help="radius uji dalam tubuh (px)")
    ap.add_argument("--body-frac", type=float, default=0.35,
                    help="fraksi piksel tubuh minimum agar dianggap 'di dalam'")
    ap.add_argument("--baseline-n", type=int, default=60)
    ap.add_argument("--overlays", type=int, default=0,
                    help="tulis N montase per klip untuk kandidat terburuk")
    ap.add_argument("--no-flow", action="store_true")
    args = ap.parse_args(argv)

    if cv2 is None:
        print("opencv (cv2) tidak tersedia; validasi visual tidak bisa jalan")
        return 2

    df = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    df["clip"] = df["clip"].astype(str)
    cand = pd.read_csv(args.candidates)
    if "klip" in cand.columns and "clip" not in cand.columns:
        cand = cand.rename(columns={"klip": "clip"})
    if "skor_kecurigaan" not in cand.columns:
        cand["skor_kecurigaan"] = 0.0

    overlay_dir = os.path.join(args.out, "overlays")
    if args.overlays:
        os.makedirs(overlay_dir, exist_ok=True)

    rows = []
    for clip, g in df.groupby("clip", sort=False):
        g = g.sort_values("frame").reset_index(drop=True)
        path = find_video(args.clips_dir, clip)
        if path is None:
            print(f"[{clip}] video tidak ditemukan, dilewati")
            continue
        bg = build_background(path)
        if bg is None:
            print(f"[{clip}] gagal membangun latar, dilewati")
            continue
        cap = cv2.VideoCapture(path)
        pos = {int(f): i for i, f in enumerate(g["frame"].to_numpy())}

        # --- baseline: frame acak, semua landmark ---
        rng = np.random.default_rng(0)
        pool = np.arange(5, max(6, len(g) - 5))
        base_fr = rng.choice(pool, size=min(args.baseline_n, len(pool)), replace=False)
        b_off = b_n = 0
        mask_cache = {}
        for f in base_fr:
            f = int(f)
            if f not in mask_cache:
                gray = read_gray(cap, f)
                mask_cache[f] = foreground(gray, bg) if gray is not None else None
            m = mask_cache[f]
            if m is None:
                continue
            for lm in WATCH:
                x, y = int(g[f"{lm}_x"].iloc[f]), int(g[f"{lm}_y"].iloc[f])
                b_n += 1
                b_off += 0 if body_fraction(m, x, y, args.r) >= args.body_frac else 1

        # --- kandidat ---
        sub = cand[cand["clip"] == clip]
        print(f"[{clip}] baseline di luar tubuh {b_off}/{b_n} "
              f"({100 * b_off / max(b_n, 1):.2f}%) | kandidat {len(sub)}")

        worst = []
        for _, c in sub.iterrows():
            lm = str(c["landmark"])
            f = int(c["frame"])
            i = pos.get(f)
            if i is None or f + 1 >= len(g):
                continue
            if f not in mask_cache:
                gray = read_gray(cap, f)
                mask_cache[f] = foreground(gray, bg) if gray is not None else None
            m = mask_cache[f]
            if m is None:
                continue
            x, y = int(g[f"{lm}_x"].iloc[i]), int(g[f"{lm}_y"].iloc[i])
            frac = body_fraction(m, x, y, args.r)
            on_body = frac >= args.body_frac
            dist = 0.0 if on_body else dist_to_body(m, x, y)

            flow_rows = {}
            if not args.no_flow:
                g0 = read_gray(cap, f)
                g1 = read_gray(cap, f + 1)
                if g0 is not None and g1 is not None:
                    fl = lk_flow(g0, g1, x, y)
                    if fl is not None:
                        x1, y1 = g[f"{lm}_x"].iloc[i + 1], g[f"{lm}_y"].iloc[i + 1]
                        cv = np.array([x1 - x, y1 - y])
                        cm = float(np.linalg.norm(cv))
                        fm = float(np.linalg.norm(fl))
                        flow_rows = {
                            "csv_disp_px": round(cm, 2),
                            "flow_disp_px": round(fm, 2),
                            "flow_csv_ratio": round(fm / cm, 3) if cm > 1e-6 else None,
                            "cos_flow_csv": (round(float(np.dot(fl, cv) / (fm * cm)), 3)
                                             if fm > 1e-6 and cm > 1e-6 else None),
                        }

            rec = {"klip": clip, "landmark": lm, "frame": f,
                   "klasifikasi": c.get("klasifikasi"),
                   "skor_kecurigaan": c.get("skor_kecurigaan"),
                   "di_dalam_siluet": bool(on_body),
                   "body_frac": round(frac, 3),
                   "jarak_ke_tubuh_px": round(dist, 2) if not on_body else 0.0,
                   **flow_rows}
            rows.append(rec)
            if not on_body:
                worst.append((float(c.get("skor_kecurigaan") or 0), i, lm, f))
                print(f"    DI LUAR SILUET: {lm} f{f} jarak={dist:.1f}px "
                      f"skor={c.get('skor_kecurigaan')}")

        # --- montase untuk kandidat terburuk ---
        if args.overlays and worst:
            for _, i, lm, f in sorted(worst, reverse=True)[:args.overlays]:
                nm = write_overlay(cap, g, i, lm, {"klip": clip, "frame": f}, overlay_dir)
                if nm:
                    print(f"    overlay: {nm}")
        cap.release()
        rows.append({"klip": clip, "_baseline": True,
                     "baseline_off": b_off, "baseline_n": b_n,
                     "baseline_pct": round(100 * b_off / max(b_n, 1), 2)})

    out = pd.DataFrame(rows)
    base = out[out.get("_baseline").fillna(False).astype(bool)] if "_baseline" in out else pd.DataFrame()
    cand_only = out[~out.get("_baseline", pd.Series(False, index=out.index)).fillna(False).astype(bool)]
    cand_only = cand_only.drop(columns=[c for c in ("_baseline",) if c in cand_only.columns])
    cand_only.to_csv(os.path.join(args.out, "candidate_pixel_validation.csv"), index=False)
    if len(base):
        base.drop(columns=["_baseline"]).to_csv(
            os.path.join(args.out, "baseline_offbody_rate.csv"), index=False)

    print("\n== RINGKAS ==")
    if len(cand_only):
        off = ~cand_only["di_dalam_siluet"].astype(bool)
        print(f"kandidat diuji: {len(cand_only)} | di luar siluet: {int(off.sum())} "
              f"({100 * off.mean():.2f}%)")
        if "klasifikasi" in cand_only:
            print(cand_only.groupby("klasifikasi")["di_dalam_siluet"].agg(
                n="size", off=lambda s: int((~s.astype(bool)).sum()),
                pct=lambda s: round(100 * (~s.astype(bool)).mean(), 2)).to_string())
    print("ditulis:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
