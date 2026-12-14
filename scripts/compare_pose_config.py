#!/usr/bin/env python
"""Eksperimen terukur konfigurasi pose: running mode (Stage 1) dan varian
model (Stage 2).

Menjalankan beberapa konfigurasi pada KLIP dan RENTANG FRAME yang sama, lalu
menulis perbandingan yang bisa diperiksa angkanya:

  <out>/tracking_comparison.json     ringkasan per konfigurasi + selisih ke baseline
  <out>/pose_<nama>.csv              CSV pose tiap konfigurasi (skema 49 kolom)
  <out>/landmark_visibility.csv      visibility per landmark per konfigurasi

Metrik per konfigurasi:
  pose_rate, det_frames, fps_proses, durasi_proses
  vis_wrist_L/R, vis_elbow_L/R, vis_shoulder, vis_hip  (fraksi vis >= ambang)
  jitter_px            median |Δ(x,y)| antarframe, dinormalisasi ke tinggi frame
  spike_rate           fraksi langkah dengan |Δ| > 6x median (lonjakan)
  wrist_jitter_px      sama, khusus pergelangan

Penting: perbandingan harus memakai `roi_enabled=False` (frame penuh) kalau
tujuannya menilai running mode, karena pada IMAGE mode recheck frame penuh
menyelamatkan frame yang hilang dan itu bukan efek running mode. Script ini
mencatat `roi_enabled` di setiap konfigurasi supaya asumsi itu terlihat.

Pakai:
    python scripts/compare_pose_config.py \
        --clip annotasi/dataset01/clips/series_02.mp4 \
        --mode IMAGE --mode VIDEO --variant full --max-frames 300 \
        --out annotasi/exp/stage1_mode
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POSECORE = os.path.join(os.path.dirname(HERE), "pose-core")
sys.path.insert(0, POSECORE)

from posecore.pose import PoseConfig, extract_clip_pose, write_pose_csv  # noqa: E402

WATCH = ("left_elbow", "right_elbow", "left_wrist", "right_wrist",
         "left_shoulder", "right_shoulder", "left_hip", "right_hip")


def _track(rows, name):
    xs, ys, vs = [], [], []
    for r in rows:
        x, y, v = r.get(f"{name}_x"), r.get(f"{name}_y"), r.get(f"{name}_v")
        xs.append(float(x) if x not in (None, "") else float("nan"))
        ys.append(float(y) if y not in (None, "") else float("nan"))
        vs.append(float(v) if v not in (None, "") else float("nan"))
    return np.array(xs), np.array(ys), np.array(vs)


def jitter_stats(rows, names, frame_h):
    """Jitter = median |Δ posisi| antarframe yang keduanya terdeteksi."""
    all_d, sharp = [], 0
    per = {}
    for n in names:
        x, y, v = _track(rows, n)
        d = np.hypot(np.diff(x), np.diff(y))
        d = d[np.isfinite(d)]
        if d.size == 0:
            continue
        med = float(np.median(d))
        per[f"{n}_jitter_px"] = round(med, 3)
        all_d.extend(d.tolist())
        if med > 0:
            sharp += int((d > 6 * med).sum())
    if not all_d:
        return {"jitter_px": None, "jitter_frac_h": None, "spike_rate": None,
                "per_landmark": per}
    arr = np.array(all_d)
    return {
        "jitter_px": round(float(np.median(arr)), 3),
        "jitter_frac_h": round(float(np.median(arr)) / frame_h, 5) if frame_h else None,
        "spike_rate": round(sharp / float(arr.size), 5),
        "per_landmark": per,
    }


def run_config(clip, cfg, clip_name, series, vis_th):
    t0 = time.time()
    rows, res = extract_clip_pose(clip, cfg, clip_name=clip_name, series=series,
                                  progress_every=0)
    elapsed = time.time() - t0
    n = len(rows) or 1
    frame_h = float(rows[0]["frame_h"]) if rows else 0.0

    def vis(name):
        _, _, v = _track(rows, name)
        v = v[np.isfinite(v)]
        return round(float((v >= vis_th).mean()), 4) if v.size else None

    jit = jitter_stats(rows, WATCH, frame_h)
    detected = sum(1 for r in rows if str(r.get("pose_detected")) in ("1", "1.0"))
    out = {
        "pose_rate": round(res.pose_rate, 4),
        "n_frame": len(rows),
        "n_terdeteksi": detected,
        "fps_proses": round(len(rows) / elapsed, 2) if elapsed > 0 else None,
        "detik_proses": round(elapsed, 2),
        "camera_mode": res.camera_mode_used,
        "static_shift_px": res.static_shift_px,
        "frames_rechecked": res.frames_rechecked,
        "frames_recovered": res.frames_recovered_by_roi,
        "warnings": res.warnings,
        "vis": {k: vis(k) for k in WATCH},
        "jitter": jit,
    }
    return rows, out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--mode", action="append", default=None, help="IMAGE / VIDEO")
    ap.add_argument("--variant", action="append", default=None, help="lite / full / heavy")
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--max-side", type=int, default=720)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--roi", action="store_true",
                    help="aktifkan ROI (default: frame penuh)")
    ap.add_argument("--vis-threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None,
                    help="label konfigurasi baseline (mis. full_image); default: konfigurasi pertama")
    args = ap.parse_args(argv)

    modes = args.mode or ["IMAGE"]
    variants = args.variant or ["full"]
    os.makedirs(args.out, exist_ok=True)
    clip_name = os.path.splitext(os.path.basename(args.clip))[0]

    results, vis_rows = {}, []
    for mode, variant in itertools.product(modes, variants):
        label = f"{variant}_{mode.lower()}"
        cfg = PoseConfig(
            stride=args.stride, max_frames=args.max_frames, max_side=args.max_side,
            model_variant=variant, running_mode=mode,
            camera="static", roi_enabled=bool(args.roi),
        )
        print(f"[{label}] jalan: {os.path.basename(args.clip)} max_frames={args.max_frames} "
              f"roi={bool(args.roi)}", flush=True)
        rows, out = run_config(args.clip, cfg, clip_name, 0, args.vis_threshold)
        out["konfigurasi"] = {"running_mode": mode, "model_variant": variant,
                              "roi_enabled": bool(args.roi),
                              "max_frames": args.max_frames, "max_side": args.max_side,
                              "stride": args.stride}
        results[label] = out
        write_pose_csv(rows, os.path.join(args.out, f"pose_{label}.csv"))
        for lm, val in out["vis"].items():
            vis_rows.append({"konfigurasi": label, "landmark": lm,
                             f"vis_ge_{args.vis_threshold}": val,
                             "jitter_px": out["jitter"]["per_landmark"].get(f"{lm}_jitter_px")})
        print(f"  pose_rate {out['pose_rate']} | wrist_L {out['vis']['left_wrist']} "
              f"| wrist_R {out['vis']['right_wrist']} | jitter {out['jitter']['jitter_px']} px "
              f"| {out['fps_proses']} fps", flush=True)

    base_label = args.baseline or next(iter(results))
    if base_label not in results:
        print(f"PERINGATAN: baseline '{base_label}' tidak ada di hasil; "
              f"pilih salah satu dari {list(results)}", file=sys.stderr)
        base_label = next(iter(results))
    base = results[base_label]
    for label, out in results.items():
        if base and label != base_label:
            out["selisih_vs_baseline"] = {
                "pose_rate": round(out["pose_rate"] - base["pose_rate"], 4),
                "vis_left_wrist": _delta(out, base, "left_wrist"),
                "vis_right_wrist": _delta(out, base, "right_wrist"),
                "vis_left_elbow": _delta(out, base, "left_elbow"),
                "vis_right_elbow": _delta(out, base, "right_elbow"),
                "jitter_px": (round(out["jitter"]["jitter_px"] - base["jitter"]["jitter_px"], 3)
                              if out["jitter"]["jitter_px"] is not None
                              and base["jitter"]["jitter_px"] is not None else None),
                "fps_proses": (round(out["fps_proses"] - base["fps_proses"], 2)
                               if out["fps_proses"] is not None and base["fps_proses"] is not None else None),
            }

    payload = {
        "clip": os.path.abspath(args.clip),
        "n_frame_diminta": args.max_frames,
        "ambang_visibility": args.vis_threshold,
        "baseline": base_label,
        "catatan": [
            "detection rate / visibility BUKAN akurasi posisi landmark",
            "jitter = median |Δ(x,y)| antarframe pada landmark yang terdeteksi",
            "roi_enabled harus sama di semua konfigurasi agar perbandingan sah",
            "hasil satu klip satu rentang frame; replikasi di 4 klip sebelum menyimpulkan",
        ],
        "hasil": results,
    }
    jpath = os.path.join(args.out, "tracking_comparison.json")
    with open(jpath, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    cpath = os.path.join(args.out, "landmark_visibility.csv")
    with open(cpath, "w", newline="") as f:
        import csv as _csv
        w = _csv.DictWriter(f, fieldnames=list(vis_rows[0]))
        w.writeheader()
        w.writerows(vis_rows)

    print("\nringkasan:")
    for label, out in results.items():
        d = out.get("selisih_vs_baseline")
        extra = (f" | Δpose {d['pose_rate']:+} | ΔwristL {d['vis_left_wrist']:+}"
                 if d else "")
        print(f"  {label:16s} pose {out['pose_rate']:.3f} | "
              f"wrist {out['vis']['left_wrist']}/{out['vis']['right_wrist']} | "
              f"elbow {out['vis']['left_elbow']}/{out['vis']['right_elbow']} | "
              f"jitter {out['jitter']['jitter_px']} | {out['fps_proses']} fps{extra}")
    print("ditulis:", jpath)
    return 0


def _delta(out, base, k):
    a, b = out["vis"].get(k), base["vis"].get(k)
    if a is None or b is None:
        return None
    return round(a - b, 4)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
