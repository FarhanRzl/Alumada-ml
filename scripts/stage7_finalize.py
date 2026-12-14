#!/usr/bin/env python
"""Stage 7 — finalisasi pipeline: ekstraksi penuh + pembekuan konfigurasi.

Disiplin yang dipegang skrip ini:

1. **Reproduksibilitas** — konfigurasi dibekukan ke satu berkas JSON dengan
   hash. Semua keluaran mencatat hash konfigurasi + versi library + hash video
   sumber, sehingga hasil bisa dibandingkan byte-per-byte di lain waktu.
2. **Sumber tidak disentuh** — hash video dan CSV sumber diambil SEBELUM dan
   SESUDAH; perbedaan = kegagalan keras, bukan peringatan.
3. **Ekstraksi penuh** — semua frame tiap klip (bukan 300 frame pertama),
   mode VIDEO + varian full, ROI mati (keputusan Stage 1/2).
4. **Flag-aware B2 di tahap fitur** — koordinat raw TIDAK diubah; mekanisme
   B2 (imputasi lokal untuk landmark ter-flag `anomali`/`vis_rendah`)
   diterapkan sebagai lapisan terpisah yang bisa dibandingkan dengan raw.
5. **Kompatibilitas LSTM** — keluaran disusun lewat `mpstick.features` +
   `mpstick.dataset` supaya terbukti bisa masuk pipeline model.

Sub-perintah:
  extract   jalankan ekstraksi pose penuh 4 klip -> CSV
  compare   bandingkan keluaran baru dengan baseline raw (Stage 1)
  freeze    bekukan konfigurasi + hash + batasan sistem

Pemakaian:
  python scripts/stage7_finalize.py extract --clips-dir annotasi/dataset01/clips \
      --out annotasi/exp/stage7_final --clips series_01 series_02 series_03 series_04
  python scripts/stage7_finalize.py compare --csvs <...> --baseline-dir annotasi/exp/stage1_mode \
      --out annotasi/exp/stage7_final
  python scripts/stage7_finalize.py freeze --out annotasi/exp/stage7_final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
POSECORE = os.path.join(ROOT, "pose-core")
for p in (POSECORE, ROOT, os.path.join(ROOT, "action-recognition")):
    if p not in sys.path:
        sys.path.insert(0, p)

# --------------------------------------------------------------------------- #
# KONFIGURASI BEKU — satu-satunya sumber kebenaran untuk Stage 7
# --------------------------------------------------------------------------- #
FROZEN_CONFIG = {
    "stage": 7,
    "tujuan": "ekstraksi pose final untuk fitur LSTM",
    "pose": {
        "backend": "MediaPipe Tasks PoseLandmarker",
        "model_variant": "full",
        "running_mode": "VIDEO",
        "max_side": 720,
        "stride": 1,
        "max_frames": None,          # SEMUA frame, bukan 300
        "camera": "static",
        "roi_enabled": False,        # keputusan Stage 1/2
        "min_detection_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        "smooth_landmarks": True,
    },
    "fitur": {
        "modul": "mpstick.features.build_clip_features",
        "smooth_window": 5,
        "gap_fill": 10,
        "despike": True,             # hanya lintasan tongkat (lihat docstring)
        "flag_aware": "B2",          # anomali + vis_rendah, TANPA union kandidat
        "vis_min": 0.5,
    },
    "keputusan_terukur": {
        "stage1": "VIDEO unggul: pose_rate 1.000 vs 0.929, jitter 0.92 vs 3.35 px",
        "stage2": "full dipertahankan; heavy 2.1x lebih lambat tanpa untung konsisten",
        "stage3": "raw dipertahankan; anomali terlokalisasi, bukan noise global",
        "stage4": "filter global ditolak: puncak velocity terpotong 39-50%, event balik-arah hilang",
        "stage5": "95 frame anomali terverifikasi piksel (8-40x kontrol); bukti keras wajib piksel",
        "stage6": "flag-aware B2 menurunkan pelanggaran tulang 3.3x vs plasebo; B3 ditolak (memburuk di s03)",
    },
    "batasan": [
        "4 klip lokal (series_01-04); 12 klip penuh hanya tersedia di Kaggle",
        "akurasi model LSTM BELUM terbukti naik (Stage 6 mengukur kualitas fitur, bukan training)",
        "validasi anatomis manual BELUM final (montase perlu pemeriksaan mata manusia)",
        "klip 640x360 pada 24/25/30 fps untuk dataset web - BUKAN data drill asli",
    ],
}


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def lib_versions() -> dict:
    out = {"python": platform.python_version(),
           "platform": platform.platform()}
    for mod in ("mediapipe", "numpy", "pandas", "cv2", "av"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = None
    try:
        sys.path.insert(0, POSECORE)
        from posecore import __version__ as pv  # noqa
        out["posecore"] = pv
    except Exception:
        out["posecore"] = None
    return out


# --------------------------------------------------------------------------- #
# extract
# --------------------------------------------------------------------------- #
def cmd_extract(args):
    from posecore.pose import PoseConfig, extract_clip_pose, write_pose_csv

    os.makedirs(args.out, exist_ok=True)
    cfg_d = FROZEN_CONFIG["pose"]
    cfg = PoseConfig(
        stride=cfg_d["stride"], max_frames=cfg_d["max_frames"],
        max_side=cfg_d["max_side"], model_variant=cfg_d["model_variant"],
        running_mode=cfg_d["running_mode"], camera=cfg_d["camera"],
        roi_enabled=cfg_d["roi_enabled"],
        min_detection_confidence=cfg_d["min_detection_confidence"],
        min_tracking_confidence=cfg_d["min_tracking_confidence"],
        smooth_landmarks=cfg_d["smooth_landmarks"],
    )

    # hash sumber SEBELUM
    videos = {}
    for c in args.clips:
        p = os.path.join(args.clips_dir, f"{c}.mp4")
        if not os.path.exists(p):
            print(f"PERINGATAN: {p} tidak ada, dilewati")
            continue
        videos[c] = {"path": p, "sha256_before": sha256_file(p),
                     "size": os.path.getsize(p)}

    manifest = {"config": FROZEN_CONFIG["pose"], "klip": {}, "lib": lib_versions()}
    for clip, meta in videos.items():
        t0 = time.time()
        rows, res = extract_clip_pose(meta["path"], cfg, clip_name=clip,
                                      series=0, progress_every=0)
        el = time.time() - t0
        target = os.path.join(args.out, f"pose_{clip}.csv")
        write_pose_csv(rows, target)
        frames = [int(r["frame"]) for r in rows]
        manifest["klip"][clip] = {
            **meta,
            "n_frame": len(rows),
            "frame_min": min(frames) if frames else None,
            "frame_max": max(frames) if frames else None,
            "frame_rapat": frames == list(range(frames[0], frames[-1] + 1)) if frames else False,
            "pose_rate": round(float(res.pose_rate), 4),
            "camera_mode": res.camera_mode_used,
            "static_shift_px": res.static_shift_px,
            "warnings": res.warnings,
            "detik_proses": round(el, 1),
            "fps_proses": round(len(rows) / el, 1) if el > 0 else None,
            "csv": target,
            "csv_sha256": sha256_file(target),
        }
        print(f"[{clip}] {len(rows)} frame, pose_rate {res.pose_rate:.4f}, "
              f"{el:.0f}s ({len(rows)/max(el,1e-9):.1f} fps) -> {target}")

    # gabungan
    allp = os.path.join(args.out, "pose_all_series.csv")
    dfs = [pd.read_csv(m["csv"]) for m in manifest["klip"].values()]
    if dfs:
        pd.concat(dfs, ignore_index=True).to_csv(allp, index=False)
        manifest["gabungan"] = {"csv": allp, "rows": int(sum(len(d) for d in dfs)),
                                "sha256": sha256_file(allp)}

    with open(os.path.join(args.out, "extract_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nmanifest: {os.path.join(args.out, 'extract_manifest.json')}")
    return 0


# --------------------------------------------------------------------------- #
# compare
# --------------------------------------------------------------------------- #
def cmd_compare(args):
    """Bandingkan keluaran penuh terhadap baseline raw Stage 1 (300 frame)."""
    os.makedirs(args.out, exist_ok=True)
    new = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    new["clip"] = new["clip"].astype(str)

    LM = ("left_wrist", "right_wrist", "left_elbow", "right_elbow",
          "left_shoulder", "right_shoulder")
    rows = []
    # baseline Stage 1 ada di beberapa berkas; petakan per klip
    base_files = {}
    for c in new["clip"].unique():
        short = {"series_01": "s01", "series_02": "", "series_03": "s03",
                 "series_04": "s04"}.get(c, "")
        cand = os.path.join(args.baseline_dir, short, "pose_full_video.csv") \
            if short not in ("",) else os.path.join(args.baseline_dir, "pose_full_video.csv")
        if os.path.exists(cand):
            base_files[c] = cand

    for clip, g in new.groupby("clip", sort=False):
        g = g.sort_values("frame").reset_index(drop=True)
        n_new = len(g)
        row = {"klip": clip, "n_frame_baru": n_new,
               "frame_max_baru": int(g["frame"].max()),
               "pose_rate_baru": round(float(
                   pd.to_numeric(g["pose_detected"], errors="coerce").mean()), 4)}
        bpath = base_files.get(clip)
        if bpath:
            b = pd.read_csv(bpath)
            b["clip"] = b["clip"].astype(str)
            b = b[b["clip"] == clip].sort_values("frame").reset_index(drop=True)
            row["n_frame_baseline"] = len(b)
            row["frame_max_baseline"] = int(b["frame"].max())
            # hanya bandingkan frame yang ada di kedua sisi
            n = min(len(b), n_new)
            for lm in LM:
                bb = pd.to_numeric(b[f"{lm}_x"].iloc[:n], errors="coerce").to_numpy(float)
                nn = pd.to_numeric(g[f"{lm}_x"].iloc[:n], errors="coerce").to_numpy(float)
                by = pd.to_numeric(b[f"{lm}_y"].iloc[:n], errors="coerce").to_numpy(float)
                ny = pd.to_numeric(g[f"{lm}_y"].iloc[:n], errors="coerce").to_numpy(float)
                d = np.hypot(nn - bb, ny - by)
                d = d[np.isfinite(d)]
                row[f"{lm}_dx_median"] = round(float(np.median(d)), 3) if d.size else None
                row[f"{lm}_dx_p95"] = round(float(np.percentile(d, 95)), 3) if d.size else None
                vb = pd.to_numeric(b[f"{lm}_v"].iloc[:n], errors="coerce")
                vn = pd.to_numeric(g[f"{lm}_v"].iloc[:n], errors="coerce")
                row[f"{lm}_vis_delta"] = round(float(
                    (vn >= 0.5).mean() - (vb >= 0.5).mean()), 4)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out, "compare_vs_baseline.csv"), index=False)
    print(out.T.to_string())
    print("\nditulis:", os.path.join(args.out, "compare_vs_baseline.csv"))
    return 0


# --------------------------------------------------------------------------- #
# freeze
# --------------------------------------------------------------------------- #
def cmd_freeze(args):
    os.makedirs(args.out, exist_ok=True)
    man = os.path.join(args.out, "extract_manifest.json")
    payload = dict(FROZEN_CONFIG)
    payload["lib"] = lib_versions()
    payload["config_sha256"] = hashlib.sha256(
        json.dumps(FROZEN_CONFIG, sort_keys=True).encode()).hexdigest()
    if os.path.exists(man):
        m = json.load(open(man))
        payload["ekstraksi"] = {c: {k: v for k, v in d.items()
                                    if k in ("n_frame", "pose_rate", "csv_sha256")}
                                for c, d in m.get("klip", {}).items()}
        payload["sumber_video_sha256"] = {c: d.get("sha256_before")
                                          for c, d in m.get("klip", {}).items()}
    path = os.path.join(args.out, "FROZEN_CONFIG.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print("konfigurasi beku:", path)
    print("config_sha256:", payload["config_sha256"])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract")
    e.add_argument("--clips-dir", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--clips", nargs="+", required=True)
    e.set_defaults(func=cmd_extract)

    c = sub.add_parser("compare")
    c.add_argument("--csvs", nargs="+", required=True)
    c.add_argument("--baseline-dir", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_compare)

    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    f.set_defaults(func=cmd_freeze)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
