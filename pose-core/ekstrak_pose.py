"""Ekstraksi pose ujung-ke-ujung: video -> CSV pose. Jalankan mandiri.

    python ekstrak_pose.py klip.mp4 --keluar out/ --max-frames 60

Sengaja tidak mengimpor apa pun dari paket lain di repo ini: hanya posecore.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from posecore import POSE_CSV_COLUMNS, __version__          # noqa: E402
from posecore.pose import PoseConfig, extract_clip_pose, write_pose_csv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Ekstraksi pose MediaPipe dari satu video.")
    ap.add_argument("video", help="berkas video")
    ap.add_argument("--keluar", default="out", help="folder CSV keluaran")
    ap.add_argument("--nama", default=None, help="nama klip (default: nama berkas)")
    ap.add_argument("--series", type=int, default=0, help="nomor seri klip")
    ap.add_argument("--max-frames", type=int, default=None, help="batasi jumlah frame")
    ap.add_argument("--stride", type=int, default=1, help="ambil tiap frame ke-N")
    ap.add_argument("--max-side", type=int, default=720, help="sisi terpanjang sebelum MediaPipe")
    ap.add_argument("--kompleksitas", type=int, default=1, choices=(0, 1, 2),
                    help="0 cepat / 1 seimbang / 2 akurat")
    ap.add_argument("--kamera", default="static", choices=("static", "moving", "auto"),
                    help="static: kamera diam; moving: ROI dari pose sebelumnya")
    ap.add_argument("--csv-gabung", default="pose_all.csv", help="nama CSV gabungan")
    args = ap.parse_args()

    if not os.path.exists(args.video):
        print(f"video tidak ada: {args.video}", file=sys.stderr)
        return 2

    os.makedirs(args.keluar, exist_ok=True)
    cfg = PoseConfig(
        stride=args.stride,
        max_frames=args.max_frames,
        max_side=args.max_side,
        model_complexity=args.kompleksitas,
        camera=args.kamera,
    )
    nama = args.nama or os.path.splitext(os.path.basename(args.video))[0]

    print(f"poscore {__version__} | {args.video}")
    print(f"config: stride={cfg.stride} max_side={cfg.max_side} "
          f"kompleksitas={cfg.model_complexity} kamera={cfg.camera}"
          + (f" max_frames={cfg.max_frames}" if cfg.max_frames else ""))

    rows, result = extract_clip_pose(args.video, cfg, clip_name=nama, series=args.series,
                                    progress_every=30)

    target = os.path.join(args.keluar, args.csv_gabung)
    path = write_pose_csv(rows, target)
    print()
    print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    print()
    print(f"kolom  : {len(POSE_CSV_COLUMNS)}")
    print(f"baris  : {len(rows)}")
    print(f"deteksi: {result.frames_with_pose}/{result.frames_written} "
          f"(pose_rate {result.pose_rate:.3f})")
    print(f"csv    : {path} ({os.path.getsize(path)/1024:.1f} KB)")

    if result.pose_rate < 0.6:
        print("\nPERINGATAN: pose_rate < 0.6 — peserta sering tidak terdeteksi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
