"""Uji format-agnostic: probe + sampling semua varian container/codec.

Yang diuji BUKAN sekadar "tidak error", tapi kebenaran frame yang diambil:
  - shape/dtype benar (T,H,W,3) uint8 RGB
  - timestamp monoton, tersebar, dan berada di dalam rentang window
    (menangkap bug seek-satuan-salah yang mengembalikan frame sama berulang)
  - frame tidak identik semua (bukti decode nyata)
  - span timestamp menutupi sebagian besar durasi (menangkap file terpotong)
  - pipeline window bergerak (build_windows) berjalan untuk tiap format

Jalankan: python tests/test_formats.py [--clips DIR]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arn import io as vio  # noqa: E402
from arn import windows as win  # noqa: E402

DEFAULT_DIR = os.path.expanduser("~/.hermes/cache/scratch/clips")


def check_one(path: str) -> dict:
    name = os.path.basename(path)
    rec: dict = {"file": name, "ok": False, "notes": []}
    t0 = time.time()
    try:
        meta = vio.probe(path)
        rec.update(container=meta.container.split(",")[0], codec=meta.codec,
                   resolution=f"{meta.width}x{meta.height}",
                   duration=round(meta.duration, 2), fps=round(meta.fps, 2))

        batch = vio.sample_frames(path, 16)
        f = batch.frames
        if f.ndim != 4 or f.shape[0] != 16 or f.shape[3] != 3:
            rec["notes"].append(f"shape salah {f.shape}")
        if f.dtype != np.uint8:
            rec["notes"].append(f"dtype salah {f.dtype}")

        uniq = len({f[i].tobytes() for i in range(16)})
        rec["uniq"] = uniq
        if uniq < 4:
            rec["notes"].append(f"frame identik (uniq={uniq}) -> jalur seek/decode salah")

        ts = np.asarray(batch.times, dtype=float)
        rec["coverage"] = round(float(batch.coverage), 2)
        if not np.all(np.diff(ts) >= -1e-3):
            rec["notes"].append("timestamp tidak monoton")
        span = float(ts.max() - ts.min())
        rec["span"] = round(span, 2)
        if meta.duration and span < meta.duration * 0.7 and len(ts) > 2:
            rec["notes"].append(f"span {span:.1f}s < 70% durasi {meta.duration:.1f}s")

        plans, _ = win.build_windows(path, 16, clip_duration=1.0, max_windows=3,
                                     meta=meta)
        rec["windows"] = len(plans)
        if not plans:
            rec["notes"].append("tidak ada window")
        else:
            for p in plans:
                if p.frames.shape[0] != 16:
                    rec["notes"].append(f"window {p.index} frame {p.frames.shape[0]}")
                if not (p.start - 0.05 <= float(p.times.min()) <= p.end + 0.05):
                    rec["notes"].append(f"window {p.index} frame di luar rentang")

        rec["ok"] = not rec["notes"]
    except Exception as exc:
        rec["notes"].append(f"{type(exc).__name__}: {exc}")
    rec["ms"] = int((time.time() - t0) * 1000)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=DEFAULT_DIR)
    ap.add_argument("--pattern", default="**/*")
    args = ap.parse_args()

    files = sorted(
        p for p in glob.glob(os.path.join(args.clips, args.pattern), recursive=True)
        if os.path.isfile(p) and vio.is_probably_video(p)
    )
    if not files:
        print(f"tidak ada file video di {args.clips}")
        return 2

    rows = [check_one(p) for p in files]
    hdr = (f"{'file':26} {'container':9} {'codec':9} {'resolusi':10} {'dur':>7} "
           f"{'uniq':>4} {'span':>6} {'cov':>4} {'win':>3} {'ms':>5}  status")
    print(hdr)
    print("-" * len(hdr))
    bad = 0
    for r in rows:
        if not r["ok"]:
            bad += 1
        print(f"{r['file'][:26]:26} {str(r.get('container','-'))[:9]:9} "
              f"{str(r.get('codec','-'))[:9]:9} {str(r.get('resolution','-')):10} "
              f"{r.get('duration',0):>7} {r.get('uniq',0):>4} {r.get('span',0):>6} "
              f"{r.get('coverage',0):>4} {r.get('windows',0):>3} {r.get('ms',0):>5}  "
              f"{'OK' if r['ok'] else 'FAIL'}")
        for n in r["notes"]:
            print(f"{'':26} -> {n}")
    print(f"\n{len(rows) - bad}/{len(rows)} lolos")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
