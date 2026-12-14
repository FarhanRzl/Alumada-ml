#!/usr/bin/env python3
"""Contact sheet + info per berkas, untuk memutuskan label secara visual.

Keluaran: <out>/<berkas>.jpg, 8 frame bertimestamp, satu baris judul berisi
durasi/rotasi/ukuran, supaya label bisa diputuskan dari gambar ini saja tanpa
membuka video satu per satu.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

from PIL import Image, ImageDraw

FFMPEG, FFPROBE = "ffmpeg", "ffprobe"
OUT = "/home/farharzl/.hermes/cache/scratch/sheets_baru"
N, SKALA = 8, 260
COLS = 4


def info(path: str) -> dict:
    j = json.loads(subprocess.run(
        [FFPROBE, "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", path],
        capture_output=True, text=True, check=True).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    return {"dur": float(j["format"]["duration"]), "rot": rot,
            "w": v["width"], "h": v["height"]}


def frame(path: str, t: float, skala: int) -> Image.Image:
    r = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
         "-vf", f"scale={skala}:-2:flags=area", "-f", "image2pipe",
         "-vcodec", "png", "-"], capture_output=True)
    if not r.stdout:
        raise RuntimeError(f"frame gagal @ {t:.2f}s")
    import io
    return Image.open(io.BytesIO(r.stdout)).convert("RGB")


def sheet(path: str, dst: str) -> dict:
    mi = info(path)
    tiles = []
    for i in range(N):
        t = mi["dur"] * (i + 0.5) / N
        try:
            im = frame(path, t, SKALA)
        except Exception:
            continue
        w, h = im.size
        tiles.append((im, t, w, h))
    if not tiles:
        raise RuntimeError("tidak ada frame")
    tw = max(t[2] for t in tiles)
    th = max(t[3] for t in tiles)
    baris = (len(tiles) + COLS - 1) // COLS
    sh = Image.new("RGB", (COLS * tw, 26 + baris * (th + 20)), (12, 12, 14))
    dr = ImageDraw.Draw(sh)
    dr.text((4, 6), "%s | %.2fs %dx%d rot=%d" %
            (os.path.basename(path)[:52], mi["dur"], mi["w"], mi["h"], mi["rot"]),
            fill=(240, 240, 120))
    for i, (im, t, w, h) in enumerate(tiles):
        x, y = (i % COLS) * tw, 26 + (i // COLS) * (th + 20)
        sh.paste(im, (x, y))
        dr.rectangle([x, y, x + 62, y + 14], fill=(0, 0, 0))
        dr.text((x + 3, y + 2), f"{t:.1f}s", fill=(255, 255, 255))
    sh.save(dst, quality=88)
    return {**mi, "sheet": dst, "tiles": len(tiles)}


def main() -> int:
    pola = sys.argv[1] if len(sys.argv) > 1 else "/home/farharzl/Downloads/Video/**/*.mp4"
    os.makedirs(OUT, exist_ok=True)
    berkas = sorted(glob.glob(pola, recursive=True))
    if not berkas:
        print("tidak ada berkas untuk", pola)
        return 1
    hasil = []
    for p in berkas:
        dst = os.path.join(OUT, os.path.basename(p).replace(".mp4", "") + ".jpg")
        try:
            r = sheet(p, dst)
        except Exception as exc:
            print(f"  ! {os.path.basename(p)}: {exc}")
            continue
        r["path"] = p
        hasil.append(r)
        print(f"  {os.path.basename(dst)}  ({r['tiles']} frame, {r['dur']:.1f}s)")
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(hasil, fh, indent=1)
    print(f"\n{len(hasil)} sheet -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
