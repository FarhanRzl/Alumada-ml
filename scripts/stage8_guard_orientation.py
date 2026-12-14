#!/usr/bin/env python3
"""Preflight orientasi — periksa video input SEBELUM dipotong/diekstraksi.

Masalah yang dicegah: video ponsel sering membawa display-matrix (rotation
-90/90) sementara pikselnya masih tersimpan dalam orientasi landscape. Kalau
video seperti itu diekstraksi pose TANPA lebih dulu dilewatkan ffmpeg
(autorotate), seluruh koordinat landmark menjadi TERTRANSPOS: sumbu x berisi
gerak vertikal dan sebaliknya. Pose tetap terdeteksi -- jadi kegagalannya
senyap, dan model belajar gerakan yang salah.

Skrip ini melaporkan tiap video:
  rot_display : display matrix yang tertanam (0 = tidak ada)
  aman        : True kalau tidak ada rotasi, ATAU pembaca yang dipakai
                (ffmpeg/PyAV) sudah diketahui menanganinya

Contoh:
  python stage8_guard_orientation.py --dir ~/Downloads/video_baru
  python stage8_guard_orientation.py --dir clips/ --json out.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".3gp")


def ffprobe_json(path):
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe tidak ada")
    p = subprocess.run([exe, "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", path],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        return None
    return json.loads(p.stdout)


def inspect(path):
    j = ffprobe_json(path)
    if not j:
        return {"file": path, "error": "ffprobe gagal"}
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        return {"file": path, "error": "tidak ada video stream"}
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rot = int(float(sd["rotation"]))
            except Exception:
                pass
    try:
        dur = float(j["format"].get("duration") or 0.0)
    except Exception:
        dur = 0.0
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    # orientasi TAMPIL setelah rotasi diterapkan
    disp_w, disp_h = (h, w) if abs(rot) in (90, 270) else (w, h)
    return {
        "file": os.path.basename(path),
        "path": path,
        "duration": round(dur, 2),
        "stored": f"{w}x{h}",
        "rot_display": rot,
        "display": f"{disp_w}x{disp_h}",
        "orientation": ("portrait" if disp_h > disp_w else
                        "landscape" if disp_w > disp_h else "square"),
        "codec": v.get("codec_name"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preflight orientasi video input")
    ap.add_argument("--dir", required=True, help="folder berisi video")
    ap.add_argument("--json", help="tulis ringkasan ke file JSON ini")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.dir):
        print("folder tidak ada: %s" % args.dir)
        return 2

    files = sorted(p for p in glob.glob(os.path.join(args.dir, "**", "*"),
                                        recursive=True)
                   if os.path.isfile(p) and p.lower().endswith(EXTS))
    if not files:
        print("tidak ada video di %s" % args.dir)
        return 1

    rows = [inspect(p) for p in files]
    bad = [r for r in rows if "error" in r]
    rot = [r for r in rows if "error" not in r and r["rot_display"] != 0]

    print("%-46s %8s %11s %7s %9s %s"
          % ("file", "durasi", "tersimpan", "rot", "tampil", "orientasi"))
    print("-" * 100)
    for r in rows:
        if "error" in r:
            print("%-46s  %s" % (r["file"][:46], r["error"]))
            continue
        print("%-46s %8.2f %11s %7d %9s %s"
              % (r["file"][:46], r["duration"], r["stored"],
                 r["rot_display"], r["display"], r["orientation"]))

    total = sum(r.get("duration", 0) for r in rows if "error" not in r)
    print("\n%d video, total %.1fs (%.2f menit)" % (len(rows), total, total / 60))
    print("berkas rusak/tak terbaca: %d" % len(bad))
    print("punya display-matrix (perlu autorotate): %d" % len(rot))

    if rot:
        print("\nPERINGATAN — %d video membawa display-matrix:" % len(rot))
        for r in rot:
            print("  %s  rot=%d  %s -> tampil %s"
                  % (r["file"], r["rot_display"], r["stored"], r["display"]))
        print("""
  ARTINYA: piksel tersimpan dalam orientasi berbeda dari yang dilihat mata.
  ffmpeg (dan karena itu notebook 01b) MENERAPKAN display-matrix secara
  otomatis, jadi hasil potong sudah tegak dan aman.
  BAHAYA: kalau video mentah ini diekstraksi pose LANGSUNG tanpa lewat
  ffmpeg/01b, PyAV mengembalikan frame apa adanya -> koordinat landmark
  TERTRANSPOS (x berisi gerak vertikal). Pose tetap terdeteksi sehingga
  kegagalannya senyap.
  TINDAKAN: selalu lewatkan video mentah ke 01b (potong) dulu; jangan
  arahkan skrip ekstraksi pose ke folder ini.""")

    if len(set(r.get("orientation") for r in rows if "error" not in r)) > 1:
        print("\nCATATAN: ada campuran orientasi portrait & landscape.")
        print("  Ekstraksi pose menormalkan skala lewat max_side=720 dengan")
        print("  mempertahankan aspek, jadi campuran ini aman SELAMA aspek")
        print("  rasio sama. Aspek berbeda = skala berbeda antar klip.")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"dir": args.dir, "n": len(rows), "total_seconds": total,
                       "punya_rotasi": len(rot), "rusak": len(bad),
                       "videos": rows}, f, indent=2)
        print("\nditulis: %s" % args.json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
