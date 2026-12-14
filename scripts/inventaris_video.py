#!/usr/bin/env python3
"""Inventaris berkas video baru: md5, duplikat lintas folder, durasi, rotasi.

Kenapa skrip ini ada: pipeline Kaggle (01b) memotong klip dan menomori seri
secara GLOBAL. Menambahkan berkas yang sudah ada di dataset lain akan membuat
klip yang sama masuk dua kali dengan label berbeda -> kebocoran train/test yang
tidak terlihat di keluaran mana pun.

Keluaran: JSON per berkas + ringkasan duplikat + berkas yang belum berlabel.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict

FFPROBE = "ffprobe"
ROOT = "/home/farharzl/Downloads/Video"
OUT = "/home/farharzl/.hermes/cache/scratch/inventaris_video.json"


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blok in iter(lambda: fh.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def probe(path: str) -> dict:
    j = json.loads(subprocess.run(
        [FFPROBE, "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", path],
        capture_output=True, text=True, check=True).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    a, _, b = v["r_frame_rate"].partition("/")
    fps = float(a) / float(b or 1)
    return {
        "durasi": round(float(j["format"]["duration"]), 3),
        "w": v["width"], "h": v["height"],
        "fps": round(fps, 3), "rot_display": rot,
        "codec": v["codec_name"],
        "audio": any(s["codec_type"] == "audio" for s in j["streams"]),
    }


def lokasi(path: str) -> str:
    """Nama folder induk = satu sesi rekam. Dipakai untuk LOVO di 05b."""
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def main() -> int:
    berkas = sorted(glob.glob(os.path.join(ROOT, "**", "*.mp4"), recursive=True))
    if not berkas:
        print("tidak ada mp4 di", ROOT)
        return 1

    rows, per_md5 = [], defaultdict(list)
    for p in berkas:
        r = {"path": p, "nama": os.path.basename(p), "lokasi": lokasi(p),
             "bytes": os.path.getsize(p), "md5": md5(p)}
        r.update(probe(p))
        rows.append(r)
        per_md5[r["md5"]].append(p)

    print(f"berkas mp4       : {len(rows)}")
    print(f"rekaman unik     : {len(per_md5)}")
    print(f"duplikat bit     : {len(rows) - len(per_md5)}")

    dup = {h: ps for h, ps in per_md5.items() if len(ps) > 1}
    if dup:
        print("\n--- duplikat bit-identik (SATU rekaman, banyak salinan) ---")
        for h, ps in sorted(dup.items(), key=lambda kv: kv[1][0]):
            print(f"  {h[:10]}  {len(ps)} salinan")
            for p in ps:
                print(f"      {p.replace(ROOT + '/', '')}")

    # berkas dengan display-matrix: WAJIB lewat 01b (ffmpeg menerapkan rotasi).
    # PyAV/posecore MENGABAIKAN rotasi -> koordinat tertranspos.
    rot = [r for r in rows if r["rot_display"] != 0]
    print(f"\nberkunci display-matrix (wajib lewat 01b): {len(rot)}/{len(rows)}")
    per_rot = defaultdict(int)
    for r in rot:
        per_rot[r["rot_display"]] += 1
    for k, v in sorted(per_rot.items()):
        print(f"  rot={k:4d} : {v} berkas")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"root": ROOT, "rows": rows,
                   "duplikat": {h: ps for h, ps in dup.items()}},
                  fh, indent=1, ensure_ascii=False)
    print("\ninventaris ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
