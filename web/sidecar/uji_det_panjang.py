#!/usr/bin/env python3
"""Uji determinisme + efek transkode pada SATU berkas panjang, berselang-seling.

Motif: pada `uji_fps.py`, dua perintah ffmpeg yang ARGUMENNYA IDENTIK
(`-r 30 -crf 20 -preset veryfast`) menghasilkan label berbeda pada berkas
`WA_2026-11-26_1022_seri2`. Kalau itu terulang, berarti sidecar TIDAK
deterministik pada berkas panjang, dan setiap perbandingan label (paritas,
fps, transkode) mengandung derau.

Rancangan: buat varian transkode SEKALI, lalu jalankan sidecar bergantian
asli/varian beberapa kali. Bergantian, bukan berurutan semua-asli lalu
semua-varian, supaya beban mesin yang berubah di tengah tidak tampak seperti
perbedaan berkas.

Pemakaian:
    ../../.venv/bin/python uji_det_panjang.py --video path.mp4 --ulang 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model", "lstm_body.pt")


def seri_of(label: str) -> str:
    if len(label) >= 4 and label[0] == "s" and label[1] in "1234" and label[2:4] == "_g":
        return "seri" + label[1]
    return ""


def satu(path: str, python: str) -> dict:
    r = subprocess.run([python, os.path.join(HERE, "analyze.py"),
                        "--video", path, "--model", MODEL],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout).strip()[-300:]}
    d = json.loads(r.stdout)
    per = defaultdict(float)
    for s in d["segments"]:
        k = seri_of(s["label"])
        if k:
            per[k] += s["end"] - s["start"]
    tot = sum(per.values())
    return {
        "dominan": d["dominant"]["label"],
        "seri": max(per, key=per.get) if per else "",
        "share_seri": round(max(per.values()) / tot, 4) if tot else 0.0,
        "n_segmen": len(d["segments"]),
        "frames": d["frames"], "fps": d["fps"],
        # checksum label per frame: kalau ini berubah, penyebabnya bukan
        # pembulatan, melainkan label yang benar-benar berbeda.
        "jejak": "|".join(f'{s["start"]:.3f}-{s["end"]:.3f}:{s["label"]}'
                          for s in d["segments"])[:400],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ulang", type=int, default=2)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    if not os.path.isfile(a.video):
        print(f"FATAL: {a.video} tidak ada")
        return 2

    tmp = tempfile.mkdtemp(prefix="uji_det_panjang_")
    varian = os.path.join(tmp, "v30.mp4")
    # Sama persis dengan perintah di uji_fps.py.
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", a.video,
           "-vf", "scale=720:720:force_original_aspect_ratio=decrease:"
                  "force_divisible_by=2",
           "-r", "30", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-an", varian]
    if subprocess.run(cmd, capture_output=True).returncode != 0:
        print("FATAL: transkode gagal")
        return 2

    hasil = {"asli": [], "varian": []}
    print(f"{'run':4} {'sumber':7} {'dominan':9} {'seri':7} {'seg':4} {'frame':6} {'fps':6}")
    for i in range(a.ulang):
        for kunci, p in (("asli", a.video), ("varian", varian)):
            h = satu(p, a.python)
            hasil[kunci].append(h)
            if "error" in h:
                print(f"{i+1:4} {kunci:7} GAGAL {h['error'][:60]}")
            else:
                print(f"{i+1:4} {kunci:7} {h['dominan']:9} {h['seri']:7} "
                      f"{h['n_segmen']:4} {h['frames']:6} {h['fps']:6.2f}")
            sys.stdout.flush()

    print()
    for kunci in ("asli", "varian"):
        ok = [h for h in hasil[kunci] if "error" not in h]
        if len(ok) < 2:
            continue
        stabil = len({(h["dominan"], h["n_segmen"], h["jejak"]) for h in ok}) == 1
        print(f"{kunci:7}: {len(ok)} jalan -> {'STABIL' if stabil else 'TIDAK STABIL'}")
        if not stabil:
            for j, h in enumerate(ok, 1):
                print(f"   jalan {j}: {h['dominan']} seg {h['n_segmen']} "
                      f"share {h['share_seri']}")
    os.unlink(varian)
    os.rmdir(tmp)
    json.dump(hasil, open(os.environ.get("TMPDIR", "/tmp") + "/det_panjang.json", "w"),
              indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())