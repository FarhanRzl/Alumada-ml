#!/usr/bin/env python3
"""Uji DETERMINISME sidecar: berkas yang sama, dijalankan berulang.

Kalau dua kali jalan pada berkas yang sama menghasilkan label berbeda, maka
setiap perbandingan (paritas, fps, transkode) mengandung derau yang tidak bisa
diatribusikan ke variabel yang diuji. Itu harus diukur lebih dulu, bukan
diasumsikan nol: pada uji fps, dua perintah ffmpeg yang identik menghasilkan
label berbeda, dan penyebabnya belum diketahui.

Juga membandingkan berkas yang sama setelah DISALIN byte-per-byte, untuk
memisahkan "isi berbeda" dari "jalur berkas berbeda".

Pemakaian:
    ../../.venv/bin/python uji_determinisme.py                      # 1 klip
    ../../.venv/bin/python uji_determinisme.py --video x.mp4 --ulang 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(HERE)
ROOT = os.path.dirname(WEB)
MODEL = os.path.join(HERE, "model", "lstm_body.pt")
CLIPS = os.path.expanduser(
    "~/.hermes/cache/scratch/uji_pipeline/output_batch/clips")


def seri_of(label: str) -> str:
    if len(label) >= 4 and label[0] == "s" and label[1] in "1234" and label[2:4] == "_g":
        return "seri" + label[1]
    return ""


def satu_kali(path: str, python: str) -> dict:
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
    return {
        "dominant": d["dominant"]["label"],
        "share": d["dominant"]["share"],
        "seri": max(per, key=per.get) if per else "",
        "n_segmen": len(d["segments"]),
        "n_windows": d["n_windows"],
        "frames": d["frames"],
        "frames_with_pose": d["frames_with_pose"],
        "prob_dominan": round(max(d["segments"][0]["probabilities"].values()), 4)
        if d["segments"] else 0,
    }


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--ulang", type=int, default=3)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    vid = a.video or os.path.join(CLIPS, "series_01.mp4")
    if not os.path.isfile(vid):
        print(f"FATAL: {vid} tidak ada")
        return 2
    print(f"berkas: {os.path.basename(vid)}  sha {sha(vid)}")
    print(f"{'run':4} {'dominan':9} {'share':6} {'seri':7} {'seg':4} {'win':5} "
          f"{'frame':6} {'pose':6}")

    hasil = []
    for i in range(1, a.ulang + 1):
        d = satu_kali(vid, a.python)
        if "error" in d:
            print(f"{i:4} GAGAL {d['error'][:70]}")
            hasil.append(d)
            continue
        print(f"{i:4} {d['dominant']:9} {d['share']:6.3f} {d['seri']:7} "
              f"{d['n_segmen']:4} {d['n_windows']:5} {d['frames']:6} "
              f"{d['frames_with_pose']:6}")
        hasil.append(d)
        sys.stdout.flush()

    ok = [h for h in hasil if "error" not in h]
    if len(ok) < 2:
        print("tidak cukup hasil untuk dibandingkan")
        return 1
    sama = len({(h["dominant"], h["seri"], h["n_segmen"]) for h in ok}) == 1
    print()
    print(f"deterministik: {'YA' if sama else 'TIDAK'} "
          f"({len(ok)} jalan pada berkas yang sama)")
    if not sama:
        print("label berubah antar-jalan -> setiap perbandingan label mengandung "
              "derau; selisih pada uji lain tidak bisa diatribusikan tanpa ulangan")

    # Salinan byte-per-byte: memisahkan efek ISI dari efek JALUR berkas.
    tmp = tempfile.mkdtemp(prefix="uji_det_")
    salinan = os.path.join(tmp, os.path.basename(vid))
    shutil.copy2(vid, salinan)
    d2 = satu_kali(salinan, a.python)
    shutil.rmtree(tmp, ignore_errors=True)
    if "error" not in d2:
        print(f"salinan byte-identik: {d2['dominant']} "
              f"({'sama' if d2['dominant'] == ok[0]['dominant'] else 'BERBEDA'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())