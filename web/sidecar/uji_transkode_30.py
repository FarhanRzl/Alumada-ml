#!/usr/bin/env python3
"""Uji apakah TRANSKODE (bukan fps) mengubah prediksi pada berkas 30 fps.

Keputusan yang diuji: bolehkah sidecar MELEWATI transkode untuk unggahan yang
sudah 30 fps CFR tanpa rotasi?

  - Kalau transkode netral pada 30 fps, sidecar cukup menormalkan berkas yang
    fps-nya != 30 atau berotasi. Unggahan 30 fps diproses langsung: cepat dan
    tidak menambah generasi kompresi.
  - Kalau transkode MENGUBAH label, maka model sensitif terhadap artefak
    kompresi, dan sidecar harus selalu memakai jalur yang sama dengan latih
    (reencode 30 fps) meski berkas sudah 30 fps -- dengan biaya satu transkode
    per unggahan.

A vs B memakai argumen `cut()` Tahap 4 yang sama seperti `uji_fps.py`.

Pemakaian:
    ../../.venv/bin/python uji_transkode_30.py --n 8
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
WEB = os.path.dirname(HERE)
ROOT = os.path.dirname(WEB)
MODEL = os.path.join(HERE, "model", "lstm_body.pt")
CONFIG = os.path.join(ROOT, "segment_out", "v2", "videos_config.json")
CRF, PRESET = 18, "veryfast"


def seri_of(label: str) -> str:
    if len(label) >= 4 and label[0] == "s" and label[1] in "1234" and label[2:4] == "_g":
        return "seri" + label[1]
    return ""


def fps_sumber(path: str) -> float:
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", path],
                       capture_output=True, text=True).stdout.strip()
    try:
        a, b = o.split("/")
        return float(a) / float(b)
    except Exception:
        return 0.0


def rotasi(path: str) -> int:
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream_side_data=rotation",
                        "-of", "json", path],
                       capture_output=True, text=True).stdout
    try:
        for sd in (json.loads(o or "{}").get("streams") or [{}])[0].get(
                "side_data_list") or []:
            if sd.get("rotation") is not None:
                return int(sd["rotation"])
    except Exception:
        pass
    return 0


def reencode(src: str, dst: str, fps: float) -> bool:
    args = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src,
            "-c:v", "libx264", "-preset", PRESET, "-crf", str(CRF),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-vf", f"fps={fps:g},pad=ceil(iw/2)*2:ceil(ih/2)*2", "-an", dst]
    return subprocess.run(args, capture_output=True).returncode == 0


def analisis(path: str, python: str) -> dict:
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
    return {"dominan": d["dominant"]["label"],
            "seri": max(per, key=per.get) if per else "",
            "n_segmen": len(d["segments"]), "frames": d["frames"],
            "fps": d["fps"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--json", default="")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    cfg = json.load(open(CONFIG))
    kandidat = []
    for v in cfg["videos"]:
        if not os.path.isfile(v["path"]):
            continue
        f = fps_sumber(v["path"])
        if abs(f - 30) <= 0.5 and rotasi(v["path"]) == 0:
            kandidat.append({**v, "fps": f})
    kandidat.sort(key=lambda v: v["name"])
    # Sebar merata ke empat seri, bukan ambil N pertama (itu semua seri1).
    per = defaultdict(list)
    for v in kandidat:
        per[v["name"].rsplit("_seri", 1)[-1]].append(v)
    pilih = []
    for s in sorted(per):
        pilih.extend(per[s][: max(1, a.n // 4)])
    if not pilih:
        print("TIDAK ADA berkas 30 fps CFR tanpa rotasi")
        return 2

    print(f"{len(pilih)} berkas 30 fps CFR tanpa rotasi (dari {len(kandidat)} yang memenuhi)")
    print("A = apa adanya, B = reencode 30 fps dengan argumen cut() Tahap 4")
    print(f"{'berkas':26} {'A':9} {'B':9} {'sama':5} {'seg A/B':9} {'frames':12}")
    tmp = tempfile.mkdtemp(prefix="uji_tk30_")
    hasil = []
    for v in pilih:
        A = analisis(v["path"], a.python)
        if "error" in A:
            print(f"{v['name']:26} GAGAL A: {A['error'][:60]}")
            continue
        dst = os.path.join(tmp, "b.mp4")
        if not reencode(v["path"], dst, 30):
            print(f"{v['name']:26} GAGAL reencode")
            continue
        B = analisis(dst, a.python)
        os.unlink(dst)
        if "error" in B:
            print(f"{v['name']:26} GAGAL B: {B['error'][:60]}")
            continue
        sama = A["dominan"] == B["dominan"] and A["seri"] == B["seri"]
        print(f"{v['name']:26} {A['dominan']:9} {B['dominan']:9} "
              f"{'ya' if sama else 'TIDAK':5} "
              f"{A['n_segmen']:3}/{B['n_segmen']:<3} {A['frames']:5}/{B['frames']:5}")
        hasil.append({"video": v["name"], "fps": v["fps"], "A": A, "B": B,
                      "sama": sama})
        sys.stdout.flush()

    if a.json:
        json.dump(hasil, open(a.json, "w"), indent=1)
    if not hasil:
        print("tidak ada hasil")
        return 1
    beda = [h for h in hasil if not h["sama"]]
    print()
    print(f"transkode pada 30 fps netral: {len(hasil)-len(beda)}/{len(hasil)} = "
          f"{(len(hasil)-len(beda))/len(hasil):.0%}")
    if beda:
        print("TIDAK netral -- sidecar harus SELALU memakai jalur reencode 30 fps:")
        for h in beda:
            print(f"  {h['video']}: A {h['A']['dominan']} vs B {h['B']['dominan']}")
    else:
        print("netral -- sidecar boleh melewati transkode untuk berkas 30 fps CFR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())