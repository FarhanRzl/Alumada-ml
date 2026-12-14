#!/usr/bin/env python3
"""Ukur dampak fps sumber terhadap prediksi sidecar -- dengan kontrol yang benar.

Pipeline latih menormalkan semua klip ke 30 fps CFR (`TARGET_FPS=30` di Tahap 4)
sebelum ekstraksi pose. Sidecar web membaca berkas apa adanya. Untuk sumber
60/120 fps, window `seq_len=128` FRAME berarti 2.1 s / 1.1 s, bukan 4.3 s.

RANCANGAN (versi pertama skrip ini cacat dan menghasilkan kesimpulan salah):
  A. asli         -- berkas sumber apa adanya
  B. reenc-fps    -- reencode dengan argumen `cut()` Tahap 4 PERSIS, tetapi
                     fps DIPERTAHANKAN -> mengisolasi efek reencode
  C. reenc-30     -- reencode dengan argumen `cut()` Tahap 4 PERSIS, fps=30
                     -> yang dilakukan pipeline latih
Perbandingan yang bermakna adalah B vs C: keduanya sudah reencoded identik,
yang berbeda hanya fps. A vs C tidak bisa dipakai karena mencampur dua sebab.

Versi pertama memakai `-vf scale=720:720` yang TIDAK ada di `cut()`; downscale
tambahan itu mengubah piksel dan membuat selisihnya tidak bisa diatribusikan ke
fps. Argumen di sini diambil dari `cut()`: `-c:v libx264 -preset veryfast
-crf 18 -pix_fmt yuv420p -movflags +faststart -vf fps=N,pad=...` dan `-an`.

Pemakaian:
    ../../.venv/bin/python uji_fps.py
    ../../.venv/bin/python uji_fps.py --video x.mp4 --ulang 2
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

CRF = 18
PRESET = "veryfast"


def seri_of(label: str) -> str:
    if len(label) >= 4 and label[0] == "s" and label[1] in "1234" and label[2:4] == "_g":
        return "seri" + label[1]
    return ""


def fps_sumber(path: str) -> float:
    """fps yang DILAPORKAN sidecar, bukan r_frame_rate.

    Berkas WhatsApp bisa punya `r_frame_rate=120/1` tetapi `avg_frame_rate`
    30.0 (VFR). Sidecar memakai avg; menguji dengan r_frame_rate akan
    membandingkan dua hal yang berbeda.

    ffprobe menulis field `-show_entries` dalam URUTAN INTERNALNYA, bukan urutan
    yang kita minta: meminta `avg_frame_rate,r_frame_rate` tetap menghasilkan
    `r_frame_rate` lebih dulu. Karena itu keduanya dibaca terpisah dengan nama
    eksplisit, bukan dengan indeks posisi. (Bug ini nyata: versi sebelumnya
    mengambil `o[0]` dan diam-diam memakai `r_frame_rate`, sehingga satu berkas
    VFR dilaporkan 120 fps padahal avg 30.0.)
    """
    def baca(field: str) -> list:
        # `.splitlines()` bukan `.split(",")`: berkas D03_* dari WhatsApp
        # mengembalikan `39570/1321,` (koma ekor tanpa field kedua), dan
        # split(",") menghasilkan potongan kosong yang menyamar sebagai nilai.
        return subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", field, "-of", "csv=p=0", path],
            capture_output=True, text=True).stdout.strip().splitlines()

    def rate(s: str) -> float:
        s = (s or "").strip().rstrip(",")
        try:
            a, b = s.split("/")
            return float(a) / float(b) if float(b) else 0.0
        except Exception:
            return 0.0

    # Ambil baris pertama yang menghasilkan laju > 0; field kosong/koma ekor
    # tidak boleh membuat fps terbaca 0 lalu memicu transkode tanpa alasan.
    for baris in baca("stream=avg_frame_rate"):
        f = rate(baris)
        if f > 0:
            return f
    for baris in baca("stream=r_frame_rate"):
        f = rate(baris)
        if f > 0:
            return f
    return 0.0


def reencode(src: str, dst: str, fps: float) -> bool:
    """Argumen `cut()` Tahap 4, tanpa `-ss`/`-t`."""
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
        return {"error": (r.stderr or r.stdout).strip()[-400:]}
    d = json.loads(r.stdout)
    per = defaultdict(float)
    for s in d["segments"]:
        k = seri_of(s["label"])
        if k:
            per[k] += s["end"] - s["start"]
    tot = sum(per.values())
    return {
        "fps_terbaca": d["fps"], "frames": d["frames"],
        "dominan": d["dominant"]["label"],
        "seri": max(per, key=per.get) if per else "",
        "share_seri": round(max(per.values()) / tot, 4) if tot else 0.0,
        "n_segmen": len(d["segments"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--semua", action="store_true",
                    help="semua berkas (bukan hanya >31 fps)")
    ap.add_argument("--ulang", type=int, default=1,
                    help="jalan berulang untuk menguji determinisme")
    ap.add_argument("--json", default="")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    if a.video:
        kandidat = [{"name": os.path.basename(a.video), "path": a.video}]
    else:
        cfg = json.load(open(CONFIG))
        kandidat = [v for v in cfg["videos"] if os.path.isfile(v["path"])]
        if not a.semua:
            kandidat = [v for v in kandidat if fps_sumber(v["path"]) > 31]
        kandidat.sort(key=lambda v: v["name"])
    if not kandidat:
        print("TIDAK ADA berkas yang diuji")
        return 2

    tmp = tempfile.mkdtemp(prefix="uji_fps_")
    print(f"{len(kandidat)} berkas; reenc-fps = argumen Tahap 4 dengan fps sumber")
    print("B vs C mengisolasi fps; A vs C mencampur fps dengan reencode.")
    print(f"{'berkas':24} {'fps':6} {'A asli':9} {'B reenc':9} {'C 30fps':9} "
          f"{'B=C':5} {'frame A/B/C':14}")

    hasil = []
    for v in kandidat:
        f = fps_sumber(v["path"])
        if f <= 0:
            print(f"{v['name']:24} fps tidak terbaca, dilewati")
            continue
        A = analisis(v["path"], a.python)
        if "error" in A:
            print(f"{v['name']:24} GAGAL A: {A['error'][:70]}")
            continue

        pB = os.path.join(tmp, "B.mp4")
        pC = os.path.join(tmp, "C.mp4")
        if not reencode(v["path"], pB, f):
            print(f"{v['name']:24} GAGAL reencode fps sumber")
            continue
        if not reencode(v["path"], pC, 30):
            print(f"{v['name']:24} GAGAL reencode 30")
            continue

        runs_B, runs_C = [], []
        for _ in range(max(1, a.ulang)):
            runs_B.append(analisis(pB, a.python))
            runs_C.append(analisis(pC, a.python))
        B = runs_B[0]
        C = runs_C[0]
        if "error" in B or "error" in C:
            print(f"{v['name']:24} GAGAL B/C: "
                  f"{(B.get('error') or C.get('error'))[:70]}")
            continue

        stabil_b = len({(d["dominan"], d["n_segmen"]) for d in runs_B}) == 1
        stabil_c = len({(d["dominan"], d["n_segmen"]) for d in runs_C}) == 1
        sama = (B["dominan"] == C["dominan"] and B["seri"] == C["seri"])
        print(f"{v['name']:24} {f:6.1f} {A['dominan']:9} {B['dominan']:9} "
              f"{C['dominan']:9} {'ya' if sama else 'TIDAK':5} "
              f"{A['frames']:4}/{B['frames']:4}/{C['frames']:4}")
        hasil.append({
            "video": v["name"], "fps_sumber": f,
            "A_asli": A, "B_reenc_fps_sumber": B, "C_reenc_30": C,
            "B_sama_C": sama, "B_stabil": stabil_b, "C_stabil": stabil_c,
        })
        os.unlink(pB)
        os.unlink(pC)
        sys.stdout.flush()

    if a.json:
        json.dump(hasil, open(a.json, "w"), indent=1)
    if not hasil:
        print("tidak ada hasil")
        return 1
    beda = [h for h in hasil if not h["B_sama_C"]]
    tidak_stabil = [h for h in hasil if not (h["B_stabil"] and h["C_stabil"])]
    print()
    print(f"B vs C sama: {len(hasil)-len(beda)}/{len(hasil)} = "
          f"{(len(hasil)-len(beda))/len(hasil):.0%}")
    print(f"deterministik (semua ulangan sama): "
          f"{len(hasil)-len(tidak_stabil)}/{len(hasil)}")
    if tidak_stabil:
        print("TIDAK deterministik pada:", [h["video"] for h in tidak_stabil])
    if beda:
        print("\nfps sumber MENGUBAH prediksi (argumen reencode identik):")
        for h in beda:
            print(f"  {h['video']}: fps {h['fps_sumber']:.1f} -> "
                  f"{h['B_reenc_fps_sumber']['dominan']} / seri "
                  f"{h['B_reenc_fps_sumber']['seri']}   vs   fps 30 -> "
                  f"{h['C_reenc_30']['dominan']} / seri {h['C_reenc_30']['seri']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())