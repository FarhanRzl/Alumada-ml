#!/usr/bin/env python3
"""E4 — alat anotasi sudut tongkat (2 klik per frame), keluaran sesuai
`../DATASET-ANOTASI.md`.

Kenapa alat sendiri, bukan memakai `annotasi/run_annotate.py`:
skrip itu menulis CSV dengan skema 2 titik (`a_*`, `b_*`) per klip untuk
pelatihan, dan menuntut urutan A-B konsisten yang tidak bisa diverifikasi.
Gerbang E4 hanya butuh >= 5 klip berisi sudut acuan, dan sudut itu harus
punya MAKNA arah: `grip_end -> tip_blade`, bukan sembarang dua ujung. Alat ini
memaksa urutan itu (klik pegangan dulu, lalu ujung badan) dan menulis JSON per
klip, satu berkas per klip, sehingga klip yang dianotasi ulang bisa diganti
tanpa menyentuh yang lain.

Pakai:
    python e4_anotasi.py --klip "annotasi/dataset03/video/D01/Drill tongkat seri 1 (1).mp4"
    python e4_anotasi.py --daftar 5        # 5 klip pertama, berurutan

Tombol:
    klik kiri #1 = grip_end (ujung pegangan yang dipegang)
    klik kiri #2 = tip_blade (ujung badan tongkat)
    u / Backspace = ulangi frame ini (batalkan 2 klik terakhir)
    n  = lewati frame (tandai missing, tidak diinterpolasi)
    s  = simpan sekarang
    q  = simpan lalu keluar
    spasi = frame berikutnya tanpa menyimpan
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT_DIR = os.path.join(ROOT, "anotasi", "anotasi-tongkat")
VIDEO_DIR = os.path.join(ROOT, "annotasi", "dataset03", "video")


def daftar_klip(n=None):
    k = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(VIDEO_DIR)
               for f in fs if f.lower().endswith(".mp4"))
    return k[:n] if n else k


def muat_ada(path):
    if os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klip", default=None, help="satu berkas video")
    ap.add_argument("--daftar", type=int, default=5, help="ambil N klip pertama")
    ap.add_argument("--setiap", type=int, default=15, help="anotasi tiap N frame")
    ap.add_argument("--mulai", type=int, default=None, help="frame awal")
    ap.add_argument("--ke", type=int, default=None, help="frame akhir")
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    klips = [a.klip] if a.klip else daftar_klip(a.daftar)
    for path in klips:
        nama = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(OUT_DIR, nama + ".json")
        lama = muat_ada(out)
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fr = a.mulai if a.mulai is not None else 0
        akhir = a.ke if a.ke is not None else n - 1
        frames = []
        if lama:
            frames = lama.get("frames", [])
            print(f"{nama}: melanjutkan, {len(frames)} frame sudah ada")
            if a.mulai is None and frames:
                fr = max(f["frame"] for f in frames) + a.setiap
        klik = []
        print(f"\n== {nama} == ({n} frame, {fw}x{fh})  klik grip_end lalu tip_blade")

        while fr <= akhir:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, img = cap.read()
            if not ok:
                break
            tampil = img.copy()
            cv2.putText(tampil, f"{nama}  f{fr}/{n}  klik: grip_end -> tip_blade  "
                                f"[u ulangi | n lewati | s simpan | q keluar]",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            for i, (x, y) in enumerate(klik):
                cv2.circle(tampil, (int(x), int(y)), 5, (0, 0, 255), -1)
                cv2.putText(tampil, "grip" if i == 0 else "tip", (int(x) + 7, int(y) - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if len(klik) == 2:
                cv2.line(tampil, tuple(int(v) for v in klik[0]),
                         tuple(int(v) for v in klik[1]), (0, 255, 0), 2)
            cv2.imshow("E4 anotasi tongkat", tampil)

            def on_mouse(ev, x, y, flags, param):
                if ev == cv2.EVENT_LBUTTONDOWN and len(klik) < 2:
                    klik.append((float(x), float(y)))
                    cv2.circle(tampil, (x, y), 5, (0, 0, 255), -1)
                    cv2.imshow("E4 anotasi tongkat", tampil)

            cv2.setMouseCallback("E4 anotasi tongkat", on_mouse)
            lanjut = False
            while not lanjut:
                k = cv2.waitKey(30) & 0xFF
                if k == ord("q") or k == 27:
                    simpan(out, path, nama, frames, fps, fw, fh, n)
                    cap.release(); cv2.destroyAllWindows()
                    print("disimpan lalu keluar")
                    return
                if k == ord("u") or k == 8:
                    klik = []
                    cv2.imshow("E4 anotasi tongkat", tampil)
                if k == ord("n"):
                    frames.append({"frame": fr, "t": round(fr / fps, 3),
                                   "tip_blade": None, "joint_head": None,
                                   "grip_end": None,
                                   "terlihat": {"tip_blade": False, "joint_head": False,
                                                "grip_end": False},
                                   "yakin": {"tip_blade": False, "joint_head": False,
                                             "grip_end": False},
                                   "status": "missing", "alasan": "dilewati anotator"})
                    lanjut = True
                if k == ord(" ") and len(klik) < 2:
                    lanjut = True
                if len(klik) == 2 and k in (13, 32):
                    frames.append({"frame": fr, "t": round(fr / fps, 3),
                                   "grip_end": [round(klik[0][0], 1), round(klik[0][1], 1)],
                                   "tip_blade": [round(klik[1][0], 1), round(klik[1][1], 1)],
                                   "joint_head": None,
                                   "terlihat": {"tip_blade": True, "joint_head": False,
                                                "grip_end": True},
                                   "yakin": {"tip_blade": True, "joint_head": False,
                                             "grip_end": True},
                                   "status": "detected"})
                    lanjut = True
            fr += a.setiap
            klik = []

        simpan(out, path, nama, frames, fps, fw, fh, n)
        cap.release(); cv2.destroyAllWindows()
        print(f"  -> {os.path.relpath(out, ROOT)}  ({len(frames)} frame)")
    return


def simpan(out, path, nama, frames, fps, fw, fh, n):
    doc = {
        "clip": nama,
        "sumber_video": os.path.relpath(path, ROOT),
        "resolusi": [fw, fh],
        "fps": round(fps, 3),
        "rotasi_diterapkan": False,
        "skema_titik": ["tip_blade", "joint_head", "grip_end"],
        "anotator": os.environ.get("USER", "unknown"),
        "tanggal": time.strftime("%Y-%m-%d"),
        "n_frame_video": n,
        "frames": sorted(frames, key=lambda f: f["frame"]),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
