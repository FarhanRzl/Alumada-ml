#!/usr/bin/env python3
"""E4 — uji optical flow Lucas-Kanade pada perpindahan besar.

Pertanyaan yang dijawab: *pada perpindahan berapa LK berhenti melaporkan
perpindahan sebenarnya, dan apakah memperbesar piramida memperbaikinya?*

Kenapa diuji pada perpindahan yang DIKETAHUI (sintetis) lebih dulu:
pada video nyata tidak ada perpindahan acuan, sehingga "LK meleset 15.8 px"
tidak bisa dinilai salah atau benar. Dengan menggeser citra sebesar d px yang
pasti, galat LK terukur langsung. Uji video nyata menyusul untuk memastikan
perilakunya sama pada tekstur tongkat, bukan hanya pada kotak buatan.

Keluaran: hasil/E4_optical_flow.json + hasil/E4_optical_flow.csv
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HASIL = os.path.join(HERE, "hasil")

# Parameter LK yang diuji. Baseline = default OpenCV yang dipakai Stage 3
# (winSize 21, maxLevel 3). Varian menambah piramida / jendela.
VARIAN = {
    "lk_default_w21_l3": dict(winSize=(21, 21), maxLevel=3),
    "lk_piramida_l5": dict(winSize=(21, 21), maxLevel=5),
    "lk_jendela_besar_w41_l4": dict(winSize=(41, 41), maxLevel=4),
    "lk_kecil_w11_l2": dict(winSize=(11, 11), maxLevel=2),
}
LK_KW = dict(criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def patch_tekstur(n=240, seed=0):
    """Citra uji bertekstur: garis miring rapat + bintik, menyerupai tongkat
    bergaris pada latar bertekstur. Tanpa tekstur, LK tidak punya yang dilacak."""
    rng = np.random.default_rng(seed)
    img = np.full((n, n), 110, np.uint8)
    cv2.line(img, (0, 40), (n, 100), 30, 9, cv2.LINE_AA)
    cv2.line(img, (0, 80), (n, 20), 200, 6, cv2.LINE_AA)
    cv2.rectangle(img, (60, 60), (150, 200), 45, -1)
    bintik = rng.integers(0, n, size=(180, 2))
    for x, y in bintik:
        cv2.circle(img, (int(x), int(y)), 2, int(rng.integers(20, 235)), -1)
    return img


def geser(img, dx, dy):
    """Geser isi citra sebesar (dx,dy) tanpa mengubah ukuran.

    Memakai warpAffine, bukan np.roll: roll membungkus tepi sehingga titik
    sudut bisa "melompat" ke sisi lain dan mengacaukan galat.
    """
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def uji_sintetis(perpindahan, ukuran_titik=12):
    """Untuk tiap perpindahan, ukur galat LK pada 4 arah. -> list baris."""
    dasar = patch_tekstur()
    h, w = dasar.shape
    cx, cy = w // 2, h // 2
    titik = cv2.goodFeaturesToTrack(dasar, maxCorners=40, qualityLevel=0.01,
                                    minDistance=7, blockSize=7)
    if titik is None:
        return []
    out = []
    arah = {"kanan": (1, 0), "kiri": (-1, 0), "bawah": (0, 1), "diagonal": (0.7071, 0.7071)}
    for d in perpindahan:
        for nama_arah, (ux, uy) in arah.items():
            dx, dy = ux * d, uy * d
            nxt = geser(dasar, dx, dy)
            for nama_v, kw in VARIAN.items():
                p1, st, err = cv2.calcOpticalFlowPyrLK(dasar, nxt, titik, None, **kw, **LK_KW)
                baik = (st.ravel() == 1)
                if not baik.any():
                    out.append(dict(uji="sintetis", perpindahan_px=round(d, 1),
                                    arah=nama_arah, varian=nama_v,
                                    estimasi_px=None, galat_px=None,
                                    rasio=None, benar=False))
                    continue
                dxy = (p1[baik] - titik[baik]).reshape(-1, 2)
                est = float(np.median(np.hypot(dxy[:, 0], dxy[:, 1])))
                benar_px = math.hypot(dx, dy)
                galat = est - benar_px
                out.append(dict(
                    uji="sintetis", perpindahan_px=round(benar_px, 2), arah=nama_arah,
                    varian=nama_v, estimasi_px=round(est, 2), galat_px=round(galat, 2),
                    rasio=round(est / benar_px, 3) if benar_px else None,
                    n_titik=int(baik.sum()),
                    # "benar" = dalam 1 px atau 10% dari perpindahan sebenarnya
                    benar=bool(abs(galat) <= max(1.0, 0.10 * benar_px)),
                ))
    return out


def uji_video(csv_pose, video, maks_goyang=None):
    """Uji pada pergelangan nyata: ambil patch di pergelangan frame t, lalu
    laporkan perpindahan yang dilaporkan LK vs perpindahan koordinat pose.
    Pose dipakai sebagai acuan, dan itu keterbatasannya sendiri (pose bukan
    kebenaran mutlak) — dicatat di laporan."""
    if not (os.path.exists(csv_pose) and os.path.exists(video)):
        return []
    pose = {}
    with open(csv_pose, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("pose_detected") not in ("1", "True", "true"):
                continue
            try:
                pose[int(r["frame"])] = (float(r["right_wrist_x"]), float(r["right_wrist_y"]))
            except (KeyError, ValueError):
                pass
    cap = cv2.VideoCapture(video)
    out, prev = [], None
    fr = 0
    P = 15  # setengah sisi patch
    while True:
        ok, img = cap.read()
        if not ok:
            break
        p = pose.get(fr)
        if p is not None:
            x, y = int(p[0]), int(p[1])
            if P <= x < img.shape[1] - P and P <= y < img.shape[0] - P:
                abu = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                patch = abu[y - P:y + P, x - P:x + P].copy()
                if prev is not None and prev[0] == fr - 1:
                    px0, py0, patch0 = prev[1], prev[2], prev[3]
                    benar = math.hypot(x - px0, y - py0)
                    row = dict(uji="video", frame=fr, acuan="pose_right_wrist",
                               perpindahan_px=round(benar, 2))
                    for nama_v, kw in VARIAN.items():
                        p1, st, _ = cv2.calcOpticalFlowPyrLK(
                            patch0, patch,
                            np.array([[[P, P]]], np.float32), None, **kw, **LK_KW)
                        if st.ravel()[0] == 1:
                            d = p1[0, 0] - np.array([P, P], np.float32)
                            row[f"est_{nama_v}"] = round(float(np.hypot(*d)), 2)
                        else:
                            row[f"est_{nama_v}"] = None
                    out.append(row)
                prev = (fr, x, y, patch)
        fr += 1
        if maks_goyang and len(out) >= maks_goyang:
            break
    cap.release()
    return out


def main():
    os.makedirs(HASIL, exist_ok=True)
    perpindahan = [2, 5, 10, 15, 20, 25, 30, 35, 40, 41.7, 45, 50, 60, 80]
    sint = uji_sintetis(perpindahan)
    vid = uji_video(
        os.path.join(ROOT, "annotasi", "pose_series_03.csv"),
        os.path.join(ROOT, "annotasi", "dataset01", "clips", "series_03.mp4"),
    )

    # titik saturasi: perpindahan terbesar yang masih "benar"
    saturasi = {}
    for v in VARIAN:
        rows = [r for r in sint if r["varian"] == v and r["estimasi_px"] is not None]
        benar = [r["perpindahan_px"] for r in rows if r["benar"]]
        gagal = sorted({r["perpindahan_px"] for r in rows if not r["benar"]})
        saturasi[v] = {
            "perpindahan_maks_benar_px": max(benar) if benar else None,
            "perpindahan_pertama_gagal_px": gagal[0] if gagal else None,
            "n_uji": len(rows),
            "n_benar": len(benar),
        }

    # rasio under-report pada perpindahan > 30 px
    besar = [r for r in sint if r["perpindahan_px"] > 30 and r["rasio"] is not None]
    rasio_besar = {}
    for v in VARIAN:
        rr = [r["rasio"] for r in besar if r["varian"] == v]
        rasio_besar[v] = {
            "median_rasio_estimasi_per_sebenarnya": round(float(np.median(rr)), 3) if rr else None,
            "min": round(min(rr), 3) if rr else None,
            "max": round(max(rr), 3) if rr else None,
            "n": len(rr),
        }

    doc = {
        "pertanyaan": "pada perpindahan berapa LK berhenti benar, dan apakah piramida memperbaikinya",
        "parameter_uji": VARIAN,
        "periode_cari": {k: list(v) if hasattr(v, "__iter__") else v for k, v in []},
        "saturasi_sintetis": saturasi,
        "under_report_perpindahan_gt30px": rasio_besar,
        "catatan_metode": [
            "Uji sintetis: patch bertekstur digeser dengan warpAffine sebesar d px "
            "yang diketahui, LK melacak 40 sudut. Galat = estimasi - d.",
            "Uji video: patch 30x30 di pergelangan kanan, acuan perpindahan = "
            "selisih koordinat pose MediaPipe. Pose BUKAN kebenaran mutlak "
            "(validator siluet Stage 3 menemukan 15.2% titik spike di luar siluet), "
            "jadi uji video hanya menunjukkan kesesuaian, bukan galat sebenarnya.",
            f"OpenCV {cv2.__version__}.",
        ],
    }
    with open(os.path.join(HASIL, "E4_optical_flow.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)

    kolom = ["uji", "varian", "arah", "frame", "perpindahan_px", "estimasi_px",
             "galat_px", "rasio", "n_titik", "benar"]
    kolom += [f"est_{v}" for v in VARIAN]
    with open(os.path.join(HASIL, "E4_optical_flow.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom, extrasaction="ignore")
        w.writeheader()
        for r in sint + vid:
            w.writerow(r)

    print(f"{'varian':24s}{'maks benar(px)':>16s}{'gagal mulai(px)':>17s}{'rasio >30px':>13s}")
    for v in VARIAN:
        s = saturasi[v]
        rb = rasio_besar[v]["median_rasio_estimasi_per_sebenarnya"]
        print(f"{v:24s}{str(s['perpindahan_maks_benar_px']):>16s}"
              f"{str(s['perpindahan_pertama_gagal_px']):>17s}{str(rb):>13s}")
    print(f"\nsintetis: {len(sint)} baris, video: {len(vid)} baris")
    print(f"hasil: {HASIL}")


if __name__ == "__main__":
    main()
