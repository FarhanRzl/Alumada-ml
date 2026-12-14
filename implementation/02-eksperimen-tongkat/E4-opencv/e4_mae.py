#!/usr/bin/env python3
"""E4 — orientation MAE.

Ada dua hal berbeda yang sering dicampur, dan di sini dipisah tegas:

1. **MAE terhadap anotasi manual** (`--anotasi DIR`). Ini angka yang diminta
   gerbang E4: |sudut_estimasi - sudut_anotasi| pada frame yang cocok. Butuh
   berkas anotasi sesuai `DATASET-ANOTASI.md`. Bila belum ada, skrip ini
   TIDAK mengarang angka — ia melaporkan `tersedia: false` beserta jumlah
   berkas yang diharapkan.

2. **MAE injeksi sintetis** (`--sintetis`). Tongkat buatan digambar pada sudut
   yang diketahui, di atas tiga latar dan empat tingkat degradasi. Ini mengukur
   galat estimator pada kondisi yang sudutnya PASTI. Namanya sengaja bukan
   "orientation MAE footage": ia menjawab "seberapa tepat estimator bila
   tongkatnya jelas", bukan "seberapa tepat pada rekaman asli".

Tanpa pemisahan ini, angka sintetis akan dikutip sebagai validitas pada footage
nyata — kesalahan yang sudah terjadi di proyek ini dengan akurasi 0.765.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "annotasi"))
import stick_dark     # noqa: E402
import stick_hough    # noqa: E402

HASIL = os.path.join(HERE, "hasil")
SUDUT_UJI = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]


def selisih_sudut(a, b):
    """Selisih dua sudut 0..180, simetris (tongkat tidak punya arah)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


# ------------------------------------------------------------------------- #
# 1. dari anotasi manual
# ------------------------------------------------------------------------- #
def mae_anotasi(dir_anotasi, maks_klip=5):
    berkas = sorted(glob.glob(os.path.join(dir_anotasi, "*.json")))
    out = {"tersedia": False, "n_klip_ditemukan": len(berkas),
           "n_klip_diminta": maks_klip, "detail": []}
    if not berkas:
        out["alasan"] = (
            "tidak ada berkas anotasi sudut di " + os.path.relpath(dir_anotasi, ROOT) +
            "; gerbang E4 mensyaratkan >= 5 klip. Angka MAE footage nyata "
            "TIDAK diisi karena tidak boleh ditaksir."
        )
        return out
    for b in berkas[:maks_klip]:
        try:
            d = json.load(open(b, encoding="utf-8"))
        except Exception as exc:
            out["detail"].append({"berkas": os.path.basename(b), "galat": str(exc)})
            continue
        bars = [f for f in d.get("frames", [])
                if f.get("tip_blade") and f.get("grip_end")
                and f.get("terlihat", {}).get("tip_blade", True)]
        if not bars:
            continue
        sudut_ref = []
        for f in bars:
            (ax, ay), (bx, by) = f["grip_end"], f["tip_blade"]
            # arah grip -> tip, sesuai DATASET-ANOTASI.md
            sudut_ref.append(math.degrees(math.atan2(-(by - ay), bx - ax)) % 180.0)
        out["detail"].append({"berkas": os.path.basename(b), "n_frame": len(bars),
                              "sudut_ref_median": round(float(np.median(sudut_ref)), 2)})
    out["tersedia"] = len(out["detail"]) >= 1
    out["catatan"] = ("MAE hanya bisa dihitung setelah per-frame estimasi di-join "
                      "dengan anotasi; lihat fungsi `mae_gabung`.")
    return out


# ------------------------------------------------------------------------- #
# 2. injeksi sintetis
# ------------------------------------------------------------------------- #
def latar(n=260, jenis="aspal"):
    if jenis == "aspal":
        img = np.full((n, n), 120, np.uint8)
        img = cv2.add(img, np.random.default_rng(1).integers(-8, 8, (n, n), dtype=np.int16).astype(np.uint8))
    elif jenis == "dinding":
        img = np.full((n, n), 175, np.uint8)
    else:  # keramik bergaris
        img = np.full((n, n), 150, np.uint8)
        for i in range(0, n, 26):
            cv2.line(img, (0, i), (n, i), 90, 2)
            cv2.line(img, (i, 0), (i, n), 90, 2)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def gambar_tongkat(img, sudut, cx=None, cy=None, panjang=300, tebal=9, nilai=35):
    """Gambar tongkat pada sudut tertentu; sudut 0 = horizontal (+x)."""
    h, w = img.shape[:2]
    cx = w // 2 if cx is None else cx
    cy = h // 2 if cy is None else cy
    r = math.radians(sudut)
    dx, dy = math.cos(r) * panjang / 2, -math.sin(r) * panjang / 2
    p1 = (int(cx - dx), int(cy - dy))
    p2 = (int(cx + dx), int(cy + dy))
    out = img.copy()
    cv2.line(out, p1, p2, (nilai, nilai, nilai), tebal, cv2.LINE_AA)
    # Sudut acuan dihitung dari koordinat CITRA (y ke bawah), bukan dari `sudut`
    # yang dipakai menggambar. Detektor melaporkan atan2(dy_citra, dx_citra) % 180;
    # memakai `sudut` langsung akan menghasilkan galat palsu sebesar 2*sudut
    # karena y citra terbalik. Tongkat 45 derajat akan dilaporkan "salah 45".
    sudut_citra = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
    return out, (cx - dx * 0.35, cy - dy * 0.35), sudut_citra


def blur_gerak(img, panjang=15, sudut=30):
    k = np.zeros((panjang, panjang), np.float32)
    k[panjang // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((panjang / 2 - 0.5, panjang / 2 - 0.5), sudut, 1.0)
    k = cv2.warpAffine(k, M, (panjang, panjang))
    k /= k.sum()
    return cv2.filter2D(img, -1, k)


def jitter(img, sigma):
    n = np.random.default_rng(7).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


DEGRADASI = {
    "bersih": lambda im: im,
    "noise_s10": lambda im: jitter(im, 10),
    "blur_gerak_11": lambda im: blur_gerak(im, 11, 25),
    "blur_gerak_21": lambda im: blur_gerak(im, 21, 25),
}


def uji_sintetis():
    baris = []
    for nama_latar in ("aspal", "dinding", "keramik"):
        dasar = latar(jenis=nama_latar)
        for sudut in SUDUT_UJI:
            img0, (px, py), sudut_ref = gambar_tongkat(dasar, sudut)
            for nama_deg, fn in DEGRADASI.items():
                img = fn(img0)
                h = stick_hough.deteksi_frame(img, px, py, radius=200)
                d = stick_dark.deteksi_frame(img, px, py, radius=140)
                baris.append(dict(
                    latar=nama_latar, sudut_gambar=sudut, sudut_ref=round(sudut_ref, 2),
                    degradasi=nama_deg,
                    hough_ok=int(h is not None),
                    hough_sudut=None if h is None else round(h["angle_deg"], 2),
                    hough_galat=None if h is None else round(selisih_sudut(h["angle_deg"], sudut_ref), 2),
                    dark_ok=int(d is not None),
                    dark_sudut=None if d is None else round(d["angle_deg"], 2),
                    dark_galat=None if d is None else round(selisih_sudut(d["angle_deg"], sudut_ref), 2),
                ))
    return baris


def ringkas_sintetis(baris):
    out = {}
    for m in ("hough", "dark"):
        per_deg = {}
        for r in baris:
            if r[f"{m}_galat"] is not None:
                per_deg.setdefault(r["degradasi"], []).append(r[f"{m}_galat"])
        out[m] = {
            d: {"MAE_deg": round(float(np.mean(v)), 2),
                "p90_deg": round(float(np.percentile(v, 90)), 2),
                "maks_deg": round(max(v), 2),
                "n": len(v),
                "n_gagal": sum(1 for r in baris if r["degradasi"] == d and not r[f"{m}_ok"])}
            for d, v in per_deg.items()
        }
    return out


# ------------------------------------------------------------------------- #
# 3. kestabilan sudut pada footage nyata (bukan MAE)
# ------------------------------------------------------------------------- #
def kestabilan_per_frame(csv_per_frame, kolom="hough_angle"):
    """Sebaran sudut antar frame bertetangga. Ini konsistensi, bukan akurasi:
    estimator bisa sangat stabil dan tetap salah 20 derajat."""
    if not os.path.exists(csv_per_frame):
        return None
    rows = list(csv.DictReader(open(csv_per_frame, newline="")))
    per_klip = {}
    for r in rows:
        v = r.get(kolom) or ""
        if v == "":
            continue
        per_klip.setdefault(r["klip"], []).append((int(r["frame"]), float(v)))
    detail = {}
    for k, v in per_klip.items():
        v.sort()
        delta = [selisih_sudut(b[1], a[1]) for a, b in zip(v, v[1:]) if b[0] - a[0] <= 5]
        if not delta:
            continue
        detail[k] = {
            "n": len(v),
            "delta_median_deg": round(float(np.median(delta)), 2),
            "delta_p95_deg": round(float(np.percentile(delta, 95)), 2),
            "fraksi_lompat_gt15deg": round(float(np.mean([d > 15 for d in delta])), 4),
        }
    if not detail:
        return None
    return {"kolom": kolom,
            "delta_median_semua_klip": round(float(np.median(
                [d["delta_median_deg"] for d in detail.values()])), 2),
            "detail": detail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anotasi", default=os.path.join(ROOT, "anotasi", "anotasi-tongkat"))
    ap.add_argument("--per-frame", default=os.path.join(HASIL, "E4_per_frame.csv"))
    ap.add_argument("--out", default=HASIL)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    an = mae_anotasi(a.anotasi)
    sint = uji_sintetis()
    rs = ringkas_sintetis(sint)
    stab_h = kestabilan_per_frame(a.per_frame, "hough_angle")
    stab_d = kestabilan_per_frame(a.per_frame, "dark_angle")

    doc = {
        "MAE_anotasi_manual": an,
        "MAE_injeksi_sintetis": {
            "catatan": "sudut diketahui; mengukur galat estimator pada kasus bersih "
                       "dan terdegradasi. BUKAN MAE pada footage nyata.",
            "n_uji": len(sint), "ringkas": rs,
        },
        "kestabilan_footage_nyata": {
            "catatan": "konsistensi antar frame, bukan akurasi.",
            "hough": stab_h, "dark": stab_d,
        },
    }
    with open(os.path.join(a.out, "E4_orientation_mae.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)

    with open(os.path.join(a.out, "E4_orientation_mae.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sint[0].keys()))
        w.writeheader()
        w.writerows(sint)

    print("MAE anotasi manual:", "TERSEDIA" if an["tersedia"] else "BELUM ADA",
          f"({an['n_klip_ditemukan']} berkas)")
    if not an["tersedia"]:
        print("  ", an["alasan"])
    print(f"\n{'metode':8s}{'degradasi':16s}{'MAE':>8s}{'p90':>8s}{'maks':>8s}{'gagal':>7s}")
    for m, dd in rs.items():
        for d, v in dd.items():
            print(f"{m:8s}{d:16s}{v['MAE_deg']:>8.2f}{v['p90_deg']:>8.2f}"
                  f"{v['maks_deg']:>8.2f}{v['n_gagal']:>7d}")
    if stab_h:
        print(f"\nkestabilan Hough: delta median {stab_h['delta_median_semua_klip']} deg")
    if stab_d:
        print(f"kestabilan dark : delta median {stab_d['delta_median_semua_klip']} deg")


if __name__ == "__main__":
    main()
