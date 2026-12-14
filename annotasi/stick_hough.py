#!/usr/bin/env python3
"""Prototipe deteksi tongkat tanpa ML: ROI pergelangan tangan + segmen garis.

Ide: tongkat selalu dipegang tangan, jadi MediaPipe Pose (yang sudah ada, tanpa
anotasi) mempersempit pencarian garis secara drastis. Di ROI kecil sekitar
pergelangan, Hough/RANSAC menjadi andal dan murah.

Alur:
    1. ambil titik pergelangan dari CSV pose
    2. bikin ROI di sekitar pergelangan (gabungan dua tangan)
    3. Canny -> HoughLinesP -> kandidat segmen
    4. pilih segmen terbaik: panjang x kelurusan, dan konsisten antar frame
    5. perpanjang segmen sampai tepi ROI -> dua ujung A/B

Yang diukur: berapa persen frame berhasil, dan seberapa stabil sudutnya.
"""

from __future__ import annotations

import csv
import glob
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# 1. Muat pose
# --------------------------------------------------------------------------- #

def muat_pose(path_csv: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    with open(path_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("pose_detected") not in ("True", "true", "1"):
                continue
            try:
                out[int(r["frame"])] = {
                    "lw": (float(r["left_wrist_x"]), float(r["left_wrist_y"]),
                           float(r["left_wrist_v"])),
                    "rw": (float(r["right_wrist_x"]), float(r["right_wrist_y"]),
                           float(r["right_wrist_v"])),
                    "le": (float(r["left_elbow_x"]), float(r["left_elbow_y"]),
                           float(r["left_elbow_v"])),
                    "re": (float(r["right_elbow_x"]), float(r["right_elbow_y"]),
                           float(r["right_elbow_v"])),
                    "wh": (int(float(r["frame_w"])), int(float(r["frame_h"]))),
                }
            except (KeyError, TypeError, ValueError):
                continue
    return out


def pilih_tangan(p: dict, sisi: str = "auto") -> tuple[float, float, float]:
    """Titik pergelangan yang dipakai. 'auto' = visibility tertinggi."""
    lw, rw = p["lw"], p["rw"]
    if sisi == "kiri":
        return lw
    if sisi == "kanan":
        return rw
    return lw if lw[2] >= rw[2] else rw


# --------------------------------------------------------------------------- #
# 2. ROI
# --------------------------------------------------------------------------- #

def roi_dari_tangan(px: float, py: float, fw: int, fh: int,
                    radius: float) -> tuple[int, int, int, int]:
    x0 = int(max(0, px - radius))
    y0 = int(max(0, py - radius))
    x1 = int(min(fw, px + radius))
    y1 = int(min(fh, py + radius))
    return x0, y0, x1, y1


# --------------------------------------------------------------------------- #
# 3. Kandidat segmen
# --------------------------------------------------------------------------- #

def kandidat_segmen(abu: np.ndarray, min_len: float) -> list[tuple]:
    tepi = cv2.Canny(abu, 50, 150, apertureSize=3)
    tepi = cv2.dilate(tepi, np.ones((3, 3), np.uint8), iterations=1)
    garis = cv2.HoughLinesP(tepi, 1, np.pi / 180, threshold=25,
                            minLineLength=int(min_len), maxLineGap=8)
    out = []
    if garis is None:
        return out
    # OpenCV 4 mengembalikan (N,1,4), OpenCV 5 mengembalikan (N,4). Ratakan
    # ke (N,4) supaya kode sama untuk keduanya.
    g_arr = np.asarray(garis).reshape(-1, 4)
    for g in g_arr:
        x1, y1, x2, y2 = (float(v) for v in g)
        L = math.hypot(x2 - x1, y2 - y1)
        if L >= min_len:
            out.append((x1, y1, x2, y2, L))
    return out


def skor_segmen(seg: tuple, abu: np.ndarray, konektivitas: float = 0.0) -> float:
    """Nilai kandidat segmen. Tinggi = kemungkinan tongkat.

    Tiga komponen, dan alasan masing-masing:

    1. kontras tepi sepanjang garis
       Tongkat punya tepi nyata. Gradien diukur pada titik-titik di garis.

    2. hukuman menyentuh tepi ROI
       Ini yang paling penting dan sebelumnya tidak ada. Garis latar (marka
       parkir, garis aspal, tepi bangunan) memotong SELURUH crop, jadi ujungnya
       menempel tepi ROI. Tongkat berhenti di dalam crop. Tanpa hukuman ini,
       skor berbobot panjang selalu memilih garis latar -- terbukti salah pada
       uji visual: tongkat vertikal dilaporkan 179 derajat.

    3. konektivitas (fraksi piksel tepi di sepanjang garis)
       Tongkat memberi tepi menerus; bayangan dan tepi kabur memberi celah.
    """
    x1, y1, x2, y2, L = seg
    H, W = abu.shape[:2]

    n = max(int(L / 4), 8)
    ts = np.linspace(0.05, 0.95, n)
    xs = np.clip((x1 + (x2 - x1) * ts).round().astype(int), 0, W - 1)
    ys = np.clip((y1 + (y2 - y1) * ts).round().astype(int), 0, H - 1)

    gx = cv2.Sobel(abu, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(abu, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx[ys, xs], gy[ys, xs])
    kuat = float((mag > np.percentile(mag, 60)).mean()) if mag.size else 0.0

    # 2. hukuman tepi ROI: 0 px dari tepi = hukuman penuh, > 12 px = bebas
    tepi = 12.0
    def dekat_tepi(x: float, y: float) -> float:
        d = min(x, W - 1 - x, y, H - 1 - y)
        return max(0.0, 1.0 - d / tepi)

    hukuman = max(dekat_tepi(x1, y1), dekat_tepi(x2, y2))
    faktor_tepi = 1.0 - 0.85 * hukuman

    return L * (0.35 + 0.65 * kuat) * faktor_tepi * (1.0 + 0.5 * konektivitas)


# --------------------------------------------------------------------------- #
# 4. Perpanjang menjadi dua ujung
# --------------------------------------------------------------------------- #

def perpanjang(seg: tuple, roi_wh: tuple[int, int], abu: np.ndarray | None = None,
               max_ratio: float = 4.0) -> tuple[float, float, float, float]:
    """Perpanjang segmen sampai tepi ROI, dengan batas rasio panjang.

    Dua pengaman:
    - `max_ratio` : tanpa ini, satu garis latar memanjang menutupi seluruh ROI
                    dan panjang tongkat menjadi tak masuk akal.
    - `abu`       : kalau diberikan, perpanjangan berhenti begitu gradien di
                    sepanjang arah garis hilang. Tongkat berakhir di ujungnya;
                    marka parkir berlanjut. Berhenti di penurunan gradien lebih
                    benar daripada selalu mentok ke tepi ROI.
    """
    x1, y1, x2, y2, L = seg
    W, H = roi_wh
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = (x2 - x1) / L, (y2 - y1) / L

    def sisa(kx: float, ky: float) -> float:
        """Jarak sampai tepi ROI dari titik tengah, sepanjang arah (kx,ky)."""
        t = []
        if abs(kx) > 1e-9:
            t += [(-cx) / kx, (W - 1 - cx) / kx]
        if abs(ky) > 1e-9:
            t += [(-cy) / ky, (H - 1 - cy) / ky]
        t = [v for v in t if v > 0]
        return min(t) if t else 0.0

    # ambang gradien: sepersepuluh dari median gradien di sepanjang segmen asli
    ambang = None
    if abu is not None:
        n = max(int(L / 3), 8)
        ts = np.linspace(0.1, 0.9, n)
        xs = np.clip((x1 + (x2 - x1) * ts).round().astype(int), 0, W - 1)
        ys = np.clip((y1 + (y2 - y1) * ts).round().astype(int), 0, H - 1)
        gx = cv2.Sobel(abu, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(abu, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx[ys, xs], gy[ys, xs])
        if mag.size:
            ambang = max(float(np.median(mag)) * 0.15, 5.0)

    def maju(kx: float, ky: float, batas: float) -> float:
        if ambang is None or abu is None:
            return batas
        gx = cv2.Sobel(abu, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(abu, cv2.CV_32F, 0, 1, ksize=3)
        langkah = 3.0
        d = L / 2
        while d < batas:
            x = int(round(cx + kx * d))
            y = int(round(cy + ky * d))
            if not (0 <= x < W and 0 <= y < H):
                break
            # cari gradien maksimum pada jendela tegak lurus 5 px: tongkat
            # miring sedikit antar seksi, jadi satu titik bisa meleset
            nilai = 0.0
            for o in (-4, -2, 0, 2, 4):
                xx = int(round(x - ky * o))
                yy = int(round(y + kx * o))
                if 0 <= xx < W and 0 <= yy < H:
                    nilai = max(nilai, float(math.hypot(gx[yy, xx], gy[yy, xx])))
            if nilai < ambang:
                return d
            d += langkah
        return min(d, batas)

    batas = L * max_ratio / 2
    a = maju(-dx, -dy, min(sisa(-dx, -dy), batas))
    b = maju(dx, dy, min(sisa(dx, dy), batas))
    return cx - dx * a, cy - dy * a, cx + dx * b, cy + dy * b


# --------------------------------------------------------------------------- #
# 5. Sudut
# --------------------------------------------------------------------------- #

def sudut_deg(ax, ay, bx, by) -> float:
    """Sudut dalam derajat, 0..180, dari sumbu +x. Urutan-INDEPENDEN.

    Sengaja dibuat simetris: tanpa anotasi manual, tidak ada cara mengetahui
    mana ujung A yang benar. Sudut yang berbeda 180 derajat secara fisika
    adalah tongkat yang sama, jadi keduanya harus memberi angka yang sama.
    """
    d = math.degrees(math.atan2(by - ay, bx - ax)) % 180.0
    return d


# --------------------------------------------------------------------------- #
# 6. Deteksi satu frame
# --------------------------------------------------------------------------- #

def deteksi_frame(img: np.ndarray, px: float, py: float,
                  radius: float = 220.0, min_len_frac: float = 0.25,
                  sudut_acuan: float | None = None,
                  bobot_acuan: float = 2.0) -> dict | None:
    """Deteksi tongkat di sekitar pergelangan (px, py).

    `sudut_acuan` = sudut frame sebelumnya. Kalau diisi, pemilihan kandidat
    diberi hukuman proporsional pada selisih sudut. Tanpa ini, dua frame
    bertetangga bisa memilih garis berbeda yang sama-sama "panjang dan lurus"
    (mis. tepi tongkat vs garis lapangan), dan sudut melompat meski keduanya
    terlihat benar secara lokal.
    """
    fh, fw = img.shape[:2]
    x0, y0, x1, y1 = roi_dari_tangan(px, py, fw, fh, radius)
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None

    crop = img[y0:y1, x0:x1]
    abu = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    abu = cv2.GaussianBlur(abu, (5, 5), 0)

    H, W = crop.shape[:2]
    min_len = max(W, H) * min_len_frac
    kandidat = kandidat_segmen(abu, min_len)
    if not kandidat:
        return None

    def nilai(s: tuple) -> float:
        dasar = skor_segmen(s, abu)
        if sudut_acuan is None:
            return dasar
        cx, cy = (s[0] + s[2]) / 2 + x0, (s[1] + s[3]) / 2 + y0
        d = sudut_deg(s[0] + x0, s[1] + y0, s[2] + x0, s[3] + y0)
        selisih = abs(d - sudut_acuan) % 180.0
        selisih = min(selisih, 180 - selisih)
        # hukuman: makin jauh dari acuan makin turun, pada 90 derajat jadi 0
        return dasar * max(0.0, 1.0 - (selisih / 90.0) ** 1.5) * bobot_acuan

    terbaik = max(kandidat, key=nilai)
    ax, ay, bx, by = perpanjang(terbaik, (W, H), abu)

    # kembali ke koordinat frame penuh
    ax, ay, bx, by = ax + x0, ay + y0, bx + x0, by + y0
    L = math.hypot(bx - ax, by - ay)
    sudut = sudut_deg(ax, ay, bx, by)

    # Kalau ada acuan dan hasil akhir masih jauh melampaui toleransi, jangan
    # paksa: lebih baik tandai sebagai gagal daripada menyuntik derau ke fitur.
    if sudut_acuan is not None:
        sel = abs(sudut - sudut_acuan) % 180.0
        sel = min(sel, 180 - sel)
        if sel > 25.0:
            return None

    return {
        "a": (ax, ay), "b": (bx, by), "length_px": L,
        "angle_deg": sudut,
        "roi": (x0, y0, x1, y1), "n_kandidat": len(kandidat),
        "skor": skor_segmen(terbaik, abu),
    }


# --------------------------------------------------------------------------- #
# 7. Jalan atas semua frame
# --------------------------------------------------------------------------- #

def jalan(frames_dir: str, pose: dict[int, dict], sisi: str, radius: float,
          lacak: bool = True, toleransi: float = 25.0) -> dict:
    """Deteksi semua frame, dengan pelacakan sudut sekuensial per klip.

    Pelacakan itu wajib: tanpa acuan dari frame sebelumnya, detektor memilih
    ulang dari nol di setiap frame dan bisa berpindah antara tepi tongkat dan
    garis lapangan yang sama-sama panjang+lurus. Sudutnya lalu melompat meski
    tiap frame "benar" secara lokal.
    """
    berkas = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    hasil, gagal_pose, gagal_deteksi = [], 0, 0

    # kelompokkan per klip supaya acuan tidak menyeberang antar klip
    per_klip: dict[str, list[tuple[int, str]]] = {}
    for b in berkas:
        nama = os.path.splitext(os.path.basename(b))[0]
        klip, fr_s = nama.rsplit("_f", 1)
        per_klip.setdefault(klip, []).append((int(fr_s), b))

    for klip in sorted(per_klip):
        acuan: float | None = None
        for fr, b in sorted(per_klip[klip]):
            p = pose.get(fr)
            if p is None:
                gagal_pose += 1
                continue
            px, py, vis = pilih_tangan(p, sisi)
            if vis <= 0.1:
                gagal_pose += 1
                continue

            img = cv2.imread(b)
            if img is None:
                gagal_deteksi += 1
                continue

            d = deteksi_frame(img, px, py, radius=radius,
                              sudut_acuan=acuan if lacak else None)
            # Kalau gagal dengan acuan, coba sekali tanpa acuan (re-akuisisi).
            # Tanpa ini, satu frame gagal membuat rantai pelacakan mati total.
            if d is None and acuan is not None:
                d = deteksi_frame(img, px, py, radius=radius, sudut_acuan=None)
            if d is None:
                gagal_deteksi += 1
                continue

            d["clip"], d["frame"] = klip, fr
            d["wrist_vis"] = vis
            acuan = d["angle_deg"]
            hasil.append(d)

    return {"hasil": hasil, "gagal_pose": gagal_pose,
            "gagal_deteksi": gagal_deteksi, "total_berkas": len(berkas)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=os.path.join(HERE, "frames_for_annotation"))
    ap.add_argument("--pose-dir", default=HERE)
    ap.add_argument("--sisi", default="auto", choices=["auto", "kiri", "kanan"])
    ap.add_argument("--radius", type=float, default=220.0)
    ap.add_argument("--konsistensi", type=float, default=None)
    a = ap.parse_args()

    semua = {}
    for c in sorted(glob.glob(os.path.join(a.pose_dir, "pose_series_*.csv"))):
        semua.update(muat_pose(c))
    print(f"pose dimuat: {len(semua)} frame")

    r = jalan(a.frames, semua, a.sisi, a.radius, a.konsistensi)
    n = r["total_berkas"]
    print(f"\nberkas         : {n}")
    print(f"berhasil deteksi: {len(r['hasil'])} ({len(r['hasil'])/max(n,1):.1%})")
    print(f"gagal pose     : {r['gagal_pose']}")
    print(f"gagal deteksi  : {r['gagal_deteksi']}")

    if r["hasil"]:
        ang = [h["angle_deg"] for h in r["hasil"]]
        ln = [h["length_px"] for h in r["hasil"]]
        print(f"\nsudut   : median {np.median(ang):.1f}  IQR "
              f"{np.percentile(ang,25):.1f}-{np.percentile(ang,75):.1f}")
        print(f"panjang : median {np.median(ln):.0f} px  "
              f"rentang {min(ln):.0f}-{max(ln):.0f}")

        per = {}
        for h in r["hasil"]:
            per.setdefault(h["clip"], []).append(h["angle_deg"])
        print("\nper klip (median sudut, n):")
        for k, v in sorted(per.items()):
            print(f"  {k}: {np.median(v):.1f} deg, n={len(v)}")
