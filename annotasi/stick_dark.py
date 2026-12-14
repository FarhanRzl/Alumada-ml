"""Deteksi tongkat lewat segmentasi intensitas, bukan Hough.

Kenapa bukan Hough: tongkat di footage ini hitam pekat, tipis (~10 px), dan
berlatar aspal yang juga gelap. Yang lebih panjang dan lebih kontras di ROI
justru tiang lampu, tiang bendera, dan garis bangunan. Tiga iterasi Hough
(versi awal, hukuman tepi ROI, perpanjangan berbasis gradien) semuanya
melaporkan garis latar sebagai tongkat -- terbukti lewat uji visual.

Yang justru terbukti kuat: tongkat adalah benda GELAP PEKAT yang menempel di
tangan. Di ROI 240x240 sekitar pergelangan, 16-18% piksel berintensitas < 60,
dan itu stabil antar frame. Jadi pendekatannya:

  1. ambang gelap adaptif di ROI
  2. komponen terhubung yang menyentuh titik pergelangan
  3. sumbu utama komponen (PCA) = arah tongkat
  4. ujung A/B = titik terjauh komponen proyeksi pada sumbu itu

Tidak ada pencarian garis, tidak ada skor panjang, tidak ada pilihan kandidat.
Satu komponen, satu sumbu.
"""

from __future__ import annotations

import math

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def muat_pose(csv_path: str) -> dict[int, dict]:
    """Baca CSV pose keluaran `extract_clip_pose`, indeks per nomor frame.

    Nama kolom mengikuti `schema.BODY_POINTS`: `left_wrist_x`, bukan `wrist_l_x`.
    """
    import csv

    def kolom(row: dict, prefix: str) -> tuple[float, float, float] | None:
        try:
            return (float(row[f"{prefix}_x"]), float(row[f"{prefix}_y"]),
                    float(row[f"{prefix}_v"]))
        except (KeyError, TypeError, ValueError):
            return None

    out: dict[int, dict] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                fr = int(row["frame"])
            except (KeyError, TypeError, ValueError):
                continue
            lw, rw = kolom(row, "left_wrist"), kolom(row, "right_wrist")
            if lw is None or rw is None:
                continue
            out[fr] = {
                "lw": lw, "rw": rw,
                "le": kolom(row, "left_elbow"), "re": kolom(row, "right_elbow"),
                "ls": kolom(row, "left_shoulder"), "rs": kolom(row, "right_shoulder"),
            }
    return out


def pilih_tangan(p: dict, sisi: str = "auto") -> tuple[float, float, float]:
    """Pilih pergelangan mana yang memegang tongkat.

    `auto` memakai pergelangan dengan visibility tertinggi. Ini kasar, tapi
    cukup: pada footage ini tangan yang memegang tongkat selalu terlihat
    sepenuhnya, sedangkan tangan lain sering terpotong badan.
    """
    lw, rw = p["lw"], p["rw"]
    if sisi == "left":
        return lw
    if sisi == "right":
        return rw
    return lw if lw[2] >= rw[2] else rw


def _komponen_di_tangan(mask: np.ndarray, cx: int, cy: int) -> np.ndarray | None:
    """Komponen terhubung yang menyentuh (cx, cy), atau yang terdekat ke situ."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None

    # buang komponen kecil (derau) dan yang terlalu besar (dinding/bayangan)
    H, W = mask.shape
    luas_total = H * W
    kandidat = []
    for i in range(1, n):
        luas = stat[i, cv2.CC_STAT_AREA]
        if luas < luas_total * 0.004 or luas > luas_total * 0.55:
            continue
        kandidat.append(i)
    if not kandidat:
        return None

    # utamakan yang benar-benar memuat titik pergelangan
    if 0 <= cy < H and 0 <= cx < W:
        label_tangan = lab[cy, cx]
        if label_tangan in kandidat:
            return lab == label_tangan

    # kalau tidak ada, ambil yang titik terdekatnya paling dekat ke pergelangan
    terbaik, jarak_terbaik = None, 1e9
    ys, xs = np.nonzero(mask)
    for i in kandidat:
        ys_i = ys[lab[ys, xs] == i]
        xs_i = xs[lab[ys, xs] == i]
        if ys_i.size == 0:
            continue
        d = float(np.hypot(xs_i - cx, ys_i - cy).min())
        if d < jarak_terbaik:
            terbaik, jarak_terbaik = i, d
    if terbaik is None or jarak_terbaik > 45:
        return None
    return lab == terbaik


def deteksi_frame(img: np.ndarray, px: float, py: float,
                  radius: int = 130, ambang_gelap: int = 70,
                  sudut_acuan: float | None = None) -> dict | None:
    """Deteksi tongkat: komponen gelap yang menempel di pergelangan (px, py)."""
    if cv2 is None:
        raise RuntimeError("opencv tidak tersedia; pip install opencv-python-headless")

    fh, fw = img.shape[:2]
    x0, y0 = max(0, int(px) - radius), max(0, int(py) - radius)
    x1, y1 = min(fw, int(px) + radius), min(fh, int(py) + radius)
    if x1 - x0 < 60 or y1 - y0 < 60:
        return None

    crop = img[y0:y1, x0:x1]
    abu = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    abu = cv2.GaussianBlur(abu, (5, 5), 0)

    # Ambang gelap. JANGAN pakai persentil ROI: pada footage ini persentil 12
    # jatuh di 19, dan ambang 28 membuat tongkat menyatu dengan lengan serta
    # bayangan menjadi satu gumpalan (elongasi 1.1, terdeteksi sebagai bulat).
    # Tongkat berintensitas ~10-40, aspal ~100-150, seragam lengan ~120-180,
    # jadi ambang tetap di 65 memisahkan tongkat dari lengan.
    mask = (abu < ambang_gelap).astype(np.uint8)

    # tutup celah akibat pantulan, buang bintik
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    cx, cy = int(px) - x0, int(py) - y0
    komp = _komponen_di_tangan(mask, cx, cy)
    if komp is None:
        return None

    ys, xs = np.nonzero(komp)
    if xs.size < 60:
        return None

    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(axis=0)
    # PCA: arah sumbu utama komponen
    u, s, vt = np.linalg.svd(pts - mean, full_matrices=False)
    arah = vt[0]
    L2, L1 = s[0], s[1]
    if L1 <= 0:
        return None
    rasio = float(L2 / max(L1, 1e-6))
    # tongkat itu memanjang; komponen hampir bulat berarti bukan tongkat
    if rasio < 2.0:
        return None

    # proyeksi semua piksel komponen ke sumbu utama
    proj = (pts - mean) @ arah
    i_min, i_max = int(np.argmin(proj)), int(np.argmax(proj))
    ujung_a = pts[i_min] + np.array([x0, y0])
    ujung_b = pts[i_max] + np.array([x0, y0])

    ax, ay = float(ujung_a[0]), float(ujung_a[1])
    bx, by = float(ujung_b[0]), float(ujung_b[1])
    L = math.hypot(bx - ax, by - ay)
    sudut = math.degrees(math.atan2(by - ay, bx - ax)) % 180.0

    # arah konsisten antar frame: kalau acuan membuat selisih > 90 derajat,
    # balik urutan ujung supaya sudutnya dekat acuan
    if sudut_acuan is not None:
        d1 = abs(sudut - sudut_acuan) % 180.0
        d1 = min(d1, 180 - d1)
        sudut_balik = (sudut + 180.0) % 180.0
        d2 = abs(sudut_balik - sudut_acuan) % 180.0
        d2 = min(d2, 180 - d2)
        if d2 < d1:
            ax, ay, bx, by = bx, by, ax, ay
            sudut = sudut_balik

    return {
        "a": (ax, ay), "b": (bx, by),
        "length_px": L, "angle_deg": sudut,
        "roi": (x0, y0, x1, y1),
        "luas_komponen": int(xs.size),
        "elongasi": rasio,
        "thr": ambang_gelap,
    }


def jalan(frames_dir: str, pose: dict[int, dict], sisi: str = "auto",
          radius: int = 130, lacak: bool = True) -> dict:
    """Deteksi semua frame. `lacak` hanya membalik urutan ujung antar frame."""
    import glob
    import os

    berkas = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    hasil, gagal_pose, gagal_deteksi = [], 0, 0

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
            if d is None:
                gagal_deteksi += 1
                continue
            d["clip"], d["frame"], d["wrist_vis"] = klip, fr, vis
            acuan = d["angle_deg"]
            hasil.append(d)

    return {"hasil": hasil, "gagal_pose": gagal_pose,
            "gagal_deteksi": gagal_deteksi, "total_berkas": len(berkas)}
