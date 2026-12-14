#!/usr/bin/env python3
"""E4 — harness deteksi tongkat OpenCV: ukur per frame, kelompokkan per kondisi.

Tiga keputusan bentuk, dan alasannya:

1. **Kondisi diturunkan dari angka terukur, bukan dari label folder.** Kalau
   kondisi diberi label tangan ("klip ini blur"), hasil tidak bisa direproduksi
   dan tidak bisa diperiksa. Di sini setiap frame membawa kontras lokal, varian
   Laplacian, kerapatan tepi, jumlah kandidat Hough, jarak pergelangan ke tepi
   frame, dan jumlah orang. Ambang kondisinya ada di `AMBANG` dan ikut tercetak
   di laporan, jadi mengubah ambang terlihat sebagai perubahan hasil.

2. **Dua detektor menerima input yang identik.** Hough dan dark-stick diuji pada
   frame yang sama dengan ROI pergelangan yang sama; kalau ROI-nya beda,
   perbandingannya mengukur ROI, bukan detektor.

3. **ROI berasal dari MediaPipe, bukan anotasi.** Detektor ini dipakai di jalur
   yang tidak punya anotasi. Memberi ROI dari anotasi menghasilkan angka yang
   tidak mungkin dicapai di produksi.

Keluaran: E4_per_frame.csv (satu baris per frame tersampel) dan E4_<kondisi>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "annotasi"))

import stick_dark    # noqa: E402
import stick_hough   # noqa: E402

MODEL = os.path.expanduser("~/.cache/posecore/pose_landmarker_lite.task")
VIDEO_DIR = os.path.join(ROOT, "annotasi", "dataset03", "video")
HASIL = os.path.join(HERE, "hasil")

# --- ambang kondisi ------------------------------------------------------- #
AMBANG = {
    "kontras_rendah": 12.0,     # std intensitas ROI < ini -> tongkat/latar menyatu
    "blur_motion": 60.0,        # varian Laplacian ROI < ini -> tepi hilang
    "dekat_batas": 0.12,        # pergelangan < 12% sisi terpanjang dari tepi frame
    "latar_bertekstur": 18,     # >= 18 kandidat Hough di ROI -> banyak garis palsu
    "oklusi_panjang": 0.55,     # panjang < 55% median klip -> ujung tertutup
}

KOLOM = [
    "klip", "lokasi", "frame", "t", "ada_pose", "n_pose",
    "wrist_x", "wrist_y", "wrist_vis",
    "hough_ok", "hough_angle", "hough_len", "hough_kand",
    "dark_ok", "dark_angle", "dark_len", "dark_elong",
    "kontras_lokal", "blur_lap", "kerapatan_tepi", "n_kandidat_hough",
    "jarak_tepi_px", "jarak_tepi_rel", "roi_kepotong",
]


# ------------------------------------------------------------------------- #
# pose
# ------------------------------------------------------------------------- #
class PoseReader:
    """MediaPipe PoseLandmarker IMAGE mode, num_poses=2.

    IMAGE (bukan VIDEO) karena tiap frame diuji sendiri-sendiri: satu frame
    gagal tidak boleh mempengaruhi frame berikutnya, dan hasilnya harus sama
    kalau frame yang sama dijalankan ulang.
    """

    def __init__(self, n_poses: int = 2):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.lm = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=MODEL),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=n_poses,
                min_pose_detection_confidence=0.3,
                min_pose_presence_confidence=0.3,
            )
        )

    def baca(self, img):
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        orang = []
        for ps in res.pose_landmarks:
            lw, rw = ps[15], ps[16]
            orang.append(((lw.x * w, lw.y * h, lw.visibility),
                          (rw.x * w, rw.y * h, rw.visibility)))
        return len(orang), orang


def pilih_tangan(cand):
    """Pergelangan dengan visibility tertinggi — sama dengan `pilih_tangan`
    di kedua modul, supaya ROI-nya setara."""
    lw, rw = cand
    return lw if lw[2] >= rw[2] else rw


# ------------------------------------------------------------------------- #
# metrik ROI
# ------------------------------------------------------------------------- #
def metrik_roi(img, px, py, radius):
    fh, fw = img.shape[:2]
    # MediaPipe mengembalikan koordinat ternormalisasi yang bisa sedikit di luar
    # [0,1]; tanpa clip, jarak_tepi_rel menjadi negatif dan kondisi "dekat batas"
    # salah hitung. Nilai negatif yang terukur: -0.11.
    px = min(max(px, 0.0), fw - 1.0)
    py = min(max(py, 0.0), fh - 1.0)
    x0 = int(max(0, px - radius)); y0 = int(max(0, py - radius))
    x1 = int(min(fw, px + radius)); y1 = int(min(fh, py + radius))
    crop = img[y0:y1, x0:x1]
    if crop.shape[0] < 20 or crop.shape[1] < 20:
        return None
    abu = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    tepi = cv2.Canny(abu, 50, 150)
    garis = cv2.HoughLinesP(cv2.dilate(tepi, np.ones((3, 3), np.uint8)), 1, np.pi / 180,
                            threshold=25, minLineLength=int(max(crop.shape[:2]) * 0.25),
                            maxLineGap=8)
    return {
        "kontras_lokal": float(abu.std()),
        "blur_lap": float(cv2.Laplacian(abu, cv2.CV_64F).var()),
        "kerapatan_tepi": float((tepi > 0).mean()),
        "n_kandidat_hough": 0 if garis is None else int(np.asarray(garis).reshape(-1, 4).shape[0]),
        "jarak_tepi_px": float(min(px, fw - 1 - px, py, fh - 1 - py)),
        "jarak_tepi_rel": float(min(px, fw - 1 - px, py, fh - 1 - py) / max(fw, fh)),
        "roi_kepotong": int(x0 == 0 or y0 == 0 or x1 == fw or y1 == fh),
    }


# ------------------------------------------------------------------------- #
# satu klip
# ------------------------------------------------------------------------- #
def proses_klip(path, lokasi, pr, stride, r_hough, r_dark, maks_frame=None):
    cap = cv2.VideoCapture(path)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keluar, idx, diproses = [], 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            if maks_frame and diproses >= maks_frame:
                break
            diproses += 1
            n_pose, orang = pr.baca(img)
            baris = {"klip": os.path.splitext(os.path.basename(path))[0], "lokasi": lokasi,
                     "frame": idx, "t": round(idx / fps, 3) if fps else "",
                     "ada_pose": int(n_pose > 0), "n_pose": n_pose}
            if not orang:
                keluar.append(baris)
            else:
                px, py, vis = pilih_tangan(orang[0])
                m = metrik_roi(img, px, py, r_hough)
                h = stick_hough.deteksi_frame(img, px, py, radius=r_hough)
                d = stick_dark.deteksi_frame(img, px, py, radius=r_dark)
                baris.update({
                    "wrist_x": round(px, 1), "wrist_y": round(py, 1),
                    "wrist_vis": round(vis, 3),
                    "hough_ok": int(h is not None),
                    "hough_angle": None if h is None else round(h["angle_deg"], 2),
                    "hough_len": None if h is None else round(h["length_px"], 1),
                    "hough_kand": None if h is None else h["n_kandidat"],
                    "dark_ok": int(d is not None),
                    "dark_angle": None if d is None else round(d["angle_deg"], 2),
                    "dark_len": None if d is None else round(d["length_px"], 1),
                    "dark_elong": None if d is None else round(d["elongasi"], 2),
                })
                if m:
                    for k, v in m.items():
                        baris[k] = round(v, 4) if isinstance(v, float) else v
                keluar.append(baris)
        idx += 1
    cap.release()
    return dict(meta=dict(n_frame=n_total, fps=round(fps, 3), w=fw, h=fh), baris=keluar)


# ------------------------------------------------------------------------- #
# kondisi
# ------------------------------------------------------------------------- #
def tandai_kondisi(rows):
    """Beri tiap baris daftar kondisi yang terpenuhi. Satu frame bisa masuk
    lebih dari satu kondisi — itu disengaja: kejadian nyata bertumpuk, dan
    memaksa satu label per frame akan menyembunyikan tumpang tindihnya."""
    per_klip = {}
    for r in rows:
        if r.get("dark_len") is not None:
            per_klip.setdefault(r["klip"], []).append(r["dark_len"])
    median_panjang = {k: float(np.median(v)) for k, v in per_klip.items() if v}

    for r in rows:
        k = []
        if not r.get("ada_pose"):
            k.append("tanpa_pose")
        else:
            if r.get("kontras_lokal") is not None and r["kontras_lokal"] < AMBANG["kontras_rendah"]:
                k.append("kontras_rendah")
            if r.get("blur_lap") is not None and r["blur_lap"] < AMBANG["blur_motion"]:
                k.append("motion_blur")
            if r.get("jarak_tepi_rel") is not None and r["jarak_tepi_rel"] < AMBANG["dekat_batas"]:
                k.append("dekat_batas_frame")
            if r.get("n_kandidat_hough") is not None and r["n_kandidat_hough"] >= AMBANG["latar_bertekstur"]:
                k.append("latar_bertekstur")
            if r.get("n_pose", 0) >= 2:
                k.append("dua_orang")
            mp_ = median_panjang.get(r["klip"])
            if mp_ and r.get("dark_len") is not None and r["dark_len"] < AMBANG["oklusi_panjang"] * mp_:
                k.append("oklusi_tangan")
        r["kondisi"] = k
    return rows


KONDISI_WAJIB = ["kontras_rendah", "oklusi_tangan", "motion_blur",
                 "dekat_batas_frame", "dua_orang", "latar_bertekstur"]


def ringkas_kondisi(rows, nama, baris_kondisi):
    """Satu berkas JSON per kondisi: angka yang sama bentuknya untuk keenamnya."""
    sub = [r for r in rows if nama in r.get("kondisi", [])]
    berpose = [r for r in sub if r.get("ada_pose")]
    out = {
        "kondisi": nama,
        "definisi_ambang": {k: v for k, v in AMBANG.items()},
        "n_frame": len(sub),
        "n_frame_dengan_pose": len(berpose),
        "n_klip": len({r["klip"] for r in sub}),
        "metode": {},
    }
    for m in ("hough", "dark"):
        ok = [r for r in berpose if r.get(f"{m}_ok")]
        ang = [r[f"{m}_angle"] for r in ok if r.get(f"{m}_angle") is not None]
        ln = [r[f"{m}_len"] for r in ok if r.get(f"{m}_len") is not None]
        out["metode"][m] = {
            "recall_ada_tongkat": round(len(ok) / max(len(berpose), 1), 4),
            "fraksi_frame_hilang": round(1 - len(ok) / max(len(berpose), 1), 4),
            "n_deteksi": len(ok),
            "sudut_median_deg": round(float(np.median(ang)), 2) if ang else None,
            "sudut_iqr_deg": [round(float(np.percentile(ang, 25)), 2),
                              round(float(np.percentile(ang, 75)), 2)] if ang else None,
            "panjang_median_px": round(float(np.median(ln)), 1) if ln else None,
            "orientation_MAE_deg": None,
            "catatan_MAE": "butuh anotasi sudut manual; lihat e4_mae.py",
        }
    out["keterbatasan"] = keterbatasan(nama)
    return out


def keterbatasan(nama):
    """Ditulis per kondisi, bukan generik — keterbatasan yang tidak menyebut
    mekanisme kegagalannya tidak berguna untuk memutuskan E3."""
    return {
        "kontras_rendah": "Hough bergantung pada gradien Canny; bila std ROI < 12 "
                          "tongkat dan latar menghasilkan gradien setara, segmen "
                          "terpanjang dipilih tanpa dasar. Dark-stick lebih tahan "
                          "selama tongkat masih < 70 intensitas, tapi ambang itu "
                          "tetap mutlak sehingga klip yang lebih terang gagal total.",
        "oklusi_tangan": "Kedua metode memotong tongkat di titik pergelangan karena "
                         "ROI berpusat di sana. Bagian tongkat yang tertutup badan "
                         "hilang dari komponen/segmen, sehingga panjang terbaca "
                         "lebih pendek dan ujung B bergeser sepanjang oklusi.",
        "motion_blur": "Canny mendeteksi tepi tunggal yang lebih panjang pada "
                       "tongkat yang bergerak cepat; Hough lalu memberi sudut "
                       "searah gerak, bukan searah tongkat. Dark-stick menggabungkan "
                       "jejak blur dengan tongkat menjadi satu komponen, elongasi "
                       "turun, dan deteksi ditolak.",
        "dekat_batas_frame": "ROI terpotong tepi frame membuat perpanjangan segmen "
                             "berhenti di tepi citra, bukan di ujung tongkat. "
                             "Panjang sistematis terlalu pendek; sudut masih bisa "
                             "benar kalau sebagian besar batang terlihat.",
        "dua_orang": "ROI hanya diambil dari orang pertama yang dikembalikan "
                     "MediaPipe (indeks 0). Bila dua orang berdekatan, tangan orang "
                     "kedua bisa masuk ROI dan komponen gelapnya menyatu dengan "
                     "tongkat orang pertama. Tidak ada penugasan identitas.",
        "latar_bertekstur": "Ini mode kegagalan utama Hough: garis lantai, nat "
                            "keramik, dan tiang menghasilkan kandidat lebih panjang "
                            "dan lebih lurus daripada tongkat. Hukuman tepi-ROI "
                            "hanya menekan garis yang memotong seluruh crop; nat "
                            "keramik yang berhenti di tengah tidak tertekan.",
    }[nama]


def dari_csv(path_csv, out):
    """Bangun E4_pengukuran.json dari CSV yang sudah ada, tanpa decode ulang.

    Tanpa jalur ini, memperbaiki bentuk berkas ringkasan berarti mengulang
    decode 68 klip (kurang lebih 20 menit) hanya untuk menulis ulang angka yang
    tidak berubah.
    """
    rows = list(csv.DictReader(open(path_csv, newline="", encoding="utf-8")))
    def b(v):
        return str(v).strip().lower() in ("1", "true", "yes")
    berpose = [r for r in rows if b(r.get("ada_pose"))]
    h_ok = [r for r in berpose if b(r.get("hough_ok"))]
    d_ok = [r for r in berpose if b(r.get("dark_ok"))]
    gab = {
        "n_frame_tersampel": len(rows),
        "n_frame_berpose": len(berpose),
        "n_klip": len({r["klip"] for r in rows}),
        "sumber": os.path.relpath(path_csv, ROOT),
        "total": {
            "hough_terdeteksi": round(len(h_ok) / max(len(berpose), 1), 4),
            "dark_terdeteksi": round(len(d_ok) / max(len(berpose), 1), 4),
            "catatan": "laju deteksi, BUKAN recall: keberadaan tongkat per frame "
                       "belum dianotasi di dataset ini",
        },
        "per_klip": {},
    }
    for r in rows:
        k = r["klip"]
        e = gab["per_klip"].setdefault(k, {"lokasi": r["lokasi"], "n": 0,
                                           "hough": 0, "dark": 0, "pose": 0})
        e["n"] += 1
        if b(r.get("ada_pose")):
            e["pose"] += 1
            e["hough"] += int(b(r.get("hough_ok")))
            e["dark"] += int(b(r.get("dark_ok")))
    for e in gab["per_klip"].values():
        e["hough_terdeteksi"] = round(e["hough"] / max(e["pose"], 1), 4)
        e["dark_terdeteksi"] = round(e["dark"] / max(e["pose"], 1), 4)
    with open(os.path.join(out, "E4_pengukuran.json"), "w", encoding="utf-8") as f:
        json.dump(gab, f, indent=1, ensure_ascii=False)
    print(f"frame {len(rows)} berpose {len(berpose)} klip {gab['n_klip']}")
    print(f"terdeteksi hough {gab['total']['hough_terdeteksi']} "
          f"dark {gab['total']['dark_terdeteksi']}")
    return gab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dari-csv", default=None,
                    help="bangun E4_pengukuran.json dari CSV ini, tanpa decode")
    ap.add_argument("--video-dir", default=VIDEO_DIR)
    ap.add_argument("--out", default=HASIL)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--maks-frame", type=int, default=None)
    ap.add_argument("--maks-klip", type=int, default=None)
    ap.add_argument("--radius-hough", type=float, default=220.0)
    ap.add_argument("--radius-dark", type=int, default=130)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.dari_csv:
        dari_csv(a.dari_csv, a.out)
        return
    klip = sorted(
        os.path.join(dp, f)
        for dp, _, fs in os.walk(a.video_dir) for f in fs if f.lower().endswith(".mp4")
    )
    if a.maks_klip:
        klip = klip[:a.maks_klip]
    print(f"klip: {len(klip)}  stride={a.stride}")

    pr = PoseReader()
    semua, meta = [], []
    for i, p in enumerate(klip, 1):
        lokasi = os.path.basename(os.path.dirname(p))
        r = proses_klip(p, lokasi, pr, a.stride, a.radius_hough, a.radius_dark, a.maks_frame)
        semua.extend(r["baris"])
        meta.append(dict(klip=os.path.splitext(os.path.basename(p))[0], lokasi=lokasi,
                         path=os.path.relpath(p, ROOT), **r["meta"]))
        print(f"  [{i}/{len(klip)}] {lokasi[:20]:22s} {os.path.basename(p)[:34]:36s} "
              f"n={len(r['baris']):4d} pose0={sum(1 for b in r['baris'] if not b.get('ada_pose'))}")

    # Harness ini SENGAJA tidak menulis E4_<kondisi>.json maupun E4_ringkasan.json.
    # Ambang kondisi harus diturunkan dari sebaran data, dan percobaan pertama
    # dengan ambang mutlak menghasilkan kondisi "kontras_rendah" berisi 0 frame
    # (kontras terendah di dataset 17.5, ambang 12). Tahap itu ada di
    # `e4_kondisi.py`; memisahkannya membuat harness tetap murni pengukuran.
    f_csv = os.path.join(a.out, "E4_per_frame.csv")
    with open(f_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KOLOM, extrasaction="ignore")
        w.writeheader()
        w.writerows(semua)

    total_berpose = sum(1 for r in semua if r.get("ada_pose"))
    h_ok = sum(1 for r in semua if r.get("hough_ok"))
    d_ok = sum(1 for r in semua if r.get("dark_ok"))
    ringkasan = {}
    gab = {
        "n_frame_tersampel": len(semua),
        "n_frame_berpose": total_berpose,
        "n_klip": len(klip),
        "stride": a.stride,
        "radius_hough": a.radius_hough,
        "radius_dark": a.radius_dark,
        "model_pose": os.path.basename(MODEL),
        "ambang": AMBANG,
        "total": {
            "hough_terdeteksi": round(h_ok / max(total_berpose, 1), 4),
            "dark_terdeteksi": round(d_ok / max(total_berpose, 1), 4),
            "catatan": "laju deteksi, BUKAN recall: keberadaan tongkat per frame "
                       "belum dianotasi di dataset ini",
        },
        "meta_klip": meta,
    }
    # Nama berbeda dari E4_ringkasan.json milik e4_kondisi.py: dua skrip yang
    # menulis berkas bernama sama akan saling menimpa, dan yang hilang justru
    # angka pengukuran mentah.
    with open(os.path.join(a.out, "E4_pengukuran.json"), "w", encoding="utf-8") as f:
        json.dump(gab, f, indent=1, ensure_ascii=False)

    print(f"\nframe tersampel {len(semua)}  berpose {total_berpose}")
    print(f"terdeteksi Hough {h_ok/max(total_berpose,1):.3f}  "
          f"dark {d_ok/max(total_berpose,1):.3f}")
    print(f"\nCSV: {f_csv}")
    print("lanjut: python e4_kondisi.py   (ambang kondisi dari sebaran data)")


if __name__ == "__main__":
    main()
