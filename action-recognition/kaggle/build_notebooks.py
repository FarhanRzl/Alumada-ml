"""Pembangun notebook Kaggle 02-06 untuk pipeline drill tongkat.

Dijalankan sekali dari mesin lokal:

    python build_notebooks.py

Menulis lima notebook ke direktori yang sama. Notebook dibangun dari kode
Python (bukan ditulis tangan sebagai JSON) supaya sel-selnya bisa diuji
sintaksnya lebih dulu dan supaya perubahan kontrak (mis. nama kolom) cukup
diubah di satu tempat.

Alasan setiap notebook dibuat terpisah, bukan satu notebook panjang: Kaggle
membatasi waktu sesi dan memutus koneksi saat idle. Notebook 01-03 berjalan
tanpa GPU; hanya 06 yang butuh GPU. Memisahkan keduanya memungkinkan eksperimen
LSTM diulang tanpa mengekstraksi pose ulang (yang makan puluhan menit).
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.strip("\n").splitlines(True),
    }


def notebook(cells: list[dict], title: str) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {"accelerator": "none", "dataSources": [], "isInternetEnabled": True,
                       "language": "python", "sourceType": "notebook"},
            "title": title,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# --------------------------------------------------------------------------- #
# sel bersama: pemasangan paket
# --------------------------------------------------------------------------- #

SETUP_PKG = '''
# ============================== SETUP PAKET ==============================
# Paket `mpstick` + `arn` diambil dari repo. Kalau dataset Kaggle sudah memuat
# salinannya (mis. /kaggle/input/mpstick-src), baris git di bawah dilewati.
import glob, importlib, os, subprocess, sys

REPO_URL   = "https://github.com/FarhanRzl/Visary-project.git"
REPO_SUBDIR = "action-recognition"
WORK = "/kaggle/working"
SRC_PARENT = os.path.join(WORK, "src")

# Cari salinan lokal lebih dulu: jaringan Kaggle tidak selalu bisa git clone,
# dan kegagalan clone tidak boleh menghentikan notebook.
candidates = [
    "/kaggle/input/mpstick-src/action-recognition",
    "/kaggle/input/mpstick-src",
    "/kaggle/input/action-recognition/action-recognition",
    os.path.join(SRC_PARENT, REPO_SUBDIR),
]
# Sapu juga /kaggle/input untuk dataset yang namanya kita tidak tahu. Nama
# dataset Kaggle ditentukan saat unggah, dan salinan upload di Mediapipe-LSTM/
# memakai slug `actionrecognitionv2` yang tidak ada di daftar tetap mana pun:
# tanpa sapuan ini notebook berhenti ModuleNotFoundError padahal paketnya ada
# di disk, lalu jatuh ke git clone yang di Kaggle sering tidak punya jaringan.
for _slug in sorted(glob.glob("/kaggle/input/**/mpstick", recursive=True)):
    candidates.append(os.path.dirname(_slug))

pkg_parent = next((c for c in candidates if os.path.isdir(os.path.join(c, "mpstick"))), None)

if pkg_parent is None:
    os.makedirs(SRC_PARENT, exist_ok=True)
    print("mengambil repo...")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, os.path.join(SRC_PARENT, "repo")],
                   check=True)
    pkg_parent = os.path.join(SRC_PARENT, "repo", REPO_SUBDIR)

if pkg_parent not in sys.path:
    sys.path.insert(0, pkg_parent)

import mpstick
from mpstick import schema
print(f"mpstick {mpstick.__version__} dari {pkg_parent}")
print("mode fitur:", list(schema.FEATURE_SETS), "| titik tubuh:", len(schema.BODY_POINTS))
'''

PATHS_IN = '''
# ============================== INPUT & OUTPUT ==============================
# `os` diimpor DI SINI, bukan diwarisi dari sel atas. Versi sebelumnya
# mengandalkan `import os` dari sel setup; sel ini jalan di Kaggle karena
# kebetulan sel sebelumnya mengimpornya, tetapi ia pecah begitu dijalankan
# lebih dulu atau diuji terpisah -- dan kegagalannya NameError di tengah jalan.
import os
# Sumber klip BISA DUA, dan keduanya sah:
#   notebook 01  -> /kaggle/working/output/clips/series_01..04.mp4
#   notebook 01b -> /kaggle/working/output_batch/clips/series_01..28.mp4
#                   (atau /kaggle/input/<dataset>/output_batch/clips bila
#                    hasilnya diunggah sebagai dataset antar sesi)
#
# Path TIDAK di-hardcode ke satu lokasi: bila folder bawaan kosong, kandidat
# lain dicoba berurutan dan yang terpilih DICETAK. Hardcode ke `output/clips`
# membuat notebook ini gagal FileNotFoundError pada alur 01b walaupun 28 klipnya
# ada di disk — kegagalan yang menunjuk tempat yang salah.
import glob as _glob

_KANDIDAT_CLIP = (
    "/kaggle/working/output/clips",
    "/kaggle/working/output_batch/clips",
    "/kaggle/input/*/output_batch/clips",
    "/kaggle/input/*/output/clips",
    "/kaggle/input/*/clips",
    "/kaggle/input/*/*/clips",
)


def _cari_dir_clip():
    """Folder clips pertama yang berisi minimal satu seri_*.mp4."""
    for pat in _KANDIDAT_CLIP:
        for d in sorted(_glob.glob(pat)):
            if _glob.glob(os.path.join(d, "series_*.mp4")):
                return d
    return _KANDIDAT_CLIP[0]


CLIP_DIR   = _cari_dir_clip()
META_CSV   = os.path.join(os.path.dirname(CLIP_DIR), "metadata", "segments.csv")
OUT_DIR    = "/kaggle/working/out"
os.makedirs(OUT_DIR, exist_ok=True)
print("CLIP_DIR  :", CLIP_DIR)
print("META_CSV  :", META_CSV, "(hanya dibaca kalau ada)")


def find_clips(clip_dir: str) -> list[str]:
    """Cari klip seri_XX.mp4, urut berdasarkan nomor seri.

    Diurutkan secara numerik, bukan alfabetis: `series_10` harus setelah
    `series_9`, dan urutan alfabetis menaruhnya sebelum `series_2` — itu akan
    menukar label kelas tanpa error apa pun.
    """
    import re
    # Folder yang tidak ada harus ditangani di sini, bukan dibiarkan melempar
    # FileNotFoundError mentah dari os.listdir: pesan mentah itu menyebut path
    # tanpa memberi tahu bahwa ada kandidat LAIN yang sudah dicoba.
    if not os.path.isdir(clip_dir):
        return []
    found = [f for f in os.listdir(clip_dir) if f.lower().endswith((".mp4", ".mov", ".mkv"))]
    def key(fn: str) -> tuple:
        m = re.search(r"(\\d+)", fn)
        return (int(m.group(1)) if m else 10**6, fn)
    return [os.path.join(clip_dir, f) for f in sorted(found, key=key)]


CLIPS = find_clips(CLIP_DIR)
if not CLIPS:
    raise FileNotFoundError(
        f"tidak ada klip di {CLIP_DIR}. Jalankan notebook 01 atau 01b lebih dulu, "
        f"atau pasang dataset klip lewat panel Add Input. Kandidat yang dicoba: "
        f"{list(_KANDIDAT_CLIP)}"
    )

# Spesifikasi klip dipakai notebook 02/04/05 untuk memberi nama + nomor seri.
clip_specs = [{"path": c,
               "name": os.path.splitext(os.path.basename(c))[0],
               "series": i + 1} for i, c in enumerate(CLIPS)]

print(f"{len(CLIPS)} klip:")
for s in clip_specs:
    print(f"  {s['name']:16} series={s['series']}  "
          f"{os.path.getsize(s['path'])/1e6:.2f} MB")
'''

# Notebook 06 tidak memakai PATHS_IN: ia hanya membaca seq_*.npz hasil notebook
# 05, dan tidak ada frame video yang disentuh. PATHS_IN menuntut folder klip
# ada, sehingga notebook 06 mati di sel input walaupun seluruh input yang
# benar-benar dipakai sudah lengkap. Terukur: paket + seq_*.npz ada, folder
# klip tidak -> FileNotFoundError di sel 4.
PATHS_IN_06 = '''
# ============================== INPUT & OUTPUT ==============================
# Notebook ini HANYA membaca hasil notebook 05:
#     seq_<mode>_train.npz / _val.npz / _test.npz  (+ .meta.json)
#
# Klip .mp4 TIDAK dibutuhkan dan tidak pernah dibaca di sini — tidak ada frame
# yang diproses. Blok CLIPS/clip_specs dari versi sebelumnya sudah dibuang:
# selain tidak terpakai, ia melempar FileNotFoundError saat folder klip tidak
# ada, sehingga notebook berhenti sebelum membaca satu file pun yang benar.
OUT_DIR = "/kaggle/working/out"
os.makedirs(OUT_DIR, exist_ok=True)

# Kalau notebook 05 dijalankan di sesi lain, unggah seq_*.npz + seq_*.meta.json
# sebagai Kaggle Dataset, lalu arahkan SEQ_DIR di sel 06.1 ke folder itu.
'''


def build_02() -> dict:
    cells = [
        md("""
# 02 — Ekstraksi Landmark MediaPipe Pose (Tahap 1)

Notebook ini mengubah setiap klip seri menjadi tabel landmark tubuh:
33 titik × (x, y, z, visibility, presence) + timestamp. Keluarannya CSV per klip
plus satu CSV gabungan, dengan header yang didefinisikan di
`mpstick.schema.POSE_CSV_COLUMNS` — satu sumber kebenaran yang dipakai juga oleh
notebook 05.

**Yang diukur dan disimpan dalam piksel**, bukan koordinat ternormalisasi.
Normalisasi baru dilakukan di Tahap 5 setelah skala tubuh diketahui; menyimpan
nilai ternormalisasi lebih dulu akan membuang informasi yang dibutuhkan untuk
menghitung kecepatan dalam satuan yang bisa dibandingkan antar kamera.

**Model complexity**: `1` (full) dipakai default. Kalau waktu sesi Kaggle
terbatas, turunkan ke `0`; konsekuensinya akurasi sendi tangan menurun dan itu
akan terlihat pada `visibility` di CSV, bukan tersembunyi.
"""),
        md("## 02.0 — Setup"),
        code(SETUP_PKG),
        code("""
# ============================== KONFIGURASI ==============================
# mediapipe dipasang di sini, bukan di level modul paket: kalau dipasang lebih
# awal dan versinya bentrok dengan numpy bawaan Kaggle, kernel harus restart.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "mediapipe>=0.10.9", "opencv-python-headless"], check=False)
print("mediapipe terpasang")
"""),
        code(PATHS_IN),
        code("""
from mpstick.schema import POSE_CSV_COLUMNS
from mpstick.pose import PoseConfig

POSE_CFG = PoseConfig(
    model_complexity=1,     # 0 = cepat/kasar, 1 = penuh, 2 = paling akurat tapi lambat
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    static_image_mode=False,   # False = tracking antar frame, lebih stabil & lebih cepat
    smooth_landmarks=True,
    max_side=720,              # sisi terpanjang saat inferensi; None = resolusi asli
    camera="auto",             # "static" | "moving" | "auto"
    stride=1,                  # >1 untuk uji cepat; 1 untuk data final
    roi_margin=0.25,
    roi_anchor="hips",
)
POSE_CSV = os.path.join(OUT_DIR, "pose_all.csv")
print(POSE_CFG)
"""),
        md("""
## 02.1 — Ekstraksi satu klip (uji cepat)

Jalankan sel ini pada satu klip sebelum memproses semuanya. Kalau hasilnya
kosong atau deteksinya rendah, ubah `POSE_CFG` sekarang — memproses empat klip
dengan konfigurasi yang salah hanya menghabiskan waktu sesi.

`extract_clip_pose` mengembalikan `(rows, ClipPoseResult)`. `ClipPoseResult`
membawa statistik yang dibutuhkan untuk memutuskan apakah konfigurasi ini layak
dipakai — termasuk mode kamera yang akhirnya dipakai dan berapa frame yang
berhasil dipulihkan lewat ROI.
"""),
        code("""
from mpstick.pose import extract_clip_pose

probe_rows, probe = extract_clip_pose(clip_specs[0]["path"], POSE_CFG,
                                      clip_name=clip_specs[0]["name"],
                                      series=clip_specs[0]["series"])
det_rate = probe.frames_with_pose / max(1, probe.frames_decoded)
print("klip        :", probe.clip)
print("frame       :", probe.frames_decoded, "dibaca,", probe.frames_written, "ditulis")
print("dengan pose :", probe.frames_with_pose, f"({det_rate:.1%})")
print("mode kamera :", probe.camera_mode_used, f"| shift {probe.static_shift_px:.2f} px")
print("ROI         : dicek", probe.frames_rechecked, "x, memulihkan",
      probe.frames_recovered_by_roi, "frame")
print("fps         :", f"{probe.fps_used:.2f}")
print("waktu       :", f"{probe.seconds_elapsed:.1f}s")
for w in probe.warnings:
    print("PERINGATAN  :", w)
print("kolom CSV   :", len(POSE_CSV_COLUMNS))

# Ambang ini bukan angka suci: di bawah 50% berarti model sering kehilangan
# subjek, dan statistik fitur di Tahap 5 akan didominasi hasil imputasi.
if det_rate < 0.5:
    print("\\\\nPERINGATAN: deteksi < 50%. Periksa apakah subjek terlalu kecil di frame,")
    print("terlalu banyak gerakan, atau pencahayaan kurang. Jangan lanjut tanpa memeriksa.")
"""),
        md("""
## 02.2 — Ekstraksi semua klip

Satu CSV per klip **plus** CSV gabungan. Keduanya perlu: CSV per klip memudahkan
mengulang satu seri saja, CSV gabungan dipakai notebook 05 agar tidak perlu
menggabungkan file sendiri.
"""),
        code("""
from mpstick.pose import write_pose_csv
import time

rows_all, reports = [], []
t0 = time.time()
for spec in clip_specs:
    rows, rep = extract_clip_pose(spec["path"], POSE_CFG,
                                  clip_name=spec["name"], series=spec["series"])
    write_pose_csv(rows, os.path.join(OUT_DIR, f"pose_{spec['name']}.csv"))
    rows_all.extend(rows)
    reports.append(rep)
    rate = rep.frames_with_pose / max(1, rep.frames_decoded)
    print(f"{spec['name']:16} {rate:6.1%}  {rep.frames_written:5d} frame  "
          f"{rep.seconds_elapsed:6.1f}s  {rep.camera_mode_used}")

POSE_CSV = write_pose_csv(rows_all, POSE_CSV)
print(f"\\\\nCSV gabungan: {POSE_CSV} ({len(rows_all)} baris, "
      f"{os.path.getsize(POSE_CSV)/1e6:.1f} MB)")
print(f"total waktu  : {time.time()-t0:.1f}s")
"""),
        md("""
## 02.3 — Ringkasan kualitas

Tabel ini yang menentukan apakah data layak masuk Tahap 5. Kolom visibility
rendah berarti imputasi akan bekerja berat — dan imputasi berat berarti fitur
yang dilatih sebagian adalah tebakan, bukan pengukuran.
"""),
            code("""
import pandas as pd

df = pd.DataFrame([{
    "clip": r.clip, "series": r.series,
    "frames_decoded": r.frames_decoded, "frames_written": r.frames_written,
    "detection_rate": r.frames_with_pose / max(1, r.frames_decoded),
    "camera": r.camera_mode_used, "static_shift_px": round(r.static_shift_px, 2),
    "roi_rechecked": r.frames_rechecked, "roi_recovered": r.frames_recovered_by_roi,
    "seconds": round(r.seconds_elapsed, 1),
} for r in reports])
display(df)

pose_df = pd.read_csv(POSE_CSV)

# ---------------------------------------------------------------------------
# Validasi koordinat: WAJIB, bukan opsional.
#
# MediaPipe mengembalikan x,y ternormalisasi yang TIDAK dijamin berada di
# [0,1]. Saat sendi terhalang atau keluar bingkai, model mengekstrapolasi, dan
# frame seperti itu tetap ditandai `pose_detected=1` dengan confidence tinggi,
# sehingga konsumen hilir tidak tahu barisnya bermasalah.
#
# SEBERAPA JAUH model mengekstrapolasi -- terukur, bukan diasumsikan.
# 9515 sampel dari 12 klip, frame asli dipotong tepinya 5-65% supaya sendi
# benar-benar keluar bingkai:
#   elbow kiri 3.09x | ankle 2.6-2.7x | hip 2.4x | shoulder kiri 2.4x
#   knee 1.7-2.4x   | wrist 0.8-2.3x  | nose 0.84x
# Jadi klaim lama "tidak pernah melewati 1.0x" SALAH. Konsekuensinya: satu
# baris >1.0x BUKAN bukti skala rusak -- pada 12849 baris yang sama, 6 baris
# sah duduk di 0.74-0.92x dan tidak bisa dibedakan dari "1.081x".
#
# Dua bug lama di blok ini, keduanya membuat gerbang tidak memeriksa apa pun:
#   1. Kolom visibility bernama "<joint>_v", bukan "<joint>_visibility".
#      Dengan suffix salah, vis_cols kosong dan "semua titik terlihat: 100.0%"
#      tercetak untuk data apa pun.
#   2. frame_w/frame_h diambil dari .iloc[0] -- satu resolusi untuk SEMUA baris.
#      Tiga video punya 720x1280, 864x496, dan 464x832, jadi ambang dari
#      720x1280 salah untuk 8 dari 12 klip.
#
# YANG MEMBEDAKAN bug skala dari ekstrapolasi bukan besar satu baris, tapi
# berapa BANYAK baris yang keluar. Terukur pada 12849 baris yang sama:
#   data nyata    0.05% baris >0.5x (6 baris),     maks 0.92x
#   skala 1.10x   0.11% (14 baris),                maks 1.09x  <- tak terbedakan
#   skala 1.20x   0.20% (27 baris),                maks 1.28x
#   skala 1.40x   1.29% (170 baris),               maks 1.66x
#   skala 1.78x  34.96% (4611 baris),              maks 2.38x  <- max_side lama
# Run 19 Nov mati pada 1 baris 1.081x dari 13192 -- persis kasus "skala 1.10x"
# yang memang tidak bisa dibedakan dari normal. Mematikan run karena satu baris
# aneh itu salah: yang harus dihentikan adalah pergeseran massal.
# ---------------------------------------------------------------------------

from operator import itemgetter as _itemgetter

import numpy as _np

from mpstick import schema as _schema

_BODY = list(_schema.BODY_POINTS)
_MARGIN_WARN = 0.10       # baris keluar >10% frame: catat, normal
_BESAR = 0.50             # "keluar besar" per baris: >50% frame di luar
_FRAKSI_FATAL = 0.01      # >1% baris keluar besar -> skala rusak
_MAKS_FATAL = 3.00        # >3x frame: di luar jangkauan sah model (3.09x ekstrem)
_SKALA_JOINTS = {"left_hip", "right_hip", "left_shoulder", "right_shoulder"}

# --- visibility: nama kolom "<joint>_v" ---
_vis_cols = [f"{_j}_v" for _j in _BODY if f"{_j}_v" in pose_df.columns]
if not _vis_cols:
    raise AssertionError(
        "tidak ada kolom visibility di CSV (dicari suffix '_v'). "
        f"Kolom yang ada: {list(pose_df.columns)[:12]}..."
    )
# Baris tanpa pose punya NaN di semua kolom _v, dan NaN tidak pernah "< 0.5",
# sehingga versi lama menghitungnya sebagai "semua titik terlihat" (terukur:
# 340 baris / 2.6% pada run 12 klip). Semua persentase dibatasi ke baris
# yang benar-benar berpose.
if "pose_detected" in pose_df.columns:
    _berpose = pose_df["pose_detected"].astype(int) == 1
else:
    _berpose = pose_df[_vis_cols].notna().any(axis=1)
_n_pose = int(_berpose.sum())
if not _n_pose:
    raise AssertionError("tidak ada satu pun baris berpose di CSV; periksa ekstraksi")

_low = (pose_df[_vis_cols] < 0.5).fillna(False).sum(axis=1)[_berpose]
print()
print(f"visibility (ambang 0.5, {len(_vis_cols)} titik, {_n_pose} baris berpose):")
print(f"  frame berpose              : {_n_pose} / {len(pose_df)}"
      f" ({_n_pose / max(len(pose_df), 1):.1%})")
print(f"  frame semua titik terlihat : {int((_low == 0).sum())} / {_n_pose}"
      f" ({( _low == 0).mean():.1%})")
print(f"  rata-rata titik low-vis    : {_low.mean():.2f} / {len(_vis_cols)}")
_top = (pose_df[_vis_cols] < 0.5).fillna(False)[_berpose].mean()
_top = _top.sort_values(ascending=False).head(6)
print("  paling sering low-vis      : "
      + ", ".join(f"{k} {v:.0%}" for k, v in _top.items()))

# --- batas bingkai: PER BARIS, resolusi berbeda per klip ---
if "frame_w" not in pose_df.columns or "frame_h" not in pose_df.columns:
    raise AssertionError("kolom frame_w/frame_h tidak ada; tidak bisa validasi koordinat")

_fw = pose_df["frame_w"].astype(float).to_numpy()
_fh = pose_df["frame_h"].astype(float).to_numpy()
_over = _np.zeros(len(pose_df), dtype=float)
_skala_keluar = _np.zeros(len(pose_df), dtype=bool)
_per_joint = {}

for _j in _BODY:
    _cx, _cy = f"{_j}_x", f"{_j}_y"
    if _cx not in pose_df.columns:
        continue
    _x = pose_df[_cx].astype(float).to_numpy()
    _y = pose_df[_cy].astype(float).to_numpy()
    with _np.errstate(invalid="ignore"):
        _ox = _np.maximum(_np.maximum(-_x, _x - _fw) / _fw, 0.0)
        _oy = _np.maximum(_np.maximum(-_y, _y - _fh) / _fh, 0.0)
    # NaN (baris tanpa pose) -> 0: tidak ada koordinat, bukan koordinat liar.
    _oj = _np.where(_np.isfinite(_ox), _ox, 0.0)
    _oj = _np.maximum(_oj, _np.where(_np.isfinite(_oy), _oy, 0.0))
    _over = _np.maximum(_over, _oj)
    _per_joint[_j] = int((_oj > 0).sum())
    if _j in _SKALA_JOINTS:
        _skala_keluar |= _oj > 0

_besar = _over > _BESAR
_n_warn = int((_over > _MARGIN_WARN).sum())
_n_besar = int(_besar.sum())
_fraksi_besar = float(_besar.mean())
_maks = float(_over.max())

_alasan_fatal = []
if _fraksi_besar > _FRAKSI_FATAL:
    _alasan_fatal.append(
        f"{_fraksi_besar:.2%} baris keluar >{_BESAR:.1f}x frame ({_n_besar} baris, "
        f"batas {_FRAKSI_FATAL:.0%}) -- bug pengali skala menggeser banyak sendi sekaligus"
    )
if _maks > _MAKS_FATAL:
    _alasan_fatal.append(
        f"koordinat mencapai {_maks:.2f}x frame (jangkauan sah model terukur 3.09x)"
    )

print()
print(f"validasi koordinat (batas per baris, warning >{_MARGIN_WARN:.0%} frame):")
print("  resolusi terdeteksi        : "
      + ", ".join(sorted({f"{int(a)}x{int(b)}" for a, b in zip(_fw, _fh)})))
print(f"  di luar bingkai (semua)    : {int((_over > 0).sum())} / {len(pose_df)}"
      f" ({( _over > 0).mean():.2%})")
print(f"  > {_MARGIN_WARN:.0%} dari frame        : {_n_warn}")
print(f"  keluar >{_BESAR:.1f}x frame         : {_n_besar}"
      f" ({_fraksi_besar:.3%}; FATAL bila > {_FRAKSI_FATAL:.0%})")
print(f"  maksimum keluar            : {_maks:.3f} x frame"
      f" (FATAL bila > {_MAKS_FATAL:.1f}x)")
print(f"  baris dgn sendi skala keluar: {int(_skala_keluar.sum())}"
      f" ({_skala_keluar.mean():.3%})")
_worst = sorted(_per_joint.items(), key=_itemgetter(1), reverse=True)[:4]
print("  sendi paling sering keluar : " + ", ".join(f"{k} {v}" for k, v in _worst))

if int(_skala_keluar.sum()):
    _hi_x = (pose_df["left_hip_x"] + pose_df["right_hip_x"]) / 2
    _hi_y = (pose_df["left_hip_y"] + pose_df["right_hip_y"]) / 2
    _sh_x = (pose_df["left_shoulder_x"] + pose_df["right_shoulder_x"]) / 2
    _sh_y = (pose_df["left_shoulder_y"] + pose_df["right_shoulder_y"]) / 2
    _torso = _np.hypot(_hi_x - _sh_x, _hi_y - _sh_y).to_numpy()
    print(f"  torso median / maks        : {float(_np.nanmedian(_torso)):.1f} px /"
          f" {float(_np.nanmax(_torso[_skala_keluar])):.1f} px")

if _alasan_fatal:
    raise AssertionError(
        "pola koordinat di luar bingkai tidak konsisten dengan ekstrapolasi "
        "MediaPipe: " + "; ".join(_alasan_fatal) + ". Ekstrapolasi sah mencapai "
        "3.09x dan hanya mengenai sedikit baris (terukur 6 dari 12849). Bug "
        "pengali skala di pose._extract_points menggeser SEMUA sendi sekaligus "
        "(terukur 97% baris, maks 2.38x pada pengali 1/0.5625). "
        "Jangan lanjut ke notebook 05b."
    )

if _n_besar:
    print()
    print(f"  CATATAN: {_n_besar} baris keluar >{_BESAR:.1f}x frame. Di bawah ambang")
    print(f"  fatal ({_FRAKSI_FATAL:.0%} baris / {_MAKS_FATAL:.1f}x) ini ekstrapolasi sah:")
    print("  sudut tetap terbatas karena sin/cos dihitung dari vektor bersatuan,")
    print("  jadi barisnya tidak perlu dibuang.")
else:
    print("  OK - semua koordinat di dalam bingkai + margin")
            """),
        md("""
## 02.4 — Simpan untuk Tahap 5

`pose_all.csv` adalah keluaran notebook ini. Simpan juga ke Kaggle Dataset
kalau ingin mengerjakan Tahap 3-4 di sesi terpisah (notebook 03 butuh banyak
waktu untuk anotasi manual).
"""),
        code("""
import json, shutil

summary_path = os.path.join(OUT_DIR, "pose_summary.json")
with open(summary_path, "w", encoding="utf-8") as fh:
    json.dump({"config": {k: v for k, v in POSE_CFG.__dict__.items()},
               "reports": [{"clip": r.clip, "series": r.series,
                            "frames_decoded": r.frames_decoded,
                            "frames_written": r.frames_written,
                            "frames_with_pose": r.frames_with_pose,
                            "camera_mode_used": r.camera_mode_used,
                            "static_shift_px": r.static_shift_px,
                            "frames_rechecked": r.frames_rechecked,
                            "frames_recovered_by_roi": r.frames_recovered_by_roi,
                            "fps_used": r.fps_used,
                            "seconds": r.seconds_elapsed,
                            "warnings": r.warnings} for r in reports],
               "columns": list(POSE_CSV_COLUMNS),
               "n_rows": len(rows_all)}, fh, indent=2, default=str)

print("berkas keluaran:")
for p in (POSE_CSV, summary_path):
    print(f"  {p}  {os.path.getsize(p)/1e6:.2f} MB")

# Paket untuk diunduh -> bisa dijadikan Kaggle Dataset agar notebook 04/05
# tidak perlu mengekstraksi ulang (ini yang paling banyak makan waktu).
bundle = shutil.make_archive(os.path.join("/kaggle/working", "pose_bundle"), "zip", OUT_DIR)
print("\\\\nbundel:", bundle, f"({os.path.getsize(bundle)/1e6:.1f} MB)")
"""),
        md("""
## 02.5 — Langkah berikutnya

Keluaran notebook ini dipakai oleh:

- **05_build_lstm_sequences** — butuh `pose_all.csv` + `stick_all.csv`.

Notebook **03** tidak bergantung pada hasil di sini; ia hanya butuh klip dari
notebook 01. Kalau waktu sesi Kaggle terbatas, kerjakan 03 di sesi terpisah
(anotasi manual paling lama) selagi 04/05 menunggu model tongkat.
"""),
    ]
    return notebook(cells, "02 Extract Pose Landmarks")


def build_03() -> dict:
    cells = [
        md("""
# 03 — Anotasi & Training Keypoint Tongkat (Tahap 2 & 3)

Tongkat **bukan** objek yang cocok dideteksi dengan bounding box: benda ini
tipis, panjang, dan berputar. Rotasi 1 derajat bisa menggeser sudut bbox puluhan
piksel, dan bbox-nya sendiri tidak menyimpan informasi ujung mana yang mana.
Karena itu model dilatih sebagai **YOLO-pose dengan k=2 keypoint**: satu titik
per ujung.

## Alur
1. **Ambil frame** dari klip — sebar merata, tambahkan frame dengan gerakan
   cepat (motion blur) dan frame dari kondisi kamera bergerak.
2. **Anotasi manual** — klik ujung A, lalu ujung B, untuk setiap frame.
3. **Ekspor ke format YOLO-pose** — label `.txt` per gambar.
4. **Training** — `yolo11n-pose.pt` sebagai basis, `k=2`.
5. **Validasi** — deteksi pada frame yang tidak dipakai training.

## Batas kejujuran

Anotasi manual untuk 200-400 frame adalah pekerjaan berjam-jam. Notebook ini
menyediakan alat bantunya, tetapi **tidak** mengisi anotasi secara otomatis.
Kalau model tongkat belum ada, notebook 04 tetap bisa dijalankan dengan
`stick_source="none"` dan Tahap 6 melaporkan mode `stick` sebagai tidak
tersedia — lebih jujur daripada mengarang posisi tongkat dari deteksi tubuh.
"""),
        md("## 03.0 — Setup"),
        code(SETUP_PKG),
        code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0"], check=False)
import ultralytics
print("ultralytics", ultralytics.__version__)
"""),
        code(PATHS_IN),
        md("""
## 03.1 — Sampling frame untuk anotasi

Frame diambil dengan dua strategi yang digabung:

- **merata** sepanjang klip (`n_uniform` per klip) — memberi cakupan seluruh fase
- **gerakan tinggi** (`n_motion` per klip) — dipilih dari puncak selisih frame;
  di sinilah motion blur muncul, dan model yang tidak pernah melihat blur akan
  gagal tepat pada fase tercepat gerakan
"""),
        code("""
import inspect
from mpstick import stick as stick_mod

for fn in ("export_frames", "build_dataset", "train_stick", "validate_stick",
           "predict_frames"):
    obj = getattr(stick_mod, fn, None)
    print(f"{fn:16}", inspect.signature(obj) if obj else "TIDAK ADA")

from mpstick.stick import export_frames

FRAMES_DIR = os.path.join(OUT_DIR, "stick_frames")
os.makedirs(FRAMES_DIR, exist_ok=True)
print()
print(export_frames.__doc__)
"""),
        code("""
# Argumen export_frames: (clips, out_dir, every=5, max_side=0, jpeg_quality=92).
# `every` = ambil 1 dari setiap N frame. every=5 pada 30 fps -> 6 frame/detik.
# Untuk anotasi manual, itu terlalu banyak; pakai every lebih besar.
FRAMES_DIR = os.path.join(OUT_DIR, "stick_frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

frame_infos = export_frames(
    clips=clip_specs,
    out_dir=FRAMES_DIR,
    every=15,            # ~2 frame/detik pada 30 fps
    max_side=1280,       # cukup besar untuk anotasi presisi
    jpeg_quality=92,
)
print(f"{len(frame_infos)} frame siap dianotasi di {FRAMES_DIR}")
for fi in frame_infos[:5]:
    print("  ", fi)
"""),
        md("""
## 03.2 — Anotasi manual

Dua cara, pilih satu:

**A. Anotasi di laptop, unggah hasilnya (disarankan).** Kaggle tidak membuka
port ke browser Anda, jadi server anotasi berjalan paling nyaman di mesin lokal:

```
python -m mpstick.annotate --clips <folder_klip> --out <dir_anotasi> --port 8765
```

Lalu unggah CSV hasilnya sebagai Kaggle Dataset.

**B. Server anotasi di dalam notebook** — hanya berguna kalau notebook ini
dijalankan lokal (`jupyter lab` di laptop), bukan di Kaggle.

Aturan anotasi yang ditegakkan alat ini:

- **Urutan klik penting**: A dulu, lalu B. Kedua ujung harus konsisten di
  seluruh dataset; kalau tertukar, sudut tongkat akan melompat 180 derajat
  antar frame dan fitur polar jadi tidak berarti.
- **Dua ujung tidak boleh berimpit** (< 8 piksel ditolak). Tongkat yang
  terlihat sebagai titik tidak punya sudut — menyimpannya sebagai anotasi sah
  akan merusak statistik sudut.
"""),
        code("""
import inspect as _inspect
from mpstick.annotate import AnnotationSession, serve_annotation

print("AnnotationSession:", _inspect.signature(AnnotationSession))
print("serve_annotation :", _inspect.signature(serve_annotation))
print()
print("Jalankan di LAPTOP (bukan di Kaggle):")
print("  python -m mpstick.annotate --clips <folder_klip> --out <dir> --port 8765")
print()
print("Kalau notebook ini jalan lokal, aktifkan blok di bawah.")
print("FRAMES_DIR:", FRAMES_DIR)
"""),
        code("""
# AKTIFKAN hanya kalau notebook berjalan lokal (bukan di Kaggle).
# from mpstick.annotate import AnnotationSession, serve_annotation
# sess = AnnotationSession(clip=clip_specs[0]["name"], video_path=clip_specs[0]["path"],
#                          out_dir=OUT_DIR, port=8765)
# serve_annotation(sess, block=True)
print("sel server anotasi dinonaktifkan (Kaggle tidak membuka port).")
"""),
        code("""
import csv, os, glob, statistics as st

# Lokasi CSV anotasi hasil anotasi manual. Cari juga di /kaggle/input bila
# sudah diunggah sebagai dataset.
ANN_DIR = os.path.join(OUT_DIR, "annot")
ANN_CSV = os.path.join(ANN_DIR, "annotations.csv")
if not os.path.exists(ANN_CSV):
    hits = glob.glob("/kaggle/input/**/annotations.csv", recursive=True)
    if hits:
        ANN_CSV = hits[0]

ann_rows = []
if os.path.exists(ANN_CSV):
    with open(ANN_CSV, newline="", encoding="utf-8") as fh:
        ann_rows = list(csv.DictReader(fh))
    print(f"{len(ann_rows)} anotasi dari {ANN_CSV}")
    print("kolom:", list(ann_rows[0].keys()) if ann_rows else "-")
    if ann_rows:
        _len = [float(r["length_px"]) for r in ann_rows if r.get("length_px")]
        if _len:
            print(f"panjang tongkat: median {st.median(_len):.0f} px, "
                  f"rentang {min(_len):.0f}-{max(_len):.0f}")
            if len(_len) > 1 and st.pstdev(_len) / st.mean(_len) > 0.35:
                print("\\\\nPERINGATAN: panjang tongkat bervariasi > 35%.")
                print("Normal kalau tongkat menjauh/mendekat; kalau kamera diam,")
                print("variasi ini berarti anotasi tidak konsisten.")
else:
    print("belum ada anotasi di", ANN_CSV)
    print("Sel build dataset dan training di bawah akan dilewati.")
"""),
        md("""
## 03.3 — Ekspor ke dataset YOLO-pose

Format YOLO-pose untuk satu objek dengan 2 keypoint:

```
<class> <cx> <cy> <w> <h> <x1> <y1> <v1> <x2> <y2> <v2>
```

Semua nilai ternormalisasi 0..1. bbox **dihitung dari dua ujung** (dengan
margin), bukan digambar tangan — kalau dihitung terpisah, ada risiko bbox tidak
konsisten dengan keypoint dan training gagal secara membingungkan.

`build_dataset` menerima `annotations` sebagai **dict `{nama_klip: path_csv}`**,
bukan satu CSV datar. Split dilakukan lewat `val_clips`, **per klip**, bukan
per frame: frame bersebelahan hampir identik, jadi split acak membuat validasi
mengukur hafalan.
"""),
        code("""
from mpstick.stick import build_dataset

# Pemetaan per klip. Kalau semua anotasi ada di satu CSV, pemetaan ini tetap
# benar: build_dataset memfilter baris berdasarkan kolom `clip` di dalam CSV.
ANNOTATIONS = {spec["name"]: ANN_CSV for spec in clip_specs} if ann_rows else {}

# Klip validasi HARUS klip yang berbeda dari klip training.
VAL_CLIPS = tuple(spec["name"] for spec in clip_specs[-1:])
print("train clips:", [s["name"] for s in clip_specs if s["name"] not in VAL_CLIPS])
print("val clips  :", list(VAL_CLIPS))

DS_DIR = os.path.join(OUT_DIR, "stick_dataset")
summary = {}
if ANNOTATIONS:
    summary = build_dataset(
        annotations=ANNOTATIONS,
        frames_dir=FRAMES_DIR,
        data_root=DS_DIR,
        val_clips=VAL_CLIPS,
        copy_frames=True,
        seed=42,
    )
    print("dataset:", DS_DIR)
    for k, v in summary.items():
        if isinstance(v, (int, float, str)):
            print(f"  {k}: {v}")
    for s in summary.get("skipped", []) or []:
        print("  DILEWATI:", s)
else:
    print("DILEWATI: belum ada anotasi.")
"""),
        md("""
## 03.4 — Training

Model dasar `yolo11n-pose.pt` dengan `kpt_shape=(2, 3)` — dua keypoint, masing
masing (x, y, visibility). `imgsz=640` sudah cukup untuk tongkat pada video
720p; naikkan ke 960 hanya kalau tongkat benar-benar kecil di frame (cek
`length_px` median di atas).

Augmentasi relevan: `degrees` (tongkat berputar), `mosaic`, dan `scale`.
`fliplr` **dimatikan** secara bawaan di `StickTrainConfig`? Tidak — periksa
`train_stick`; kalau augmentasi horizontal flip aktif, urutan ujung A/B akan
tertukar di sebagian data latih. Kalau perlu, matikan lewat `cfg` tambahan.

Tanpa GPU, 80 epoch pada ratusan gambar bisa memakan berjam-jam di CPU.
Turunkan `epochs` untuk uji, bukan untuk model final.
"""),
        code("""
from mpstick.stick import StickTrainConfig, train_stick

RUN = None
if ANNOTATIONS:
    cfg_train = StickTrainConfig(
        data_root=DS_DIR,
        annotations=ANNOTATIONS,
        frames_dir=FRAMES_DIR,
        val_clips=VAL_CLIPS,
        model="yolo11n-pose.pt",
        imgsz=640,
        epochs=80,
        batch=16,
        patience=20,
        seed=42,
        project=os.path.join(OUT_DIR, "runs"),
        name="stick_k2",
        kpt_shape=(2, 3),
    )
    RUN = train_stick(cfg_train)
    print("bobot terbaik:", RUN.get("best_weights"))
    if RUN.get("metrics"):
        import pandas as pd
        display(pd.DataFrame(RUN["metrics"]).tail())
else:
    print("DILEWATI: tidak ada anotasi -> tidak ada training.")
"""),
        md("""
## 03.5 — Validasi pada klip yang tidak dipakai training

`validate_stick` melaporkan dua angka yang harus dibaca terpisah:

- **keypoint mAP** — seberapa baik model menemukan ujung tongkat
- **error sudut** (derajat) — seberapa baik sudut yang dihitung dari keypoint

Model bisa punya mAP tinggi tetapi error sudut besar kalau kedua ujungnya
terdeteksi dengan offset yang berlawanan arah. Angka kedua itulah yang
menentukan kualitas fitur LSTM.
"""),
        code("""
from mpstick.stick import validate_stick

VAL = None
if RUN and RUN.get("best_weights") and ANNOTATIONS:
    VAL = validate_stick(
        weights=RUN["best_weights"],
        annotations=ANNOTATIONS,
        val_clips=VAL_CLIPS,
        frames_dir=FRAMES_DIR,
        imgsz=640,
    )
    print(VAL)
    err = VAL.get("angle_err_median_deg")
    if err is not None and err > 15:
        print("\\\\nPERINGATAN: error sudut median > 15 derajat. Fitur polar di Tahap 5")
        print("akan lebih banyak mengandung derau daripada gerakan. Tambah anotasi")
        print("pada frame dengan blur, atau periksa konsistensi urutan A/B.")
else:
    print("DILEWATI: tidak ada bobot model.")
"""),
        md("""
## 03.6 — Simpan untuk notebook 04

Bobot inilah yang dipakai `04_extract_stick_tracking` untuk mendeteksi ujung
tongkat di semua frame. Simpan ke Kaggle Dataset agar tidak hilang saat sesi
berakhir — `/kaggle/working` dibersihkan setelah sesi.
"""),
        code("""
import json, shutil

if RUN and RUN.get("best_weights"):
    wz = RUN["best_weights"]
    print("bobot terbaik:", wz, f"({os.path.getsize(wz)/1e6:.1f} MB)")
    bundle = shutil.make_archive(os.path.join("/kaggle/working", "stick_model"), "zip",
                                 os.path.dirname(wz))
    print("bundel bobot:", bundle, f"({os.path.getsize(bundle)/1e6:.1f} MB)")
    with open(os.path.join(OUT_DIR, "stick_training_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"dataset": {k: v for k, v in summary.items()
                               if isinstance(v, (int, float, str))},
                   "train": {k: v for k, v in RUN.items() if k != "metrics"},
                   "validate": VAL}, fh, indent=2, default=str)
    print("\\\\nUnggah bundel ini sebagai Kaggle Dataset, lalu arahkan STICK_WEIGHTS")
    print("di notebook 04 ke best.pt di dalamnya.")
else:
    print("tidak ada model untuk disimpan.")
"""),
    ]
    return notebook(cells, "03 Annotate and Train Stick Keypoint")


def build_04() -> dict:
    cells = [
        md("""
# 04 — Deteksi & Tracking Tongkat (Tahap 4)

Notebook ini menjalankan model keypoint tongkat pada **semua** frame setiap
klip, lalu mengasosiasikan hasilnya antar frame dengan tracker (ByteTrack atau
BoT-SORT bawaan Ultralytics).

## Yang perlu ditegaskan lebih dulu

Tracker **tidak** mendeteksi tongkat. Ia hanya mengasosiasikan deteksi yang
sudah ada menjadi track yang konsisten sepanjang waktu. Kalau model mendeteksi
salah tempat, tracker akan dengan setia melacak tempat yang salah itu. Karena
itu metrik di bawah dipisah tiga:

- `detection_rate` — berapa persen frame punya deteksi. Ini **batas atas**
  kualitas tracking; tracker tidak bisa melebihi ini.
- `track_gaps` — berapa kali track putus lalu tersambung lagi. Setiap gap
  adalah frame yang harus diimputasi Tahap 5.
- `identity_switches` — berapa kali ujung A dan B bertukar label. Ini yang
  paling merusak fitur sudut, karena sudut melompat 180 derajat.

Menggabungkan ketiganya menjadi satu "akurasi tracking" akan menyembunyikan
jenis masalah yang membutuhkan perbaikan berbeda.
"""),
        md("## 04.0 — Setup"),
        code(SETUP_PKG),
        code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0"], check=False)
import ultralytics; print("ultralytics", ultralytics.__version__)
"""),
        code(PATHS_IN),
        code("""
# ============================== BOBOT MODEL ==============================
# Arahkan ke bobot hasil notebook 03. Kalau belum ada model tongkat, set
# STICK_WEIGHTS = None dan notebook tetap menghasilkan stick_all.csv berisi
# NaN — Tahap 5 akan melaporkan mode `stick` tidak tersedia, dan Tahap 6
# hanya bisa membandingkan mode `body`.
STICK_WEIGHTS = "/kaggle/working/out/runs/stick_k2/weights/best.pt"
if not os.path.exists(STICK_WEIGHTS):
    import glob
    hits = glob.glob("/kaggle/input/**/best.pt", recursive=True)
    STICK_WEIGHTS = hits[0] if hits else None
    print("bobot tidak ditemukan di jalur default;", "memakai", STICK_WEIGHTS if STICK_WEIGHTS else "TIDAK ADA")
else:
    print("bobot:", STICK_WEIGHTS)
"""),
        md("""
## 04.1 — Konfigurasi tracking

`tracker` dipilih dari `botsort.yaml` (lebih tahan occlusion, sedikit lebih
lambat) atau `bytetrack.yaml` (lebih cepat, lebih mudah kehilangan objek saat
tongkat berputar cepat). Untuk gerakan drill yang cepat dan sering bersilangan
dengan tubuh, BoT-SORT biasanya lebih stabil.

`max_age` adalah berapa frame track boleh hilang sebelum dianggap selesai.
Untuk 30 fps, `max_age=30` berarti tongkat boleh hilang 1 detik. Nilai besar
menjaga kontinuitas tetapi berisiko menyambung tongkat baru ke track lama;
`track_gaps` akan menunjukkan mana yang terjadi.
"""),
        code("""
from mpstick.tracking import TrackingConfig

TRACK_CFG = TrackingConfig(
    tracker="botsort.yaml",     # "botsort.yaml" | "bytetrack.yaml"
    conf=0.25,
    imgsz=640,
    max_angle_jump_deg=35.0,    # penjaga konsistensi ujung A/B
    max_length_ratio=1.6,       # tongkat kaku: panjang tidak boleh berubah drastis
    min_length_px=12.0,         # di bawah ini sudut tak bermakna
    swap_fix=True,              # perbaiki ujung bertukar otomatis
    max_gap_fill=5,
    smooth_window=3,
)
print(TRACK_CFG)
"""),
        md("""
## 04.2 — Tracking semua klip

`track_series` mengembalikan `(combined_path, tracks, summaries)`. Baris CSV
ditulis **per klip selesai**, bukan di akhir: kalau klip ke-3 gagal, dua klip
pertama tetap tersimpan dan tidak perlu diulang.
"""),
        code("""
from mpstick.tracking import track_series

combined_path, all_tracks, summaries = None, [], []
if STICK_WEIGHTS:
    combined_path, all_tracks, summaries = track_series(
        clip_specs, STICK_WEIGHTS, TRACK_CFG,
        out_dir=OUT_DIR, combined_name="stick_all.csv",
    )
    import pandas as pd
    display(pd.DataFrame(summaries))
    print("CSV:", combined_path)
else:
    print("DILEWATI: tidak ada model tongkat.")
"""),
        md("""
## 04.3 — Validasi konsistensi

Tiga pemeriksaan yang menentukan apakah data tongkat layak dipakai:

1. **Panjang tongkat relatif tetap.** Tongkat adalah benda kaku. Panjang yang
   berubah-ubah drastis berarti deteksi satu ujung meleset, bukan tongkatnya
   memanjang.
2. **Tidak ada lompatan sudut tunggal.** Lompatan ~180 derajat di satu frame
   adalah tanda ujung bertukar. Ini dideteksi, bukan diabaikan.
3. **`detection_rate` memadai.** Di bawah 70% berarti imputasi di Tahap 5
   bekerja lebih banyak daripada deteksi.
"""),
        code("""
import numpy as np
import pandas as pd

if combined_path:
    st = pd.read_csv(combined_path)
    print("baris:", len(st), "kolom:", len(st.columns))

    present = st["a_x"].notna() & st["b_x"].notna()
    print(f"frame dengan kedua ujung terdeteksi: {present.sum()} ({present.mean():.1%})")

    det = st[present].copy()
    if len(det):
        print(f"panjang tongkat: median {det['length_px'].median():.0f} px, "
              f"CV {det['length_px'].std()/det['length_px'].mean():.3f}")

        ang = det["angle_deg"].to_numpy()
        d = np.abs(np.diff(ang))
        d = np.minimum(d, 360 - d)      # jarak sudut melingkar
        jumps = int((d > 120).sum())
        print(f"lompatan sudut > 120 derajat antar frame: {jumps}")
        if jumps > max(3, 0.01 * len(det)):
            print("  -> kemungkinan ujung A/B bertukar. Periksa TRACK_CFG.swap_fix")
            print("     atau konsistensi anotasi di notebook 03.")

        if det["length_px"].std() / det["length_px"].mean() > 0.30:
            print("  -> panjang tongkat bervariasi > 30%: deteksi satu ujung sering meleset.")
else:
    print("DILEWATI: tidak ada CSV tongkat.")
"""),
        md("""
## 04.4 — Keluaran

`stick_all.csv` dipakai bersama `pose_all.csv` oleh notebook 05. Kolomnya:

| kolom | isi |
|---|---|
| `frame`, `t` | indeks frame pada klip & detik sejak awal klip |
| `a_x`, `a_y` | ujung A (piksel) |
| `b_x`, `b_y` | ujung B (piksel) |
| `length_px`, `angle_deg` | panjang & sudut segmen (piksel, derajat) |
| `confidence` | skor deteksi |
| `frame_w`, `frame_h` | ukuran frame asal |
| `clip`, `series` | asal klip |

Baris dengan `a_x` NaN adalah frame tanpa deteksi — **bukan** frame yang
dibuang. Notebook 05 yang memutuskan apakah lubang itu bisa diimputasi; lubang
panjang (mis. seluruh fase gerakan hilang) tidak boleh diisi, karena itu sama
dengan mengarang gerakan.
"""),
        code("""
import json

if combined_path:
    report = {"config": {k: str(v) for k, v in TRACK_CFG.__dict__.items()},
              "summaries": summaries,
              "rows": len(st),
              "detection_rate_overall": float(present.mean())}
    with open(os.path.join(OUT_DIR, "stick_tracking_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    print("laporan:", os.path.join(OUT_DIR, "stick_tracking_report.json"))
    print("\\\\nLanjut ke notebook 05 dengan:")
    print("  pose_all.csv  =", os.path.join(OUT_DIR, "pose_all.csv"))
    print("  stick_all.csv =", combined_path)
else:
    print("tidak ada data tongkat untuk dilaporkan.")
"""),
    ]
    return notebook(cells, "04 Extract Stick Tracking")


def build_05() -> dict:
    cells = [
        md("""
# 05 — Feature Engineering & Sequence Building (Tahap 5 & 6a)

Menggabungkan `pose_all.csv` (Tahap 1) dan `stick_all.csv` (Tahap 4) menjadi
matriks fitur per klip, lalu membentuk sequence untuk LSTM.

## Tiga sistem koordinat, dan alasannya

| ruang | isi | mengapa |
|---|---|---|
| image | koordinat piksel | untuk audit — memperlihatkan apakah data masuk akal sebelum dinormalisasi |
| body-centered | `(x - hip_mid) / shoulder_span` | menghilangkan jarak kamera & posisi subjek di frame |
| polar tongkat | `(panjang/span, sin θ, cos θ)` | sudut sebagai vektor, bukan skalar |

Sudut **tidak** disimpan sebagai derajat. Alasannya melingkar: 179° dan 1°
hanya 2° terpisah, tetapi sebagai skalar terlihat seperti lompatan 178°. LSTM
akan menganggapnya gerakan besar. Menyimpan `(sin, cos)` membuat keduanya
berdekatan di ruang fitur.

## Yang dimaksud "cukup" pada smoothing

Smoothing yang berlebihan akan menghapus puncak gerakan — justru bagian yang
membedakan satu seri drill dari yang lain. `smooth_window=5` (≈0,17 detik pada
30 fps) meredam jitter MediaPipe tanpa meratakan fase gerakan. Nilai 15+ akan
mulai menghapus dinamika.
"""),
        md("## 05.0 — Setup"),
        code(SETUP_PKG),
        code(PATHS_IN),
        code("""
# ============================== INPUT ==============================
POSE_CSV  = os.path.join(OUT_DIR, "pose_all.csv")
STICK_CSV = os.path.join(OUT_DIR, "stick_all.csv")

import glob
if not os.path.exists(POSE_CSV):
    hits = glob.glob("/kaggle/input/**/pose_all.csv", recursive=True)
    if hits:
        POSE_CSV = hits[0]
if not os.path.exists(STICK_CSV):
    hits = glob.glob("/kaggle/input/**/stick_all.csv", recursive=True)
    STICK_CSV = hits[0] if hits else None

print("pose :", POSE_CSV, "ADA" if os.path.exists(POSE_CSV) else "TIDAK ADA")
print("stick:", STICK_CSV or "-",
      "ADA" if STICK_CSV and os.path.exists(STICK_CSV) else "TIDAK ADA")
if not (STICK_CSV and os.path.exists(STICK_CSV)):
    print("\\\\nstick_all.csv tidak ada -> fitur tongkat tidak tersedia;")
    print("mode `stick`/`both` tidak bisa dilatih. Mode `body` tetap bisa.")
    STICK_CSV = None
"""),
        md("""
## 05.1 — Muat & audit per klip

`load_clip(clip, series, pose_rows, stick_rows, fps)` membutuhkan baris CSV
**sudah dimuat sebagai list of dict**, bukan path. `audit_clip` dijalankan
sebelum membangun fitur: tujuannya menemukan klip yang datanya terlalu
berlubang, supaya masalahnya terlihat sebagai angka di sini — bukan muncul
nanti sebagai loss yang tidak turun tanpa penjelasan.
"""),
        code("""
import numpy as np
import pandas as pd
from mpstick.features import load_clip, audit_clip, build_clip_features

pose_rows = pd.read_csv(POSE_CSV).to_dict("records")
stick_rows = pd.read_csv(STICK_CSV).to_dict("records") if STICK_CSV else None

# FPS dibaca dari kolom t/frame, bukan diasumsikan 30
_head = pose_rows[:4000]
_t = np.array([float(r["t"]) for r in _head], dtype=float)
_f = np.array([float(r["frame"]) for r in _head], dtype=float)
_dt = np.diff(_t) / np.maximum(np.diff(_f), 1)
FPS = float(1.0 / np.nanmedian(_dt)) if np.isfinite(_dt).any() else 30.0
print("fps terdeteksi:", round(FPS, 3))

frames_list, audit_rows = [], []
for spec in clip_specs:
    cf = load_clip(spec["name"], spec["series"], pose_rows, stick_rows, fps=FPS)
    frames_list.append(cf)
    a = audit_clip(cf)
    a["clip"] = spec["name"]
    audit_rows.append(a)

display(pd.DataFrame(audit_rows))
"""),
        md("""
## 05.2 — Bangun fitur

Satu klip dibangun dulu dan diperiksa. Kalau ada klip yang harus dibuang,
lakukan sekarang — bukan setelah 30 menit membangun semuanya.
"""),
        code("""
SMOOTH_WINDOW = 5      # ~0.17 detik pada 30 fps; lihat penjelasan di atas
GAP_FILL      = 10     # frame bolong maksimum yang masih diimputasi

feats = []
for cf in frames_list:
    f = build_clip_features(cf, smooth_window=SMOOTH_WINDOW, gap_fill=GAP_FILL, despike=True)
    feats.append(f)
    r = f.report
    print(f"{cf.clip:16} T={r['frames']:5d}  "
          f"body_cells_imputed={r.get('body_cells_imputed', 0):5d}  "
          f"body_cells_unresolved={r.get('body_cells_unresolved', 0):5d}  "
          f"stick_missing_after={r.get('stick_frames_missing_after', 0):5d}")
"""),
        md("""
## 05.3 — Periksa matriks sebelum masuk LSTM

Tiga hal yang diperiksa di sini, dan ketiganya pernah menjadi sumber bug yang
sulit dilacak:

1. **Tidak ada NaN** setelah perakitan. LSTM akan menghasilkan loss NaN dan
   training berhenti dengan pesan yang tidak menunjuk ke penyebab.
2. **Normalisasi masuk akal** — titik pinggul harus mendekati (0,0), lebar
   bahu harus mendekati 1.
3. **Dimensi sesuai kontrak schema**, bukan angka yang dihafal.
"""),
        code("""
from mpstick.features import assemble_matrix
from mpstick import schema

mode_utama = "both" if STICK_CSV else "body"
mx = assemble_matrix(feats, mode_utama)
print(f"mode {mode_utama}: {mx['dim']} kolom")
print("dimensi kontrak:", {m: schema.mode_width(m) for m in schema.FEATURE_SETS})
print("irisan blok   :", mx["block_slices"])

assert mx["dim"] == schema.mode_width(mode_utama), "dimensi tidak cocok dengan kontrak schema"

bad = [(c["clip"], int(np.isnan(c["X"]).sum())) for c in mx["clips"]
       if not np.isfinite(c["X"]).all()]
print("klip dengan NaN:", bad if bad else "tidak ada")

# Normalisasi: pinggul mendekati nol, PANJANG TORSO mendekati 1.
#
# Kontrak skala adalah torso (bahu-tengah ke pinggul-tengah), BUKAN lebar bahu.
# Lebar bahu menyusut sampai 0.3 px saat orang menoleh, dan memakainya sebagai
# pembagi membuat fitur meledak sampai 566 sigma pada 12 klip nyata.
# PENTING: `body_xy` memuat 13 titik (`schema.BODY_POINTS`), bukan 33 landmark
# MediaPipe. Memakai `schema.LANDMARK_INDEX` di sini akan mengindeks keluar
# batas — indeks 23 ada di daftar 33 landmark, tidak ada di matriks.
X0 = mx["clips"][0]["X"]
s = mx["block_slices"]["body_xy"]
bxy = X0[:, s[0]:s[1]].reshape(-1, len(schema.BODY_POINTS), 2)
li, ri = schema.BODY_POINTS.index("left_hip"), schema.BODY_POINTS.index("right_hip")
ls, rs = (schema.BODY_POINTS.index("left_shoulder"),
          schema.BODY_POINTS.index("right_shoulder"))
hip0 = (bxy[:, li] + bxy[:, ri]) / 2
torso0 = np.linalg.norm((bxy[:, ls] + bxy[:, rs]) / 2 - hip0, axis=1)
print(f"setelah normalisasi: pinggul |max|={np.nanmax(np.abs(hip0)):.4f} (harus ~0)")
print(f"                     torso median ={np.nanmedian(torso0):.3f} (harus ~1)")
if np.nanmax(np.abs(hip0)) > 0.05 or abs(np.nanmedian(torso0) - 1.0) > 0.05:
    print("\\nPERINGATAN: normalisasi tidak sesuai harapan. Periksa body_scale_ex di")
    print("Tahap 5; fitur yang tidak ternormalisasi membuat LSTM belajar ukuran")
    print("orang dan posisi di frame, bukan gerakan.")
"""),
        md("""
## 05.4 — Label

**Batas nyata dataset ini.** Satu video berisi empat seri menghasilkan empat
klip. Empat sampel tidak cukup untuk melatih klasifikasi yang bermakna, dan
tidak ada cara jujur untuk menyulapnya menjadi lebih banyak — window dari klip
yang sama saling tumpang tindih dan bukan sampel independen.

Dua mode di bawah ini mencerminkan pilihan yang benar-benar tersedia:

- **`label_mode="series"`** — satu label per seri (4 kelas, 1 klip masing-masing).
  Berguna hanya untuk memastikan pipeline berjalan end-to-end.
- **`label_mode="binary"`** — dikotomi kasar, mis. `gerakan` vs `diam`. Dengan
  satu video tetap tidak cukup untuk akurasi, tetapi ini bentuk yang akan
  dipakai setelah data bertambah.

`LABELS` dikosongkan secara default. Mengisinya dengan tebakan akan membuat
notebook 06 menampilkan angka akurasi yang tidak berarti.
"""),
        code("""
# Isi bila sudah ada anotasi kelas per seri. Contoh:
#   LABELS = {"series_01": "salam", "series_02": "pukulan_depan",
#             "series_03": "putaran", "series_04": "tangkisan"}
LABELS: dict[str, str] = {}

# Pemetaan nama kelas -> indeks. Urutan alfabetis supaya deterministik.
# PENTING: `labels` dikirim sebagai STRING (nama kelas), bukan hasil CLASS_MAP.
#
# KENAPA: split_clips menstratifikasi per kelas HANYA kalau sampel punya
# `label_name`. int membuat label_name=None, sehingga stratifikasi dilewatkan
# dan split kembali ke pengacakan global. Terukur pada 12 klip / 2 kelas /
# 200 seed: dengan int, satu kelas hilang dari VAL pada 15% seed dan dari TEST
# pada 21% seed -> evaluasi di split itu hanya berisi satu kelas, akurasinya
# mengukur bias. Dengan string: 0% di ketiga split.
#
# CLASS_MAP tetap dihitung untuk pelaporan; `labels` sendiri memakai nama.
if LABELS:
    names = sorted(set(LABELS.values()))
    CLASS_MAP = {n: i for i, n in enumerate(names)}
    labels = dict(LABELS)          # string, BUKAN CLASS_MAP[v]
    print("kelas:", CLASS_MAP)
    _c = {}
    for v in LABELS.values():
        _c[v] = _c.get(v, 0) + 1
    print("klip per kelas:", _c, "| dikirim sebagai nama kelas (stratifikasi aktif)")
else:
    labels = {}
    print("LABELS kosong -> sequence dibangun tanpa label (inferensi/analisis saja).")
    print("Notebook 06 akan melaporkan verdict 'INFERENSI SAJA'.")
"""),
        md("""
## 05.5 — Bentuk sequence & split per klip

Split dilakukan **per klip**, bukan per window. Window dari klip yang sama
saling tumpang tindih (stride 8, panjang 48 → tumpang tindih 5/6), jadi
membaginya acak membuat validasi mengukur hafalan dan loss validasi turun
manis walaupun model tidak menggeneralisasi.

Dengan satu klip per kelas dan `val_frac/test_frac > 0`, `split_report` akan
mengosongkan val/test dan memberi peringatan. Itu hasil yang benar untuk empat
sampel — bukan bug yang perlu diakali dengan menurunkan fraksi.
"""),
        code("""
from mpstick.dataset import (SequenceConfig, samples_from_features, split_clips,
                             split_report, build_sequences, save_sequences, class_balance)

SEQ_CFG = SequenceConfig(
    seq_len=48,        # ~1.6 detik @30fps: satu gerakan drill utuh
    stride=8,          # tumpang tindih 5/6 antar window
    # Mengikuti `mode_utama` dari sel 05.3, bukan hardcode "both": kalau
    # stick_all.csv tidak ada, mode_utama = "body" dan seluruh sel ini harus
    # jalan di mode itu. Hardcode "both" membuat notebook MATI di sini
    # (ValueError dari samples_from_features) tepat ketika mode body sedang
    # diuji -- padahal mode body justru yang harus tetap bisa dilatih.
    mode=mode_utama,   # "body" | "stick" | "both"
    val_frac=0.25,
    test_frac=0.25,
    seed=42,
)

samples = samples_from_features(feats, mode=SEQ_CFG.mode, labels=labels)
split = split_clips(samples, SEQ_CFG)
rep = split_report(split, SEQ_CFG)

print("split:", rep["counts"], "| grouping:", rep["grouping"])
for w in rep["warnings"]:
    print("PERINGATAN:", w)

tr = build_sequences(split["train"], SEQ_CFG)
va = build_sequences(split["val"], SEQ_CFG) if split["val"] else None
te = build_sequences(split["test"], SEQ_CFG) if split["test"] else None

print(f"\\\\ntrain: {len(tr)} window, bentuk {tr.X.shape}, dim {tr.dim}")
print(f"val  : {len(va) if va else 0} window")
print(f"test : {len(te) if te else 0} window")
print("kelas train:", class_balance(tr.y, tr.label_names))
"""),
        md("""
## 05.6 — Simpan per mode

Disimpan per mode supaya notebook 06 bisa membandingkan body/stick/both
tanpa membangun ulang, dan agar tiga varian itu benar-benar memakai matriks
fitur yang identik (bukan hasil ekstraksi ulang yang bisa berbeda).

Mode yang mustahil (mis. `stick` tanpa `stick_all.csv`) akan **gagal dengan
pesan**, bukan menghasilkan tensor berisi NaN — `samples_from_features` menolak
mode yang bloknya tidak ada di fitur.
"""),
        code("""
saved = {}
for mode in ("body", "stick", "both"):
    cfg_m = SequenceConfig(seq_len=SEQ_CFG.seq_len, stride=SEQ_CFG.stride, mode=mode,
                           val_frac=SEQ_CFG.val_frac, test_frac=SEQ_CFG.test_frac,
                           seed=SEQ_CFG.seed)
    try:
        smp = samples_from_features(feats, mode=mode, labels=labels)
    except ValueError as exc:
        print(f"{mode:6} DILEWATI: {str(exc)[:110]}")
        continue
    sp = split_clips(smp, cfg_m)
    if not sp["train"]:
        print(f"{mode:6} DILEWATI: train kosong")
        continue
    # Simpan KETIGA partisi, bukan hanya train.
    #
    # Kalau hanya train yang disimpan, notebook 06 tidak bisa memakai kembali
    # split yang sudah sah — ia harus memecah ulang, dan memecah ulang 8 klip
    # menghasilkan 1 klip per kelas di val/test (verdict TIDAK BERMAKNA) sambil
    # membuang holdout 2+2 klip yang sebenarnya sudah tersedia.
    for part in ("train", "val", "test"):
        if not sp[part]:
            continue
        bp = build_sequences(sp[part], cfg_m)
        path = save_sequences(bp, os.path.join(OUT_DIR, f"seq_{mode}_{part}.npz"),
                              meta={"seq_cfg": {k: str(v) for k, v in cfg_m.__dict__.items()},
                                    "labels": labels, "partisi": part,
                                    "split": rep["counts"],
                                    "clips": sorted({s.clip for s in sp[part]})})
        if part == "train":
            saved[mode] = path
        print(f"{mode:6} {part:5} {len(bp):4d} window  dim {bp.dim:3d}  "
              f"{len({s.clip for s in sp[part]})} klip  -> {os.path.basename(path)}")

print(f"\\\\n{len(saved)} mode tersimpan di {OUT_DIR}. Lanjut ke notebook 06.")
"""),
    ]
    return notebook(cells, "05 Build LSTM Sequences")


def build_06() -> dict:
    cells = [
        md("""
# 06 — Training & Perbandingan LSTM (Tahap 6b)

Melatih tiga varian fitur dan membandingkannya:

| mode | isi | hipotesis |
|---|---|---|
| `body` | landmark tubuh + sudut sendi + kecepatan | gerakan drill terlihat dari postur |
| `stick` | dua ujung tongkat + polar + kecepatan sudut | tongkat adalah alat utama; lintasannya paling informatif |
| `both` | gabungan | biasanya terbaik, tapi tidak otomatis |

## Kenapa perbandingannya harus dikontrol ketat

Tiga varian dijalankan dengan **split klip yang sama, seed yang sama,
arsitektur yang sama**. Hanya matriks fiturnya yang berbeda. Tanpa kontrol ini,
selisih akurasi antar mode tidak bisa disimpulkan — bisa saja berasal dari
inisialisasi bobot yang kebetulan lebih baik.

## Yang tidak akan dilakukan notebook ini

Menampilkan "Akurasi: 100%". Dengan satu klip per kelas, akurasi sempurna
berarti model menghafal. `verdict` di setiap evaluasi menyatakan apakah angka
itu layak dipercaya, dan untuk dataset 4 sampel jawabannya **tidak**.

Yang bisa dibuktikan dengan data ini:

- pipeline berjalan end-to-end tanpa error
- ketiga mode menghasilkan tensor dengan dimensi yang benar
- training menurunkan loss, jadi gradien mengalir
- protokol evaluasi (per klip, bukan per window) bekerja

Yang **tidak** bisa dibuktikan: bahwa model bisa mengenali gerakan drill.
"""),
        md("## 06.0 — Setup"),
        code(SETUP_PKG),
        code("""
import subprocess, sys
# torch sudah ada di image Kaggle (CPU atau GPU). Baris ini hanya memastikan.
try:
    import torch
    print(f"torch {torch.__version__} | cuda: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch"], check=True)
    import torch; print("torch dipasang:", torch.__version__)
"""),
        code(PATHS_IN_06),
        md("""
## 06.1 — Muat sequence hasil notebook 05

Kalau notebook 05 dijalankan di sesi lain, unggah `seq_*.npz` +
`seq_*.meta.json` sebagai Kaggle Dataset dan arahkan `SEQ_DIR` ke sana.
"""),
        code("""
SEQ_DIR = OUT_DIR
MODES = ("body", "stick", "both")
PARTISI = ("train", "val", "test")

# SEQ_DIR boleh menunjuk FOLDER atau satu FILE .npz. Diisi file, ia dianggap
# bentuk lama satu-file: foldernya diambil, dan nama file itu diprioritaskan.
_seq_file_khusus = None
if SEQ_DIR.endswith(".npz"):
    _seq_file_khusus = os.path.basename(SEQ_DIR)
    SEQ_DIR = os.path.dirname(SEQ_DIR) or "."
    print(f"SEQ_DIR menunjuk satu file: {_seq_file_khusus} -> folder {SEQ_DIR}")

# Kalau di SEQ_DIR belum ada apa-apa, coba folder yang biasanya dipakai untuk
# mengunggah hasil notebook 05. Dicetak di mana ketemu, bukan gagal diam-diam.
if not any(os.path.exists(os.path.join(SEQ_DIR, f"seq_{m}_{p}.npz"))
           for m in MODES for p in PARTISI) and \
   not any(os.path.exists(os.path.join(SEQ_DIR, f"seq_{m}.npz")) for m in MODES):
    for _alt in ("/kaggle/input/datasets/faruqfarhan/seqdir",
                 "/kaggle/input/seqdir",
                 "/kaggle/input/seq-body", "/kaggle/input/seq_body",
                 "/kaggle/working/out"):
        if _alt == SEQ_DIR or not os.path.isdir(_alt):
            continue
        if any(os.path.exists(os.path.join(_alt, f"seq_{m}_{p}.npz"))
               for m in MODES for p in PARTISI):
            print(f"SEQ_DIR pindah ke {_alt} (di {SEQ_DIR} tidak ada seq_*.npz)")
            SEQ_DIR = _alt
            break

# Bentuk yang diutamakan: satu file per (mode, partisi), ditulis notebook 05.
# Split per klip sudah dihitung di sana, jadi notebook ini TIDAK mengulanginya.
split_paths = {m: {p: os.path.join(SEQ_DIR, f"seq_{m}_{p}.npz") for p in PARTISI}
               for m in MODES if os.path.exists(os.path.join(SEQ_DIR, f"seq_{m}_train.npz"))}

# Bentuk lama: satu file per mode, isinya hanya partisi train. Kalau ini yang
# dipakai, split harus diulang di sini — dan itu menghasilkan 1 klip per kelas
# di val/test. Peringatannya dicetak, bukan disembunyikan.
single_paths = {m: os.path.join(SEQ_DIR, f"seq_{m}.npz") for m in MODES}
if _seq_file_khusus:                      # bentuk lama: satu file, nama dari user
    single_paths = {"body": os.path.join(SEQ_DIR, _seq_file_khusus)}
    if not os.path.exists(single_paths["body"]):
        print(f"PERINGATAN: {single_paths['body']} tidak ada, dilewati")
        single_paths = {}
single_paths = {m: p for m, p in single_paths.items() if os.path.exists(p)}
single_paths = {m: p for m, p in single_paths.items() if m not in split_paths}

if split_paths:
    print("split tersimpan dari notebook 05:", sorted(split_paths))
    for m, ps in split_paths.items():
        kurang = [p for p in PARTISI if not os.path.exists(ps[p])]
        if kurang:
            print(f"  PERINGATAN {m}: partisi tidak lengkap, hilang {kurang}")
elif single_paths:
    print("PERINGATAN: hanya seq_<mode>.npz (berisi TRAIN saja) yang ditemukan.")
    print("  Split akan DIULANG di sini dari klip train itu, sehingga val/test")
    print("  berisi potongan klip yang sudah dilatih -> akurasinya tidak sah.")
    print("  Jalankan notebook 05 versi terbaru agar seq_<mode>_train/val/test.npz")
    print("  tersedia.", sorted(single_paths))
else:
    raise FileNotFoundError(
        "tidak ada seq_*.npz di " + str(SEQ_DIR) + ". "
        "SEQ_DIR boleh diisi folder ATAU satu file .npz. "
        "Yang dicari: seq_<mode>_train/val/test.npz, atau seq_<mode>.npz."
    )
"""),
        code("""
from mpstick.dataset import load_sequences

batches = {}
batches_split = {}
for mode in sorted(split_paths):
    bagian = {}
    for p in PARTISI:
        f = split_paths[mode][p]
        if not os.path.exists(f):
            continue
        bagian[p], _ = load_sequences(f)
    batches_split[mode] = bagian
    b = bagian.get("train", next(iter(bagian.values())))
    print(f"{mode:6} {len(b):4d} window train  L={b.seq_len}  D={b.dim}  "
          f"klip={len(set(str(c) for c in b.clip_id))}  label={sorted(set(b.y.tolist()))}")

for mode in sorted(single_paths):
    b, meta = load_sequences(single_paths[mode])
    batches[mode] = b
    print(f"{mode:6} {len(b):4d} window  L={b.seq_len}  D={b.dim}  "
          f"klip={len(set(str(c) for c in b.clip_id))}  label={sorted(set(b.y.tolist()))}")

# Semua mode harus melihat klip yang sama. Kalau tidak, perbandingan tidak sah:
# perbedaan hasil bisa berasal dari data yang berbeda, bukan dari fiturnya.
# Sumber pembanding: partisi train tiap mode (bentuk baru), atau batch tunggal
# (bentuk lama). `batches` bisa kosong saat partisi tersimpan yang dipakai,
# dan `next(iter({}))` akan melempar StopIteration di tengah notebook.
train_per_mode = {m: bagian["train"] for m, bagian in batches_split.items()
                  if "train" in bagian}
train_per_mode.update(batches)

clip_sets = {m: set(str(c) for c in b.clip_id) for m, b in train_per_mode.items()}
if not clip_sets:
    print("\\ntidak ada batch train untuk dibandingkan (periksa sel sebelumnya)")
else:
    first_mode = sorted(clip_sets)[0]
    first = clip_sets[first_mode]
    same = all(s == first for s in clip_sets.values())
    print(f"\\nklip train identik di semua mode (acuan: {first_mode}): {same}")
    if not same:
        for m in sorted(clip_sets):
            print(" ", m, sorted(clip_sets[m]))
        print("PERBANDINGAN TIDAK SAH: klip berbeda antar mode.")
    for m in sorted(clip_sets):
        print(f"  {m:6} {len(clip_sets[m])} klip train")
"""),
        md("""
## 06.2 — Latih satu mode (verifikasi cepat)

Sebelum membandingkan tiga mode, latih satu dengan epoch kecil. Tujuannya
memastikan bentuk tensor, masking, dan fungsi loss cocok. Kalau di sini NaN
muncul, tidak perlu menunggu tiga training selesai untuk tahu ada masalah.
"""),
        code("""
from mpstick.lstm import TrainConfig, train_model, evaluate, pick_device

# Sumber batch: `train_per_mode` (sel sebelumnya) mencakup partisi tersimpan
# maupun bentuk lama. Memakai `batches` langsung akan StopIteration ketika
# yang tersedia hanya seq_<mode>_{train,val,test}.npz.
_sumber = train_per_mode if train_per_mode else batches
if not _sumber:
    raise FileNotFoundError(
        "tidak ada batch untuk dilatih. Periksa sel 06.1: harus ada "
        "seq_<mode>_train.npz atau seq_<mode>.npz di SEQ_DIR."
    )
MODE = "both" if "both" in _sumber else sorted(_sumber)[0]
b = _sumber[MODE]
print(f"smoke-test pada mode: {MODE} ({len(b)} window)")

TRAIN_CFG = TrainConfig(
    hidden=96,
    layers=2,
    dropout=0.3,
    bidirectional=True,
    lr=3e-3,
    weight_decay=1e-4,
    batch_size=32,
    epochs=60,
    patience=12,
    seed=42,
    device="auto",
    head="mean",       # "mean" = rata-rata berbobot topeng; "last" = state terakhir
)

DEV = pick_device("auto")
# Jumlah kelas dari label yang benar-benar ada di batch ini, bukan dari
# `y.max()+1` saja: kalau kelas terakhir hanya muncul di val, ruang kelas
# akan lebih kecil dari labelnya dan evaluasi menilai kelas yang tidak ada.
n_classes = max(len(b.label_names), int(b.y.max()) + 1) if (b.y >= 0).any() else 2
print(f"mode={MODE} dim={b.dim} kelas={n_classes} device={DEV}")

# Latihan singkat 3 epoch dulu, semata-mata memeriksa jalurnya jalan dan
# loss-nya finite. Training sebenarnya ada di sel perbandingan di bawah.
import dataclasses
_smoke_cfg = dataclasses.replace(TRAIN_CFG, epochs=3) if dataclasses.is_dataclass(TRAIN_CFG) \
    else TrainConfig(**{**TRAIN_CFG.__dict__, "epochs": 3})
model, res = train_model(b, None, n_classes, _smoke_cfg)
print("parameter:", res.n_params, "| detik:", round(res.seconds, 1))


def _losses(hist):
    out = []
    for h in hist or []:
        out.append(h["train_loss"] if isinstance(h, dict) else float(h.train_loss))
    return out


_loss = _losses(res.history)
print("loss epoch:", [round(v, 4) for v in _loss])

import math
if any(not math.isfinite(v) for v in _loss):
    print("")
    print("LOSS TIDAK FINITE. Periksa: NaN pada fitur, lr terlalu besar,")
    print("atau kelas dengan bobot ekstrem. Jangan lanjut ke perbandingan.")
else:
    print("")
    print("loss finite -> lanjut ke perbandingan tiga mode")
"""),
        md("""
## 06.3 — Bandingkan body / stick / both

Split klip, seed, dan arsitektur dikunci sama. Yang berbeda hanya fitur.

Perhatikan kolom `verdict`: untuk data ini isinya akan menyatakan bahwa angka
akurasinya **tidak bermakna**, dan itu memang hasil yang benar — bukan tanda
pipeline gagal.
"""),
        code("""
import json
import numpy as np
import pandas as pd
from mpstick.dataset import SequenceConfig, rebuild_clip_samples
from mpstick.lstm import TrainConfig, comparison_table

# Rekonstruksi satu ClipSample per klip lewat fungsi paket, BUKAN dengan
# menumpuk batch.X.
#
# Kenapa: X berisi window bertumpang-tindih (stride), bukan deret waktu.
# `batch.X[idxs].reshape(-1, batch.dim)` menyambung 8 frame ekor window ke-k
# dengan 40 frame kepala window ke-(k+1), jadi potongan waktunya melompat.
# Terukur pada 12 klip / 890 window: 5231 window terbentuk (5.88x) dan 86.5%
# di antaranya bukan potongan waktu yang sah. Model tetap melatih dan akurasi
# tetap tercetak, jadi kerusakannya tidak terlihat dari angka.
#
# `rebuild_clip_samples` memakai `start[i]` sehingga deret tiap klip pulih
# byte-per-byte (diuji: 166 window -> 166 window identik, 0 lompatan).
# Partisi tersimpan: tidak perlu rekonstruksi. Potongan train/val/test sudah
# dihitung notebook 05 dan dipakai apa adanya.
# Bentuk lama: hanya train yang ada -> rekonstruksi deret per klip lewat
# `rebuild_clip_samples` supaya split bisa diulang dengan benar.
samples_by_mode = {}
for mode, batch in batches.items():
    smp = rebuild_clip_samples(batch)
    samples_by_mode[mode] = smp
    print(f"{mode:6} {len(smp)} klip, {sum(len(s.X) for s in smp)} baris "
          f"(direkonstruksi dari `start`)")

if batches_split:
    print(f"mode dengan partisi tersimpan: {sorted(batches_split)} "
          f"(split TIDAK diulang)")

from mpstick.dataset import (build_sequences, split_clips, split_report,
                             assert_no_clip_leak, class_balance)
from mpstick.lstm import train_model, evaluate, pick_device

TRAIN_CFG_FULL = TrainConfig(**{**TRAIN_CFG.__dict__})
DEV = pick_device("auto")

# Mode yang dipakai = partisi tersimpan + bentuk lama. Untuk mode partisi,
# `smp` sengaja None: split-nya tidak diulang.
mode_semua = sorted(set(batches_split) | set(samples_by_mode))
results = {}
MODELS = {}
for mode in mode_semua:
    smp = samples_by_mode.get(mode)
    cfg_m = SequenceConfig(seq_len=48, stride=8, mode=mode,
                           val_frac=0.25, test_frac=0.25, seed=42)

    if mode in batches_split:
        # Split sudah dihitung notebook 05 dan tersimpan per partisi. Diulang
        # di sini hanya akan memecah klip train lagi -> 1 klip/kelas di
        # val/test. Pakai apa yang ada.
        bagian = batches_split[mode]
        tr = bagian["train"]
        va = bagian.get("val")
        te = bagian.get("test")
        rep = {"counts": {k: len(v) for k, v in bagian.items()},
               "counts_mode": "tersimpan (tidak dihitung ulang)",
               "clips_per_part": {k: len({str(c) for c in v.clip_id})
                                  for k, v in bagian.items()},
               "n_clips": sum(len({str(c) for c in v.clip_id}) for v in bagian.values()),
               "warnings": []}
    else:
        # Bentuk lama: hanya train yang tersimpan -> split harus diulang.
        if smp is None:
            results[mode] = {"mode": mode, "status": "GAGAL",
                             "reason": "tidak ada sampel untuk mode ini"}
            continue
        split = split_clips(smp, cfg_m)
        rep = split_report(split, cfg_m)
        rep["counts_mode"] = "DIHITUNG ULANG dari klip train (val/test tidak sah)"
        if not split["train"]:
            results[mode] = {"mode": mode, "status": "GAGAL", "reason": "train kosong"}
            continue
        try:
            tr = build_sequences(split["train"], cfg_m)
            va = build_sequences(split["val"], cfg_m) if split["val"] else None
            te = build_sequences(split["test"], cfg_m) if split["test"] else None
        except ValueError as exc:
            results[mode] = {"mode": mode, "status": "GAGAL", "reason": str(exc)}
            print(mode, "GAGAL:", exc)
            continue

    if va is not None:
        assert_no_clip_leak(tr, va, "val")
    if te is not None:
        assert_no_clip_leak(tr, te, "test")

    # Jumlah kelas dari SEMUA partisi, bukan dari train saja. Kalau kelas
    # terakhir hanya muncul di val, `tr.y.max()+1` menghasilkan ruang kelas
    # lebih kecil dari label yang sebenarnya ada.
    all_y = np.concatenate([tr.y] + [p.y for p in (va, te) if p is not None])
    nc = max(len(tr.label_names), int(all_y.max()) + 1) if (all_y >= 0).any() else 2
    model_m, res_m = train_model(tr, va, nc, TRAIN_CFG_FULL)
    MODELS[mode] = model_m

    def hist_rows(h):
        out = []
        for e in (h or []):
            out.append(dict(e) if isinstance(e, dict) else
                       {k: getattr(e, k) for k in dir(e) if not k.startswith("_")})
        return out

    results[mode] = {
        "mode": mode, "status": "OK", "dim": tr.dim, "split": rep,
        "n_train_windows": len(tr),
        "n_val_windows": len(va) if va else 0,
        "n_test_windows": len(te) if te else 0,
        "n_classes": nc,
        "class_balance_train": class_balance(tr.y, tr.label_names),
        "train": {"best_epoch": res_m.best_epoch, "best_score": res_m.best_score,
                  "stopped_early": res_m.stopped_early, "n_params": res_m.n_params,
                  "seconds": round(res_m.seconds, 1), "device": res_m.device,
                  "notes": res_m.notes},
        "history": hist_rows(res_m.history),
        "eval_train": evaluate(model_m, tr, nc, tr.label_names, res_m.device),
        **({"eval_val": evaluate(model_m, va, nc, tr.label_names, res_m.device)} if va else {}),
        **({"eval_test": evaluate(model_m, te, nc, tr.label_names, res_m.device)} if te else {}),
    }
    print(f"{mode:6} OK  dim={tr.dim:3d}  kelas={nc}  train={len(tr):4d}  "
          f"val={len(va) if va else 0:3d}  test={len(te) if te else 0:3d}  "
          f"acc_clip={results[mode]['eval_train'].get('acc_clip')}  "
          f"best_epoch={res_m.best_epoch}")

    # Verdict ditulis terpisah dari angka: akurasi window yang tinggi dari
    # sedikit klip bukan bukti performa. Yang menentukan `clips_per_class`.
    cpc = results[mode]["eval_train"].get("clips_per_class", {})
    if len(tr.label_names) > 1 and cpc and min(cpc.values()) < 3:
        print(f"       PERINGATAN: kelas tersedikit hanya {min(cpc.values())} klip. "
              "Angka akurasi belum layak dilaporkan sebagai performa model.")

# ---------------------------------------------------------------------------
# Simpan bobot. Tanpa ini notebook selesai tanpa menghasilkan model: yang
# tersisa hanya lstm_report.json dan gambar loss, dan tidak ada yang bisa
# dipakai untuk inferensi. `lstm_<mode>.pt` (state_dict) + `lstm_<mode>.json`
# (label, dim, seq_len, train_cfg) adalah pasangan yang dibutuhkan konsumen.
# ---------------------------------------------------------------------------
import os
import torch

ARTEFAK_DIR = os.path.join(OUT_DIR, "model")
os.makedirs(ARTEFAK_DIR, exist_ok=True)
artefak = {}
for mode, entri in results.items():
    model_m = MODELS.get(mode)
    if model_m is None or entri.get("status") != "OK":
        continue
    pt = os.path.join(ARTEFAK_DIR, f"lstm_{mode}.pt")
    js = os.path.join(ARTEFAK_DIR, f"lstm_{mode}.json")
    torch.save(model_m.state_dict(), pt)
    with open(js, "w", encoding="utf-8") as fh:
        json.dump(entri, fh, indent=2, ensure_ascii=False, default=str)
    artefak[mode] = {"pt": pt, "json": js,
                     "kb": round(os.path.getsize(pt) / 1024, 1),
                     "dim": entri.get("dim"),
                     "n_classes": entri.get("n_classes"),
                     "label_names": list(entri.get("eval_train", {}).get("label_names", []) or [])}

print("artefak model:", ARTEFAK_DIR)
for mode, a in artefak.items():
    print(f"  {mode:6} {a['kb']:>7.1f} KB  dim={a['dim']}  kelas={a['n_classes']}  "
          f"label={a['label_names']}")
if not artefak:
    print("  TIDAK ADA — periksa status mode di atas")

table = comparison_table(results)
display(pd.DataFrame(table))
"""),
        md("""
## 06.4 — Kurva training

Kalau loss training turun sementara loss validasi naik, model menghafal. Dengan
data sekecil ini keduanya akan terjadi pada hampir semua konfigurasi — yang
penting adalah melihatnya, bukan menganggapnya kegagalan tak terduga.
"""),
        code("""
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, max(1, len(results)), figsize=(5 * max(1, len(results)), 3.5),
                         squeeze=False)
for ax, (mode, r) in zip(axes[0], results.items()):
    if r.get("status") != "OK" or not r.get("history"):
        ax.set_title(f"{mode}: gagal")
        ax.axis("off")
        continue
    ep = [h["epoch"] for h in r["history"]]
    ax.plot(ep, [h["train_loss"] for h in r["history"]], label="train")
    if any("val_loss" in h for h in r["history"]):
        ax.plot(ep, [h.get("val_loss", np.nan) for h in r["history"]], label="val")
    ax.set_title(f"{mode} (dim {r['dim']})")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "lstm_loss.png"), dpi=110)
plt.show()
print("grafik:", os.path.join(OUT_DIR, "lstm_loss.png"))
"""),
        md("""
## 06.4b — Evaluasi Validasi Silang: LOOCV, LOVO & Peluang Tebak

Evaluasi pada data sekecil ini rawan overfit atau bias split beruntung:
1. **LOOCV (Leave-One-Clip-Out)**: Menahan satu klip per fold (12 fold pada dataset 12-klip, 28 fold pada dataset02).
2. **LOVO (Leave-One-Video/Location-Out)**: Menahan seluruh rekaman satu lokasi/subjek per fold (7 fold lokasi pada dataset02). Ini pengukur generalisasi paling jujur agar model terbukti mempelajari gerakan, bukan menghafal latar atau orang.
3. **Peluang Tebak (Chance Level) & Lift**: Peluang tebak acak adalah `1 / n_kelas` (0.500 untuk 2 kelas, 0.250 untuk 4 kelas). Akurasi mentah harus selalu dinilai terhadap peluang tebak: `lift_vs_peluang = acc / peluang`. Bila lift < 1.5x, model belum bermakna di atas menebak acak.

Sel di bawah hanya berjalan kalau `samples_by_mode` tersedia (jalur rekonstruksi).
Pada jalur partisi tersimpan, LOOCV/LOVO tidak bisa dijalankan tanpa menggabungkan
kembali partisi.
"""),
        code("""
from mpstick.dataset import loocv_folds, lovo_folds, loocv_report, split_report as _sr

try:
    from mpstick.dataset import _loocv_verdict
except ImportError:
    def _loocv_verdict(n: int, mean: float, std: float, peluang: float = 0.5) -> str:
        if n < 5: return f"INDIKATIF SAJA: hanya {n} fold (efektif < 5)"
        layak = 1.8 * peluang
        sinyal = 1.5 * peluang
        if mean >= layak and std <= 0.10: return "LAYAK: konsisten tinggi"
        if mean >= layak: return f"TIDAK KONSISTEN: mean {mean:.2f} tetapi std {std:.2f}"
        if mean >= sinyal: return "INDIKATIF: ada sinyal, belum layak sertifikasi"
        return f"TIDAK BERMAKNA: mean {mean:.2f} dekat tebakan acak ({peluang:.3f})"

loocv_hasil = {}
loocv_ringkas = {}
lovo_hasil = {}
lovo_ringkas = {}

if not samples_by_mode:
    print("LOOCV/LOVO dilewati: partisi tersimpan dipakai, deret klip tidak direkonstruksi.")
    print("Untuk menjalankan LOOCV/LOVO, pakai dataset 05b (satu seq_<mode>.npz)")
    print("atau jalankan notebook ini dengan partisi digabung lebih dulu.")
else:
    # 1. Subjek/lokasi untuk LOVO.
    #
    # Sumbernya HARUS metadata yang benar-benar mencatat lokasi rekaman. Kalau
    # tidak ada, LOVO DILEWATI dengan alasan yang dicetak -- bukan ditebak.
    #
    # KENAPA TIDAK MENEBAK dari nomor seri (mis. (series-1)//4+1): di dataset02
    # satu klip = satu BERKAS per seri, jadi 4 klip berurutan TIDAK berasal dari
    # satu lokasi. Tebakan itu menghasilkan 7 "lokasi" karangan, LOVO tetap
    # mencetak angka, dan angkanya tidak mengukur apa pun. Angka yang salah
    # lebih berbahaya daripada tidak ada angka.
    #
    # KENAPA kolom `location`, BUKAN `video`: di dataset02 satu entri video =
    # satu berkas, sehingga `video` unik per klip dan LOVO berubah jadi LOOCV
    # 28 fold yang berpura-pura jadi LOVO 7 fold.
    import glob
    subj_map = {}
    _sumber_subjek = None

    # (a) sidecar seq_*.meta.json -- ditulis notebook 05b bersama split-nya,
    #     jadi paling otoritatif: subjeknya persis yang dipakai saat split.
    for _mode in sorted(samples_by_mode):
        _mp = os.path.join(SEQ_DIR, f"seq_{_mode}.meta.json")
        if os.path.exists(_mp):
            try:
                _m = json.load(open(_mp, encoding="utf-8"))
                if _m.get("subjects"):
                    subj_map = {str(k): str(v) for k, v in _m["subjects"].items()}
                    _sumber_subjek = _mp
                    break
            except Exception as _e:
                print(f"meta {os.path.basename(_mp)} tidak terbaca: {_e}")

    # (b) manifest 01b -- hanya kalau punya kolom `location`.
    if not subj_map:
        _hits = []
        for _pat in ("/kaggle/input/**/clips_manifest.csv",
                     "/kaggle/working/**/clips_manifest.csv"):
            _hits += glob.glob(_pat, recursive=True)
        if _hits:
            try:
                _mdf = pd.read_csv(_hits[0])
                if "location" in _mdf.columns:
                    for _, _r in _mdf.iterrows():
                        if pd.notna(_r.get("location")):
                            subj_map[str(_r["clip"]).replace(".mp4", "")] = str(_r["location"])
                    _sumber_subjek = _hits[0]
                else:
                    print(f"manifest {_hits[0]} tidak punya kolom `location` -- "
                          f"potong ulang klip lewat 01b versi sekarang. LOVO dilewati.")
            except Exception as _e:
                print(f"Gagal membaca manifest: {_e}")

    if subj_map:
        print(f"subjek LOVO: {len(subj_map)} klip, "
              f"{len(set(subj_map.values()))} lokasi -- dari {_sumber_subjek}")
        for _mode, _smp in samples_by_mode.items():
            for _s in _smp:
                _s.subject = subj_map.get(_s.clip)   # None kalau tidak tercatat
    else:
        print("subjek LOVO tidak diketahui: tidak ada meta `subjects` maupun "
              "manifest berkolom `location`.")
        print("  LOVO akan dilewati (split per lokasi mustahil tanpa lokasi). "
              "LOOCV tetap jalan; jalankan 05b versi sekarang agar meta "
              "`subjects` ikut tersimpan.")

    mode_eval = sorted(samples_by_mode)
    print(f"mode evaluasi: {mode_eval}")

    for mode in mode_eval:
        smp = samples_by_mode[mode]
        all_labels = sorted({s.label_name for s in smp if getattr(s, "label_name", None) is not None})
        n_kls = len(all_labels) if len(all_labels) >= 2 else (
            max([s.label for s in smp if getattr(s, "label", None) is not None] + [1]) + 1
        )
        peluang = 1.0 / max(n_kls, 1)

        # ------------------- A. LOOCV (Leave-One-Clip-Out) -------------------
        folds = loocv_folds(smp, None)
        print()
        print(f"=== {mode} [LOOCV]: {len(folds)} fold (kelas={n_kls}, peluang tebak={peluang:.3f}) ===")
        catatan = []
        for held in folds:
            cfg_f = SequenceConfig(seq_len=cfg_m.seq_len if 'cfg_m' in dir() else 48,
                                   stride=cfg_m.stride if 'cfg_m' in dir() else 8,
                                   mode=mode, val_frac=0.0, test_frac=0.0,
                                   seed=42, loocv_holdout=held)
            sp = split_clips(smp, cfg_f)
            if not sp["train"] or not sp["val"]:
                print(f"  {held:>10} dilewati: train/val kosong")
                continue
            tr_f = build_sequences(sp["train"], cfg_f)
            va_f = build_sequences(sp["val"], cfg_f)
            assert_no_clip_leak(tr_f, va_f, "LOOCV")

            kelas_train = sorted({int(v) for v in tr_f.y if int(v) >= 0})
            if len(kelas_train) < 2:
                print(f"  {held:>10} dilewati: train hanya {len(kelas_train)} kelas "
                      f"{kelas_train} — tidak bisa mengklasifikasi")
                catatan.append({"held": held, "acc_window": None, "acc_clip": None,
                                "benar": None, "best_epoch": None, "val_loss": None,
                                "dilewati": f"train {len(kelas_train)} kelas"})
                continue
            nc_f = max(kelas_train) + 1
            mdl, res_f = train_model(tr_f, va_f, nc_f, TRAIN_CFG_FULL)
            ev = evaluate(mdl, va_f, nc_f, tr_f.label_names, res_f.device)

            pred = ev.get("pred_per_clip") or {}
            benar = None
            duga = asli = None
            for k, v in pred.items():
                if str(k) == str(held):
                    if isinstance(v, dict):
                        benar = v.get("benar")
                        duga = v.get("pred_name")
                        asli = v.get("y_true_name")
                    else:
                        benar = bool(v)
            catatan.append({
                "held": held,
                "acc_window": ev.get("acc_window"),
                "acc_clip": ev.get("acc_clip"),
                "benar": benar,
                "asli": asli,
                "dugaan": duga,
                "best_epoch": res_f.best_epoch,
                "val_loss": (res_f.history[-1].get("val_loss")
                             if res_f.history else None),
            })
            print(f"  {held:>10} acc_window={ev.get('acc_window')}  "
                  f"asli={asli} duga={duga} benar={benar}  best_epoch={res_f.best_epoch}")
        loocv_hasil[mode] = catatan
        ringkas = loocv_report(catatan, n_classes=n_kls)
        loocv_ringkas[mode] = ringkas
        print()
        print(f"--- Ringkasan LOOCV {mode} ---")
        for k, v in ringkas.items():
            print(f"  {k:22}: {v}")

        # ------------------- B. LOVO (Leave-One-Video/Location-Out) ----------
        try:
            v_folds = lovo_folds(smp, None)
        except Exception as _e:
            v_folds = []
            print(f"LOVO dilewati untuk mode {mode}: {_e}")

        if len(v_folds) >= 2:
            print()
            print(f"=== {mode} [LOVO]: {len(v_folds)} fold lokasi/subjek (peluang tebak={peluang:.3f}) ===")
            lovo_catatan = []
            for held_subj in v_folds:
                cfg_v = SequenceConfig(seq_len=cfg_m.seq_len if 'cfg_m' in dir() else 48,
                                       stride=cfg_m.stride if 'cfg_m' in dir() else 8,
                                       mode=mode, val_frac=0.0, test_frac=0.0,
                                       seed=42, lovo_holdout=held_subj)
                sp_v = split_clips(smp, cfg_v)
                if not sp_v["train"] or not sp_v["val"]:
                    print(f"  {held_subj:>12} dilewati: train/val kosong")
                    continue
                tr_v = build_sequences(sp_v["train"], cfg_v)
                va_v = build_sequences(sp_v["val"], cfg_v)
                assert_no_clip_leak(tr_v, va_v, "LOVO")

                kelas_train_v = sorted({int(v) for v in tr_v.y if int(v) >= 0})
                if len(kelas_train_v) < 2:
                    print(f"  {held_subj:>12} dilewati: train hanya {len(kelas_train_v)} kelas")
                    continue
                nc_v = max(kelas_train_v) + 1
                mdl_v, res_v = train_model(tr_v, va_v, nc_v, TRAIN_CFG_FULL)
                ev_v = evaluate(mdl_v, va_v, nc_v, tr_v.label_names, res_v.device)

                acc_w = ev_v.get("acc_window")
                acc_c = ev_v.get("acc_clip")
                lovo_catatan.append({
                    "held_subject": held_subj,
                    "acc_window": acc_w,
                    "acc_clip": acc_c,
                    "n_clips_val": len(sp_v["val"]),
                    "best_epoch": res_v.best_epoch,
                })
                print(f"  Lokasi {held_subj:>12}: acc_clip={acc_c} (acc_window={acc_w}) "
                      f"val_clips={len(sp_v['val'])} best_epoch={res_v.best_epoch}")

            lovo_hasil[mode] = lovo_catatan
            accs_c = [f["acc_clip"] for f in lovo_catatan if f.get("acc_clip") is not None]
            if accs_c:
                arr_c = np.asarray(accs_c, dtype=float)
                mean_c = float(arr_c.mean())
                std_c = float(arr_c.std(ddof=0))
                lift_c = round(mean_c / peluang, 3) if peluang else None
                verdict_c = _loocv_verdict(len(accs_c), mean_c, std_c, peluang)
                v_ringkas = {
                    "n_fold": len(lovo_catatan),
                    "n_fold_dipakai": len(accs_c),
                    "n_kelas": n_kls,
                    "peluang_tebak": round(peluang, 4),
                    "lift_vs_peluang": lift_c,
                    "acc_clip_mean": round(mean_c, 4),
                    "acc_clip_std": round(std_c, 4),
                    "acc_clip_min": round(float(arr_c.min()), 4),
                    "acc_clip_max": round(float(arr_c.max()), 4),
                    "verdict": verdict_c,
                }
                lovo_ringkas[mode] = v_ringkas
                print()
                print(f"--- Ringkasan LOVO (Generalisasi Lokasi) {mode} ---")
                for k, v in v_ringkas.items():
                    print(f"  {k:22}: {v}")

if loocv_ringkas:
    with open(os.path.join(OUT_DIR, "loocv_report.json"), "w", encoding="utf-8") as fh:
        json.dump(loocv_ringkas, fh, indent=2, ensure_ascii=False, default=str)
    print("\\n[TABEL LOOCV]")
    display(pd.DataFrame(loocv_ringkas).T)

if lovo_ringkas:
    with open(os.path.join(OUT_DIR, "lovo_report.json"), "w", encoding="utf-8") as fh:
        json.dump(lovo_ringkas, fh, indent=2, ensure_ascii=False, default=str)
    print("\\n[TABEL LOVO - Generalisasi Lintas Lokasi]")
    display(pd.DataFrame(lovo_ringkas).T)
"""),
        md("""
## 06.5 — Baca verdict, jangan baca angka

Tabel ini yang harus dibaca sebelum menyimpulkan apa pun. `verdict` menyatakan
apakah akurasi layak dilaporkan; `clips_per_class` menunjukkan berapa **klip**
(bukan window) yang mendukung tiap kelas.
"""),
        code("""
for mode, r in results.items():
    if r.get("status") != "OK":
        print(f"{mode}: GAGAL — {r.get('reason')}")
        continue
    for part in ("eval_test", "eval_val", "eval_train"):
        ev = r.get(part)
        if not ev:
            continue
        print(f"{mode:6} {part:11} window={ev.get('n')}  acc_window={ev.get('acc_window')}  "
              f"acc_clip={ev.get('acc_clip')}")
        print(f"       klip per kelas: {ev.get('clips_per_class')}")
        print(f"       VERDICT: {ev.get('verdict')}")
    print()
"""),
        md("""
## 06.6 — Simpan hasil

Laporan JSON per mode. Untuk melanjutkan di sesi baru, unggah `OUT_DIR`
sebagai Kaggle Dataset.
"""),
        code("""
import json

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)

report_path = os.path.join(OUT_DIR, "lstm_report.json")
payload = {
    "results": results,
    "table": table,
    "train_cfg": TRAIN_CFG.__dict__,
    "loocv_ringkas": loocv_ringkas if "loocv_ringkas" in dir() else {},
    "lovo_ringkas": lovo_ringkas if "lovo_ringkas" in dir() else {},
}
with open(report_path, "w", encoding="utf-8") as fh:
    json.dump(jsonable(payload), fh, indent=2, ensure_ascii=False)
print("laporan:", report_path, f"({os.path.getsize(report_path)/1e3:.1f} KB)")
"""),
        md("""
## 06.7 — Langkah berikutnya (fase 2)

Yang dibutuhkan agar angka akurasi menjadi bermakna, berurutan menurut
dampaknya:

1. **Tambah rekaman dari subjek berbeda.** Split per subjek — model harus
   diuji pada orang yang tidak pernah dilihat. Ini satu-satunya cara mengukur
   generalisasi.
2. **Variasikan kondisi kamera.** Statis dan bergerak, jarak dekat dan jauh,
   sudut depan dan samping. Normalisasi skala bahu menyerap sebagian, bukan
   semuanya.
3. **Variasikan pencahayaan**, termasuk kondisi sore/hari mendung — MediaPipe
   paling rapuh di sini.
4. **Anotasi lebih banyak frame tongkat**, khususnya dengan motion blur.
5. **Konsistensi label.** Definisi kelas harus tertulis dan dipakai sama oleh
   semua pemberi label; dua orang yang menamai "putaran" secara berbeda akan
   menghasilkan label yang tidak bisa dipelajari.
6. **Baru setelah itu** menaikkan kapasitas model: `hidden`, `layers`,
   `bidirectional`, atau mencoba GRU/TCN sebagai pembanding.

Untuk asesmen satpam, pertanyaan yang harus dijawab lebih dulu bukan "akurasi
berapa" melainkan "kesalahan seperti apa yang bisa diterima". Model yang
melewatkan satu gerakan salah mungkin lebih baik daripada model yang sering
menuduh gerakan benar sebagai salah.
"""),
    ]
    return notebook(cells, "06 Train LSTM")


NOTEBOOKS = {
    "02_extract_pose_landmarks.ipynb": build_02,
    "03_annotate_and_train_stick.ipynb": build_03,
    "04_extract_stick_tracking.ipynb": build_04,
    "05_build_lstm_sequences.ipynb": build_05,
    "06_train_lstm.ipynb": build_06,
}


def main() -> None:
    for name, builder in NOTEBOOKS.items():
        nb = builder()
        path = os.path.join(HERE, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(nb, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        sizes = sum(len("".join(c["source"])) for c in nb["cells"])
        print(f"{name:44} {len(nb['cells']):2d} sel  {sizes:6d} char")


if __name__ == "__main__":
    main()
