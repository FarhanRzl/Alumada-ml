"""Kontrak data untuk ekstraksi pose — tanpa apa pun soal objek yang dipegang.

Kenapa modul ini ada: notebook ekstraksi menulis CSV pose, tahap fitur
membacanya. Kalau nama kolom berbeda satu karakter antar tahap, kegagalannya
baru terlihat jauh di hilir sebagai ValueError yang tidak informatif. Semua
nama kolom dan urutan landmark didefinisikan SEKALI di sini, dan setiap tahap
memvalidasi terhadapnya.

Konvensi absolut:
    - Koordinat disimpan dalam PIKsel (bukan ternormalisasi) supaya bisa
      digambar kembali dan dibandingkan dengan deteksi mentah. Normalisasi
      dilakukan nanti di tahap fitur, bukan saat penyimpanan.
    - Semua CSV memakai header `frame` sebagai kunci gabung.
    - `t` = detik sejak awal klip (bukan waktu absolut video sumber).
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# MediaPipe Pose — 33 landmark, urutan resmi
# --------------------------------------------------------------------------- #
# Urutan ini adalah kontrak keras MediaPipe. Jangan diubah urutannya.
POSE_LANDMARKS: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

LANDMARK_INDEX: dict[str, int] = {name: i for i, name in enumerate(POSE_LANDMARKS)}

assert len(POSE_LANDMARKS) == 33, "MediaPipe Pose harus 33 landmark"

# --------------------------------------------------------------------------- #
# Kolom CSV ekstraksi pose
# --------------------------------------------------------------------------- #
POSE_CSV_COLUMNS: tuple[str, ...] = (
    "clip",
    "series",
    "frame",
    "t",
    "pose_detected",
    "pose_confidence",
    # --- landmark inti, koordinat piksel ---
    "nose_x", "nose_y", "nose_v",
    "left_shoulder_x", "left_shoulder_y", "left_shoulder_v",
    "right_shoulder_x", "right_shoulder_y", "right_shoulder_v",
    "left_elbow_x", "left_elbow_y", "left_elbow_v",
    "right_elbow_x", "right_elbow_y", "right_elbow_v",
    "left_wrist_x", "left_wrist_y", "left_wrist_v",
    "right_wrist_x", "right_wrist_y", "right_wrist_v",
    "left_hip_x", "left_hip_y", "left_hip_v",
    "right_hip_x", "right_hip_y", "right_hip_v",
    "left_knee_x", "left_knee_y", "left_knee_v",
    "right_knee_x", "right_knee_y", "right_knee_v",
    "left_ankle_x", "left_ankle_y", "left_ankle_v",
    "right_ankle_x", "right_ankle_y", "right_ankle_v",
    # --- kualitas & konteks ---
    "frame_w",
    "frame_h",
    "roi_crop",          # 1 kalau frame ini didekode dari crop ROI (kamera bergerak)
    "backend",           # POSE | POSE_HEAVY | ROI_RECHECK
)

# Titik tubuh yang dipakai sebagai fitur (koordinat + visibility).
# Tiga belas ini cukup untuk merepresentasikan postur drill: batang tubuh
# (bahu-pinggul), dua lengan penuh, dan dua kaki untuk base stance.
#
# SENGAJA 13, bukan 17. Landmark yang dibuang dan alasannya:
#   heel, foot_index  hanya bermakna kalau kaki terlihat penuh; pada rekaman
#                 setengah badan titik-titik ini hampir selalu visibility < 0.5,
#                 jadi yang masuk model hanya noise imputasi
#   eye/ear/mouth     tidak bergerak relatif batang tubuh pada drill; menambah
#                 noise wajah yang tidak relevan
#
# Menambah titik berarti: tambah kolom di POSE_CSV_COLUMNS, lalu jalankan ulang
# tahap ekstraksi dan tahap fitur. Tidak bisa hanya menambah di sini.
BODY_POINTS: tuple[str, ...] = (
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
)


def validate_columns(columns, expected, name: str) -> None:
    """Gagal cepat kalau CSV yang dibaca tidak sesuai kontrak.

    Dipanggil di awal setiap tahap pembaca. Lebih baik gagal di baris pertama
    dengan pesan yang menyebut nama kolom hilang, daripada gagal di tengah
    proses dengan NaN yang tidak bisa dilacak.
    """
    have = set(columns)
    want = set(expected)
    missing = sorted(want - have)
    if missing:
        raise ValueError(
            f"kolom pada {name} tidak lengkap; hilang {len(missing)}: {missing[:8]}"
            + (" ..." if len(missing) > 8 else "")
        )
