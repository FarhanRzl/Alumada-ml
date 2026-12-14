"""Satu sumber kebenaran untuk semua kontrak data antar-notebook.

Kenapa modul ini ada: notebook 02 menulis CSV pose, notebook 04 menulis CSV
tongkat, notebook 05 membacanya dan menyusun feature, notebook 06 melatih LSTM.
Kalau nama kolom berbeda satu karakter antar notebook, kegagalannya baru
terlihat di notebook 06 sebagai ValueError yang tidak informatif. Semua nama
kolom dan urutan landmark didefinisikan SEKALI di sini, dan setiap notebook
memvalidasi terhadapnya.

Konvensi absolut:
    - Koordinat disimpan dalam PIKsel (bukan ternormalisasi) supaya bisa
      digambar kembali dan dibandingkan dengan deteksi mentah. Normalisasi
      dilakukan di Tahap 5 (features.py), bukan saat penyimpanan.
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
# Kolom CSV ekstraksi pose (notebook 02)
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
# Dua belas ini cukup untuk merepresentasikan postur drill: batang tubuh
# (bahu-pinggul), dua lengan penuh, dan dua kaki untuk base stance.
#
# SENGAJA 12, bukan 17. Landmark yang dibuang dan alasannya:
#   nose          tidak bergerak relatif batang tubuh pada drill tongkat;
#                 menambah noise wajah yang tidak relevan
#   heel, foot_index  hanya bermakna kalau kaki terlihat penuh; pada rekaman
#                 setengah badan titik-titik ini hampir selalu visibility < 0.5,
#                 jadi yang masuk LSTM hanya noise imputasi
#
# Menambah titik berarti: tambah kolom di POSE_CSV_COLUMNS, lalu jalankan ulang
# notebook 02 (ekstraksi) dan 05 (fitur). Tidak bisa hanya menambah di sini.
BODY_POINTS: tuple[str, ...] = (
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
)

# --------------------------------------------------------------------------- #
# Kolom CSV tracking tongkat (notebook 03 anotasi / 04 tracking)
# --------------------------------------------------------------------------- #
# Tongkat direpresentasikan sebagai SEGMEN (dua ujung), bukan bbox, karena
# bbox tongkat tipis sangat tidak stabil terhadap rotasi. Dua ujung = 2 titik
# keypoint, yang berarti ini masalah YOLO-pose dengan k=2.
STICK_POINTS: tuple[str, ...] = ("stick_a", "stick_b")

STICK_CSV_COLUMNS: tuple[str, ...] = (
    "clip",
    "series",
    "frame",
    "t",
    "stick_source",      # yolo | tracked | interpolated | missing
    "stick_confidence",  # confidence deteksi/tracker (0-1)
    "a_x", "a_y", "a_conf",
    "b_x", "b_y", "b_conf",
    "length_px",         # panjang tongkat terukur (untuk audit skala/rotasi)
    "angle_deg",         # sudut tongkat terhadap sumbu-x gambar (0-180)
    "frame_w",
    "frame_h",
    "track_id",
    "track_age",         # berapa frame sejak deteksi asli terakhir
)

# --------------------------------------------------------------------------- #
# Definisi triplet (iset) fitur untuk Tahap 5 & 6
# --------------------------------------------------------------------------- #
# `base_fast`  = turunan aturan SEBELUM video ditonton; boleh dipakai di loop
#                refactor cepat tanpa re-ekstraksi.
# `base_full`  = turunan aturan SETELAH video ditonton & dipastikan.
#
# Notebook 05 menandai dua kolom: `extractor_version` (base_fast/base_full) dan
# `feature_set_version` (schema fitur). Tanpa penanda ini, CSV lama akan
# tercampur dengan CSV baru dan hasil training tidak bisa direproduksi.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    # --- tubuh saja -------------------------------------------------------- #
    "body": (
        "body_xy",            # (B, T, 2*len(BODY_POINTS)) hip-centered, shoulder-scaled
        "body_vis",           # (B, T, len(BODY_POINTS)) visibility mentah
        "body_dxy",           # (B, T, 2*len(BODY_POINTS)) kecepatan titik
        "body_angles",        # (B, T, n_angle) sudut sendi (derajat)
    ),
    # --- tongkat saja ------------------------------------------------------ #
    "stick": (
        "stick_xy",           # (B, T, 4) kedua ujung, ternormalisasi ke frame + skala bahu
        "stick_polar",        # (B, T, 3) [panjang ternormalisasi, sin θ, cos θ]
        "stick_dpolar",       # (B, T, 3) turunan waktu dari stick_polar
        "stick_vis",          # (B, T, 2) confidence kedua ujung
        "stick_available",    # (B, T, 1) 1=terdeteksi, 0.5=hasil imputasi, 0=hilang
    ),
    # --- gabungan ---------------------------------------------------------- #
    "both": (),  # diisi di akhir modul (union body + stick, urutan tetap)
}

FEATURE_SETS["both"] = FEATURE_SETS["body"] + FEATURE_SETS["stick"]

# Semua blok fitur yang mungkin ada, di urutan kanonik.
ALL_FEATURE_BLOCKS: tuple[str, ...] = FEATURE_SETS["both"]

# Jumlah sudut sendi di blok `body_angles`. Dihitung dari definisi sendi di
# `features.JOINT_ANGLES`, dan setiap sudut disimpan sebagai (sin, cos) — jadi
# lebarnya 2x lipat. Angka ini ada di sini supaya dimensi matriks fitur bisa
# DIPERIKSA, bukan dihitung ulang dengan asumsi di setiap notebook.
N_JOINT_ANGLES = 10
ANGLE_COMPONENTS = 2   # sin + cos


def block_width(block: str) -> int:
    """Jumlah kolom satu blok fitur.

    Satu sumber kebenaran untuk dimensi. `dataset.build_sequences` memakainya
    untuk menolak batch yang mode-nya tidak cocok dengan datanya — tanpa ini,
    batch berlabel "both" berisi 13 kolom bisa lolos dan tersimpan tanpa error.
    """
    n = len(BODY_POINTS)
    table = {
        "body_xy": 2 * n,
        "body_vis": n,
        "body_dxy": 2 * n,
        "body_angles": ANGLE_COMPONENTS * N_JOINT_ANGLES,
        "stick_xy": 4,
        "stick_polar": 3,
        "stick_dpolar": 3,
        "stick_vis": 2,
        "stick_available": 1,
    }
    if block not in table:
        raise ValueError(f"blok fitur tidak dikenal: {block!r}")
    return int(table[block])


def mode_width(mode: str) -> int:
    """Jumlah kolom matriks fitur untuk mode `body` / `stick` / `both`."""
    return int(sum(block_width(b) for b in feature_blocks_for(mode)))


def block_slices_for_mode(mode: str) -> dict[str, tuple[int, int]]:
    """Peta nama blok -> rentang kolom (start, stop) pada matriks mode `mode`.

    Dipakai untuk melaporkan kontribusi per blok dan untuk ablasi tanpa
    membangun ulang matriks.
    """
    out: dict[str, tuple[int, int]] = {}
    cur = 0
    for b in feature_blocks_for(mode):
        w = block_width(b)
        out[b] = (cur, cur + w)
        cur += w
    return out


def column_names_for_mode(mode: str) -> list[str]:
    """Nama kolom bernomor, mis. `stick_polar[1]`, sepanjang `mode_width(mode)`."""
    names: list[str] = []
    for b in feature_blocks_for(mode):
        names.extend(f"{b}[{i}]" for i in range(block_width(b)))
    return names

# Label yang dipakai LSTM: satu kelas per seri drill.
# Diisi saat notebook 05 dijalankan (series -> nama kelas). Sementara kosong
# supaya tidak ada asumsi yang tertanam di kode sebelum anotasi selesai.
CLASS_NAMES: tuple[str, ...] = ()


def feature_blocks_for(mode: str) -> tuple[str, ...]:
    """Blok fitur untuk mode `body` / `stick` / `both`. Mode tak dikenal -> error jelas."""
    if mode not in FEATURE_SETS:
        raise ValueError(
            f"mode fitur tidak dikenal: {mode!r}; pilih salah satu dari {sorted(FEATURE_SETS)}"
        )
    return FEATURE_SETS[mode]


def validate_columns(columns, expected, name: str) -> None:
    """Gagal cepat kalau CSV yang dibaca tidak sesuai kontrak.

    Dipanggil di awal setiap notebook pembaca. Lebih baik gagal di baris
    pertama dengan pesan yang menyebut nama kolom hilang, daripada gagal di
    tengah training dengan NaN yang tidak bisa dilacak.
    """
    have = set(columns)
    want = set(expected)
    missing = sorted(want - have)
    if missing:
        raise ValueError(
            f"kolom pada {name} tidak lengkap; hilang {len(missing)}: {missing[:8]}"
            + (" ..." if len(missing) > 8 else "")
        )
