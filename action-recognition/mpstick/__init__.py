"""mpstick — MediaPipe Pose + custom stick-keypoint + LSTM untuk drill tongkat.

Paket ini adalah lapisan tugas-spesifik di atas `arn` (yang menangani video I/O
lintas-format). Semua modul di sini sengaja tidak mengimpor mediapipe /
ultralytics / torch di level modul — impor dilakukan di dalam fungsi, supaya
notebook Kaggle bisa mengimpor paket ini lebih dulu lalu memasang dependency
satu per satu tanpa harus restart kernel.

Tahapan (sesuai rancangan 6 notebook):

    Tahap 1  pose.py      ekstraksi 33 landmark MediaPipe Pose
    Tahap 2  annotate.py  anotasi manual 2 ujung tongkat
    Tahap 3  stick.py     label YOLO-pose + training keypoint
    Tahap 4  tracking.py  BoT-SORT/ByteTrack + validasi konsistensi
    Tahap 5  features.py  normalisasi, sudut, kecepatan, imputasi, smoothing
    Tahap 6  dataset.py   penyusunan sequence (split per klip, padding + length)
             lstm.py      model, training, evaluasi (body/stick/both)
             schema.py    satu sumber kebenaran untuk semua kontrak data

Modul yang butuh dependency berat (`pose`, `stick`, `tracking`, `lstm`)
mengimpor mediapipe/ultralytics/torch di dalam fungsinya. Modul yang murni
numpy (`schema`, `features`, `dataset`, `annotate`) bisa diimpor dan diuji
tanpa dependency tersebut.
"""

from __future__ import annotations

__version__ = "0.2.0"

# Nama kolom & konstanta adalah bagian dari kontrak antar-notebook.
from .schema import (  # noqa: F401
    POSE_LANDMARKS,
    LANDMARK_INDEX,
    BODY_POINTS,
    STICK_POINTS,
    POSE_CSV_COLUMNS,
    STICK_CSV_COLUMNS,
    FEATURE_SETS,
    feature_blocks_for,
)

__all__ = [
    "__version__",
    "POSE_LANDMARKS",
    "LANDMARK_INDEX",
    "BODY_POINTS",
    "STICK_POINTS",
    "POSE_CSV_COLUMNS",
    "STICK_CSV_COLUMNS",
    "FEATURE_SETS",
    "feature_blocks_for",
    # Submodul diekspor sebagai nama agar `from mpstick import stick` bekerja
    # tanpa memicu impor dependency berat: modul-modul ini mengimpor
    # mediapipe/ultralytics/torch di dalam fungsinya, bukan di level modul.
    "schema",
    "features",
    "dataset",
    "annotate",
    "pose",
    "stick",
    "tracking",
    "lstm",
]

from . import annotate, dataset, features, lstm, pose, schema, stick, tracking  # noqa: F401,E402
