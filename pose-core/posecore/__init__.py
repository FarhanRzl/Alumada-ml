"""posecore — ekstraksi pose saja. Tanpa fitur, tanpa model, tanpa objek.

Modul:
    schema   kontrak kolom CSV + 33 landmark MediaPipe + 13 titik tubuh
    pose     ekstraksi landmark dari video (MediaPipe Pose Landmarker)

Yang sengaja TIDAK ada di sini: anotasi objek, tracking objek, matriks fitur,
pelatihan. Modul-modul itu tetap di `action-recognition/mpstick`.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .schema import (  # noqa: F401
    BODY_POINTS,
    LANDMARK_INDEX,
    POSE_CSV_COLUMNS,
    POSE_LANDMARKS,
    validate_columns,
)
from . import pose, schema  # noqa: F401,E402

__all__ = [
    "BODY_POINTS",
    "LANDMARK_INDEX",
    "POSE_CSV_COLUMNS",
    "POSE_LANDMARKS",
    "validate_columns",
    "pose",
    "schema",
    "__version__",
]
