"""Paket assessment engine — penilaian indikator rubrik, bukan klasifikasi model.

Batas paket ini jelas dan sengaja sempit:

- **Masuk:** rubrik (JSON yang sudah divalidasi), segmen gerakan (dari F5), dan
  pengukuran per indikator (dari lapisan fitur).
- **Keluar:** laporan berskor atau penolakan bersebab.
- **Tidak masuk:** model LSTM. Model hanya dipakai untuk tahap 01 (verifikasi
  seri yang dideklarasikan). Confidence model bukan skor teknik, dan skor
  teknik bukan confidence model.

Pintu masuk yang dipakai pemanggil:

    from assessment import assess, muat_rubrik, MovementSegment, Measurement

`technical_score = None` adalah jawaban yang sah dan sering benar. Ia berarti
"tidak diterbitkan", bukan "nol".
"""

from __future__ import annotations

from .assessment_engine import (
    assess,
    assess_from_pose,
    assess_path,
    muat_rubrik,
    ringkas_indikator_unobservable,
)
from .contract import (
    JOB_COMPLETED,
    JOB_FAILED,
    JOB_INCOMPLETE,
    JOB_LOW_QUALITY,
    JOB_SERIES_MISMATCH,
    STATUS_COMPLIANT,
    STATUS_NEEDS_IMPROVEMENT,
    STATUS_UNOBSERVABLE,
    AssessmentError,
    AssessmentReport,
    Finding,
    IndicatorAssessment,
    IndicatorDef,
    Measurement,
    MeasurementRejected,
    MovementAssessment,
    MovementDef,
    MovementSegment,
    Rubric,
    RubricRejected,
    alasan_konkret,
)
from .loader import muat_semua, pastikan_disahkan, parse_rubric
from . import measurement, recommendation, scoring

__all__ = [
    "assess",
    "assess_from_pose",
    "assess_path",
    "muat_rubrik",
    "muat_semua",
    "parse_rubric",
    "pastikan_disahkan",
    "ringkas_indikator_unobservable",
    "scoring",
    "recommendation",
    "AssessmentError",
    "AssessmentReport",
    "RubricRejected",
    "MeasurementRejected",
    "Rubric",
    "MovementDef",
    "MovementSegment",
    "IndicatorDef",
    "IndicatorAssessment",
    "Measurement",
    "MovementAssessment",
    "Finding",
    "JOB_COMPLETED",
    "JOB_INCOMPLETE",
    "JOB_LOW_QUALITY",
    "JOB_SERIES_MISMATCH",
    "JOB_FAILED",
    "STATUS_COMPLIANT",
    "STATUS_NEEDS_IMPROVEMENT",
    "STATUS_UNOBSERVABLE",
    "alasan_konkret",
]

__version__ = "0.1.0"
