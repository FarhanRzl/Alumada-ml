"""Kontrak data assessment engine — satu sumber kebenaran untuk bentuk hasil.

Kenapa modul terpisah: `assessment_engine`, `criterion_evaluator`, `scoring`,
dan `recommendation` semuanya berbicara tentang objek yang sama. Kalau bentuknya
didefinisikan di masing-masing modul, kontraknya bercabang dan yang pertama
menyimpang tidak terlihat sampai hasilnya dibaca UI.

Aturan yang mengikat seluruh paket ini:

1. `nilai = None` bila dan hanya bila `status = unobservable`. `nilai = 0` adalah
   nilai sah hasil pengukuran dan HARUS dibedakan dari "tidak terukur".
2. `unobservable` wajib punya `alasan_unobservable` yang menyebut penyebab
   konkret (nama landmark, persen frame, atau modul yang belum ada). Alasan
   generik seperti "data tidak cukup" ditolak keras.
3. Indikator unobservable tidak pernah diberi nilai nol dan tidak pernah
   diberi nilai default apa pun.
4. Skor tidak pernah diterbitkan tanpa `coverage`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

# --------------------------------------------------------------------------- #
# Kosakata status — tertutup, sama dengan implementation/03-rubric/common.defs.json
# --------------------------------------------------------------------------- #

STATUS_COMPLIANT = "compliant"
STATUS_NEEDS_IMPROVEMENT = "needs_improvement"
STATUS_UNOBSERVABLE = "unobservable"
STATUS_SAH = (STATUS_COMPLIANT, STATUS_NEEDS_IMPROVEMENT, STATUS_UNOBSERVABLE)

JOB_COMPLETED = "completed"
JOB_LOW_QUALITY = "low_quality"
JOB_INCOMPLETE = "incomplete"
JOB_SERIES_MISMATCH = "series_mismatch"
JOB_FAILED = "failed"

ARAH_MAKIN_KECIL = "makin_kecil_makin_baik"
ARAH_MAKIN_BESAR = "makin_besar_makin_baik"
ARAH_DUA_ARAH = "dua_arah"
ARAH_SAH = (ARAH_MAKIN_KECIL, ARAH_MAKIN_BESAR, ARAH_DUA_ARAH)

SUMBER_SAH = ("body", "stick", "fusion")

STATUS_PENGESAHAN_SAH = "disahkan_instruktur"

# Landmark MediaPipe yang boleh disebut di alasan unobservable. Dipakai untuk
# memeriksa bahwa alasannya konkret, bukan kalimat penghibur.
LANDMARK_BODY: tuple[str, ...] = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
)

# Frasa yang TIDAK boleh menjadi alasan tunggal: tidak menunjuk apa pun yang
# bisa diperiksa orang lain.
ALASAN_GENERIK: tuple[str, ...] = (
    "data tidak cukup",
    "tidak ada data",
    "tidak tersedia",
    "gagal",
    "error",
    "unobservable",
    "unknown",
    "n/a",
    "tidak diketahui",
)

MIN_OBSERVABILITY_TERUKUR = 1e-9


class AssessmentError(RuntimeError):
    """Akar semua penolakan engine. Selalu berarti: jangan terbitkan hasil."""


class RubricRejected(AssessmentError):
    """Rubrik tidak memenuhi kontrak — engine berhenti, bukan menebak."""


class MeasurementRejected(AssessmentError):
    """Data pengukuran tidak memenuhi kontrak (mis. alasan kosong, timestamp liar)."""


# --------------------------------------------------------------------------- #
# Definisi dari rubrik
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IndicatorDef:
    """Satu indikator sebagaimana tertulis di rubrik. Tidak ada nilai default."""

    id: str
    nama: str
    satuan: str
    sumber: str
    bobot: float
    toleransi: float
    arah: str
    status_bila_lewat: str
    target: float | None
    risiko_observasi: str | None
    rekomendasi: str | None
    definisi_ukur: str | None
    # `lengan_acuan`/`kaki_acuan` menentukan sisi mana yang diukur. Rubrik hari
    # ini masih berisi "menunggu SOP", jadi nilainya None dan pengukur
    # melaporkan indikator itu unobservable alih-alih memilih sisi sendiri.
    lengan_acuan: str | None = None
    kaki_acuan: str | None = None

    @property
    def butuh_target(self) -> bool:
        """Arah mana yang tidak bisa dihitung tanpa `target` di rubrik.

        `dua_arah` jelas butuh target. `makin_besar_makin_baik` juga: rumus di
        implementation/05-assessment/RENCANA.md memakai `deviasi = |target -
        nilai|`. Menganggap target = 0 adalah pengisian default, dan itu
        dilarang. `makin_kecil_makin_baik` tidak butuh — targetnya nol secara
        definisi (makin kecil makin baik).
        """
        return self.arah in (ARAH_DUA_ARAH, ARAH_MAKIN_BESAR)


@dataclass(frozen=True)
class MovementDef:
    movement_id: int
    nama: str
    bobot: float
    indicators: tuple[IndicatorDef, ...]


@dataclass(frozen=True)
class Rubric:
    series: str
    versi: int
    status_pengesahan: str
    disahkan_oleh: str | None
    tanggal_pengesahan: str | None
    coverage_minimum: float
    share_minimum_deklarasi: float
    confidence_segmen_minimum: float
    movements: tuple[MovementDef, ...]
    keterangan: str | None = None

    def gerakan(self, movement_id: int) -> MovementDef:
        for m in self.movements:
            if m.movement_id == movement_id:
                return m
        raise RubricRejected(
            f"movement_id {movement_id} tidak ada di rubrik {self.series}"
        )

    @property
    def disahkan(self) -> bool:
        return self.status_pengesahan == STATUS_PENGESAHAN_SAH


# --------------------------------------------------------------------------- #
# Masukan dari lapisan pengukuran
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Measurement:
    """Hasil pengukuran satu indikator pada satu segmen gerakan.

    `value = None` berarti pengukuran TIDAK menghasilkan angka — bukan nol.
    Lapisan pengukuran wajib memberi alasan lewat `alasan_unavailable` atau
    `missing_landmarks`; engine menolak alasan kosong, karena alasan kosong
    akan menjadi "data tidak cukup" di laporan dan itu tidak bisa diperiksa.
    """

    indicator_id: str
    value: float | None
    observability: float = 0.0
    source_available: bool = True
    n_frames_total: int = 0
    n_frames_observed: int = 0
    missing_landmarks: tuple[str, ...] = ()
    alasan_unavailable: str | None = None
    timestamp_start: float | None = None
    timestamp_end: float | None = None
    timestamp_peak: float | None = None


@dataclass(frozen=True)
class MovementSegment:
    """Satu segmen gerakan. `boundary_source` mengikuti kontrak F5.

    `proposed` berasal dari detektor batas (F1@14f 0,263 — jauh di bawah gerbang
    0,90), jadi skor tidak boleh terbit darinya. Aturan itu ditegakkan di sini,
    bukan hanya di Go, supaya engine tidak bisa dipakai jalur pintas.

    `frame_start`/`frame_end` adalah rentang frame pada video sumber. Tanpa ini
    laporan hanya bisa menunjuk detik, dan detik tidak cukup untuk memotong klip
    bukti: dua gerakan berdekatan bisa berbagi detik yang sama setelah
    pembulatan. Nilainya boleh None (mis. saat dinilai dari CSV tanpa fps);
    dalam hal itu temuan hanya membawa timestamp.
    """

    movement_id: int
    start: float
    end: float
    boundary_source: str = "verified"
    frame_start: int | None = None
    frame_end: int | None = None

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise MeasurementRejected(
                f"segmen gerakan {self.movement_id}: end ({self.end}) harus > start ({self.start})"
            )
        if self.boundary_source not in ("verified", "proposed"):
            raise MeasurementRejected(
                f"boundary_source {self.boundary_source!r} tidak dikenal; "
                "nilai sah: verified, proposed"
            )
        if self.frame_start is not None and self.frame_end is not None:
            if self.frame_end <= self.frame_start:
                raise MeasurementRejected(
                    f"segmen gerakan {self.movement_id}: frame_end "
                    f"({self.frame_end}) harus > frame_start ({self.frame_start})"
                )


# --------------------------------------------------------------------------- #
# Keluaran
# --------------------------------------------------------------------------- #


@dataclass
class IndicatorAssessment:
    """Kontrak hasil evaluasi satu indikator — bentuknya SELALU sama.

    Ini kontrak yang disebut di acceptance criteria: nilai, toleransi, status,
    coverage_kontribusi, alasan_unobservable.
    """

    id: str
    nama: str
    satuan: str
    sumber: str
    nilai: float | None
    toleransi: float
    target: float | None
    arah: str
    status: str
    skor_0_1: float | None
    coverage_kontribusi: float
    bobot_rubrik: float
    observability: float
    deviation: float | None
    alasan_unobservable: str | None
    risiko_observasi: str | None
    n_frames_total: int = 0
    n_frames_observed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "nama": self.nama,
            "satuan": self.satuan,
            "sumber": self.sumber,
            "nilai": self.nilai,
            "toleransi": self.toleransi,
            "target": self.target,
            "arah": self.arah,
            "status": self.status,
            "skor_0_1": self.skor_0_1,
            "coverage_kontribusi": self.coverage_kontribusi,
            "bobot_rubrik": self.bobot_rubrik,
            "observability": self.observability,
            "deviation": self.deviation,
            "alasan_unobservable": self.alasan_unobservable,
            "risiko_observasi": self.risiko_observasi,
            "n_frames_total": self.n_frames_total,
            "n_frames_observed": self.n_frames_observed,
        }


@dataclass
class Finding:
    """Temuan ber-timestamp. Timestamp wajib di dalam segmen gerakannya.

    `frame_start`/`frame_end` adalah rentang frame pada video sumber, dan
    `clip_ref` menunjuk segmen yang menjadi buktinya (`job:movement_id`).
    Ketiganya yang membuat temuan bisa ditelusuri balik ke video; timestamp saja
    tidak cukup untuk memotong klip bukti secara deterministik.
    """

    error_code: str
    criterion: str
    movement_id: int
    timestamp_start: float
    timestamp_end: float
    measured_value: float
    reference_value: float | None
    deviation: float
    unit: str
    observability: float
    recommendation: str | None
    rekomendasi_status: str
    risiko_observasi: str | None = None
    frame_start: int | None = None
    frame_end: int | None = None
    clip_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "criterion": self.criterion,
            "movement_id": self.movement_id,
            "timestamp_start": round(self.timestamp_start, 4),
            "timestamp_end": round(self.timestamp_end, 4),
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "clip_ref": self.clip_ref,
            "measured_value": self.measured_value,
            "reference_value": self.reference_value,
            "deviation": self.deviation,
            "unit": self.unit,
            "observability": self.observability,
            "recommendation": self.recommendation,
            "rekomendasi_status": self.rekomendasi_status,
            "risiko_observasi": self.risiko_observasi,
        }


@dataclass
class MovementAssessment:
    movement_id: int
    nama: str
    bobot: float
    start: float
    end: float
    boundary_source: str
    score: float | None
    coverage: float
    status: str
    indicators: list[IndicatorAssessment] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    alasan_tanpa_skor: list[str] = field(default_factory=list)
    frame_start: int | None = None
    frame_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "movement_id": self.movement_id,
            "nama": self.nama,
            "bobot": self.bobot,
            "start": round(self.start, 4),
            "end": round(self.end, 4),
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "boundary_source": self.boundary_source,
            "score": self.score,
            "coverage": round(self.coverage, 4),
            "status": self.status,
            "indicators": [i.to_dict() for i in self.indicators],
            "findings": [f.to_dict() for f in self.findings],
            "alasan_tanpa_skor": list(self.alasan_tanpa_skor),
        }


@dataclass
class AssessmentReport:
    series: str
    rubric_versi: int
    rubric_status: str
    disahkan_oleh: str | None
    status: str
    technical_score: float | None
    coverage: float
    assessment_confidence: float | None
    coverage_minimum: float
    coverage_gerakan_berskor: float = 0.0
    movements: list[MovementAssessment] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    penolakan: list[str] = field(default_factory=list)

    @property
    def terbit(self) -> bool:
        return self.technical_score is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "series": self.series,
            "rubric_versi": self.rubric_versi,
            "rubric_status": self.rubric_status,
            "disahkan_oleh": self.disahkan_oleh,
            "status": self.status,
            "technical_score": self.technical_score,
            "coverage": round(self.coverage, 4),
            "assessment_confidence": self.assessment_confidence,
            "coverage_minimum": self.coverage_minimum,
            "coverage_gerakan_berskor": round(self.coverage_gerakan_berskor, 4),
            "movements": [m.to_dict() for m in self.movements],
            "findings": [f.to_dict() for f in self.findings],
            "penolakan": list(self.penolakan),
        }


# --------------------------------------------------------------------------- #
# Pemeriksaan alasan unobservable
# --------------------------------------------------------------------------- #

_ANGKA = re.compile(r"\d")


def alasan_konkret(alasan: str | None) -> bool:
    """True bila alasan menyebut sesuatu yang bisa diperiksa orang lain.

    Yang dihitung konkret: ada angka (persen frame, visibilitas, jumlah), ada
    nama landmark MediaPipe, atau menyebut modul yang belum ada. Kalimat
    "data tidak cukup" tidak lolos — dan memang harusnya tidak, karena ia tidak
    memberi tahu apa yang harus diperbaiki.
    """
    if not alasan or not alasan.strip():
        return False
    teks = alasan.strip().lower()
    if teks in ALASAN_GENERIK:
        return False
    if any(bad == teks for bad in ALASAN_GENERIK):
        return False
    if _ANGKA.search(teks):
        return True
    if any(lm in teks for lm in LANDMARK_BODY):
        return True
    if "modul" in teks:
        return True
    return False


def periksa_alasan_unobservable(alasan: str | None, *, konteks: str) -> str:
    """Kembalikan alasan bila memenuhi kontrak, selain itu tolak keras."""
    if alasan is None or not alasan.strip():
        raise MeasurementRejected(
            f"{konteks}: status unobservable wajib menyertakan alasan_unobservable. "
            "Alasan kosong berarti laporan akan berbunyi 'tidak ada data', dan itu "
            "tidak bisa diperiksa."
        )
    if not alasan_konkret(alasan):
        raise MeasurementRejected(
            f"{konteks}: alasan_unobservable {alasan!r} terlalu generik. Wajib "
            "menyebut landmark yang hilang, persen frame, atau modul yang belum ada."
        )
    return alasan.strip()


def clamp01(x: float) -> float:
    if math.isnan(x):
        raise MeasurementRejected("nilai pengukuran NaN tidak bisa diskor")
    return max(0.0, min(1.0, x))


def pastikan_terhingga(nilai: float, *, konteks: str) -> float:
    if nilai is None:
        raise MeasurementRejected(f"{konteks}: nilai None bukan angka")
    if math.isnan(nilai) or math.isinf(nilai):
        raise MeasurementRejected(f"{konteks}: nilai {nilai!r} tidak terhingga")
    return float(nilai)


def jumlah_bobot(items: Iterable[Any]) -> float:
    return float(sum(i.bobot for i in items))


def hampir_sama(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol
