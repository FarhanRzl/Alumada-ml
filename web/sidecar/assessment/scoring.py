"""Agregasi skor: coverage, normalisasi ulang bobot, skor gerakan, skor seri.

Satu-satunya implementasi aturan `common.defs.json` di Python. Kalau ada jalur
lain yang menghitung `technical_score`, dua implementasi akan bercabang dan
yang pertama menyimpang tidak akan terlihat sampai angkanya dibandingkan manual.

Aturan yang ditegakkan:

1. `coverage = Σ bobot indikator teramati`. Indikator unobservable tidak
   dikeluarkan dari penyebut dengan cara membagi jumlah indikator — bobotnya
   yang dihitung, karena bobot itulah yang mewakili kepentingan indikator itu
   di rubrik.
2. Bila `coverage < ambang.coverage_minimum`, `score = None` dan status
   `incomplete`. BUKAN nol, dan BUKAN skor dengan bobot dinormalisasi penuh —
   normalisasi ulang hanya sah bila cakupan masih memadai.
3. Normalisasi ulang: `s = Σ (skor_i × w_i) / Σ w_i` atas indikator teramati.
   Pembagi adalah jumlah bobot yang benar-benar teramati, bukan 1.0. Tanpa ini
   satu indikator hilang membuat skor maksimum mustahil dicapai.
4. Skor seri memakai bobot gerakan dengan aturan yang sama: gerakan yang tidak
   berskor dikeluarkan dari penyebut dan dilaporkan di `penolakan`.
5. `assessment_confidence = coverage × min(observability indikator teramati)`.
   Indikator terlemah menentukan, bukan rata-rata — rata-rata menutupi satu
   indikator dengan observabilitas 0,2.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contract import (
    JOB_COMPLETED,
    JOB_INCOMPLETE,
    JOB_LOW_QUALITY,
    STATUS_UNOBSERVABLE,
    IndicatorAssessment,
    MeasurementRejected,
    MovementAssessment,
)


@dataclass(frozen=True)
class HasilSkor:
    """Hasil satu perhitungan skor. `score = None` adalah keputusan, bukan error."""

    score: float | None
    coverage: float
    status: str
    alasan: tuple[str, ...] = ()

    @property
    def terbit(self) -> bool:
        return self.score is not None


def hitung_coverage(
    indicators: list[IndicatorAssessment], *, bobot_tak_dinilai: float = 0.0
) -> float:
    """Porsi bobot rubrik yang benar-benar teramati. Rentang 0..1.

    `bobot_tak_dinilai` adalah bobot indikator yang TIDAK menghasilkan
    IndicatorAssessment sama sekali (mis. definisinya cacat di rubrik sehingga
    evaluasinya ditolak). Bobot itu tetap masuk penyebut: membiarkannya hilang
    akan MENAIKKAN coverage, sehingga rubrik yang lebih cacat terlihat lebih
    lengkap. Coverage yang naik karena data hilang adalah kebohongan yang
    menguntungkan, jadi arah kesalahannya harus ke bawah.
    """
    total = sum(i.bobot_rubrik for i in indicators) + bobot_tak_dinilai
    if total <= 0:
        raise MeasurementRejected(
            "jumlah bobot indikator nol; rubrik tidak bisa diskor"
        )
    teramati = sum(
        i.bobot_rubrik for i in indicators if i.status != STATUS_UNOBSERVABLE
    )
    return max(0.0, min(1.0, teramati / total))


def skor_ternormalisasi(indicators: list[IndicatorAssessment]) -> float | None:
    """Rata-rata berbobot atas indikator teramati, dikembalikan sebagai 0..1.

    Pembagi adalah bobot teramati, bukan 1.0 — itulah normalisasi ulangnya.
    Mengembalikan None bila tidak ada satu indikator pun yang teramati, supaya
    pemanggil tidak menerima pembagian nol yang dibulatkan jadi 0.
    """
    teramati = [i for i in indicators if i.status != STATUS_UNOBSERVABLE]
    if not teramati:
        return None
    total_w = sum(i.bobot_rubrik for i in teramati)
    if total_w <= 0:
        raise MeasurementRejected(
            "bobot indikator teramati berjumlah nol; normalisasi tidak terdefinisi"
        )
    for i in teramati:
        if i.skor_0_1 is None:
            raise MeasurementRejected(
                f"indikator {i.id!r} berstatus {i.status!r} tetapi skor_0_1 None"
            )
    return sum((i.skor_0_1 or 0.0) * i.bobot_rubrik for i in teramati) / total_w


def assessment_confidence(indicators: list[IndicatorAssessment]) -> float | None:
    """coverage × observability terlemah. None bila tidak ada yang teramati."""
    teramati = [i for i in indicators if i.status != STATUS_UNOBSERVABLE]
    if not teramati:
        return None
    coverage = sum(i.bobot_rubrik for i in teramati) / sum(
        i.bobot_rubrik for i in indicators
    )
    terlemah = min(i.observability for i in teramati)
    return max(0.0, min(1.0, coverage * terlemah))


def skor_gerakan(
    indicators: list[IndicatorAssessment],
    *,
    coverage_minimum: float,
    movement_id: int | None = None,
    bobot_tak_dinilai: float = 0.0,
) -> HasilSkor:
    """Skor satu gerakan (0..100) atau penolakan bersebab.

    Urutan pemeriksaan penting: coverage diperiksa LEBIH DULU. Kalau skor
    dihitung dulu lalu dibuang, satu bug di jalur pembuangan cukup untuk
    menerbitkan angka yang seharusnya ditolak.
    """
    if not indicators:
        raise MeasurementRejected("daftar indikator kosong; tidak ada yang bisa diskor")
    if not 0.0 <= coverage_minimum <= 1.0:
        raise MeasurementRejected(
            f"coverage_minimum={coverage_minimum} di luar rentang 0..1"
        )

    coverage = hitung_coverage(indicators, bobot_tak_dinilai=bobot_tak_dinilai)
    label = f"gerakan {movement_id}" if movement_id is not None else "gerakan"

    if coverage < coverage_minimum:
        tak = [i.id for i in indicators if i.status == STATUS_UNOBSERVABLE]
        return HasilSkor(
            score=None,
            coverage=coverage,
            status=JOB_INCOMPLETE,
            alasan=(
                f"{label}: coverage {coverage:.3f} < ambang {coverage_minimum:.3f}; "
                f"skor tidak diterbitkan. Indikator tidak teramati: {', '.join(tak) or '-'}",
            ),
        )

    s = skor_ternormalisasi(indicators)
    if s is None:
        return HasilSkor(
            score=None,
            coverage=coverage,
            status=JOB_INCOMPLETE,
            alasan=(f"{label}: tidak ada indikator teramati meski coverage {coverage:.3f}",),
        )

    return HasilSkor(
        score=round(100.0 * s, 2),
        coverage=coverage,
        status=JOB_COMPLETED,
    )


def skor_seri(
    movements: list[MovementAssessment],
    *,
    coverage_minimum: float,
) -> HasilSkor:
    """Skor akhir seri dari skor gerakan, dengan normalisasi ulang bobot gerakan.

    Gerakan yang tidak berskor dikeluarkan dari pembagi DAN dicatat. Kalau semua
    gerakan tidak berskor, hasilnya `incomplete` dengan skor None — bukan 0.
    """
    if not movements:
        raise MeasurementRejected("tidak ada gerakan untuk diskor")

    bobot_total = sum(m.bobot for m in movements)
    if bobot_total <= 0:
        raise MeasurementRejected("bobot gerakan berjumlah nol")

    berskor = [m for m in movements if m.score is not None]
    coverage = sum(m.bobot for m in berskor) / bobot_total

    if not berskor:
        return HasilSkor(
            score=None,
            coverage=0.0,
            status=JOB_INCOMPLETE,
            alasan=(
                "tidak ada satu pun gerakan yang menghasilkan skor; "
                "technical_score tidak diterbitkan",
            ),
        )

    if coverage < coverage_minimum:
        tak = [str(m.movement_id) for m in movements if m.score is None]
        return HasilSkor(
            score=None,
            coverage=coverage,
            status=JOB_INCOMPLETE,
            alasan=(
                f"coverage gerakan {coverage:.3f} < ambang {coverage_minimum:.3f}; "
                f"gerakan tanpa skor: {', '.join(tak) or '-'}",
            ),
        )

    pembagi = sum(m.bobot for m in berskor)
    s = sum((m.score or 0.0) * m.bobot for m in berskor) / pembagi
    return HasilSkor(score=round(s, 2), coverage=coverage, status=JOB_COMPLETED)


def status_akhir(
    *,
    skor: HasilSkor,
    confidence: float | None,
    confidence_minimum: float,
    ada_penolakan_lain: bool = False,
) -> str:
    """Status job dari hasil skor + confidence.

    `low_quality` hanya sah bila skor TERBIT. Memberi `low_quality` pada skor
    None akan membuat UI menampilkan angka kosong dengan label yang terdengar
    berhasil.
    """
    if skor.score is None:
        return JOB_INCOMPLETE
    if ada_penolakan_lain:
        return JOB_LOW_QUALITY
    if confidence is not None and confidence < confidence_minimum:
        return JOB_LOW_QUALITY
    return JOB_COMPLETED
