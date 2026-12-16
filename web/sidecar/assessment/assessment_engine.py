"""Orkestrasi penilaian: rubrik + segmen + pengukuran -> laporan.

Urutan yang sengaja dipilih, dan alasannya:

1. **Bentuk laporan dibangun lebih dulu, skor diterbitkan belakangan.** Kalau
   engine menghitung skor lalu membuangnya ketika rubrik ternyata draf, satu bug
   di jalur pembuangan cukup untuk menerbitkan angka yang seharusnya ditolak.
   Di sini `technical_score` hanya diisi oleh satu fungsi, di satu tempat,
   setelah gerbang G5 dan G6 lolos.

2. **Rubrik draf tetap dievaluasi.** Hasil per indikator berguna untuk memeriksa
   apakah definisi ukur dan toleransinya masuk akal. Yang tidak boleh adalah
   *menerbitkan* angka. Jadi status `incomplete` + `penolakan` menyebut
   `status_pengesahan`, bukan `failed` — analisisnya berhasil, kesimpulannya
   "belum bisa dinilai".

3. **Segmen ber-`boundary_source = proposed` tidak diberi skor.** Batas dari
   detektor punya F1@14f 0,263; memberi skor di atasnya berarti menilai gerakan
   dengan batas yang salah. Aturan ini sudah ada di Go (`BolehBerskor`), dan
   ditegakkan lagi di sini supaya tidak bisa dilewati lewat jalur Python.

4. **Temuan wajib ber-timestamp di dalam segmennya.** Temuan yang menunjuk ke
   luar segmen tidak bisa ditampilkan di timeline, dan di laporan akan terbaca
   sebagai catatan atas gerakan yang salah.
"""

from __future__ import annotations

import os
from typing import Iterable, Mapping, Sequence

from . import measurement, recommendation, scoring
from .contract import (
    JOB_COMPLETED,
    JOB_INCOMPLETE,
    JOB_SERIES_MISMATCH,
    STATUS_NEEDS_IMPROVEMENT,
    STATUS_UNOBSERVABLE,
    AssessmentReport,
    Finding,
    IndicatorAssessment,
    Measurement,
    MeasurementRejected,
    MovementAssessment,
    MovementSegment,
    Rubric,
    RubricRejected,
)
from .criterion_evaluator import evaluasi_gerakan
from .loader import muat_rubrik, pastikan_disahkan

SUMBER_RUBRIK_DEFAULT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))),
    "implementation",
    "03-rubric",
    "rubrics",
)


def _clip_ref(prefix: str | None, movement_id: int) -> str:
    """Rujukan segmen bukti: `<prefix>:<movement_id>`.

    Selalu terisi (prefix kosong -> hanya id gerakan) supaya setiap temuan punya
    penunjuk balik ke video, sesuai syarat "setiap hasil penilaian dapat
    ditelusuri ke bukti video yang relevan".
    """
    return f"{prefix}:{movement_id}" if prefix else str(movement_id)


def _temuan_untuk(
    ind: IndicatorAssessment,
    *,
    movement_id: int,
    segmen: MovementSegment,
    clip_ref: str | None = None,
) -> Finding | None:
    """Temuan untuk indikator yang menyimpang. None bila tidak ada yang salah."""
    if ind.status != STATUS_NEEDS_IMPROVEMENT:
        return None
    if ind.nilai is None or ind.deviation is None:
        raise MeasurementRejected(
            f"indikator {ind.id!r} berstatus {ind.status!r} tanpa nilai/deviasi terukur"
        )

    rek = recommendation.rekomendasi_untuk(ind)
    kode = rek.error_code if rek is not None else "UNMAPPED_CRITERION"

    # Timestamp: pakai jendela segmen penuh bila pengukuran tidak menyempitkan.
    t0 = segmen.start
    t1 = segmen.end
    if not (segmen.start <= t0 < t1 <= segmen.end):
        raise MeasurementRejected(
            f"temuan {kode} gerakan {movement_id}: timestamp {t0}-{t1} di luar "
            f"segmen {segmen.start}-{segmen.end}"
        )

    return Finding(
        error_code=kode,
        criterion=ind.id,
        movement_id=movement_id,
        timestamp_start=t0,
        timestamp_end=t1,
        measured_value=ind.nilai,
        reference_value=ind.target if ind.target is not None else 0.0,
        deviation=ind.deviation,
        unit=ind.satuan,
        observability=ind.observability,
        recommendation=rek.teks if rek is not None else None,
        rekomendasi_status=(
            rek.status if rek is not None else recommendation.REKOMENDASI_STATUS_KOSONG
        ),
        risiko_observasi=ind.risiko_observasi,
        # Rentang frame + rujukan segmen: inilah yang membuat temuan bisa
        # dipotong menjadi klip bukti. Tanpa keduanya, laporan hanya menunjuk
        # detik yang bisa meleset karena pembulatan.
        frame_start=segmen.frame_start,
        frame_end=segmen.frame_end,
        clip_ref=clip_ref,
    )


def _nilai_gerakan(
    *,
    rubric: Rubric,
    segmen: MovementSegment,
    indicators: list[IndicatorAssessment],
    izinkan_proposed: bool,
    clip_ref: str | None = None,
    bobot_tak_dinilai: float = 0.0,
) -> MovementAssessment:
    gerakan = rubric.gerakan(segmen.movement_id)

    mv = MovementAssessment(
        movement_id=segmen.movement_id,
        nama=gerakan.nama,
        bobot=gerakan.bobot,
        start=segmen.start,
        end=segmen.end,
        frame_start=segmen.frame_start,
        frame_end=segmen.frame_end,
        boundary_source=segmen.boundary_source,
        score=None,
        coverage=scoring.hitung_coverage(
            indicators, bobot_tak_dinilai=bobot_tak_dinilai
        ),
        status=JOB_INCOMPLETE,
        indicators=indicators,
    )

    if segmen.boundary_source == "proposed" and not izinkan_proposed:
        mv.alasan_tanpa_skor.append(
            "batas gerakan berasal dari detektor (boundary_source=proposed), "
            "bukan dari reviewer. Skor teknik tidak diterbitkan dari batas yang "
            "belum diverifikasi."
        )
        return mv

    hasil = scoring.skor_gerakan(
        indicators,
        coverage_minimum=rubric.coverage_minimum,
        movement_id=segmen.movement_id,
        bobot_tak_dinilai=bobot_tak_dinilai,
    )
    mv.score = hasil.score
    mv.coverage = hasil.coverage
    mv.status = hasil.status
    mv.alasan_tanpa_skor.extend(hasil.alasan)

    for ind in indicators:
        f = _temuan_untuk(
            ind,
            movement_id=segmen.movement_id,
            segmen=segmen,
            clip_ref=clip_ref,
        )
        if f is not None:
            mv.findings.append(f)

    return mv


def assess(
    *,
    rubric: Rubric,
    segments: Iterable[MovementSegment],
    measurements: Mapping[int, Mapping[str, Measurement]],
    terbitkan: bool = True,
    izinkan_proposed: bool = False,
    series_declared: str | None = None,
    share_declared: float | None = None,
    clip_prefix: str | None = None,
) -> AssessmentReport:
    """Nilai satu rangkaian gerakan terhadap rubrik.

    `terbitkan=False` menjalankan seluruh evaluasi tetapi tidak pernah mengisi
    `technical_score`. Itu jalur untuk pratinjau dan untuk uji.

    `share_declared` di bawah `share_minimum_deklarasi` -> `series_mismatch`,
    skor tidak terbit. Ini gerbang G7 dan hanya berlaku bila nilainya diberikan;
    engine tidak menebak share sendiri karena angkanya datang dari klasifikasi.

    `clip_prefix` (mis. id job) dirangkai menjadi `clip_ref` tiap temuan
    (`<prefix>:<movement_id>`) supaya laporan bisa menunjuk segmen video mana
    yang menjadi bukti. Tanpa prefix, `clip_ref` tetap berisi id gerakan saja —
    masih bisa ditelusuri bila pemanggil hanya menilai satu klip.
    """
    seg_list = list(segments)
    if not seg_list:
        raise MeasurementRejected("tidak ada segmen gerakan; tidak ada yang dinilai")

    ids_gerakan = [s.movement_id for s in seg_list]
    if len(set(ids_gerakan)) != len(ids_gerakan):
        raise MeasurementRejected(
            f"movement_id duplikat di segmen: {ids_gerakan}"
        )
    for s in seg_list:
        rubric.gerakan(s.movement_id)  # RubricRejected bila id tidak ada di rubrik

    # --- evaluasi per indikator (selalu jalan) -----------------------------
    mv_list: list[MovementAssessment] = []
    ditolak_rubrik: list[str] = []
    for segmen in seg_list:
        m_for_movement = measurements.get(segmen.movement_id)
        if m_for_movement is None:
            raise MeasurementRejected(
                f"gerakan {segmen.movement_id}: tidak ada pengukuran sama sekali. "
                "Kirim satu entri per indikator, termasuk yang unobservable."
            )
        inds, ditolak, bobot_ditolak = evaluasi_gerakan(
            rubric.gerakan(segmen.movement_id), dict(m_for_movement)
        )
        # Indikator yang definisinya cacat dibawa ke laporan, bukan ditelan.
        # Tanpa ini, coverage yang lebih rendah akan terlihat seperti masalah
        # pengukuran padahal sebabnya rubrik.
        ditolak_rubrik.extend(ditolak)
        mv_list.append(
            _nilai_gerakan(
                rubric=rubric,
                segmen=segmen,
                indicators=inds,
                izinkan_proposed=izinkan_proposed,
                clip_ref=_clip_ref(clip_prefix, segmen.movement_id),
                bobot_tak_dinilai=bobot_ditolak,
            )
        )
    mv_list.sort(key=lambda m: (m.start, m.movement_id))

    # --- bentuk laporan ----------------------------------------------------
    semua_indikator = [i for m in mv_list for i in m.indicators]
    # Coverage yang DILAPORKAN adalah yang terlemah di antara gerakan, bukan
    # rata-rata. Alasan: satu gerakan yang separuh indikatornya tidak teramati
    # membuat skor seri tidak bisa dipercaya walau gerakan lain lengkap, dan
    # rata-rata akan menyembunyikannya. `coverage_gerakan_berskor` melaporkan
    # angka agregat untuk pembaca yang memang ingin rata-rata.
    coverage_per_gerakan = [m.coverage for m in mv_list if m.indicators]
    coverage_indikator = min(coverage_per_gerakan) if coverage_per_gerakan else 0.0
    semua_temuan = [f for m in mv_list for f in m.findings]

    report = AssessmentReport(
        series=rubric.series,
        rubric_versi=rubric.versi,
        rubric_status=rubric.status_pengesahan,
        disahkan_oleh=rubric.disahkan_oleh,
        status=JOB_INCOMPLETE,
        technical_score=None,
        coverage=coverage_indikator,
        assessment_confidence=None,
        coverage_minimum=rubric.coverage_minimum,
        movements=mv_list,
        findings=semua_temuan,
    )
    # Indikator yang definisinya cacat dilaporkan lebih dulu: pembaca harus tahu
    # bahwa sebagian indikator TIDAK dinilai karena rubriknya kurang, sebelum
    # membaca angka coverage yang lebih rendah akibatnya.
    report.penolakan.extend(ditolak_rubrik)

    if not terbitkan:
        report.penolakan.append(
            "penerbitan skor dimatikan oleh pemanggil (terbitkan=False); "
            "hasil ini untuk pratinjau, bukan laporan."
        )
        return report

    # --- gerbang G7: deklarasi seri ---------------------------------------
    if series_declared is not None and series_declared != rubric.series:
        raise RubricRejected(
            f"series_declared {series_declared!r} != rubrik {rubric.series!r}; "
            "engine hanya boleh dipanggil dengan rubrik seri yang dideklarasikan"
        )
    if share_declared is not None and share_declared < rubric.share_minimum_deklarasi:
        report.status = JOB_SERIES_MISMATCH
        report.penolakan.append(
            f"share seri deklarasi {share_declared:.3f} < ambang "
            f"{rubric.share_minimum_deklarasi:.3f}; technical_score tidak diterbitkan"
        )
        return report

    # --- gerbang G5: rubrik harus sah -------------------------------------
    try:
        pastikan_disahkan(rubric)
    except RubricRejected as e:
        report.status = JOB_INCOMPLETE
        report.penolakan.append(str(e))
        report.penolakan.append(
            "Yang dilaporkan hanya penilaian per indikator dan penyimpangan "
            "terukurnya; tidak ada skor teknik yang diterbitkan."
        )
        return report

    # --- skor seri + gerbang G6 -------------------------------------------
    hasil_seri = scoring.skor_seri(mv_list, coverage_minimum=rubric.coverage_minimum)
    report.coverage = min(coverage_per_gerakan) if coverage_per_gerakan else 0.0
    report.coverage_gerakan_berskor = hasil_seri.coverage
    report.assessment_confidence = scoring.assessment_confidence(semua_indikator)
    report.status = scoring.status_akhir(
        skor=hasil_seri,
        confidence=report.assessment_confidence,
        confidence_minimum=rubric.confidence_segmen_minimum,
    )
    report.technical_score = hasil_seri.score
    report.penolakan.extend(hasil_seri.alasan)

    if hasil_seri.score is None and not report.penolakan:
        report.penolakan.append("skor seri tidak terbit tanpa alasan yang tercatat")
    if report.status == JOB_COMPLETED and report.coverage < rubric.coverage_minimum:
        raise MeasurementRejected(
            "kontrak rusak: status completed dengan coverage di bawah ambang"
        )

    return report


def assess_path(
    *,
    rubric_path: str,
    segments: Iterable[MovementSegment],
    measurements: Mapping[int, Mapping[str, Measurement]],
    **kwargs,
) -> AssessmentReport:
    """Pintasan untuk pemakaian dari CLI/uji."""
    return assess(
        rubric=muat_rubrik(rubric_path),
        segments=segments,
        measurements=measurements,
        **kwargs,
    )


def assess_from_pose(
    *,
    rubric: Rubric,
    segments: Iterable[MovementSegment],
    pose_rows: Sequence[dict],
    fps: float,
    clip_prefix: str | None = None,
    **kwargs,
) -> AssessmentReport:
    """Nilai langsung dari baris pose (skema CSV mpstick), tanpa CSV pengukuran.

    Ini jalur operasional: video -> pose -> pengukuran -> laporan. Jalur CSV di
    `assess()` tetap ada untuk uji dan untuk memeriksa rubrik tanpa menjalankan
    pose model.

    Pengukuran dijalankan lebih dulu untuk SELURUH segmen; kalau satu segmen
    tidak bisa dipotong (mis. rentang frame di luar panjang video), itu galat
    input dan harus terlihat sebelum laporan setengah jadi diterbitkan.
    """
    seg_list = list(segments)
    measurements = measurement.ukur_semua_gerakan(
        rubric=rubric, segments=seg_list, rows=pose_rows, fps=fps
    )
    return assess(
        rubric=rubric,
        segments=seg_list,
        measurements=measurements,
        clip_prefix=clip_prefix,
        **kwargs,
    )


def ringkas_indikator_unobservable(report: AssessmentReport) -> list[dict[str, object]]:
    """Daftar indikator yang tidak terukur beserta alasannya.

    Dipakai UI untuk menjelaskan mengapa skor tidak terbit tanpa membuat
    pengguna menebak. Alasan di sini sudah dijamin konkret oleh contract.
    """
    keluar: list[dict[str, object]] = []
    for m in report.movements:
        for ind in m.indicators:
            if ind.status == STATUS_UNOBSERVABLE:
                keluar.append(
                    {
                        "movement_id": m.movement_id,
                        "indicator_id": ind.id,
                        "sumber": ind.sumber,
                        "bobot": ind.bobot_rubrik,
                        "alasan": ind.alasan_unobservable,
                        "risiko_observasi": ind.risiko_observasi,
                    }
                )
    return keluar
