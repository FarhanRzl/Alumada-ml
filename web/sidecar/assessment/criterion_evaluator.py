"""Evaluasi satu indikator rubrik terhadap satu pengukuran segmen.

Modul ini sengaja tidak tahu apa-apa tentang agregasi skor atau laporan. Ia
menerima satu `IndicatorDef` + satu `Measurement` dan mengembalikan satu
`IndicatorAssessment` dengan bentuk yang selalu sama — termasuk ketika
indikator tidak dapat diukur.

Tiga aturan keras, semuanya punya kasus uji negatif:

1. `arah = dua_arah` tanpa `target` -> `RubricRejected`. Tidak ada target
   default. `arah = makin_besar_makin_baik` juga butuh target karena rumus
   deviasinya `|target - nilai|`.
2. `value = None` -> `unobservable`, dan alasan wajib konkret. Engine tidak
   pernah mengisi nilai 0 atau nilai apa pun untuk menggantikan pengukuran
   yang tidak ada.
3. Pengukuran yang saling bertentangan (nilai ada tetapi sumbernya dinyatakan
   tidak tersedia; observability 0 tetapi nilai ada) -> `MeasurementRejected`.
   Ini bukan kasus teoretis: lapisan pengukuran yang lupa menandai
   `source_available=False` akan menghasilkan angka dari array kosong.
"""

from __future__ import annotations

from .contract import (
    ARAH_DUA_ARAH,
    ARAH_MAKIN_BESAR,
    ARAH_MAKIN_KECIL,
    ARAH_SAH,
    STATUS_COMPLIANT,
    STATUS_NEEDS_IMPROVEMENT,
    STATUS_UNOBSERVABLE,
    IndicatorAssessment,
    IndicatorDef,
    Measurement,
    MeasurementRejected,
    RubricRejected,
    clamp01,
    pastikan_terhingga,
    periksa_alasan_unobservable,
)


def _tolak_bila_target_hilang(ind: IndicatorDef) -> float | None:
    """Kembalikan target yang sah, atau hentikan eksekusi.

    Tidak ada `or 0` dan tidak ada `get("target", 0)`. Rubrik yang tidak
    lengkap harus gagal di sini, bukan menghasilkan skor yang terlihat wajar.
    """
    if ind.arah not in ARAH_SAH:
        raise RubricRejected(
            f"indikator {ind.id!r}: arah {ind.arah!r} tidak dikenal; "
            f"nilai sah: {', '.join(ARAH_SAH)}"
        )
    if ind.butuh_target and ind.target is None:
        raise RubricRejected(
            f"indikator {ind.id!r}: arah {ind.arah!r} wajib punya 'target' di rubrik, "
            "tetapi field itu tidak ada. Engine tidak mengisi target default: "
            "menebak target berarti memberi skor dari angka yang tidak pernah "
            "ditetapkan instruktur."
        )
    if ind.arah == ARAH_MAKIN_KECIL and ind.target not in (None, 0, 0.0):
        raise RubricRejected(
            f"indikator {ind.id!r}: arah {ind.arah!r} berarti target 0, tetapi "
            f"rubrik menulis target={ind.target}. Kedua pernyataan itu bertabrakan; "
            "perbaiki rubrik, jangan biarkan engine memilih salah satu."
        )
    return ind.target


def _deviasi(ind: IndicatorDef, nilai: float, target: float | None) -> float:
    if ind.arah == ARAH_MAKIN_KECIL:
        return abs(nilai - 0.0)
    if ind.arah == ARAH_MAKIN_BESAR:
        assert target is not None  # dijaga _tolak_bila_target_hilang
        return abs(target - nilai)
    assert target is not None
    return abs(nilai - target)


def evaluasi_indikator(ind: IndicatorDef, m: Measurement) -> IndicatorAssessment:
    """Evaluasi satu indikator. Selalu mengembalikan satu objek, tidak pernah None."""
    if m.indicator_id != ind.id:
        raise MeasurementRejected(
            f"pengukuran untuk {m.indicator_id!r} diberikan ke indikator {ind.id!r}"
        )
    target = _tolak_bila_target_hilang(ind)

    # --- jalur unobservable ------------------------------------------------
    if not m.source_available:
        alasan = periksa_alasan_unobservable(
            m.alasan_unavailable,
            konteks=f"indikator {ind.id!r} (sumber {ind.sumber!r} tidak tersedia)",
        )
        if m.value is not None:
            raise MeasurementRejected(
                f"indikator {ind.id!r}: source_available=False tetapi value={m.value!r}. "
                "Sumber yang tidak tersedia tidak bisa menghasilkan angka."
            )
        return _unobservable(ind, m, alasan, target)

    if m.value is None:
        alasan = periksa_alasan_unobservable(
            m.alasan_unavailable,
            konteks=(
                f"indikator {ind.id!r} (pengukuran tidak menghasilkan angka; "
                f"landmark hilang: {list(m.missing_landmarks) or 'tidak dilaporkan'})"
            ),
        )
        return _unobservable(ind, m, alasan, target)

    # --- jalur terukur -----------------------------------------------------
    nilai = pastikan_terhingga(m.value, konteks=f"indikator {ind.id!r}")

    if m.observability <= 0.0:
        raise MeasurementRejected(
            f"indikator {ind.id!r}: nilai={nilai!r} ada tetapi observability=0. "
            "Angka tanpa satu frame pun yang teramati tidak boleh diskor; "
            "tandai unobservable beserta alasannya."
        )
    if m.n_frames_total <= 0:
        raise MeasurementRejected(
            f"indikator {ind.id!r}: nilai ada tetapi n_frames_total={m.n_frames_total}. "
            "Segmen tanpa frame tidak bisa menghasilkan pengukuran."
        )
    if m.n_frames_observed > m.n_frames_total:
        raise MeasurementRejected(
            f"indikator {ind.id!r}: n_frames_observed ({m.n_frames_observed}) "
            f"> n_frames_total ({m.n_frames_total})"
        )

    dev = _deviasi(ind, nilai, target)
    skor = clamp01(1.0 - dev / ind.toleransi) if ind.toleransi > 0 else 0.0
    status = STATUS_COMPLIANT if dev <= ind.toleransi else ind.status_bila_lewat
    if status not in (STATUS_COMPLIANT, STATUS_NEEDS_IMPROVEMENT):
        raise RubricRejected(
            f"indikator {ind.id!r}: status_bila_lewat {status!r} tidak sah; "
            "hanya 'needs_improvement' yang masuk akal untuk indikator terukur"
        )

    return IndicatorAssessment(
        id=ind.id,
        nama=ind.nama,
        satuan=ind.satuan,
        sumber=ind.sumber,
        nilai=nilai,
        toleransi=ind.toleransi,
        target=target,
        arah=ind.arah,
        status=status,
        skor_0_1=skor,
        coverage_kontribusi=ind.bobot,
        bobot_rubrik=ind.bobot,
        observability=m.observability,
        deviation=dev,
        alasan_unobservable=None,
        risiko_observasi=ind.risiko_observasi,
        n_frames_total=m.n_frames_total,
        n_frames_observed=m.n_frames_observed,
    )


def _unobservable(
    ind: IndicatorDef, m: Measurement, alasan: str, target: float | None
) -> IndicatorAssessment:
    """Bentuk hasil untuk indikator yang tidak terukur.

    `nilai = None`, `skor_0_1 = None`, dan `coverage_kontribusi = 0`. Tiga
    angka nol yang berbeda makna tidak pernah dipakai bergantian di sini.
    """
    return IndicatorAssessment(
        id=ind.id,
        nama=ind.nama,
        satuan=ind.satuan,
        sumber=ind.sumber,
        nilai=None,
        toleransi=ind.toleransi,
        target=target,
        arah=ind.arah,
        status=STATUS_UNOBSERVABLE,
        skor_0_1=None,
        coverage_kontribusi=0.0,
        bobot_rubrik=ind.bobot,
        observability=0.0,
        deviation=None,
        alasan_unobservable=alasan,
        risiko_observasi=ind.risiko_observasi,
        n_frames_total=m.n_frames_total,
        n_frames_observed=m.n_frames_observed,
    )


def evaluasi_gerakan(
    movement, measurements: dict[str, Measurement]
) -> tuple[list[IndicatorAssessment], list[str], float]:
    """Evaluasi seluruh indikator satu gerakan, urut seperti rubrik.

    Indikator yang tidak punya pengukuran sama sekali TIDAK dilewati diam-diam:
    itu berarti lapisan pengukuran lupa satu indikator, dan melewatinya akan
    menaikkan coverage secara palsu.

    Mengembalikan (hasil, penolakan). `penolakan` berisi indikator yang
    DEFINISINYA cacat di rubrik (mis. `dua_arah` tanpa `target`).

    Kenapa cacat definisi per indikator TIDAK menghentikan evaluasi gerakan:
    satu indikator tanpa target adalah temuan terhadap RUBRIK, bukan bukti
    bahwa pengukuran indikator lain salah. Menghentikan seluruh gerakan akan
    membuang nilai yang sudah terukur dan sah untuk diperiksa -- persis yang
    dilarang kontrak ini. Indikator yang ditolak tidak menghasilkan skor,
    tidak masuk coverage, dan alasannya dibawa ke laporan, sehingga hasilnya
    tetap "belum bisa dinilai" alih-alih "tidak ada data".

    `MeasurementRejected` TETAP menghentikan: itu berarti lapisan pengukuran
    mengirim hal yang tidak konsisten (nilai tanpa observability, alasan
    kosong), dan melanjutkannya akan menghasilkan angka dari data yang rusak.
    """
    hasil: list[IndicatorAssessment] = []
    penolakan: list[str] = []
    bobot_tak_dinilai = 0.0
    for ind in movement.indicators:
        m = measurements.get(ind.id)
        if m is None:
            raise MeasurementRejected(
                f"gerakan {movement.movement_id}: indikator {ind.id!r} tidak punya "
                "pengukuran. Lapisan pengukuran wajib mengirim satu entri per "
                "indikator — termasuk entri unobservable beserta alasannya."
            )
        try:
            hasil.append(evaluasi_indikator(ind, m))
        except RubricRejected as e:
            penolakan.append(str(e))
            # Bobotnya tetap dihitung sebagai "tidak dinilai" supaya coverage
            # tidak naik gara-gara indikator ini hilang dari daftar.
            bobot_tak_dinilai += ind.bobot
    return hasil, penolakan, bobot_tak_dinilai
