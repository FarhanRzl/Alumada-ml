"""Uji kontrak assessment engine — semuanya kasus yang HARUS gagal atau HARUS
menolak menerbitkan angka.

Alasan bentuk uji ini: engine yang selalu menghasilkan skor terlihat sama
dengan engine yang benar selama datanya bagus. Yang membedakan hanya kasus
negatif. Setiap uji di sini punya pasangan: satu jalur yang harus berhasil dan
satu jalur yang harus ditolak.

Jalankan tanpa dependensi eksternal:

    python3 web/sidecar/assessment/tests/test_assessment.py

Sengaja bukan pytest: paket ini harus bisa diuji tanpa dependensi eksternal,
dan harness di `main()` mencetak alasan tiap kegagalan, bukan hanya traceback.
"""

from __future__ import annotations

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIDECAR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SIDECAR)

from assessment import (  # noqa: E402
    JOB_COMPLETED,
    JOB_INCOMPLETE,
    JOB_SERIES_MISMATCH,
    STATUS_COMPLIANT,
    STATUS_NEEDS_IMPROVEMENT,
    STATUS_UNOBSERVABLE,
    Measurement,
    MeasurementRejected,
    MovementSegment,
    RubricRejected,
    assess,
    parse_rubric,
    pastikan_disahkan,
    scoring,
)

GAGAL = 0
LULUS = 0


def _ok(nama: str) -> None:
    global LULUS
    LULUS += 1
    print(f"  [OK]   {nama}")


def _gagal(nama: str, pesan: str) -> None:
    global GAGAL
    GAGAL += 1
    print(f"  [GAGAL] {nama}: {pesan}")


class HarusGagal:
    """Konteks: blok di dalamnya wajib melempar tipe tertentu."""

    def __init__(self, tipe: type[BaseException], nama: str, sebut: str | None = None):
        self.tipe = tipe
        self.nama = nama
        self.sebut = sebut

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            _gagal(self.nama, f"tidak melempar {self.tipe.__name__}")
            return True
        if not issubclass(exc_type, self.tipe):
            _gagal(self.nama, f"melempar {exc_type.__name__}, bukan {self.tipe.__name__}: {exc}")
            return True
        if self.sebut and self.sebut not in str(exc):
            _gagal(self.nama, f"pesan tidak menyebut {self.sebut!r}: {exc}")
            return True
        _ok(self.nama)
        return True


# --------------------------------------------------------------------------- #
# Rubrik sintetis — 2 gerakan x 3 indikator, cukup kecil untuk dihitung tangan
# --------------------------------------------------------------------------- #


# Id indikator memakai nama nyata dari rubrik supaya peta ERROR_CODE di
# recommendation.py ikut teruji. Memakai id karangan ("torso") akan membuat
# setiap temuan jatuh ke UNMAPPED_CRITERION dan menyembunyikan apakah peta
# kode galat benar-benar lengkap.
ID = {
    "torso": "postur_torso_tegak",
    "kuda": "kedalaman_kuda_kuda",
    "tongkat": "orientasi_tongkat",
}


def rubrik_sintetis(
    *,
    status: str = "draf",
    disahkan_oleh: str | None = None,
    tanggal: str | None = None,
    coverage_minimum: float = 0.75,
    target_dua_arah: float | None = 0.35,
) -> dict:
    def ind(id_, arah, satuan, bobot, toleransi, sumber="body", target=None):
        d = {
            "id": id_,
            "nama": id_,
            "satuan": satuan,
            "sumber": sumber,
            "bobot": bobot,
            "toleransi": toleransi,
            "arah": arah,
            "status_bila_lewat": "needs_improvement",
        }
        if target is not None:
            d["target"] = target
        return d

    return {
        "series": "seri1",
        "versi": 1,
        "status_pengesahan": status,
        "disahkan_oleh": disahkan_oleh,
        "tanggal_pengesahan": tanggal,
        "ambang": {
            "coverage_minimum": coverage_minimum,
            "share_minimum_deklarasi": 0.5,
            "confidence_segmen_minimum": 0.4,
        },
        "movements": [
            {
                "movement_id": 1,
                "nama": "gerakan_1",
                "bobot": 0.6,
                "indicators": [
                    ind(ID["torso"], "makin_kecil_makin_baik", "derajat", 0.5, 10.0),
                    ind(ID["kuda"], "dua_arah", "torso", 0.3, 0.10, target=target_dua_arah),
                    ind(ID["tongkat"], "dua_arah", "derajat", 0.2, 15.0, sumber="stick",
                        target=0.0),
                ],
            },
            {
                "movement_id": 2,
                "nama": "gerakan_2",
                "bobot": 0.4,
                "indicators": [
                    ind(ID["torso"], "makin_kecil_makin_baik", "derajat", 0.6, 10.0),
                    ind(ID["kuda"], "dua_arah", "torso", 0.4, 0.10, target=0.35),
                ],
            },
        ],
    }


def ukur(
    indicator_id: str,
    value: float | None,
    *,
    observability: float = 0.9,
    n_total: int = 30,
    n_obs: int = 27,
    sumber_ada: bool = True,
    alasan: str | None = None,
    landmarks: tuple[str, ...] = (),
) -> Measurement:
    return Measurement(
        indicator_id=ID.get(indicator_id, indicator_id),
        value=value,
        observability=observability,
        source_available=sumber_ada,
        n_frames_total=n_total,
        n_frames_observed=n_obs,
        missing_landmarks=landmarks,
        alasan_unavailable=alasan,
    )


def pengukuran_lengkap(m1: dict, m2: dict) -> dict:
    return {1: m1, 2: m2}


def normal_m1(**over) -> dict:
    """Gerakan 1 dengan semua indikator terukur. Torso tegak, kuda-kuda pas."""
    d = {
        ID["torso"]: ukur("torso", 4.0),       # dev 4 / tol 10 -> skor 0.6
        ID["kuda"]: ukur("kuda", 0.35),        # dev 0   -> skor 1.0
        ID["tongkat"]: ukur("tongkat", 0.0),   # dev 0   -> skor 1.0
    }
    for k, v in over.items():
        d[ID.get(k, k)] = v
    return d


def normal_m2(**over) -> dict:
    d = {
        ID["torso"]: ukur("torso", 5.0),       # dev 5 / tol 10 -> skor 0.5
        ID["kuda"]: ukur("kuda", 0.25),        # dev .10 / tol .10 -> skor 0.0
    }
    for k, v in over.items():
        d[ID.get(k, k)] = v
    return d


SEGMEN = [
    MovementSegment(movement_id=1, start=0.0, end=2.0),
    MovementSegment(movement_id=2, start=2.0, end=4.0),
]


# --------------------------------------------------------------------------- #
# 1. Kontrak rubrik: target dua_arah wajib ada
# --------------------------------------------------------------------------- #


def uji_target_dua_arah():
    print("\n1. Target untuk arah dua_arah wajib ada (tidak ada default)")

    # Perilaku yang diuji SEKARANG: indikator tanpa target TIDAK dinilai, dan
    # alasannya masuk `penolakan`. Evaluasi gerakan tetap berjalan -- dulu
    # seluruh laporan dibatalkan, sehingga nilai indikator lain yang sudah
    # terukur ikut hilang. Yang harus tetap tegas: tidak ada skor untuk
    # indikator itu, dan penyebabnya terlihat.
    rub = parse_rubric(rubrik_sintetis(target_dua_arah=None))
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=False,
    )
    if any("target" in p for p in rep.penolakan):
        _ok("dua_arah tanpa target: penolakan rubrik dilaporkan, bukan ditelan")
    else:
        _gagal("dua_arah tanpa target", f"penolakan={rep.penolakan}")

    # Hanya indikator pada gerakan yang targetnya dihapus yang hilang; gerakan
    # lain pada rubrik yang sama tetap punya target dan tetap dievaluasi.
    if all(i.id != ID["kuda"] for i in rep.movements[0].indicators):
        _ok("indikator tanpa target tidak muncul sebagai hasil terukur")
    else:
        _gagal("indikator tanpa target", "indikator tetap muncul dengan skor")

    # Yang terukur di gerakan lain TIDAK ikut hilang -- itu inti perbaikannya.
    if any(i.id == ID["kuda"] for i in rep.movements[1].indicators):
        _ok("indikator gerakan lain yang bertarget tetap menghasilkan hasil")
    else:
        _gagal("gerakan lain", "indikator bertarget ikut hilang")

    # Indikator lain pada gerakan yang sama TETAP dievaluasi. Ini inti
    # acceptance criteria: observasi yang sah tidak boleh hilang gara-gara
    # satu definisi rubrik cacat.
    if rep.movements[0].indicators and rep.technical_score is None:
        _ok("indikator lain tetap dievaluasi; skor teknik tetap tidak terbit")
    else:
        _gagal("indikator lain", f"jumlah={len(rep.movements[0].indicators)}")

    # `makin_besar_makin_baik` juga butuh target, dan juga dilaporkan sebagai
    # penolakan per indikator.
    raw = rubrik_sintetis()
    raw["movements"][1]["indicators"][0]["arah"] = "makin_besar_makin_baik"
    rub = parse_rubric(raw)
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=False,
    )
    if any("target" in p for p in rep.penolakan):
        _ok("makin_besar_makin_baik tanpa target juga dilaporkan")
    else:
        _gagal("makin_besar tanpa target", f"penolakan={rep.penolakan}")

    # pembanding: dengan target, jalur yang sama berhasil
    rub = parse_rubric(rubrik_sintetis())
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=False,
    )
    if rep.movements[0].indicators[1].target == 0.35:
        _ok("target terbaca apa adanya dari rubrik, bukan ditebak")
    else:
        _gagal("target terbaca", f"target={rep.movements[0].indicators[1].target}")


# --------------------------------------------------------------------------- #
# 2. Alasan unobservable harus konkret
# --------------------------------------------------------------------------- #


def uji_alasan_unobservable():
    print("\n2. Alasan unobservable harus konkret")

    for buruk in ("data tidak cukup", "tidak ada data", "", "   ", "unknown"):
        with HarusGagal(
            MeasurementRejected,
            f"alasan generik {buruk!r} ditolak",
        ):
            rub = parse_rubric(rubrik_sintetis())
            assess(
                rubric=rub,
                segments=SEGMEN,
                measurements=pengukuran_lengkap(
                    normal_m1(tongkat=ukur("tongkat", None, sumber_ada=False, alasan=buruk)),
                    normal_m2(),
                ),
                terbitkan=False,
            )

    rub = parse_rubrik = None  # noqa: F841  (hindari salah pakai nama)
    rub = parse_rubric(rubrik_sintetis())
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(
            normal_m1(
                tongkat=ukur(
                    "tongkat",
                    None,
                    observability=0.0,
                    n_obs=0,
                    sumber_ada=False,
                    alasan="modul deteksi tongkat belum ada; indikator stick selalu unobservable",
                )
            ),
            normal_m2(),
        ),
        terbitkan=False,
    )
    ind = rep.movements[0].indicators[2]
    if ind.status == STATUS_UNOBSERVABLE and ind.nilai is None:
        _ok("alasan konkret diterima; nilai tetap None (bukan 0)")
    else:
        _gagal("alasan konkret", f"status={ind.status} nilai={ind.nilai}")

    if ind.alasan_unobservable and "modul" in ind.alasan_unobservable:
        _ok("alasan diteruskan apa adanya ke laporan")
    else:
        _gagal("alasan diteruskan", f"{ind.alasan_unobservable!r}")

    # landmark konkret juga diterima
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(
            normal_m1(
                torso=ukur(
                    "torso",
                    None,
                    observability=0.0,
                    n_obs=0,
                    alasan="left_shoulder hilang di 62% frame segmen",
                    landmarks=("left_shoulder",),
                )
            ),
            normal_m2(),
        ),
        terbitkan=False,
    )
    if rep.movements[0].indicators[0].status == STATUS_UNOBSERVABLE:
        _ok("alasan berbasis nama landmark diterima")
    else:
        _gagal("landmark", "status bukan unobservable")


# --------------------------------------------------------------------------- #
# 3. Pengukuran yang saling bertentangan
# --------------------------------------------------------------------------- #


def uji_pengukuran_bertentangan():
    print("\n3. Pengukuran yang bertentangan ditolak, bukan diperbaiki")

    with HarusGagal(MeasurementRejected, "source_available=False tetapi nilai ada",
                    sebut="source_available"):
        rub = parse_rubric(rubrik_sintetis())
        assess(
            rubric=rub,
            segments=SEGMEN,
            measurements=pengukuran_lengkap(
                normal_m1(
                    tongkat=ukur("tongkat", 12.0, sumber_ada=False,
                                 alasan="modul tongkat belum ada")
                ),
                normal_m2(),
            ),
            terbitkan=False,
        )

    with HarusGagal(MeasurementRejected, "nilai ada tetapi observability 0"):
        rub = parse_rubric(rubrik_sintetis())
        assess(
            rubric=rub,
            segments=SEGMEN,
            measurements=pengukuran_lengkap(
                normal_m1(torso=ukur("torso", 4.0, observability=0.0)),
                normal_m2(),
            ),
            terbitkan=False,
        )

    with HarusGagal(MeasurementRejected, "indikator tanpa pengukuran tidak dilewati",
                    sebut="tidak punya pengukuran"):
        rub = parse_rubric(rubrik_sintetis())
        m1 = normal_m1()
        del m1[ID["tongkat"]]
        assess(
            rubric=rub,
            segments=SEGMEN,
            measurements=pengukuran_lengkap(m1, normal_m2()),
            terbitkan=False,
        )


# --------------------------------------------------------------------------- #
# 4. Normalisasi ulang bobot — dihitung tangan
# --------------------------------------------------------------------------- #


def uji_normalisasi():
    print("\n4. Normalisasi ulang bobot (dihitung tangan)")

    rub = parse_rubric(rubrik_sintetis(coverage_minimum=0.75))
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=False,
    )
    m1 = rep.movements[0]
    # torso 0.6, kuda 1.0, tongkat 1.0 ; bobot .5/.3/.2
    harap = 0.5 * 0.6 + 0.3 * 1.0 + 0.2 * 1.0
    if abs(harap - 0.80) < 1e-9 and abs(m1.indicators[0].skor_0_1 - 0.6) < 1e-9:
        _ok(f"skor indikator cocok tangan: {m1.indicators[0].skor_0_1:.4f} == 0.6000")
    else:
        _gagal("skor indikator", f"{m1.indicators[0].skor_0_1} vs 0.6")

    # tongkat unobservable -> bobot .5+.3 = .8, dinormalisasi jadi pembagi .8
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(
            normal_m1(
                tongkat=ukur("tongkat", None, observability=0.0, n_obs=0,
                             sumber_ada=False, alasan="modul tongkat belum ada")
            ),
            normal_m2(),
        ),
        terbitkan=False,
    )
    m1 = rep.movements[0]
    harap_norm = (0.5 * 0.6 + 0.3 * 1.0) / 0.8
    if m1.score is not None and abs(m1.score - round(100 * harap_norm, 2)) < 0.01:
        _ok(f"bobot dinormalisasi ulang: skor {m1.score} == {round(100*harap_norm,2)}")
    else:
        _gagal("normalisasi ulang", f"skor={m1.score} harap={round(100*harap_norm,2)}")

    if abs(m1.coverage - 0.8) < 1e-9:
        _ok("coverage = 0.8 dilaporkan bersama skor")
    else:
        _gagal("coverage", f"{m1.coverage}")

    # pembanding yang membuktikan normalisasi berbeda dari tanpa normalisasi
    tanpa_norm = 100 * (0.5 * 0.6 + 0.3 * 1.0) / 1.0
    assert m1.score is not None
    if abs(m1.score - tanpa_norm) > 1.0:
        _ok(f"tanpa normalisasi akan memberi {tanpa_norm:.2f}, engine memberi {m1.score}")
    else:
        _gagal("uji pembeda", "normalisasi tidak mengubah apa pun")


# --------------------------------------------------------------------------- #
# 5. Gerbang coverage
# --------------------------------------------------------------------------- #


def uji_coverage():
    print("\n5. Skor ditolak di bawah ambang coverage")

    rub = parse_rubric(rubrik_sintetis(coverage_minimum=0.75))
    # gerakan 1: tongkat (.2) + kuda (.3) unobservable -> coverage .5 < .75
    rep = assess(
        rubric=rub,
        segments=[SEGMEN[0]],
        measurements={
            1: normal_m1(
                tongkat=ukur("tongkat", None, observability=0.0, n_obs=0,
                             sumber_ada=False, alasan="modul tongkat belum ada"),
                kuda=ukur("kuda", None, observability=0.0, n_obs=0,
                          alasan="left_ankle hilang di 80% frame"),
            )
        },
        terbitkan=False,
    )
    m = rep.movements[0]
    if m.score is None and m.status == JOB_INCOMPLETE:
        _ok(f"coverage {m.coverage:.2f} < 0.75 -> score None, status incomplete")
    else:
        _gagal("coverage rendah", f"score={m.score} status={m.status}")

    if m.score != 0:
        _ok("skor None, bukan 0")
    else:
        _gagal("nol", "skor jadi 0")

    if any("coverage" in a for a in m.alasan_tanpa_skor):
        _ok("alasan penolakan menyebut coverage dan indikator yang tidak teramati")
    else:
        _gagal("alasan", f"{m.alasan_tanpa_skor}")

    # pembanding: coverage cukup -> skor terbit
    rep = assess(
        rubric=rub,
        segments=[SEGMEN[0]],
        measurements={
            1: normal_m1(
                tongkat=ukur("tongkat", None, observability=0.0, n_obs=0,
                             sumber_ada=False, alasan="modul tongkat belum ada")
            )
        },
        terbitkan=False,
    )
    if rep.movements[0].score is not None and rep.movements[0].coverage == 0.8:
        _ok("coverage 0.80 >= 0.75 -> skor terbit")
    else:
        _gagal("coverage cukup", f"{rep.movements[0]}")


# --------------------------------------------------------------------------- #
# 6. Rubrik draf tidak menerbitkan skor
# --------------------------------------------------------------------------- #


def uji_rubrik_draf():
    print("\n6. Rubrik draf -> technical_score null, status incomplete")

    rub = parse_rubric(rubrik_sintetis(status="draf"))
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=True,
    )
    if rep.technical_score is None:
        _ok("technical_score = null pada rubrik draf")
    else:
        _gagal("draf", f"technical_score={rep.technical_score}")

    if rep.status == JOB_INCOMPLETE:
        _ok("status = incomplete (bukan failed, bukan completed)")
    else:
        _gagal("status", rep.status)

    if any("status_pengesahan" in p or "draf" in p for p in rep.penolakan):
        _ok("penolakan menyebut status_pengesahan")
    else:
        _gagal("penolakan", f"{rep.penolakan}")

    if rep.movements and rep.movements[0].indicators[0].nilai is not None:
        _ok("evaluasi per indikator tetap dijalankan (pratinjau tetap berguna)")
    else:
        _gagal("pratinjau", "indikator tidak dievaluasi")

    # pembanding: rubrik disahkan -> skor terbit
    rub = parse_rubric(
        rubrik_sintetis(status="disahkan_instruktur",
                        disahkan_oleh="Instruktur A", tanggal="2026-12-01")
    )
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=True,
    )
    if rep.technical_score is not None and rep.status == JOB_COMPLETED:
        _ok(f"rubrik disahkan -> technical_score terbit ({rep.technical_score})")
    else:
        _gagal("disahkan", f"score={rep.technical_score} status={rep.status} alasan={rep.penolakan}")

    # hitung tangan skor seri
    # m1 = .8*100=80 (bobot gerakan .6); m2: torso .5, kuda 0.0 -> .6*.5+.4*0=0.3 -> 30
    harap_seri = 0.6 * 80.0 + 0.4 * 30.0
    assert rep.technical_score is not None  # dijaga pemeriksaan di atas
    if abs(rep.technical_score - harap_seri) < 0.02:
        _ok(f"skor seri cocok tangan: {rep.technical_score} == {harap_seri}")
    else:
        _gagal("skor seri", f"{rep.technical_score} vs {harap_seri}")


def uji_pengesahan_tidak_lengkap():
    print("\n7. Status 'disahkan' tanpa nama/tanggal tetap ditolak")

    with HarusGagal(RubricRejected, "disahkan_instruktur tanpa disahkan_oleh",
                    sebut="disahkan_oleh"):
        pastikan_disahkan(
            parse_rubric(rubrik_sintetis(status="disahkan_instruktur",
                                         disahkan_oleh=None, tanggal="2026-12-01"))
        )

    with HarusGagal(RubricRejected, "disahkan_instruktur tanpa tanggal",
                    sebut="tanggal_pengesahan"):
        pastikan_disahkan(
            parse_rubric(rubrik_sintetis(status="disahkan_instruktur",
                                         disahkan_oleh="Instruktur A", tanggal=None))
        )

    # dan engine tetap tidak menerbitkan skor pada kasus itu
    rub = parse_rubric(rubrik_sintetis(status="disahkan_instruktur",
                                       disahkan_oleh="Instruktur A", tanggal=None))
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=True,
    )
    if rep.technical_score is None and rep.status == JOB_INCOMPLETE:
        _ok("engine menolak terbit walau status teks 'disahkan'")
    else:
        _gagal("label disahkan palsu", f"score={rep.technical_score}")


# --------------------------------------------------------------------------- #
# 8. Batas gerakan dari detektor tidak boleh diberi skor
# --------------------------------------------------------------------------- #


def uji_proposed():
    print("\n8. boundary_source=proposed tidak diberi skor")

    rub = parse_rubric(rubrik_sintetis(status="disahkan_instruktur",
                                       disahkan_oleh="Instruktur A",
                                       tanggal="2026-12-01"))
    seg = [MovementSegment(movement_id=1, start=0.0, end=2.0, boundary_source="proposed")]
    rep = assess(
        rubric=rub,
        segments=seg,
        measurements={1: normal_m1()},
        terbitkan=True,
    )
    if rep.movements[0].score is None and rep.movements[0].alasan_tanpa_skor:
        _ok("segmen proposed -> skor None dengan alasan eksplisit")
    else:
        _gagal("proposed", f"{rep.movements[0].score}")

    if rep.technical_score is None or rep.status == JOB_INCOMPLETE:
        _ok("skor seri juga tidak terbit karena satu-satunya gerakan berskor None")
    else:
        _gagal("seri", f"{rep.technical_score} {rep.status}")

    seg_ok = [MovementSegment(movement_id=1, start=0.0, end=2.0, boundary_source="verified")]
    rep = assess(
        rubric=rub, segments=seg_ok, measurements={1: normal_m1()}, terbitkan=True
    )
    if rep.movements[0].score is not None:
        _ok("verified -> skor terbit (pembanding)")
    else:
        _gagal("verified", "tidak terbit")


# --------------------------------------------------------------------------- #
# 9. Gerbang G7: deklarasi seri
# --------------------------------------------------------------------------- #


def uji_series_mismatch():
    print("\n9. share deklarasi di bawah ambang -> series_mismatch")

    rub = parse_rubric(rubrik_sintetis(status="disahkan_instruktur",
                                       disahkan_oleh="Instruktur A",
                                       tanggal="2026-12-01"))
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=True,
        series_declared="seri1",
        share_declared=0.33,
    )
    if rep.status == JOB_SERIES_MISMATCH and rep.technical_score is None:
        _ok("share 0.33 < 0.5 -> series_mismatch, skor tidak terbit")
    else:
        _gagal("mismatch", f"{rep.status} {rep.technical_score}")

    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=True,
        series_declared="seri1",
        share_declared=0.71,
    )
    if rep.status == JOB_COMPLETED and rep.technical_score is not None:
        _ok("share 0.71 -> completed (pembanding)")
    else:
        _gagal("share cukup", f"{rep.status}")

    with HarusGagal(RubricRejected, "deklarasi seri beda dengan rubrik ditolak"):
        assess(
            rubric=rub,
            segments=SEGMEN,
            measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
            terbitkan=True,
            series_declared="seri2",
        )


# --------------------------------------------------------------------------- #
# 10. Status indikator & temuan
# --------------------------------------------------------------------------- #


def uji_status_dan_temuan():
    print("\n10. Status indikator dan temuan ber-timestamp")

    rub = parse_rubric(rubrik_sintetis(status="disahkan_instruktur",
                                       disahkan_oleh="Instruktur A",
                                       tanggal="2026-12-01"))
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=True,
    )
    m1 = rep.movements[0]
    if m1.indicators[0].status == STATUS_COMPLIANT:
        _ok("torso dev 4 <= tol 10 -> compliant")
    else:
        _gagal("compliant", m1.indicators[0].status)

    # dev 15 > tol 10 -> needs_improvement + temuan
    rep = assess(
        rubric=rub,
        segments=SEGMEN,
        measurements=pengukuran_lengkap(
            normal_m1(torso=ukur("torso", 15.0)), normal_m2()
        ),
        terbitkan=True,
    )
    m1 = rep.movements[0]
    if m1.indicators[0].status == STATUS_NEEDS_IMPROVEMENT:
        _ok("torso dev 15 > tol 10 -> needs_improvement")
    else:
        _gagal("needs_improvement", m1.indicators[0].status)

    if len(m1.findings) == 1:
        f = m1.findings[0]
        if f.timestamp_start >= 0.0 and f.timestamp_end <= 2.0:
            _ok(f"temuan ber-timestamp di dalam segmen ({f.timestamp_start}-{f.timestamp_end})")
        else:
            _gagal("timestamp", f"{f.timestamp_start}-{f.timestamp_end}")
        if f.error_code == "TORSO_LEANING":
            _ok("error_code stabil dari recommendation.ERROR_CODE")
        else:
            _gagal("error_code", str(f.error_code))
    else:
        _gagal("jumlah temuan", f"{len(m1.findings)}")

    # rekomendasi draf tidak menampilkan teks
    if m1.findings[0].recommendation is None and m1.findings[0].rekomendasi_status == "belum_disahkan":
        _ok("templat draf: teks tidak ditampilkan, hanya status belum_disahkan")
    else:
        _gagal(
            "rekomendasi draf",
            f"{m1.findings[0].recommendation} {m1.findings[0].rekomendasi_status}",
        )

    # indikator unobservable tidak menghasilkan rekomendasi teknik
    rep = assess(
        rubric=rub,
        segments=[SEGMEN[0]],
        measurements={
            1: normal_m1(
                tongkat=ukur("tongkat", None, observability=0.0, n_obs=0,
                             sumber_ada=False, alasan="modul tongkat belum ada")
            )
        },
        terbitkan=True,
    )
    mv = rep.movements[0]
    if all(f.criterion != "tongkat" for f in mv.findings):
        _ok("indikator unobservable tidak menghasilkan temuan/rekomendasi teknik")
    else:
        _gagal("temuan unobservable", "ada temuan untuk tongkat")

    if mv.indicators[2].coverage_kontribusi == 0.0 and mv.indicators[2].bobot_rubrik == 0.2:
        _ok("coverage_kontribusi 0 tetapi bobot_rubrik 0.2 tetap terlapor")
    else:
        _gagal("bobot", f"{mv.indicators[2]}")


# --------------------------------------------------------------------------- #
# 11. Bangun rubrik nyata (draf) — bukti engine jalan pada berkas asli
# --------------------------------------------------------------------------- #


def uji_rubrik_nyata():
    print("\n11. Rubrik asli seri1..4 (draf) dapat dimuat dan dievaluasi")

    base = os.path.dirname(os.path.dirname(SIDECAR))
    dir_rubrik = os.path.join(base, "implementation", "03-rubric", "rubrics")
    if not os.path.isdir(dir_rubrik):
        print(f"  [LEWAT] direktori rubrik tidak ada: {dir_rubrik}")
        return

    from assessment import muat_semua

    try:
        semua = muat_semua(dir_rubrik)
    except RubricRejected as e:
        _gagal("muat rubrik asli", str(e))
        return
    if set(semua) == {"seri1", "seri2", "seri3", "seri4"}:
        _ok("4 rubrik asli dimuat")
    else:
        _gagal("muat rubrik asli", f"{sorted(semua)}")

    rub = semua["seri1"]
    if not rub.disahkan:
        _ok(f"seri1 status {rub.status_pengesahan!r} -> akan ditolak saat menerbitkan")
    else:
        _gagal("status rubrik", rub.status_pengesahan)

    # evaluasi dengan seluruh indikator unobservable: harus incomplete, bukan 0
    seg, meas = [], {}
    for mv in rub.movements:
        seg.append(MovementSegment(movement_id=mv.movement_id,
                                   start=float(mv.movement_id * 3),
                                   end=float(mv.movement_id * 3 + 3)))
        meas[mv.movement_id] = {
            i.id: ukur(
                i.id,
                None,
                observability=0.0,
                n_obs=0,
                sumber_ada=False,
                alasan=(
                    f"modul deteksi tongkat belum ada di repo"
                    if i.sumber == "stick"
                    else f"left_shoulder dan right_hip hilang di 100% frame segmen"
                ),
            )
            for i in mv.indicators
        }
    # Rubrik asli belum punya `target` untuk arah dua_arah. Engine tidak boleh
    # mengisi target default. Perilaku yang benar SEKARANG: indikator itu
    # dilaporkan sebagai penolakan rubrik, indikator lain tetap dievaluasi, dan
    # skor teknik tetap tidak terbit. Dulu seluruh pemanggilan dilempar, sehingga
    # nilai indikator lain yang sah ikut hilang.
    ada_target = any(
        i.butuh_target and i.target is not None
        for mv in rub.movements for i in mv.indicators
    )
    if not ada_target:
        rep = assess(rubric=rub, segments=seg, measurements=meas, terbitkan=False)
        if any("target" in p for p in rep.penolakan):
            _ok("rubrik asli seri1 tanpa target -> penolakan rubrik per indikator")
        else:
            _gagal("rubrik asli tanpa target", f"penolakan={rep.penolakan}")
        if rep.technical_score is None:
            _ok("rubrik asli tanpa target -> tidak ada skor teknik yang terbit")
        else:
            _gagal("skor tanpa target", f"score={rep.technical_score}")
    else:
        _ok("rubrik asli sudah punya target untuk arah yang membutuhkannya")

    # Gerbang G5 tetap terbukti lebih dulu: dengan pengukuran yang sah pun
    # rubrik draf tidak menerbitkan skor. Diuji lewat rubrik sintetis karena
    # rubrik asli berhenti di target.
    rep = assess(
        rubric=parse_rubric(rubrik_sintetis(status="draf")),
        segments=SEGMEN,
        measurements=pengukuran_lengkap(normal_m1(), normal_m2()),
        terbitkan=True,
    )
    if rep.technical_score is None and rep.status == JOB_INCOMPLETE:
        _ok("semua indikator terukur + rubrik draf -> skor tetap None")
    else:
        _gagal("draf terukur", f"{rep.technical_score} {rep.status}")

    # Semua indikator unobservable -> coverage 0.0 dan skor None, bukan 0.
    rep = assess(
        rubric=parse_rubric(rubrik_sintetis(coverage_minimum=0.75)),
        segments=SEGMEN,
        measurements={
            1: {
                ID["torso"]: ukur("torso", None, observability=0.0, n_obs=0,
                                  sumber_ada=False, alasan="left_shoulder hilang di 100% frame"),
                ID["kuda"]: ukur("kuda", None, observability=0.0, n_obs=0,
                                 sumber_ada=False, alasan="left_ankle hilang di 100% frame"),
                ID["tongkat"]: ukur("tongkat", None, observability=0.0, n_obs=0,
                                    sumber_ada=False, alasan="modul tongkat belum ada"),
            },
            2: normal_m2(),
        },
        terbitkan=True,
    )
    if rep.movements[0].coverage == 0.0 and rep.movements[0].score is None:
        _ok("semua indikator gerakan unobservable -> coverage 0.0, skor None")
    else:
        _gagal("coverage 0", f"{rep.movements[0].coverage} {rep.movements[0].score}")

    # target dua_arah di rubrik asli memang belum ada -> dilaporkan sebagai
    # penolakan rubrik, dan skor tetap tidak terbit meski semua indikator lain
    # terukur 1.0. Dulu ini melempar RubricRejected dan membuang seluruh hasil.
    ada_target = any(
        i.butuh_target and i.target is not None
        for mv in rub.movements for i in mv.indicators
    )
    if not ada_target:
        meas2 = {}
        for mv in rub.movements:
            d = {}
            for i in mv.indicators:
                d[i.id] = ukur(i.id, 1.0)
            meas2[mv.movement_id] = d
        rep = assess(rubric=rub, segments=seg, measurements=meas2, terbitkan=True)
        if any("target" in p for p in rep.penolakan):
            _ok("rubrik asli tanpa target -> penolakan dilaporkan walau semua terukur")
        else:
            _gagal("rubrik asli tanpa target", f"penolakan={rep.penolakan}")
        if rep.technical_score is None:
            _ok("rubrik asli tanpa target -> skor teknik tetap tidak terbit")
        else:
            _gagal("skor terbit", f"score={rep.technical_score}")
    else:
        _ok("rubrik asli sudah punya target untuk arah yang membutuhkannya")


# --------------------------------------------------------------------------- #
# 12. Murni fungsi scoring
# --------------------------------------------------------------------------- #


def uji_scoring_terpisah():
    print("\n12. Aturan scoring tanpa rubrik")

    with HarusGagal(MeasurementRejected, "skor tanpa indikator ditolak"):
        scoring.skor_gerakan([], coverage_minimum=0.75)

    with HarusGagal(MeasurementRejected, "coverage_minimum di luar 0..1 ditolak"):
        rub = parse_rubric(rubrik_sintetis())
        rep = assess(rubric=rub, segments=[SEGMEN[0]],
                     measurements={1: normal_m1()}, terbitkan=False)
        scoring.skor_gerakan(rep.movements[0].indicators, coverage_minimum=1.5)

    # status_akhir tidak pernah memberi low_quality pada skor None
    hasil = scoring.HasilSkor(score=None, coverage=0.2, status=JOB_INCOMPLETE)
    if scoring.status_akhir(skor=hasil, confidence=0.9, confidence_minimum=0.4) == JOB_INCOMPLETE:
        _ok("status_akhir: skor None tidak pernah jadi low_quality/completed")
    else:
        _gagal("status_akhir", "memberi status lain pada skor None")


def main() -> int:
    print("=" * 70)
    print("Uji assessment engine")
    print("=" * 70)
    uji_target_dua_arah()
    uji_alasan_unobservable()
    uji_pengukuran_bertentangan()
    uji_normalisasi()
    uji_coverage()
    uji_rubrik_draf()
    uji_pengesahan_tidak_lengkap()
    uji_proposed()
    uji_series_mismatch()
    uji_status_dan_temuan()
    uji_rubrik_nyata()
    uji_scoring_terpisah()

    print("\n" + "=" * 70)
    print(f"{LULUS} lulus, {GAGAL} gagal")
    print("=" * 70)
    return 0 if GAGAL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
