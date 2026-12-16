"""Uji lapisan pengukuran: pose -> Measurement -> laporan.

Yang diuji di sini adalah klaim yang mudah terlihat benar tetapi salah:

1. Indikator yang landmark-nya hilang tidak menghasilkan angka apa pun — dan
   alasannya menyebut landmark serta jumlah frame, bukan "data tidak cukup".
2. `observability` dihitung dari landmark yang DIBUTUHKAN indikator itu, bukan
   dari visibilitas rata-rata seluruh badan. Indikator yang butuh tumit bernilai
   0 walau bahu terlihat sempurna.
3. Setiap temuan membawa rentang frame + rujukan segmen di dalam segmennya.
4. Coverage di bawah ambang -> `technical_score` None dan status `incomplete`.
5. Pengukuran yang dihitung tangan cocok dengan nilai yang dilaporkan.

Jalankan: cd web/sidecar && python3 assessment/tests/test_measurement.py
"""

from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from assessment import (  # noqa: E402
    JOB_INCOMPLETE,
    Measurement,
    MeasurementRejected,
    MovementSegment,
    assess,
    assess_from_pose,
    parse_rubric,
)
from assessment import measurement as ukur  # noqa: E402

LULUS = 0
GAGAL = 0


def cek(nama: str, kondisi: bool, pesan: str = "") -> None:
    global LULUS, GAGAL
    if kondisi:
        LULUS += 1
        print(f"  [OK]   {nama}")
    else:
        GAGAL += 1
        print(f"  [GAGAL] {nama}" + (f"\n         {pesan}" if pesan else ""))


def tolak(nama: str, fn, *args, **kwargs) -> None:
    """Pastikan fn menolak. Uji negatif: aturan yang tidak bisa gagal bukan aturan."""
    global LULUS, GAGAL
    try:
        fn(*args, **kwargs)
    except (MeasurementRejected, ValueError) as e:
        LULUS += 1
        print(f"  [OK]   {nama} -> ditolak ({type(e).__name__})")
        return
    GAGAL += 1
    print(f"  [GAGAL] {nama} -> TIDAK ditolak, padahal harusnya ditolak")


# --------------------------------------------------------------------------- #
# Bangun baris pose sintetis
# --------------------------------------------------------------------------- #

def baris(
    *,
    torso_derajat: float = 0.0,
    vis: dict[str, float] | None = None,
    tinggi: int = 720,
    lebar: int = 1280,
    lebar_kaki: float = 0.35,
    jarak_tangan: float = 0.8,
    geser_x: float = 0.0,
    geser_y: float = 0.0,
) -> dict:
    """Satu frame pose sintetis.

    Tubuh diletakkan dalam koordinat piksel seperti keluaran MediaPipe, lalu
    dimiringkan `torso_derajat`. Semua landmark yang dipakai pengukur diisi
    supaya setiap indikator punya peluang terukur; uji yang ingin indikator
    tertentu hilang memakai `vis[...] = 0`.
    """
    cx = lebar / 2 + geser_x
    skala = tinggi * 0.25  # panjang torso piksel
    # Bahu di atas pinggul sejauh `skala`, dimiringkan sebesar torso_derajat.
    rad = math.radians(torso_derajat)
    sh_x = cx + skala * math.sin(rad)
    sh_y = tinggi * 0.35 + geser_y - skala * math.cos(rad)
    hip_y = sh_y + skala * math.cos(rad)
    hip_x = sh_x - skala * math.sin(rad)

    v_default = 0.95

    def v(nama: str) -> float:
        return (vis or {}).get(nama, v_default)

    kaki = lebar_kaki * skala
    tgn = jarak_tangan * skala / 2

    titik = {
        "nose": (sh_x, sh_y - skala * 0.4),
        "left_shoulder": (sh_x - skala * 0.25, sh_y),
        "right_shoulder": (sh_x + skala * 0.25, sh_y),
        "left_elbow": (sh_x - skala * 0.35, sh_y + skala * 0.25),
        "right_elbow": (sh_x + skala * 0.35, sh_y + skala * 0.25),
        "left_wrist": (sh_x - tgn, sh_y + skala * 0.5),
        "right_wrist": (sh_x + tgn, sh_y + skala * 0.5),
        "left_hip": (hip_x - skala * 0.2, hip_y),
        "right_hip": (hip_x + skala * 0.2, hip_y),
        "left_knee": (hip_x - skala * 0.2, hip_y + skala * 0.5),
        "right_knee": (hip_x + skala * 0.2, hip_y + skala * 0.5),
        "left_ankle": (hip_x - kaki / 2, hip_y + skala),
        "right_ankle": (hip_x + kaki / 2, hip_y + skala),
        # Tumit: sengaja ada di sintetis supaya perilaku "tidak diekstrak
        # pipeline nyata" tetap bisa diuji terpisah lewat uji khusus.
        "left_heel": (hip_x - kaki / 2, hip_y + skala * 1.02),
        "right_heel": (hip_x + kaki / 2, hip_y + skala * 1.02),
    }

    row: dict[str, object] = {"pose_detected": 1, "frame_w": lebar, "frame_h": tinggi}
    for nama, (x, y) in titik.items():
        row[f"{nama}_x"] = round(x, 3)
        row[f"{nama}_y"] = round(y, 3)
        row[f"{nama}_v"] = v(nama)
    return row


def runut(n: int, **kwargs) -> list[dict]:
    return [baris(**kwargs) for _ in range(n)]


# --------------------------------------------------------------------------- #
# Rubrik sintetis: 2 gerakan, bobot penuh, satu indikator body per gerakan
# --------------------------------------------------------------------------- #

def rubrik(status: str = "draf", coverage_minimum: float = 0.75) -> dict:
    ind = {
        "id": "postur_torso_tegak",
        "nama": "Kemiringan torso",
        "satuan": "derajat",
        "sumber": "body",
        "bobot": 1.0,
        "toleransi": 15.0,
        "arah": "makin_kecil_makin_baik",
        "status_bila_lewat": "needs_improvement",
        "definisi_ukur": "Sudut vektor bahu-tengah ke pinggul-tengah terhadap vertikal.",
    }
    return {
        "series": "seri1",
        "versi": 1,
        "status_pengesahan": status,
        "disahkan_oleh": "instruktur-uji" if status == "disahkan_instruktur" else None,
        "tanggal_pengesahan": "2026-12-01" if status == "disahkan_instruktur" else None,
        "ambang": {
            "coverage_minimum": coverage_minimum,
            "share_minimum_deklarasi": 0.5,
            "confidence_segmen_minimum": 0.4,
        },
        "movements": [
            {"movement_id": 1, "nama": "gerak_1", "bobot": 0.5, "indicators": [ind]},
            {"movement_id": 2, "nama": "gerak_2", "bobot": 0.5, "indicators": [dict(ind)]},
        ],
    }


def segmen(mid: int = 1, *, f0: int = 0, f1: int = 30) -> MovementSegment:
    return MovementSegment(
        movement_id=mid,
        start=f0 / 30.0,
        end=f1 / 30.0,
        boundary_source="verified",
        frame_start=f0,
        frame_end=f1,
    )


# --------------------------------------------------------------------------- #
# 1. Indikator teramati menghasilkan angka yang cocok dengan hitungan tangan
# --------------------------------------------------------------------------- #

def uji_terukur():
    print("\n1. Indikator teramati: nilai cocok dengan hitungan tangan")
    r = parse_rubric(rubrik())
    rows = runut(30, torso_derajat=0.0)
    m = ukur.ukur_indikator(
        indikator_id="postur_torso_tegak",
        definisi_ukur="Sudut vektor bahu-tengah ke pinggul-tengah terhadap vertikal.",
        sisi_acuan=None,
        ctx=ukur._Kontek(rows, 30.0),
    )
    cek("torso tegak -> nilai ≈ 0 derajat", m.value is not None and abs(m.value) < 1.0,
        f"nilai={m.value!r}")
    cek("observability 1.0 saat semua landmark terlihat", m.observability == 1.0,
        f"observability={m.observability}")
    cek("n_frames_total diisi", m.n_frames_total == 30, f"{m.n_frames_total}")

    # Torso dimiringkan 20 derajat harus terbaca ≈ 20, bukan 0.
    rows20 = runut(30, torso_derajat=20.0)
    m20 = ukur.ukur_indikator(
        indikator_id="postur_torso_tegak",
        definisi_ukur="Sudut vektor bahu-tengah ke pinggul-tengah terhadap vertikal.",
        sisi_acuan=None,
        ctx=ukur._Kontek(rows20, 30.0),
    )
    cek("torso miring 20° -> nilai ≈ 20", m20.value is not None and abs(m20.value - 20.0) < 1.5,
        f"nilai={m20.value!r}")


# --------------------------------------------------------------------------- #
# 2. Indikator tak teramati: bukan nol, alasannya konkret
# --------------------------------------------------------------------------- #

def uji_tak_teramati():
    print("\n2. Indikator tak teramati: value None, alasan konkret")
    rows = runut(30, vis={"left_heel": 0.0, "right_heel": 0.0})
    m = ukur.ukur_indikator(
        indikator_id="kedalaman_kuda_kuda",
        definisi_ukur="|x_tumit_kanan - x_tumit_kiri| / torso.",
        sisi_acuan=None,
        ctx=ukur._Kontek(rows, 30.0),
    )
    cek("tumit tak terlihat -> value None (BUKAN 0)", m.value is None, f"nilai={m.value!r}")
    cek("observability 0 untuk indikator bertumit", m.observability == 0.0,
        f"observability={m.observability}")
    cek("alasan menyebut nama landmark",
        m.alasan_unavailable is not None and "heel" in m.alasan_unavailable,
        f"alasan={m.alasan_unavailable!r}")

    # Landmark yang tidak pernah diekstrak pipeline nyata: tumit ada di sintetis,
    # jadi kasus ini diuji lewat baris kosong total.
    rows_kosong = [{"pose_detected": 0} for _ in range(30)]
    m2 = ukur.ukur_indikator(
        indikator_id="kedalaman_kuda_kuda",
        definisi_ukur="|x_tumit_kanan - x_tumit_kiri| / torso.",
        sisi_acuan=None,
        ctx=ukur._Kontek(rows_kosong, 30.0),
    )
    cek("tanpa pose -> value None", m2.value is None, f"nilai={m2.value!r}")
    cek("alasan menyebut BODY_POINTS/ankle",
        m2.alasan_unavailable is not None
        and ("BODY_POINTS" in m2.alasan_unavailable or "ankle" in m2.alasan_unavailable),
        f"alasan={m2.alasan_unavailable!r}")

    # Indikator bersumber tongkat: selalu unobservable, bukan perkiraan.
    m3 = ukur.ukur_indikator(
        indikator_id="orientasi_tongkat",
        definisi_ukur="Sudut segmen tongkat terhadap sumbu-x.",
        sisi_acuan=None,
        ctx=ukur._Kontek(runut(30), 30.0),
    )
    cek("orientasi_tongkat unobservable", m3.value is None)
    cek("alasan menyebut modul tongkat",
        m3.alasan_unavailable is not None and "tongkat" in m3.alasan_unavailable,
        f"alasan={m3.alasan_unavailable!r}")

    # Rubrik tanpa definisi_ukur tidak boleh diukur dengan tebakan.
    m4 = ukur.ukur_indikator(
        indikator_id="stabilitas_pergelangan_kaki",
        definisi_ukur=None,
        sisi_acuan=None,
        ctx=ukur._Kontek(runut(30), 30.0),
    )
    cek("definisi_ukur kosong -> unobservable", m4.value is None)
    cek("alasan menyebut definisi_ukur",
        m4.alasan_unavailable is not None and "definisi_ukur" in m4.alasan_unavailable,
        f"alasan={m4.alasan_unavailable!r}")


# --------------------------------------------------------------------------- #
# 3. Sisi acuan belum ditetapkan SOP -> unobservable, bukan pilih sendiri
# --------------------------------------------------------------------------- #

def uji_sisi_acuan():
    print("\n3. Sisi acuan belum ditetapkan -> unobservable")
    rows = runut(30)
    m = ukur.ukur_indikator(
        indikator_id="sudut_siku_tangan_tangkis",
        definisi_ukur="Sudut bahu-siku-pergelangan pada lengan acuan.",
        sisi_acuan="menunggu SOP — sisi mana yang menangkis belum ditetapkan",
        ctx=ukur._Kontek(rows, 30.0),
    )
    cek("lengan acuan 'menunggu SOP' -> value None", m.value is None, f"nilai={m.value!r}")
    cek("alasan menyebut SOP / lengan acuan",
        m.alasan_unavailable is not None
        and ("acuan" in m.alasan_unavailable or "SOP" in m.alasan_unavailable),
        f"alasan={m.alasan_unavailable!r}")

    # Bila rubrik kelak menetapkan "kanan", barulah nilainya dihitung.
    m2 = ukur.ukur_indikator(
        indikator_id="sudut_siku_tangan_tangkis",
        definisi_ukur="Sudut bahu-siku-pergelangan pada lengan acuan.",
        sisi_acuan="kanan",
        ctx=ukur._Kontek(rows, 30.0),
    )
    cek("lengan acuan 'kanan' -> nilai terukur", m2.value is not None, f"nilai={m2.value!r}")


# --------------------------------------------------------------------------- #
# 4. Ketertelusuran bukti: rentang frame + clip_ref di dalam segmen
# --------------------------------------------------------------------------- #

def uji_bukti():
    print("\n4. Setiap temuan punya rentang frame + rujukan segmen")
    r = parse_rubric(rubrik(status="disahkan_instruktur"))
    # Torso miring 40 derajat -> jauh di atas toleransi 15 -> satu temuan.
    rows = runut(60, torso_derajat=40.0)
    segs = [segmen(1, f0=0, f1=30), segmen(2, f0=30, f1=60)]
    report = assess_from_pose(
        rubric=r, segments=segs, pose_rows=rows, fps=30.0, clip_prefix="job-uji"
    )
    semua = [f for m in report.movements for f in m.findings]
    cek("ada temuan untuk torso miring", len(semua) > 0, f"n={len(semua)}")
    if semua:
        f = semua[0]
        cek("temuan punya frame_start/frame_end",
            f.frame_start is not None and f.frame_end is not None,
            f"{f.frame_start}-{f.frame_end}")
        cek("clip_ref menyebut job dan gerakan", f.clip_ref == "job-uji:1",
            f"clip_ref={f.clip_ref!r}")
        cek("frame di dalam segmen gerakan", f.frame_start == 0 and f.frame_end == 30,
            f"{f.frame_start}-{f.frame_end}")
        d = f.to_dict()
        for kunci in ("frame_start", "frame_end", "clip_ref", "timestamp_start", "timestamp_end"):
            cek(f"to_dict memuat {kunci}", kunci in d)
    cek("temuan kedua berada di segmen kedua", len(semua) > 1 and semua[1].frame_start == 30,
        f"{semua[1].frame_start if len(semua) > 1 else None}")


# --------------------------------------------------------------------------- #
# 5. Coverage rendah -> technical_score None, status incomplete
# --------------------------------------------------------------------------- #

def uji_coverage_rendah():
    print("\n5. Coverage di bawah ambang -> skor tidak terbit")
    r = parse_rubric(rubrik(status="disahkan_instruktur", coverage_minimum=0.75))
    # Semua landmark badan hilang: torso tidak terukur di kedua gerakan.
    rows = runut(60, vis={"left_shoulder": 0.0, "right_shoulder": 0.0,
                          "left_hip": 0.0, "right_hip": 0.0})
    segs = [segmen(1, f0=0, f1=30), segmen(2, f0=30, f1=60)]
    report = assess_from_pose(rubric=r, segments=segs, pose_rows=rows, fps=30.0)
    cek("technical_score None", report.technical_score is None, f"{report.technical_score!r}")
    cek("status incomplete", report.status == JOB_INCOMPLETE, report.status)
    cek("coverage 0.0", report.coverage == 0.0, f"{report.coverage}")
    cek("alasan penolakan tercatat", len(report.penolakan) > 0, f"{report.penolakan}")
    cek("setiap indikator unobservable",
        all(i.nilai is None for m in report.movements for i in m.indicators))

    # Pembanding positif: landmark lengkap, rubrik disahkan -> skor terbit.
    rows_ok = runut(60, torso_derajat=2.0)
    report_ok = assess_from_pose(
        rubric=r, segments=segs, pose_rows=rows_ok, fps=30.0
    )
    cek("kondisi lengkap -> skor terbit", report_ok.technical_score is not None,
        f"{report_ok.technical_score!r}")
    cek("skor tinggi untuk torso hampir tegak",
        report_ok.technical_score is not None and report_ok.technical_score > 80,
        f"{report_ok.technical_score!r}")


# --------------------------------------------------------------------------- #
# 6. Rubrik draf tetap tidak menerbitkan skor walau pengukuran lengkap
# --------------------------------------------------------------------------- #

def uji_rubrik_draf_dengan_pose():
    print("\n6. Pengukuran lengkap + rubrik draf -> skor tetap None")
    r_draf = parse_rubric(rubrik(status="draf"))
    rows = runut(60, torso_derajat=2.0)
    segs = [segmen(1, f0=0, f1=30), segmen(2, f0=30, f1=60)]
    report = assess_from_pose(rubric=r_draf, segments=segs, pose_rows=rows, fps=30.0)
    cek("rubrik draf -> technical_score None", report.technical_score is None,
        f"{report.technical_score!r}")
    cek("rubrik draf tetap mengevaluasi indikator",
        all(m.indicators for m in report.movements))
    cek("penolakan menyebut status_pengesahan",
        any("status_pengesahan" in p or "draf" in p for p in report.penolakan),
        f"{report.penolakan}")


# --------------------------------------------------------------------------- #
# 7. Potong frame deterministik; segmen di luar video ditolak
# --------------------------------------------------------------------------- #

def uji_potong_frame():
    print("\n7. Pemotongan frame deterministik dan aman")
    rows = runut(60)
    seg = MovementSegment(movement_id=1, start=0.0, end=1.0,
                          boundary_source="verified", frame_start=10, frame_end=20)
    potong = ukur._potong(rows, seg, 30.0)
    cek("frame_start/frame_end dipakai apa adanya", len(potong) == 10, f"n={len(potong)}")

    # Tanpa rentang frame: jatuh ke waktu, tetap jalan.
    seg_waktu = MovementSegment(movement_id=1, start=0.0, end=1.0, boundary_source="verified")
    potong_w = ukur._potong(rows, seg_waktu, 30.0)
    cek("tanpa frame -> pakai waktu", len(potong_w) == 30, f"n={len(potong_w)}")

    # Rentang frame di luar panjang baris pose: potongannya kosong dan itu galat
    # input, bukan laporan dengan nol frame teramati.
    seg_liar = MovementSegment(movement_id=1, start=0.0, end=1.0,
                               boundary_source="verified", frame_start=100, frame_end=130)
    tolak("segmen dengan frame di luar data ditolak",
          ukur.ukur_gerakan, rubric=parse_rubric(rubrik()), segmen=seg_liar,
          rows=rows, fps=30.0)

    # Invarian kontrak: rentang frame yang tidak masuk akal ditolak saat dibuat.
    tolak("frame_end <= frame_start ditolak saat segmen dibuat",
          MovementSegment, movement_id=1, start=0.0, end=1.0,
          boundary_source="verified", frame_start=0, frame_end=0)

    # fps 0 tanpa rentang frame: tidak bisa memilih frame -> ditolak.
    tolak("fps 0 tanpa rentang frame ditolak",
          ukur._potong, rows, seg_waktu, 0.0)


# --------------------------------------------------------------------------- #
# 8. Engines menolak input yang tidak lengkap (bukan menganggap unobservable)
# --------------------------------------------------------------------------- #

def uji_input_tidak_lengkap():
    print("\n8. Input tidak lengkap ditolak, bukan diisi diam-diam")
    r = parse_rubric(rubrik())
    seg = segmen(1, f0=0, f1=30)
    # Pengukuran hanya sebagian indikator -> evaluator harus menolak.
    sebagian = {1: {"indikator_lain": Measurement(indicator_id="indikator_lain", value=1.0)}}
    tolak("indikator rubrik tanpa pengukuran ditolak",
          assess, rubric=r, segments=[seg], measurements=sebagian)

    # Nilai bertentangan: sumber tidak tersedia tapi ada nilai.
    bertentangan = {
        1: {
            "postur_torso_tegak": Measurement(
                indicator_id="postur_torso_tegak", value=5.0, observability=0.9,
                source_available=False, n_frames_total=30, n_frames_observed=27,
                alasan_unavailable="left_shoulder hilang di 3 frame",
            )
        }
    }
    tolak("sumber tidak tersedia tapi ada nilai -> ditolak",
          assess, rubric=r, segments=[seg], measurements=bertentangan)


# --------------------------------------------------------------------------- #
# 9. Kejujuran observability: satu landmark hilang menurunkan nilainya
# --------------------------------------------------------------------------- #

def uji_observability_per_indikator():
    print("\n9. Observability dihitung dari landmark yang dibutuhkan indikator")
    # Bahu dan pinggul terlihat; tumit hilang.
    rows = runut(30, vis={"left_heel": 0.0, "right_heel": 0.0})
    ctx = ukur._Kontek(rows, 30.0)
    obs_torso = ctx.observability(
        ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    )
    obs_tumit = ctx.observability(["left_heel", "right_heel"])
    cek("torso tetap observability 1.0", obs_torso == 1.0, f"{obs_torso}")
    cek("tumit observability 0.0", obs_tumit == 0.0, f"{obs_tumit}")
    cek("kedua angka berbeda (bukan observability global)", obs_torso != obs_tumit)

    # Separuh frame kehilangan bahu -> observability 0.5, bukan 1.0.
    rows_sep = runut(10) + runut(10, vis={"left_shoulder": 0.0})
    ctx2 = ukur._Kontek(rows_sep, 30.0)
    obs = ctx2.observability(["left_shoulder", "right_shoulder"])
    cek("separuh frame bahu hilang -> observability 0.5", abs(obs - 0.5) < 1e-9, f"{obs}")


def main() -> int:
    uji_terukur()
    uji_tak_teramati()
    uji_sisi_acuan()
    uji_bukti()
    uji_coverage_rendah()
    uji_rubrik_draf_dengan_pose()
    uji_potong_frame()
    uji_input_tidak_lengkap()
    uji_observability_per_indikator()
    print("\n" + "=" * 70)
    print(f"{LULUS} lulus, {GAGAL} gagal")
    print("=" * 70)
    return 1 if GAGAL else 0


if __name__ == "__main__":
    sys.exit(main())
