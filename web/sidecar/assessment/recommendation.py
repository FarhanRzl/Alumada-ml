"""Rekomendasi rule-based dari temuan — templat tetap, tanpa generasi bebas.

Kenapa tidak memakai model bahasa: rekomendasi teknik tanpa dasar SOP adalah
nasihat yang bisa menyesatkan praktisi, dan tidak ada cara mengauditnya.
Templat di sini bisa diperiksa instruktur satu per satu sebelum dirilis.

Tiga kemungkinan hasil per temuan, dan bedanya harus terlihat di laporan:

- `templat_tersedia` — ada templat untuk indikator ini; teks ikut.
- `belum_disahkan` — templat ada tetapi belum disahkan instruktur; teks TIDAK
  ikut, hanya penanda. Menampilkan teks draf sama dengan menerbitkan nasihat
  yang belum sah.
- `tanpa_templat` — indikator ini memang belum punya templat; laporan
  menyebutkan itu, bukan mengarang kalimat.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contract import IndicatorAssessment, STATUS_NEEDS_IMPROVEMENT, STATUS_UNOBSERVABLE

# Kode galat per indikator. Kode ini masuk laporan dan dipakai UI untuk
# mengelompokkan temuan, jadi ia harus stabil — jangan diganti setelah ada
# laporan yang tersimpan.
ERROR_CODE: dict[str, str] = {
    "postur_torso_tegak": "TORSO_LEANING",
    "kedalaman_kuda_kuda": "STANCE_WIDTH_DEVIATION",
    "sudut_siku_tangan_tangkis": "ELBOW_ANGLE_DEVIATION",
    "sudut_siku_pukulan": "ELBOW_ANGLE_DEVIATION",
    "sudut_siku_dua_lengan": "ELBOW_ANGLE_DEVIATION",
    "sudut_lutut_depan": "KNEE_ANGLE_DEVIATION",
    "orientasi_tongkat": "STICK_ORIENTATION_DEVIATION",
    "perpindahan_kaki": "FOOT_DISPLACEMENT_DEVIATION",
    "stabilitas_pinggul": "HIP_INSTABILITY",
    "stabilitas_pergelangan_kaki": "ANKLE_INSTABILITY",
    "sinkronisasi_tangan_kaki": "HAND_FOOT_DESYNC",
    "koordinasi_tangan_kaki": "HAND_FOOT_DESYNC",
    "kelancaran_segmen": "MOVEMENT_NOT_SMOOTH",
    "kembali_ke_posisi_awal": "NO_RETURN_TO_START",
    "rotasi_torso": "TORSO_ROTATION_DEVIATION",
    "kecepatan_puncak_tangan": "PEAK_SPEED_LOW",
    "jarak_kedua_tangan": "HAND_DISTANCE_DEVIATION",
    "stabilitas_jarak_tangan": "HAND_DISTANCE_UNSTABLE",
    "tinggi_loncatan": "JUMP_HEIGHT_DEVIATION",
    "keseimbangan_pasca_mendarat": "LANDING_IMBALANCE",
    "perubahan_orientasi": "ORIENTATION_CHANGE_EXCESS",
}

# Templat per kode galat. `{deviasi}` dan `{satuan}` diisi dari temuan.
# Ditandai DRAF karena instruktur belum mengesahkan bahasanya — `{sah: false}`
# membuat teksnya tidak muncul di laporan sampai disahkan.
TEMPLATE: dict[str, dict[str, object]] = {
    "TORSO_LEANING": {
        "sah": False,
        "teks": "Kemiringan torso {deviasi:.1f} {satuan} melewati toleransi. "
        "Periksa apakah berat badan berpindah ke depan saat gerakan dimulai.",
    },
    "STANCE_WIDTH_DEVIATION": {
        "sah": False,
        "teks": "Lebar kuda-kuda menyimpang {deviasi:.2f} {satuan} dari acuan. "
        "Periksa posisi kedua tumit sebelum gerakan dimulai.",
    },
    "ELBOW_ANGLE_DEVIATION": {
        "sah": False,
        "teks": "Sudut siku menyimpang {deviasi:.1f} {satuan} dari acuan. "
        "Periksa kedalaman tekukan siku pada saat kontak.",
    },
    "KNEE_ANGLE_DEVIATION": {
        "sah": False,
        "teks": "Sudut lutut menyimpang {deviasi:.1f} {satuan} dari acuan. "
        "Periksa posisi lutut kaki depan terhadap ujung kaki.",
    },
    "STICK_ORIENTATION_DEVIATION": {
        "sah": False,
        "teks": "Arah tongkat menyimpang {deviasi:.1f} {satuan} dari acuan. "
        "Periksa sudut pergelangan tangan yang memegang tongkat.",
    },
    "FOOT_DISPLACEMENT_DEVIATION": {
        "sah": False,
        "teks": "Perpindahan kaki {deviasi:.2f} {satuan} di luar acuan. "
        "Periksa apakah kaki melangkah melebihi yang diminta rangkaian.",
    },
    "HIP_INSTABILITY": {
        "sah": False,
        "teks": "Posisi pinggul bergoyang {deviasi:.2f} {satuan}. "
        "Periksa kestabilan tumpuan sebelum menambah kecepatan.",
    },
    "ANKLE_INSTABILITY": {
        "sah": False,
        "teks": "Pergelangan kaki tidak stabil ({deviasi:.2f} {satuan}). "
        "Periksa apakah tumit terangkat saat gerakan dijalankan.",
    },
    "HAND_FOOT_DESYNC": {
        "sah": False,
        "teks": "Selisih waktu tangan dan kaki {deviasi:.2f} {satuan}. "
        "Periksa urutan penyelesaian gerakan tangan terhadap kaki.",
    },
    "MOVEMENT_NOT_SMOOTH": {
        "sah": False,
        "teks": "Lintasan tangan lebih tersendat dari acuan ({deviasi:.2f} {satuan}). "
        "Periksa titik di mana gerakan berhenti sebelum dilanjutkan.",
    },
    "NO_RETURN_TO_START": {
        "sah": False,
        "teks": "Posisi akhir menyimpang {deviasi:.2f} {satuan} dari posisi awal. "
        "Periksa apakah rangkaian kembali ke sikap siap.",
    },
    "TORSO_ROTATION_DEVIATION": {
        "sah": False,
        "teks": "Putaran torso keluar dari acuan ({deviasi:.2f} {satuan}). "
        "Catatan: indikator ini proksi dari lebar bahu dan tidak bisa memisahkan "
        "putaran dari jarak kamera.",
    },
    "PEAK_SPEED_LOW": {
        "sah": False,
        "teks": "Kecepatan puncak tangan kurang {deviasi:.2f} {satuan} dari acuan. "
        "Periksa apakah gerakan berhenti sebelum mencapai titik henti.",
    },
    "HAND_DISTANCE_DEVIATION": {
        "sah": False,
        "teks": "Jarak kedua tangan menyimpang {deviasi:.2f} {satuan} dari acuan.",
    },
    "HAND_DISTANCE_UNSTABLE": {
        "sah": False,
        "teks": "Jarak kedua tangan tidak konsisten ({deviasi:.2f} {satuan}).",
    },
    "JUMP_HEIGHT_DEVIATION": {
        "sah": False,
        "teks": "Tinggi loncatan menyimpang {deviasi:.2f} {satuan} dari acuan.",
    },
    "LANDING_IMBALANCE": {
        "sah": False,
        "teks": "Keseimbangan setelah mendarat menyimpang {deviasi:.2f} {satuan}.",
    },
    "ORIENTATION_CHANGE_EXCESS": {
        "sah": False,
        "teks": "Perubahan orientasi melebihi acuan ({deviasi:.2f} {satuan}).",
    },
}

REKOMENDASI_STATUS_SAH = "templat_tersedia"
REKOMENDASI_STATUS_DRAF = "belum_disahkan"
REKOMENDASI_STATUS_KOSONG = "tanpa_templat"


@dataclass(frozen=True)
class Rekomendasi:
    error_code: str
    status: str
    teks: str | None
    alasan: str | None = None


def kode_galat(indicator_id: str) -> str | None:
    return ERROR_CODE.get(indicator_id)


def rekomendasi_untuk(ind: IndicatorAssessment) -> Rekomendasi | None:
    """Rekomendasi untuk satu indikator yang menyimpang.

    Mengembalikan None untuk indikator compliant — tidak ada yang perlu
    disarankan, dan mengarang saran untuk gerakan yang sudah benar justru
    membuat laporan tidak bisa dipercaya.

    Indikator unobservable TIDAK mendapat rekomendasi teknik. Kamera atau modul
    yang belum ada bukan kesalahan praktisi.
    """
    if ind.status == STATUS_UNOBSERVABLE:
        return None
    if ind.status != STATUS_NEEDS_IMPROVEMENT:
        return None

    kode = kode_galat(ind.id)
    if kode is None:
        return Rekomendasi(
            error_code="UNMAPPED_CRITERION",
            status=REKOMENDASI_STATUS_KOSONG,
            teks=None,
            alasan=f"indikator {ind.id!r} belum punya kode galat di recommendation.py",
        )

    tpl = TEMPLATE.get(kode)
    if tpl is None:
        return Rekomendasi(
            error_code=kode,
            status=REKOMENDASI_STATUS_KOSONG,
            teks=None,
            alasan=f"kode galat {kode!r} belum punya templat rekomendasi",
        )

    if not tpl.get("sah"):
        return Rekomendasi(
            error_code=kode,
            status=REKOMENDASI_STATUS_DRAF,
            teks=None,
            alasan=(
                "templat rekomendasi masih draf; teks tidak ditampilkan sampai "
                "instruktur mengesahkannya"
            ),
        )

    teks = str(tpl["teks"]).format(
        deviasi=ind.deviation if ind.deviation is not None else 0.0,
        satuan=ind.satuan,
        nilai=ind.nilai,
        target=ind.target if ind.target is not None else "-",
    )
    return Rekomendasi(error_code=kode, status=REKOMENDASI_STATUS_SAH, teks=teks)


def ringkas_rekomendasi(daftar: list[Rekomendasi]) -> dict[str, object]:
    """Ringkasan untuk laporan: berapa yang bisa ditampilkan, berapa yang draf."""
    return {
        "total": len(daftar),
        "tersedia": sum(1 for r in daftar if r.status == REKOMENDASI_STATUS_SAH),
        "belum_disahkan": sum(
            1 for r in daftar if r.status == REKOMENDASI_STATUS_DRAF
        ),
        "tanpa_templat": sum(
            1 for r in daftar if r.status == REKOMENDASI_STATUS_KOSONG
        ),
        "catatan": (
            "Selama templat masih draf, laporan tidak menampilkan kalimat saran. "
            "Yang ditampilkan hanya kode galat dan penyimpangan terukurnya."
        ),
    }
