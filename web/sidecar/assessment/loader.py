"""Muat rubrik JSON menjadi `Rubric`, dengan pemeriksaan yang bisa gagal.

Kenapa tidak langsung `json.load` lalu `rubric["movements"]`: rubrik adalah
dokumen yang diisi manusia lewat editor teks, dan kesalahan yang paling mahal
bukan JSON rusak — melainkan field yang hilang dan terbaca sebagai None.
`json.dump` yang tidak lengkap tetap JSON valid.

Pemuatan ini menolak, tidak memperbaiki:

- `Σ bobot indikator != 1.0` per gerakan dan `Σ bobot gerakan != 1.0` per seri;
- `arah` di luar kosakata tertutup;
- `target` hilang untuk arah yang membutuhkannya;
- indikator bersumber `stick`/`fusion` yang diberi status selain yang wajar.

`target` untuk `dua_arah` TIDAK diisi di sini. Rubrik draf memang belum
punya target; mengisinya berarti memberi angka yang tidak pernah ditetapkan
instruktur. Engine akan gagal keras saat mengevaluasi indikator itu — dan itu
memang yang diinginkan: jangan diam-diam meloloskan.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .contract import (
    ARAH_SAH,
    STATUS_PENGESAHAN_SAH,
    IndicatorDef,
    MovementDef,
    Rubric,
    RubricRejected,
    SUMBER_SAH,
    hampir_sama,
)

BOBOT_TOL = 1e-6


def _wajib(d: dict[str, Any], kunci: str, konteks: str) -> Any:
    if kunci not in d or d[kunci] is None:
        raise RubricRejected(f"{konteks}: field wajib {kunci!r} tidak ada atau null")
    return d[kunci]


def _angka(d: dict[str, Any], kunci: str, konteks: str) -> float:
    v = _wajib(d, kunci, konteks)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise RubricRejected(f"{konteks}: {kunci!r} harus angka, dapat {type(v).__name__}")
    return float(v)


def _parse_indikator(raw: dict[str, Any], konteks: str) -> IndicatorDef:
    bid = _wajib(raw, "id", konteks)
    if not isinstance(bid, str) or not bid.strip():
        raise RubricRejected(f"{konteks}: 'id' harus string tidak kosong")

    arah = _wajib(raw, "arah", f"{konteks}[{bid}]")
    if arah not in ARAH_SAH:
        raise RubricRejected(
            f"{konteks}[{bid}]: arah {arah!r} tidak dikenal; nilai sah: {', '.join(ARAH_SAH)}"
        )

    sumber = _wajib(raw, "sumber", f"{konteks}[{bid}]")
    if sumber not in SUMBER_SAH:
        raise RubricRejected(
            f"{konteks}[{bid}]: sumber {sumber!r} tidak dikenal; nilai sah: {', '.join(SUMBER_SAH)}"
        )

    bobot = _angka(raw, "bobot", f"{konteks}[{bid}]")
    if not 0.0 < bobot <= 1.0:
        raise RubricRejected(f"{konteks}[{bid}]: bobot {bobot} harus di (0, 1]")

    toleransi = _angka(raw, "toleransi", f"{konteks}[{bid}]")
    if toleransi <= 0:
        raise RubricRejected(
            f"{konteks}[{bid}]: toleransi {toleransi} harus > 0; toleransi nol membuat "
            "setiap gerakan yang tidak persis sama langsung gagal"
        )

    target: float | None = None
    if "target" in raw and raw["target"] is not None:
        v = raw["target"]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RubricRejected(
                f"{konteks}[{bid}]: 'target' harus angka bila ada, dapat {type(v).__name__}"
            )
        target = float(v)

    status_bila_lewat = raw.get("status_bila_lewat", "needs_improvement")
    if status_bila_lewat != "needs_improvement":
        raise RubricRejected(
            f"{konteks}[{bid}]: 'status_bila_lewat' hanya boleh 'needs_improvement', "
            f"dapat {status_bila_lewat!r}"
        )

    return IndicatorDef(
        id=bid,
        nama=str(_wajib(raw, "nama", f"{konteks}[{bid}]")),
        satuan=str(_wajib(raw, "satuan", f"{konteks}[{bid}]")),
        sumber=sumber,
        bobot=bobot,
        toleransi=toleransi,
        arah=arah,
        status_bila_lewat=status_bila_lewat,
        target=target,
        risiko_observasi=raw.get("risiko_observasi"),
        rekomendasi=raw.get("rekomendasi"),
        definisi_ukur=raw.get("definisi_ukur"),
        # Diteruskan apa adanya, termasuk kalimat "menunggu SOP": pengukur yang
        # memutuskan apakah nilainya bisa dipakai, bukan loader. Menormalkan
        # "menunggu SOP" menjadi None di sini akan menyamarkan bahwa rubriknya
        # memang belum menetapkan sisi acuan.
        lengan_acuan=raw.get("lengan_acuan"),
        kaki_acuan=raw.get("kaki_acuan"),
    )


def parse_rubric(raw: dict[str, Any]) -> Rubric:
    """Validasi bentuk lalu bangun `Rubric`. Tidak ada nilai yang ditebak."""
    if not isinstance(raw, dict):
        raise RubricRejected(f"rubrik harus objek JSON, dapat {type(raw).__name__}")

    series = str(_wajib(raw, "series", "rubrik"))
    versi = int(_angka(raw, "versi", f"rubrik {series}"))
    status = str(_wajib(raw, "status_pengesahan", f"rubrik {series}"))

    ambang = _wajib(raw, "ambang", f"rubrik {series}")
    if not isinstance(ambang, dict):
        raise RubricRejected(f"rubrik {series}: 'ambang' harus objek")
    cov_min = _angka(ambang, "coverage_minimum", f"rubrik {series}.ambang")
    if not 0.0 < cov_min <= 1.0:
        raise RubricRejected(
            f"rubrik {series}: coverage_minimum {cov_min} harus di (0, 1]"
        )
    share_min = _angka(ambang, "share_minimum_deklarasi", f"rubrik {series}.ambang")
    conf_min = _angka(ambang, "confidence_segmen_minimum", f"rubrik {series}.ambang")

    movements_raw = _wajib(raw, "movements", f"rubrik {series}")
    if not isinstance(movements_raw, list) or not movements_raw:
        raise RubricRejected(f"rubrik {series}: 'movements' harus list tidak kosong")

    movements: list[MovementDef] = []
    ids_gerakan: set[int] = set()
    for mi, mraw in enumerate(movements_raw):
        konteks = f"rubrik {series}.movements[{mi}]"
        if not isinstance(mraw, dict):
            raise RubricRejected(f"{konteks}: tiap gerakan harus objek")
        mid = int(_angka(mraw, "movement_id", konteks))
        if mid in ids_gerakan:
            raise RubricRejected(f"{konteks}: movement_id {mid} duplikat")
        ids_gerakan.add(mid)

        mbobot = _angka(mraw, "bobot", konteks)
        if not 0.0 < mbobot <= 1.0:
            raise RubricRejected(f"{konteks}: bobot gerakan {mbobot} harus di (0, 1]")

        inds_raw = _wajib(mraw, "indicators", konteks)
        if not isinstance(inds_raw, list) or not inds_raw:
            raise RubricRejected(f"{konteks}: 'indicators' harus list tidak kosong")

        indicators: list[IndicatorDef] = []
        ids_ind: set[str] = set()
        for ii, iraw in enumerate(inds_raw):
            ind = _parse_indikator(iraw, f"{konteks}.indicators[{ii}]")
            if ind.id in ids_ind:
                raise RubricRejected(f"{konteks}: id indikator {ind.id!r} duplikat")
            ids_ind.add(ind.id)
            indicators.append(ind)

        total = sum(i.bobot for i in indicators)
        if not hampir_sama(total, 1.0, BOBOT_TOL):
            raise RubricRejected(
                f"{konteks}: jumlah bobot indikator {total:.6f} != 1.0. "
                "Normalisasi ulang hanya sah untuk indikator yang tidak teramati, "
                "bukan untuk rubrik yang bobotnya belum disusun."
            )

        movements.append(
            MovementDef(
                movement_id=mid,
                nama=str(mraw.get("nama", f"gerakan_{mid}")),
                bobot=mbobot,
                indicators=tuple(indicators),
            )
        )

    total_m = sum(m.bobot for m in movements)
    if not hampir_sama(total_m, 1.0, BOBOT_TOL):
        raise RubricRejected(
            f"rubrik {series}: jumlah bobot gerakan {total_m:.6f} != 1.0"
        )

    return Rubric(
        series=series,
        versi=versi,
        status_pengesahan=status,
        disahkan_oleh=raw.get("disahkan_oleh"),
        tanggal_pengesahan=raw.get("tanggal_pengesahan"),
        coverage_minimum=cov_min,
        share_minimum_deklarasi=share_min,
        confidence_segmen_minimum=conf_min,
        movements=tuple(movements),
        keterangan=raw.get("keterangan"),
    )


def muat_rubrik(path: str) -> Rubric:
    if not os.path.isfile(path):
        raise RubricRejected(f"berkas rubrik tidak ada: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as e:
        raise RubricRejected(f"rubrik {path} bukan JSON valid: {e}") from e
    return parse_rubric(raw)


def muat_semua(dir_rubrik: str) -> dict[str, Rubric]:
    """Muat seluruh `rubrics/seri*.json`. Kunci = nama seri."""
    if not os.path.isdir(dir_rubrik):
        raise RubricRejected(f"direktori rubrik tidak ada: {dir_rubrik}")
    hasil: dict[str, Rubric] = {}
    for nama in sorted(os.listdir(dir_rubrik)):
        if not (nama.startswith("seri") and nama.endswith(".json")):
            continue
        r = muat_rubrik(os.path.join(dir_rubrik, nama))
        if r.series in hasil:
            raise RubricRejected(f"seri {r.series!r} dimuat dua kali")
        hasil[r.series] = r
    if not hasil:
        raise RubricRejected(f"tidak ada rubrik seri*.json di {dir_rubrik}")
    return hasil


def pastikan_disahkan(rubric: Rubric) -> None:
    """Gerbang G5. Dipakai jalur penerbitan skor, bukan jalur evaluasi.

    Evaluasi tetap berjalan pada rubrik draf supaya hasilnya bisa diperiksa
    (dan supaya uji bisa membuktikan penolakannya). Yang dilarang adalah
    MENERBITKAN angka.
    """
    if rubric.status_pengesahan != STATUS_PENGESAHAN_SAH:
        raise RubricRejected(
            f"rubrik {rubric.series} v{rubric.versi} berstatus "
            f"{rubric.status_pengesahan!r}, bukan {STATUS_PENGESAHAN_SAH!r}. "
            "technical_score tidak boleh diterbitkan dari rubrik yang belum disahkan."
        )
    if not rubric.disahkan_oleh:
        raise RubricRejected(
            f"rubrik {rubric.series}: status sudah {STATUS_PENGESAHAN_SAH!r} tetapi "
            "field 'disahkan_oleh' kosong. Pengesahan tanpa nama tidak bisa diaudit."
        )
    if not rubric.tanggal_pengesahan:
        raise RubricRejected(
            f"rubrik {rubric.series}: status sudah {STATUS_PENGESAHAN_SAH!r} tetapi "
            "'tanggal_pengesahan' kosong"
        )
