"""CLI assessment engine: nilai satu rekaman terhadap rubrik, cetak JSON.

Dipakai untuk tiga hal, dan sengaja tidak dipakai untuk apa pun selain itu:

1. **Pemeriksaan rubrik.** `--target-hilang` melaporkan indikator mana yang
   belum punya `target` untuk arah yang membutuhkannya. Ini pekerjaan untuk
   instruktur, bukan untuk engine.
2. **Pratinjau penilaian.** `--pratinjau` menjalankan evaluasi penuh tetapi
   TIDAK mengisi `technical_score`. Ini satu-satunya mode yang sah selama rubrik
   masih draf.
3. **Uji jalur lengkap.** Masukan pengukuran boleh dari CSV sederhana, supaya
   jalur rubrik -> evaluasi -> laporan bisa diuji tanpa menjalankan pose model
   (yang butuh torch + video).

Masukan pengukuran (CSV), satu baris per (movement_id, indicator_id):

    movement_id,indicator_id,value,observability,n_frames_total,n_frames_observed,alasan_unavailable
    1,postur_torso_tegak,12.4,0.91,90,82,
    1,orientasi_tongkat,,0,90,0,modul deteksi tongkat belum ada di repo

`value` kosong = tidak terukur, dan baris itu WAJIB punya alasan yang konkret.
Baris yang tidak ada di CSV = lapisan pengukuran lupa satu indikator -> engine
menolak, bukan menganggapnya unobservable diam-diam.

Batas segmen (CSV):

    movement_id,start,end,boundary_source
    1,0.0,2.4,verified
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from assessment import (  # noqa: E402
    Measurement,
    MovementSegment,
    RubricRejected,
    assess,
    muat_rubrik,
)
from assessment.contract import AssessmentError, IndicatorDef, Rubric  # noqa: E402


def baca_segmen(path: str) -> list[MovementSegment]:
    keluar: list[MovementSegment] = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            try:
                keluar.append(
                    MovementSegment(
                        movement_id=int(row["movement_id"]),
                        start=float(row["start"]),
                        end=float(row["end"]),
                        boundary_source=(row.get("boundary_source") or "verified").strip(),
                    )
                )
            except (KeyError, ValueError) as e:
                raise SystemExit(f"{path}:{i}: kolom segmen tidak sah: {e}") from e
    if not keluar:
        raise SystemExit(f"{path}: tidak ada segmen")
    return keluar


def baca_pengukuran(path: str) -> dict[int, dict[str, Measurement]]:
    keluar: dict[int, dict[str, Measurement]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            try:
                mid = int(row["movement_id"])
                nilai_mentah = (row.get("value") or "").strip()
                nilai = float(nilai_mentah) if nilai_mentah else None
                m = Measurement(
                    indicator_id=row["indicator_id"].strip(),
                    value=nilai,
                    observability=float(row.get("observability") or 0.0),
                    source_available=(nilai is not None),
                    n_frames_total=int(row.get("n_frames_total") or 0),
                    n_frames_observed=int(row.get("n_frames_observed") or 0),
                    alasan_unavailable=(row.get("alasan_unavailable") or "").strip() or None,
                )
            except (KeyError, ValueError) as e:
                raise SystemExit(f"{path}:{i}: kolom pengukuran tidak sah: {e}") from e
            keluar.setdefault(mid, {})[m.indicator_id] = m
    if not keluar:
        raise SystemExit(f"{path}: tidak ada pengukuran")
    return keluar


def laporan_target_hilang(rubric: Rubric) -> dict:
    """Indikator yang arahnya butuh `target` tetapi rubrik belum mengisinya."""
    kurang: list[dict] = []
    for mv in rubric.movements:
        for ind in mv.indicators:
            if _butuh_target(ind) and ind.target is None:
                kurang.append(
                    {
                        "movement_id": mv.movement_id,
                        "indicator_id": ind.id,
                        "arah": ind.arah,
                        "satuan": ind.satuan,
                        "bobot": ind.bobot,
                    }
                )
    return {
        "series": rubric.series,
        "status_pengesahan": rubric.status_pengesahan,
        "n_indikator_tanpa_target": len(kurang),
        "catatan": (
            "Selama indikator ini belum punya target, seri ini TIDAK BISA dinilai "
            "sama sekali: engine gagal keras, tidak mengisi target default."
            if kurang
            else "Semua indikator yang butuh target sudah memilikinya."
        ),
        "indikator": kurang,
    }


def _butuh_target(ind: IndicatorDef) -> bool:
    return ind.butuh_target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Nilai satu rekaman terhadap rubrik drill tongkat.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--rubric", required=True, help="path rubrik seriN.json")
    ap.add_argument("--segments", help="CSV batas gerakan")
    ap.add_argument("--measurements", help="CSV pengukuran per indikator")
    ap.add_argument(
        "--pratinjau",
        action="store_true",
        help="evaluasi penuh tetapi technical_score tidak diterbitkan",
    )
    ap.add_argument(
        "--target-hilang",
        action="store_true",
        help="laporkan indikator yang belum punya target, lalu keluar",
    )
    ap.add_argument("--series-declared", default=None)
    ap.add_argument("--share-declared", type=float, default=None)
    ap.add_argument("--izinkan-proposed", action="store_true")
    ap.add_argument("--indent", type=int, default=2)
    args = ap.parse_args(argv)

    try:
        rubric = muat_rubrik(args.rubric)
    except RubricRejected as e:
        print(json.dumps({"status": "failed", "galat_rubrik": str(e)}, indent=args.indent,
                         ensure_ascii=False))
        return 2

    if args.target_hilang:
        print(json.dumps(laporan_target_hilang(rubric), indent=args.indent,
                         ensure_ascii=False))
        return 0

    if not args.segments or not args.measurements:
        ap.error("--segments dan --measurements wajib (kecuali --target-hilang)")

    try:
        segments = baca_segmen(args.segments)
        measurements = baca_pengukuran(args.measurements)
        report = assess(
            rubric=rubric,
            segments=segments,
            measurements=measurements,
            terbitkan=not args.pratinjau,
            izinkan_proposed=args.izinkan_proposed,
            series_declared=args.series_declared,
            share_declared=args.share_declared,
        )
    except RubricRejected as e:
        print(json.dumps({"status": "failed", "galat_rubrik": str(e)}, indent=args.indent,
                         ensure_ascii=False))
        return 2
    except AssessmentError as e:
        print(json.dumps({"status": "failed", "galat_pengukuran": str(e)},
                         indent=args.indent, ensure_ascii=False))
        return 3

    print(json.dumps(report.to_dict(), indent=args.indent, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
