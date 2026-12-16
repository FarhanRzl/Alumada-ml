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
    assess_from_pose,
    muat_rubrik,
)
from assessment.contract import AssessmentError, IndicatorDef, Rubric  # noqa: E402

# ENGINE_VERSION dicatat di setiap hasil yang disimpan backend, supaya hasil lama
# bisa dibedakan dari hasil setelah pengukur/rubrik berubah. Naikkan bila aturan
# pengukuran berubah makna.
ENGINE_VERSION = "t01.1"


def baca_segmen(path: str, fps: float = 0.0) -> list[MovementSegment]:
    """Baca batas gerakan, lengkap dengan rentang frame.

    Rentang frame diisi dari kolom `frame_start`/`frame_end` bila ada, selain itu
    dihitung dari detik x fps. Selalu diisi bila fps diketahui: tanpa rentang
    frame, temuan hanya menunjuk detik, dan detik tidak cukup untuk memotong klip
    bukti secara deterministik (dua gerakan berdekatan bisa berbagi detik yang
    sama setelah pembulatan).
    """
    keluar: list[MovementSegment] = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            try:
                start = float(row["start"])
                end = float(row["end"])
                f0_raw = (row.get("frame_start") or "").strip()
                f1_raw = (row.get("frame_end") or "").strip()
                if f0_raw and f1_raw:
                    f0, f1 = int(f0_raw), int(f1_raw)
                elif fps > 0:
                    f0, f1 = int(round(start * fps)), int(round(end * fps))
                else:
                    f0 = f1 = None
                keluar.append(
                    MovementSegment(
                        movement_id=int(row["movement_id"]),
                        start=start,
                        end=end,
                        boundary_source=(row.get("boundary_source") or "verified").strip(),
                        frame_start=f0,
                        frame_end=f1,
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


def baca_pose(path: str) -> list[dict]:
    """Baca baris pose (skema CSV mpstick) untuk lapisan pengukuran.

    Nilai kosong dibiarkan kosong; `measurement._titik` yang memutuskan apakah
    landmark itu terlihat. Mengubah kosong menjadi 0.0 di sini akan membuat
    landmark hilang terbaca sebagai titik di koordinat nol — dan itu menggeser
    setiap sudut yang dihitung darinya.
    """
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def laporan_lsp(report, *, job_id: str | None, rubric, engine_version: str) -> dict:
    """Bentuk JSON yang bisa diimpor backend LSP tanpa penerjemahan tambahan.

    Kunci mengikuti kolom tabel: `movements[]` dengan `indicators[]`, plus
    `summary`. Semua field bukti (frame, clip_ref) ikut, karena tanpa itu
    backend tidak bisa menyimpan jejak yang bisa ditelusuri ke video.

    `ai_score` dikirim null bila tidak diterbitkan — bukan 0, dan bukan dihilangkan.
    """
    mvs = []
    for mv in report.movements:
        inds = []
        for ind in mv.indicators:
            temuan = next(
                (f for f in mv.findings if f.criterion == ind.id),
                None,
            )
            inds.append(
                {
                    "indicator_id": ind.id,
                    "nama": ind.nama,
                    "satuan": ind.satuan,
                    "nilai": ind.nilai,
                    "status": ind.status,
                    "skor_0_1": ind.skor_0_1,
                    "toleransi": ind.toleransi,
                    "target": ind.target,
                    "deviation": ind.deviation,
                    "bobot_rubrik": ind.bobot_rubrik,
                    "observability": ind.observability,
                    "n_frames_total": ind.n_frames_total,
                    "n_frames_observed": ind.n_frames_observed,
                    "alasan_unobservable": ind.alasan_unobservable,
                    "risiko_observasi": ind.risiko_observasi,
                    "error_code": temuan.error_code if temuan else None,
                    "timestamp_start": temuan.timestamp_start if temuan else None,
                    "timestamp_end": temuan.timestamp_end if temuan else None,
                    "frame_start": temuan.frame_start if temuan else None,
                    "frame_end": temuan.frame_end if temuan else None,
                    "clip_ref": temuan.clip_ref if temuan else None,
                    "rekomendasi": temuan.recommendation if temuan else None,
                    "rekomendasi_status": temuan.rekomendasi_status if temuan else None,
                }
            )
        mvs.append(
            {
                "idx": mv.movement_id,
                "movement_id": None,
                "ai_score": mv.score,
                "coverage": mv.coverage,
                "status": mv.status,
                "boundary_source": mv.boundary_source,
                "start_frame": mv.frame_start,
                "end_frame": mv.frame_end,
                "start_s": mv.start,
                "end_s": mv.end,
                "indicators": inds,
            }
        )

    return {
        "job_id": job_id,
        "engine_version": engine_version,
        "movements": mvs,
        "summary": {
            "rubric_series": rubric.series,
            "rubric_version": rubric.versi,
            "rubric_status": rubric.status_pengesahan,
            "status": report.status,
            "ai_technical_score": report.technical_score,
            "coverage": report.coverage,
            "assessment_confidence": report.assessment_confidence,
            "coverage_minimum": rubric.coverage_minimum,
            "penolakan": list(report.penolakan),
            "engine_version": engine_version,
        },
        "keputusan_akhir": False,
    }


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
    ap.add_argument(
        "--pose",
        default=None,
        help="CSV baris pose (skema mpstick); alternatif dari --measurements",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="fps video sumber; wajib bila --pose dipakai tanpa rentang frame",
    )
    ap.add_argument(
        "--job-id",
        default=None,
        help="id job LSP; menjadi prefix clip_ref bukti",
    )
    ap.add_argument(
        "--lsp-json",
        action="store_true",
        help="keluarkan JSON berbentuk tabel LSP (movements + summary) untuk diimpor backend",
    )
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

    if not args.segments or not (args.measurements or args.pose):
        ap.error("--segments dan salah satu --measurements/--pose wajib (kecuali --target-hilang)")

    try:
        segments = baca_segmen(args.segments, args.fps)
        if args.pose:
            if args.fps <= 0:
                ap.error("--fps wajib > 0 bila memakai --pose")
            report = assess_from_pose(
                rubric=rubric,
                segments=segments,
                pose_rows=baca_pose(args.pose),
                fps=args.fps,
                clip_prefix=args.job_id,
                terbitkan=not args.pratinjau,
                izinkan_proposed=args.izinkan_proposed,
                series_declared=args.series_declared,
                share_declared=args.share_declared,
            )
        else:
            if not args.measurements:
                ap.error("--measurements wajib bila --pose tidak dipakai")
            report = assess(
                rubric=rubric,
                segments=segments,
                measurements=baca_pengukuran(args.measurements),
                terbitkan=not args.pratinjau,
                izinkan_proposed=args.izinkan_proposed,
                series_declared=args.series_declared,
                share_declared=args.share_declared,
                clip_prefix=args.job_id,
            )
    except RubricRejected as e:
        print(json.dumps({"status": "failed", "galat_rubrik": str(e)}, indent=args.indent,
                         ensure_ascii=False))
        return 2
    except AssessmentError as e:
        print(json.dumps({"status": "failed", "galat_pengukuran": str(e)},
                         indent=args.indent, ensure_ascii=False))
        return 3

    if args.lsp_json:
        print(json.dumps(
            laporan_lsp(report, job_id=args.job_id, rubric=rubric, engine_version=ENGINE_VERSION),
            indent=args.indent, ensure_ascii=False,
        ))
        return 0

    print(json.dumps(report.to_dict(), indent=args.indent, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
