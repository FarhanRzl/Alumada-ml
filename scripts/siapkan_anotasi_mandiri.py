#!/usr/bin/env python3
"""Siapkan template anotasi batas gerakan untuk ANOTATOR MANUSIA.

KENAPA ADA SKRIP INI, DAN KENAPA TEMPLATE-NYA KOSONG:
  Uji antar-anotator hanya bermakna kalau anotator kedua tidak melihat jawaban
  pertama. Memberi `batas.csv` (draf AI, 453 batas) lalu meminta "cocokkan
  benar/tidak" mengubah tugas dari "tentukan batas" menjadi "setujui batas" --
  dan hasilnya akan selalu terlihat sepakat walaupun dua orang punya definisi
  gerakan berbeda. Karena itu template ini berisi HANYA header + durasi klip.

  Detektor (`usulan/`) TIDAK dipakai sebagai titik awal: ia memotong 2,64x
  terlalu banyak (970 vs 368), jadi menyalinnya berarti anotator mulai dari
  jawaban yang salah untuk alasan yang salah.

Pemakaian:
    python scripts/siapkan_anotasi_mandiri.py --klip D01_seri1 D01_seri2
    python scripts/siapkan_anotasi_mandiri.py --sesi D01 --semua-seri
    python scripts/siapkan_anotasi_mandiri.py --klip D01_seri1 --dari-nol

  Hasil di segment_out/anotasi_mandiri/<klip>.csv, kolom:
      mulai_s,selesai_s,label,keyakinan
  `index` diisi otomatis oleh `banding_anotasi.py` saat membaca (urutan waktu).
  Baris pertama WAJIB mulai_s=0 dan baris terakhir selesai_s=durasi klip.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
KELUARAN = os.path.join(PROJ, "segment_out", "anotasi_mandiri")

# Label sah. `persiapan`/`transisi`/`penutupan` adalah non-gerakan; gerakan
# memakai sN_gM sesuai SKEMA-LABEL.md (huruf kecil, tanpa spasi).
NON_GERAKAN = ["persiapan", "transisi", "penutupan"]


def baca_manifest() -> dict[str, dict]:
    if not os.path.isfile(MANIFEST):
        sys.exit(f"manifest tidak ada: {MANIFEST}")
    out = {}
    with open(MANIFEST, newline="") as f:
        for r in csv.DictReader(f):
            if (r.get("dipakai") or "").strip() != "ya":
                continue
            out[r["clip"]] = r
    return out


def label_sah(series: str) -> list[str]:
    """Label gerakan yang sah untuk satu seri (sN_g1..g4) + non-gerakan."""
    n = series.replace("seri", "")
    return NON_GERAKAN + [f"s{n}_g{g}" for g in (1, 2, 3, 4)]


def tulis_template(clip: str, meta: dict, keluar: str) -> str:
    os.makedirs(keluar, exist_ok=True)
    path = os.path.join(keluar, f"{clip}.csv")
    durasi = float(meta["durasi_s"])
    sah = label_sah(meta["series"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mulai_s", "selesai_s", "label", "keyakinan"])
        # Satu baris contoh yang menutup seluruh klip: anotator memecahnya
        # dengan menambahkan batas, bukan mulai dari file kosong (lebih mudah
        # salah, dan ujung klip sering terlupa).
        w.writerow([0.0, round(durasi, 3), "", ""])
    # Panduan ditulis ke berkas terpisah supaya CSV tetap bersih untuk mesin.
    panduan = os.path.join(keluar, "PANDUAN.txt")
    if not os.path.isfile(panduan):
        with open(panduan, "w") as f:
            f.write(
                "PANDUAN ANOTASI BATAS GERAKAN (mandiri)\n"
                "=======================================\n\n"
                "TUJUAN\n"
                "  Menandai batas tiap gerakan di video, TANPA melihat batas\n"
                "  draf AI. Jangan buka segment_out/batas.csv sebelum selesai.\n\n"
                "ATURAN\n"
                "1. Tiap baris = satu potongan kontigu. selesai_s baris ke-i\n"
                "   HARUS sama dengan mulai_s baris ke-(i+1). Tanpa celah,\n"
                "   tanpa tumpang tindih.\n"
                "2. Baris pertama mulai_s = 0. Baris terakhir selesai_s =\n"
                "   durasi klip (lihat kolom durasi di bawah).\n"
                "3. Label sah:\n"
                f"     non-gerakan: {', '.join(NON_GERAKAN)}\n"
                "     gerakan    : s<N>_g<1..4>, dengan N = nomor seri klip\n"
                "   Gunakan huruf kecil, tanpa spasi.\n"
                "4. keyakinan: tinggi | sedang | rendah. Tulis 'rendah' kalau\n"
                "   Anda ragu -- baris ragu tidak boleh tampil sekuat baris\n"
                "   yakin, dan itu diukur, bukan dihias.\n"
                "5. Resolusi boleh 0,1 s; grid 0,1 s sudah 4,7x lebih halus\n"
                "   dari toleransi sebenarnya (0,47 s pada gerakan median).\n\n"
                "DEFINISI 'SATU GERAKAN'\n"
                "  Satu gerakan = satu unit yang dinilai rubrik, mulai saat\n"
                "  tubuh mulai bergerak menuju bentuk gerakan itu dan berakhir\n"
                "  saat bentuknya selesai (sebelum persiapan gerakan berikut).\n"
                "  Kalau ragu antara dua batas, pilih yang lebih lebar dan\n"
                "  tulis keyakinan=rendah.\n\n"
                "DAFTAR KLIP (durasi s)\n"
            )
            for c, m in sorted(baca_manifest().items()):
                f.write(f"  {c:14s} {float(m['durasi_s']):8.3f}  {m['series']}\n")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--klip", nargs="*", default=[],
                    help="nama klip, mis. D01_seri1 D01_seri2")
    ap.add_argument("--sesi", default="",
                    help="awalan sesi, mis. D01 (dipakai dengan --semua-seri)")
    ap.add_argument("--semua-seri", action="store_true",
                    help="pakai semua seri untuk --sesi")
    ap.add_argument("--keluar", default=KELUARAN)
    a = ap.parse_args(argv)

    man = baca_manifest()
    pilih: list[str] = []
    if a.klip:
        for c in a.klip:
            if c not in man:
                print(f"  lewati {c}: tidak ada di manifest (atau bukan 'dipakai')")
                continue
            pilih.append(c)
    elif a.sesi:
        for c in sorted(man):
            if c.startswith(a.sesi + "_"):
                if a.semua_seri or c == f"{a.sesi}_seri1":
                    pilih.append(c)
    else:
        ap.print_help()
        return 2

    if not pilih:
        sys.exit("tidak ada klip yang dipilih")

    for c in pilih:
        p = tulis_template(c, man[c], a.keluar)
        print(f"  {c:14s} durasi {float(man[c]['durasi_s']):7.3f} s  -> {p}")

    print(f"\n{len(pilih)} template di {a.keluar}")
    print("Baca PANDUAN.txt di direktori yang sama sebelum mulai.")
    print("\nSetelah selesai, bandingkan dengan draf AI:")
    print("  python scripts/banding_anotasi.py \\")
    print(f"    --dicoba {os.path.join(a.keluar, '<klip>.csv')} --acuan segment_out/batas.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
