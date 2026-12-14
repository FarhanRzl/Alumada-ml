#!/usr/bin/env python3
"""Kalibrasi ambang `share_minimum_deklarasi` dari hasil matriks konfusi.

Rancangan 01 mengusulkan 0.5 tanpa mengukurnya, dan itu dilarang: angka yang
ditanam tanpa pengukuran akan menolak kasus benar atau meloloskan kasus salah,
dan tidak ada cara membedakan keduanya dari kode.

Cara mengukur: pakai `share_benar` (probabilitas rata-rata window untuk kelas
yang SEBENARNYA) dari `hasil_konfusi_{val,test}.json`. Untuk setiap ambang t,
hitung:
  - benar lolos  = klip yang prediksinya benar DAN share_benar >= t
  - salah lolos  = klip yang prediksinya salah DAN share_benar >= t
  - akurasi sistem = benar lolos / (benar lolos + salah lolos)

Ambang yang baik memisahkan dua populasi itu, bukan memaksimalkan akurasi
sistem: akurasi bisa 1.000 hanya karena sistem menolak hampir semua klip,
dan itu tidak berguna di produk.

Pemakaian:
  python implementation/01-declarasi-seri/kalibrasi_ambang.py
  python implementation/01-declarasi-seri/kalibrasi_ambang.py --json hasil.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def muat(pola: str) -> list[dict]:
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, pola))):
        split = os.path.basename(p).replace("hasil_konfusi_", "").replace(".json", "")
        for x in json.load(open(p, encoding="utf-8"))["detail"]:
            rows.append({**x, "split": split})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Kalibrasi ambang share deklarasi")
    ap.add_argument("--pola", default="hasil_konfusi_*.json",
                    help="glob berkas matriks konfusi di direktori skrip ini")
    ap.add_argument("--json", help="tulis hasil kalibrasi ke berkas ini")
    a = ap.parse_args(argv)

    rows = muat(a.pola)
    if not rows:
        print("tidak ada berkas hasil_konfusi_*.json di", HERE)
        return 2

    # `share_benar` = porsi probabilitas pada kelas yang sebenarnya. Ini persis
    # besaran yang akan dipakai Go: kalau pengguna mendeklarasikan seri yang
    # benar, share(declared) = share_benar dan sistem harus meloloskannya.
    sd = [r["share_benar"] for r in rows]
    benar = [r["share_benar"] for r in rows if r["benar"] == r["prediksi"]]
    salah = [r["share_benar"] for r in rows if r["benar"] != r["prediksi"]]

    print("=" * 74)
    print("KALIBRASI AMBANG share_minimum_deklarasi")
    print("=" * 74)
    print(f"klip          : {len(rows)} (split: "
          f"{ {s: sum(1 for r in rows if r['split'] == s) for s in sorted({r['split'] for r in rows})} })")
    print(f"share(declared) seluruh klip : min {min(sd):.3f} | median {st.median(sd):.3f} "
          f"| max {max(sd):.3f}")
    print(f"klip BENAR  (n={len(benar)})          : min {min(benar):.3f} | "
          f"median {st.median(benar):.3f} | max {max(benar):.3f}")
    print(f"klip SALAH  (n={len(salah)})          : min {min(salah):.3f} | "
          f"median {st.median(salah):.3f} | max {max(salah):.3f}"
          if salah else "klip SALAH  (n=0)")

    # Titik pisah empiris: share tertinggi yang SALAH dan terendah yang BENAR.
    # Ini bukan ambang yang dipilih -- hanya menunjukkan apakah 0.5 masuk akal.
    t_salah_max = max(salah) if salah else None
    t_benar_min = min(benar) if benar else None
    print()
    if salah and benar:
        if t_salah_max < t_benar_min:
            print(f"populasi TERPISAH pada n={len(rows)}: salah tertinggi "
                  f"{t_salah_max:.3f} < benar terendah {t_benar_min:.3f}")
        else:
            print(f"populasi TUMPANG TINDIH: salah tertinggi {t_salah_max:.3f} >= "
                  f"benar terendah {t_benar_min:.3f}")
            print("  Tidak ada ambang yang memisahkan sempurna. Pilih ambang yang")
            print("  meminimalkan kerugian produk: menolak klip benar (pengguna")
            print("  diminta ulang) vs memberi skor dari klip yang salah seri.")

    print()
    print(f"{'ambang':>8}{'benar lolos':>13}{'salah lolos':>13}"
          f"{'akurasi sistem':>16}{'benar ditolak':>15}")
    tabel = []
    for t in [i / 100 for i in range(0, 76, 5)]:
        bl = sum(1 for r in rows if r["benar"] == r["prediksi"] and r["share_benar"] >= t)
        sl = sum(1 for r in rows if r["benar"] != r["prediksi"] and r["share_benar"] >= t)
        tot = bl + sl
        akur = (bl / tot) if tot else float("nan")
        ditolak = len(benar) - bl
        tabel.append({"ambang": round(t, 3), "benar_lolos": bl, "salah_lolos": sl,
                      "akurasi_sistem": round(akur, 4) if tot else None,
                      "benar_ditolak": ditolak})
        print(f"{t:>8.2f}{bl:>13}{sl:>13}{akur:>16.3f}{ditolak:>15}")

    print()
    print("Catatan: `akurasi sistem` 1.000 bisa dicapai dengan menolak hampir")
    print("semua klip. Yang dibaca produk adalah berapa klip BENAR yang tetap")
    print("lolos -- klip yang ditolak membuat pengguna mengunggah ulang.")

    hasil = {
        "n_klip": len(rows),
        "share_declared_semua": {"min": round(min(sd), 4),
                                 "median": round(st.median(sd), 4),
                                 "max": round(max(sd), 4)},
        "klip_benar": ({"n": len(benar), "min": round(min(benar), 4),
                        "median": round(st.median(benar), 4),
                        "max": round(max(benar), 4)} if benar else None),
        "klip_salah": ({"n": len(salah), "min": round(min(salah), 4),
                        "median": round(st.median(salah), 4),
                        "max": round(max(salah), 4)} if salah else None),
        "terpisah": bool(salah and benar and t_salah_max < t_benar_min),
        "tabel": tabel,
        "catatan": [
            "Diukur dari hasil_konfusi_{val,test}.json, n kecil: satu klip "
            "menggeser ambang.",
            "Ambang ini milik MODEL SERI (4 kelas). Model per gerakan (16 kelas) "
            "punya sebaran share berbeda -- kalibrasi ulang setelah model itu ada.",
            "Jangan tanam angka ini di Go; simpan di model_config.json supaya bisa "
            "diubah tanpa rebuild.",
        ],
    }
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(hasil, fh, indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())