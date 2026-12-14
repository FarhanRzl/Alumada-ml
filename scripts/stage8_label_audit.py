#!/usr/bin/env python3
"""Audit kelayakan skema label SEBELUM training.

Dijalankan setiap kali kelas berubah (mis. dari 2 kelas menjadi 3). Memeriksa
hal-hal yang membuat akurasi tampak bagus padahal tidak bermakna:

  1. jumlah klip per kelas  -> kelas dengan < 3 klip tidak bisa dinilai
  2. peluang tebak          -> 1/n_kelas; akurasi di bawah 1.5x peluang = tebakan
  3. keseimbangan           -> rasio kelas terbesar/terkecil
  4. kelayakan LOOCV        -> butuh >= 5 fold agar verdict sah
  5. keterpisahan lokasi    -> kalau tiap kelas dari lokasi berbeda, model bisa
                              belajar LATAR bukan gerakan (kebocoran gaya diam)

Contoh:
  python stage8_label_audit.py --manifest clips_manifest.csv \
      --classes penangkis pemukul borgol lalulintas
  python stage8_label_audit.py --labels-json labels.json --classes a b c
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict


def warn(msg):
    print("  PERINGATAN: " + msg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Audit kelayakan skema label")
    ap.add_argument("--manifest",
                    help="clips_manifest.csv (kolom clip,label[,location])")
    ap.add_argument("--labels-json", help='JSON {"series_01":"penangkis",...}')
    ap.add_argument("--classes", nargs="+", required=True,
                    help="daftar kelas yang diniatkan")
    ap.add_argument("--min-per-class", type=int, default=3)
    ap.add_argument("--json", help="tulis hasil ke file ini")
    args = ap.parse_args(argv)

    labels, video_of = {}, {}
    kolom_lokasi = set()   # kolom mana yang benar-benar dipakai sebagai lokasi
    dilewati, kenapa = 0, Counter()
    if args.labels_json:
        labels = {str(k): str(v) for k, v in
                  json.load(open(args.labels_json)).items()}
    elif args.manifest and os.path.exists(args.manifest):
        with open(args.manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                c = r.get("clip") or r.get("filename") or ""
                c = os.path.splitext(os.path.basename(c))[0]
                # `dipakai` = kolom manifest dataset03. Baris yang berkasnya
                # identik dengan dataset lama WAJIB dilewati di sini juga:
                # kalau tidak, audit melaporkan sebaran yang tidak sama dengan
                # yang benar-benar masuk training (seri4 sempat terbaca 2x).
                if str(r.get("dipakai", "")).strip().lower() in ("tidak", "no", "0", "false"):
                    dilewati += 1
                    kenapa["dipakai=%s" % r.get("dipakai")] += 1
                    continue
                # `series` = skema dataset03/dataset02b (`label` di skema 01b).
                # Tanpa alias ini manifest baru diam-diam terbaca kosong.
                lab = r.get("label") or r.get("series") or ""
                if lab:
                    labels[c] = str(lab)
                # `sesi` = sesi rekam (dataset03). Tanpa alias ini uji
                # "dua kelas berbagi lokasi" memakai video unik per klip dan
                # selalu gagal padahal setiap sesi memuat 4 kelas.
                for k in ("location", "sesi", "source_video", "video"):
                    if r.get(k):
                        video_of[c] = r[k]
                        kolom_lokasi.add(k)
                        break
    else:
        print("perlu --manifest atau --labels-json")
        return 2

    if not labels:
        print("tidak ada label terbaca")
        return 2

    print("=" * 74)
    print("AUDIT SKEMA LABEL")
    print("=" * 74)
    print(f"klip berlabel : {len(labels)}")
    if dilewati:
        print(f"klip dilewati : {dilewati}  ({dict(kenapa)})")
    print(f"kelas dimaksud: {len(args.classes)} -> {args.classes}")

    cnt = Counter(labels.values())
    asing = sorted(set(labels.values()) - set(args.classes))
    kosong = sorted(set(args.classes) - set(labels.values()))

    print("\n-- 1. sebaran per kelas " + "-" * 49)
    for c in args.classes:
        n = cnt.get(c, 0)
        if n == 0:
            mark = "  <-- TIDAK ADA DATA"
        elif n < args.min_per_class:
            mark = f"  <-- di bawah {args.min_per_class}, tidak bisa dinilai"
        else:
            mark = ""
        print(f"  {c:16s} {n:3d} klip{mark}")
    for c in asing:
        print(f"  {c:16s} {cnt[c]:3d} klip  <-- TIDAK ADA di daftar kelas, akan dibuang")

    n_kelas = sum(1 for c in args.classes if cnt.get(c, 0) >= args.min_per_class)
    n_klip = sum(cnt.get(c, 0) for c in args.classes)
    print(f"\n  kelas terlayani : {n_kelas}/{len(args.classes)}")
    print(f"  klip terpakai   : {n_klip}")

    print("\n-- 2. peluang tebak & ambang " + "-" * 45)
    # Peluang memakai jumlah kelas yang dimaksud, bukan yang terlayani: kalau
    # satu kelas kosong, akurasi 3 kelas tetap diukur terhadap 3 kelas.
    chance = 1.0 / max(len(args.classes), 1)
    print(f"  peluang tebak   : 1/{len(args.classes)} = {chance:.3f}")
    print(f"  ambang 'lebih baik dari tebakan' : > {1.5 * chance:.3f}")
    print(f"  artinya akurasi di bawah {1.5*chance:.2f} TIDAK membuktikan model")
    print(f"  mengenali gerakan, hanya menebak kelas terbanyak.")

    print("\n-- 3. keseimbangan " + "-" * 56)
    vals = [cnt.get(c, 0) for c in args.classes if cnt.get(c, 0) > 0]
    if len(vals) >= 2:
        rasio = max(vals) / min(vals)
        print(f"  terbesar/terkecil : {max(vals)}/{min(vals)} = {rasio:.2f}x")
        if rasio >= 3:
            warn(f"timpang {rasio:.1f}x — akurasi bisa didominasi kelas terbanyak; "
                 "laporkan akurasi per kelas, bukan hanya rata-rata")
        # baseline "selalu tebak kelas terbanyak"
        maj = max(vals) / sum(vals)
        print(f"  akurasi 'selalu tebak terbanyak': {maj:.3f}")
        print(f"  -> model harus JELAS di atas {maj:.3f}, bukan hanya di atas {chance:.3f}")

    if kosong:
        warn(f"kelas tanpa data: {kosong} — tidak bisa dilatih/dinilai")

    print("\n-- 4. kelayakan LOOCV " + "-" * 52)
    print(f"  jumlah fold bila 1 klip/tahanan: {n_klip}")
    if n_klip < 5:
        warn(f"hanya {n_klip} fold — verdict akan 'INDIKATIF SAJA'")
    else:
        print(f"  >= 5 fold: verdict bisa bernilai")

    print("\n-- 5. keterpisahan lokasi (kebocoran gaya diam) " + "-" * 29)
    if video_of and kolom_lokasi == {"video"}:
        print("  PERINGATAN: lokasi diambil dari kolom `video`, yang pada 01b")
        print("  dataset02 adalah SATU BERKAS per seri (unik per klip). Uji ini")
        print("  TIDAK mengukur keterpisahan lokasi. Potong ulang klip lewat 01b")
        print("  versi sekarang agar kolom `location` ada.")
    if not video_of:
        print("  lokasi sumber tidak tercatat di manifest — lewati uji ini")
        print("  CATATAN: kalau tiap kelas direkam di lokasi berbeda, model")
        print("  berpotensi belajar LATAR, bukan gerakan.")
    else:
        per_kelas = defaultdict(set)
        for c, lab in labels.items():
            if c in video_of:
                per_kelas[lab].add(video_of[c])
        for c in args.classes:
            vids = per_kelas.get(c, set())
            if vids:
                print(f"  {c:16s} dari {len(vids)} lokasi: "
                      f"{sorted(os.path.basename(v) for v in vids)[:3]}")
        berbagi = False
        for c1 in args.classes:
            for c2 in args.classes:
                if c1 < c2 and per_kelas.get(c1, set()) & per_kelas.get(c2, set()):
                    berbagi = True
        if not berbagi and kolom_lokasi != {"video"}:
            warn("TIDAK ADA dua kelas yang berbagi LOKASI sumber. Model bisa")
            print("           memisahkan kelas dari latar/pencahayaan/kamera,")
            print("           bukan dari gerakan. Uji: latih dengan latar")
            print("           diacak/ di-crop ketat, bandingkan akurasi.")

    hasil = {
        "n_klip": n_klip, "n_kelas_dimaksud": len(args.classes),
        "n_kelas_terlayani": n_kelas,
        "sebaran": {c: cnt.get(c, 0) for c in args.classes},
        "kelas_asing": asing, "kelas_kosong": kosong,
        "peluang_tebak": round(chance, 4),
        "ambang_di_atas_tebakan": round(1.5 * chance, 4),
        "kelas_berbagi_video": berbagi if video_of else None,
        "kolom_lokasi": sorted(kolom_lokasi) or None,
        "layak_dinilai": bool(n_kelas == len(args.classes)
                             and not kosong and n_klip >= 5),
    }
    print("\n" + "=" * 74)
    if hasil["layak_dinilai"]:
        print("VERDICT: skema label layak dilanjutkan ke training")
    else:
        print("VERDICT: BELUM LAYAK — perbaiki butir bertanda PERINGATAN di atas")
    print("=" * 74)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(hasil, f, indent=2, ensure_ascii=False)
        print("ditulis: %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
