#!/usr/bin/env python3
"""Gabung + validasi batas gerakan manual (seri1/2/3/4) menjadi SATU batas.csv.

Kenapa ada:
  Berkas `segment_out/batas_seri{1,2,3}(_D02_D03).csv` dan `batas_seri4.csv`
  adalah hasil anotasi manual pada grid 0,1 s. F2 di
  `docs/KEBUTUHAN-SEGMENTASI-PER-GERAKAN.md` memanggil satu berkas
  `segment_out/batas.csv`; skrip ini yang membuatnya, sekaligus memeriksa
  hal-hal yang bisa gagal sebelum datanya dipakai 01b.

Yang diperiksa (semua bisa GAGAL, bukan sekadar dilaporkan):
  1. kontigu: selesai_s[i] == mulai_s[i+1], mulai pertama 0
  2. ujung terakhir == durasi_s manifest (toleransi 1e-6), SETELAH penjepitan
     ujung ke durasi manifest bila anotator memakai durasi kontainer (seri4:
     audio lebih panjang dari stream video, jadi ujung anotasi melewati durasi
     video dan 01b akan menolak `end > duration_video`). Penjepitan hanya
     menyentuh ujung yang BUKAN keputusan anotator, dicatat per klip, dan
     dibatasi maksimum 0,25 s; kelebihan lebih besar = GAGAL.
  3. tidak ada segmen terbalik / tumpang tindih
  4. label hanya dari kosakata skema (s{n}_g{1..4}, persiapan, transisi, penutupan)
  5. urutan siklus: gerakan muncul sebagai g1..g4 berulang penuh
  6. kelipatan grid 0,1 s (resolusi alat anotasi)
  7. klip di batas.csv semuanya `dipakai == ya` di manifest, dan tidak ada
     klip `dipakai == ya` seri1-4 yang hilang

Pemakaian:
    python scripts/gabung_batas_manual.py
    python scripts/gabung_batas_manual.py --json scripts/hasil_batas_manual.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import statistics
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG = os.path.join(PROJ, "segment_out")
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
FPS = 30.0
CLAMP_MAKS = 0.25      # s; kelebihan ujung lebih besar dari ini = anotasi salah kolom
SUMBER = [
    ("s1", os.path.join(SEG, "batas_seri1_D02_D03.csv")),
    ("s2", os.path.join(SEG, "batas_seri2.csv")),
    ("s3", os.path.join(SEG, "batas_seri3.csv")),
    ("s4", os.path.join(SEG, "batas_seri4.csv")),
]
KOLOM = ["clip", "index", "mulai_s", "selesai_s", "label", "asesor", "keyakinan"]


def baca(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(SEG, "batas.csv"))
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    man = {r["clip"]: r for r in
           csv.DictReader(open(MANIFEST, newline="", encoding="utf-8"))}

    galat, peringatan = [], []
    jepit = []                 # (clip, geseran_s): ujung digeser ke durasi stream
    semua, per_seri, per_label = [], {}, collections.Counter()
    clips = collections.OrderedDict()

    for pfx, path in SUMBER:
        if not os.path.isfile(path):
            galat.append("berkas tidak ada: %s" % path)
            continue
        rows = baca(path)
        by = collections.OrderedDict()
        for r in rows:
            by.setdefault(r["clip"], []).append(r)
        per_seri[pfx] = {"berkas": os.path.basename(path), "klip": len(by),
                         "baris": len(rows), "gerak": 0}
        for clip, rs in by.items():
            rs = sorted(rs, key=lambda r: int(r["index"]))
            if clip not in man:
                galat.append("%s: klip tidak ada di manifest" % clip)
                continue
            if man[clip]["dipakai"].strip() != "ya":
                galat.append("%s: klip ditandai tidak dipakai di manifest" % clip)
            if clip in clips:
                galat.append("%s: klip muncul di lebih dari satu berkas" % clip)

            # --- penjepitan ujung ke durasi STREAM video -------------------
            # Anotator seri4 memakai durasi kontainer (audio), yang pada 13/17
            # klip lebih panjang dari stream video. 01b membandingkan `end`
            # dengan duration_video dan akan menolak segmen seperti itu.
            # Ujung segmen terakhir bukan keputusan batas (selalu = akhir
            # berkas), jadi digeser ke durasi manifest; besar geseran dicatat.
            d_akhir = float(rs[-1]["selesai_s"])
            d_man = float(man[clip]["durasi_s"])
            clamp = d_akhir - d_man
            if clamp > 1e-6:
                if clamp > CLAMP_MAKS:
                    galat.append("%s: ujung %.3f melebihi durasi manifest %.3f "
                                 "sebesar %.3f s (> %.2f s) — bukan beda kontainer"
                                 % (clip, d_akhir, d_man, clamp, CLAMP_MAKS))
                else:
                    rs[-1]["selesai_s"] = "%.6f" % d_man
                    jepit.append((clip, round(clamp, 3)))
            elif clamp < -1e-6:
                galat.append("%s: ujung %.3f lebih pendek %.3f s dari durasi manifest %.3f"
                             % (clip, d_akhir, -clamp, d_man))
            clips[clip] = (pfx, rs)

            idx = [int(r["index"]) for r in rs]
            if idx != list(range(1, len(rs) + 1)):
                galat.append("%s: index tidak 1..n (%s)" % (clip, idx[:5]))
            if abs(float(rs[0]["mulai_s"])) > 1e-9:
                galat.append("%s: segmen pertama mulai %.3f, bukan 0" % (clip, float(rs[0]["mulai_s"])))
            for a, b in zip(rs, rs[1:]):
                if abs(float(a["selesai_s"]) - float(b["mulai_s"])) > 1e-6:
                    galat.append("%s: celah %s..%s" % (clip, a["selesai_s"], b["mulai_s"]))
            for r in rs:
                a, b = float(r["mulai_s"]), float(r["selesai_s"])
                if b <= a:
                    galat.append("%s seg %s: start >= end" % (clip, r["index"]))
                lab = r["label"]
                if lab in ("persiapan", "transisi", "penutupan"):
                    pass
                elif lab.startswith(pfx + "_g") and lab[-1] in "1234" and lab[-2] == "g":
                    per_seri[pfx]["gerak"] += 1
                else:
                    galat.append("%s seg %s: label %r di luar skema" % (clip, r["index"], lab))
                # Ujung segmen TERAKHIR = durasi video (67 f mis.), bukan keputusan
                # anotator -> dikecualikan dari pemeriksaan grid.
                nilai_grid = [a] if r is rs[-1] else [a, b]
                for t in nilai_grid:
                    if abs(t * 10 - round(t * 10)) > 1e-6:
                        galat.append("%s seg %s: %.3f tidak pada grid 0,1 s"
                                     % (clip, r["index"], t))

            d_end = float(rs[-1]["selesai_s"])
            if abs(d_end - d_man) > 1e-6:
                galat.append("%s: ujung %.3f != durasi manifest %.3f setelah penjepitan"
                             % (clip, d_end, d_man))

            gerak = [r["label"] for r in rs if r["label"].startswith(pfx + "_g")]
            harap = (["g1", "g2", "g3", "g4"] * 4)[:len(gerak)]
            if [g.split("_")[1] for g in gerak] != harap:
                galat.append("%s: urutan gerakan %s, bukan siklus g1..g4 penuh"
                             % (clip, [g.split("_")[1] for g in gerak]))
            if len(gerak) % 4:
                galat.append("%s: %d gerakan, bukan kelipatan 4 (siklus tidak utuh)"
                             % (clip, len(gerak)))

        for r in rows:
            per_label[r["label"]] += 1
            semua.append(r)

    # --- klip yang seharusnya ada ------------------------------------------
    teranotasi = set(clips)
    wajib = {c for c, r in man.items()
             if r["dipakai"].strip() == "ya" and r["series"] in ("seri1", "seri2", "seri3", "seri4")}
    hilang = sorted(wajib - teranotasi)
    if hilang:
        galat.append("%d klip seri1-4 belum dianotasi: %s" % (len(hilang), hilang[:5]))
    asing = sorted(teranotasi - {c for c, r in man.items() if r["dipakai"].strip() == "ya"})
    if asing:
        galat.append("%d klip dianotasi tetapi tidak wajib: %s" % (len(asing), asing[:5]))
    if jepit:
        peringatan.append("%d klip: ujung digeser ke durasi stream (max %.3f s) — "
                          "anotator memakai durasi kontainer"
                          % (len(jepit), max(x[1] for x in jepit)))

    # --- tulis batas.csv ----------------------------------------------------
    semua.sort(key=lambda r: (r["clip"].split("_seri")[0], r["clip"], int(r["index"])))
    if not galat:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=KOLOM)
            w.writeheader()
            for r in semua:
                w.writerow({k: r[k] for k in KOLOM})

    # --- ukuran isi ---------------------------------------------------------
    def dur(r):
        return float(r["selesai_s"]) - float(r["mulai_s"])

    gerak_rows = [(clips[r["clip"]][0], r) for r in semua
                  if r["label"].startswith(clips[r["clip"]][0] + "_g")]
    L = [dur(r) for _, r in gerak_rows]
    Lf = [round(d * FPS) for d in L]
    n_mov = collections.Counter()
    for clip, (pfx, rs) in clips.items():
        n_mov[sum(1 for r in rs if r["label"].startswith(pfx + "_g"))] += 1
    non = collections.defaultdict(list)
    for r in semua:
        if not r["label"].startswith(clips[r["clip"]][0] + "_g"):
            non[r["label"]].append(dur(r))
    total = sum(dur(r) for r in semua)
    gerak_total = sum(L)

    # grid / pembulatan
    batas = [float(r["mulai_s"]) for r in semua if r["index"] != "1"]
    bulat = sum(1 for b in batas if abs(b - round(b)) < 1e-6)
    setengah = sum(1 for b in batas if abs(b * 2 - round(b * 2)) < 1e-6)

    # puncak_gerak manifest vs gerakan nyata
    pk = [int(man[c]["puncak_gerak"]) for c in clips]
    nm = [sum(1 for r in rs if r["label"].startswith(pfx + "_g"))
          for pfx, rs in clips.values()]
    rasio = [p / n for p, n in zip(pk, nm)]

    ringkas = {
        "klip": len(clips), "baris": len(semua),
        "klip_dengan_4_gerak": n_mov.get(4, 0), "klip_dengan_8_gerak": n_mov.get(8, 0),
        "gerak_total": len(gerak_rows),
        "gerak_per_seri": {k: v["gerak"] for k, v in per_seri.items()},
        "durasi_total_s": round(total, 1), "durasi_gerak_s": round(gerak_total, 1),
        "pangsa_gerak": round(gerak_total / total, 3),
        "gerak_panjang_f": {"median": int(statistics.median(Lf)),
                           "p10": int(sorted(Lf)[len(Lf) // 10]),
                           "p90": int(sorted(Lf)[len(Lf) * 9 // 10]),
                           "max": max(Lf)},
        "gerak_lebih_48f": round(sum(1 for x in Lf if x > 48) / len(Lf), 3),
        "non_gerak": {k: {"n": len(v), "median_s": round(statistics.median(v), 2),
                          "total_s": round(sum(v), 1)} for k, v in non.items()},
        "label": dict(per_label),
        "batas_interior": len(batas),
        "batas_tepat_detik": bulat, "batas_tepat_setengah_detik": setengah,
        "puncak_gerak_manifest": {"total": sum(pk), "per_gerak_median": round(statistics.median(rasio), 2),
                                  "per_gerak_min": round(min(rasio), 2),
                                  "per_gerak_max": round(max(rasio), 2)},
        "ujung_dijepit": {c: v for c, v in jepit},
        "galat": galat, "peringatan": peringatan,
    }

    print("klip %d (%s) | baris %d | gerak %d" %
          (ringkas["klip"], "4 gerak: %d, 8 gerak: %d" % (n_mov.get(4, 0), n_mov.get(8, 0)),
           len(semua), len(gerak_rows)))
    print("gerak per seri: %s" % {k: v["gerak"] for k, v in per_seri.items()})
    if jepit:
        print("ujung digeser ke durasi stream: %d klip (median %.3f s, max %.3f s)"
              % (len(jepit), statistics.median([v for _, v in jepit]), max(v for _, v in jepit)))
    print("durasi total %.1f s; gerak %.1f s (%.1f%%)" %
          (total, gerak_total, 100 * gerak_total / total))
    print("panjang gerak: median %d f (%.2f s) p10 %d p90 %d max %d; >48 f: %.1f%%" %
          (int(statistics.median(Lf)), statistics.median(Lf) / FPS,
           sorted(Lf)[len(Lf) // 10], sorted(Lf)[len(Lf) * 9 // 10], max(Lf),
           100 * sum(1 for x in Lf if x > 48) / len(Lf)))
    print("non-gerak: %s" % {k: "%d blok, median %.1f s" % (len(v), statistics.median(v))
                             for k, v in non.items()})
    print("batas interior %d: %.0f%% tepat detik bulat, %.0f%% tepat 0,5 s (acak: 10%%, 20%%)"
          % (len(batas), 100 * bulat / len(batas), 100 * setengah / len(batas)))
    print("puncak_gerak manifest / gerak nyata: median %.2fx (rentang %.2f-%.2f)"
          % (statistics.median(rasio), min(rasio), max(rasio)))

    if galat:
        print("\nGAGAL: %d masalah, batas.csv TIDAK ditulis" % len(galat))
        for g in galat[:20]:
            print("  - " + g)
        return 1
    print("\nbatas.csv: %s" % args.out)
    for w in peringatan:
        print("  catatan: " + w)
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(ringkas, f, indent=1, ensure_ascii=False)
        print("json: %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())