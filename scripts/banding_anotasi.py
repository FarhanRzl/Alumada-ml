#!/usr/bin/env python3
"""Bandingkan anotasi batas MANUSIA vs acuan (draf AI / anotator lain).

YANG DIUKUR, DAN KENAPA BUKAN HANYA "MEDIAN SELISIH":
  Median |delta| hanya dihitung pada batas yang BERHASIL DIPASANGKAN. Kalau
  anotator menandai 50 batas dan acuan punya 11, memilih 11 pasangan terdekat
  lalu melaporkan "median 4 frame" menyembunyikan 39 batas yang tidak punya
  pasangan. Karena itu laporan selalu memuat:
    - pasangan (matched) + statistik |delta|
    - batas DICOBA tanpa pasangan (kelebihan)
    - batas ACUAN tanpa pasangan (kekurangan)
    - presisi/recall pada toleransi tertentu, bukan hanya median

PEMASANGAN: satu-satu, greedy dari selisih terkecil, ambang `--tol`. Batas
yang lebih jauh dari toleransi TIDAK dipasangkan -- memaksakan pasangan
terjauh akan membuat angka terlihat lebih baik dari kenyataan.

SATUAN: frame (30 fps), karena toleransi di dokumen dinyatakan dalam frame:
  - 14 f ~ 0,47 s = toleransi sebenarnya pada gerakan median 81 f
  -  3 f ~ 0,10 s = grid anotasi
Frame, bukan detik, supaya bisa dibandingkan langsung dengan F1@14f.

Pemakaian:
    python scripts/banding_anotasi.py --dicoba segment_out/anotasi_mandiri/D01_seri1.csv
    python scripts/banding_anotasi.py --dicoba a.csv b.csv --json hasil.json
    python scripts/banding_anotasi.py --dicoba a.csv --acuan segment_out/batas.csv --tol 14
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 30.0


def baca(path: str, clip_paksa: str = "") -> dict[str, list[dict]]:
    """Baca CSV batas -> {clip: [segmen]} terurut, dengan index diisi ulang.

    Menerima dua bentuk kolom:
      - anotasi mandiri : mulai_s,selesai_s,label,keyakinan
      - batas.csv resmi : clip,index,mulai_s,selesai_s,label,asesor,keyakinan
    Kolom `clip` opsional: kalau tidak ada (dan `clip_paksa` kosong), nama
    berkas dipakai sebagai clip.
    """
    if not os.path.isfile(path):
        sys.exit(f"berkas tidak ada: {path}")
    bawaan = clip_paksa or os.path.splitext(os.path.basename(path))[0]
    out: dict[str, list[dict]] = {}
    with open(path, newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            clip = (r.get("clip") or bawaan).strip()
            try:
                s = float(r.get("mulai_s") or 0)
                e = float(r.get("selesai_s") or 0)
            except ValueError:
                continue
            if e <= s:
                continue
            out.setdefault(clip, []).append({
                "mulai_s": s, "selesai_s": e,
                "label": (r.get("label") or "").strip(),
                "keyakinan": (r.get("keyakinan") or "").strip(),
                "asesor": (r.get("asesor") or "").strip(),
            })
    for clip in out:
        out[clip].sort(key=lambda m: m["mulai_s"])
        for i, m in enumerate(out[clip], start=1):
            m["index"] = i
    return out


def batas(seg: list[dict], durasi: float) -> list[float]:
    """Titik batas internal (tanpa 0 dan tanpa ujung klip).

    Ujung klip selalu 0 dan durasi pada anotasi yang benar, jadi menyertakannya
    hanya menambah "pasangan" palsu yang selalu sepakat.
    """
    b = [m["mulai_s"] for m in seg[1:]]
    return [x for x in b if 0 < x < durasi]


def pasangkan(a: list[float], b: list[float], tol: float) -> tuple[list[tuple[float, float, float]], list[float], list[float]]:
    """Greedy one-to-one. Kembalikan (pasangan, sisa_a, sisa_b)."""
    kandidat = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            d = abs(x - y)
            if d <= tol:
                kandidat.append((d, i, j))
    kandidat.sort()
    pakai_a, pakai_b = set(), set()
    hasil = []
    for d, i, j in kandidat:
        if i in pakai_a or j in pakai_b:
            continue
        pakai_a.add(i)
        pakai_b.add(j)
        hasil.append((a[i], b[j], d))
    sisa_a = [x for i, x in enumerate(a) if i not in pakai_a]
    sisa_b = [y for j, y in enumerate(b) if j not in pakai_b]
    return hasil, sisa_a, sisa_b


def label_pada(seg: list[dict], t: float) -> str:
    for m in seg:
        if m["mulai_s"] <= t < m["selesai_s"]:
            return m["label"]
    return ""


def banding_clip(coba: list[dict], acuan: list[dict], tol_f: int) -> dict:
    durasi = max(coba[-1]["selesai_s"], acuan[-1]["selesai_s"])
    tol = tol_f / FPS
    ba, bb = batas(coba, durasi), batas(acuan, durasi)
    pas, sisa_a, sisa_b = pasangkan(ba, bb, tol)

    delta_f = [d * FPS for _, _, d in pas]
    # Label dibandingkan pada segmen yang MEMUAT batas terpasang, di sisi
    # masing-masing. Batas yang sepakat tetapi labelnya berbeda tetap masalah.
    label_cocok = 0
    for x, y, _ in pas:
        la = label_pada(coba, x + 1e-6)
        lb = label_pada(acuan, y + 1e-6)
        if la and lb and la == lb:
            label_cocok += 1

    # Presisi/recall pada toleransi, memakai definisi yang sama dengan F1:
    # TP = batas berpasangan, FP = batas coba tanpa pasangan, FN = batas acuan
    # tanpa pasangan.
    tp = len(pas)
    fp = len(sisa_a)
    fn = len(sisa_b)
    presisi = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * presisi * recall / (presisi + recall) if presisi + recall else 0.0

    return {
        "clip": "",
        "n_batas_coba": len(ba),
        "n_batas_acuan": len(bb),
        "n_pasangan": tp,
        "kelebihan_coba": len(sisa_a),
        "kekurangan_acuan": len(sisa_b),
        "delta_f": {
            "median": round(st.median(delta_f), 1) if delta_f else None,
            "p90": round(sorted(delta_f)[max(0, int(0.9 * len(delta_f)) - 1)], 1) if delta_f else None,
            "maks": round(max(delta_f), 1) if delta_f else None,
        },
        "dalam_3f": round(sum(1 for d in delta_f if d <= 3) / len(delta_f), 3) if delta_f else None,
        "dalam_14f": round(sum(1 for d in delta_f if d <= 14) / len(delta_f), 3) if delta_f else None,
        "label_cocok": f"{label_cocok}/{tp}" if tp else "0/0",
        "presisi": round(presisi, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "sisa_coba_s": [round(x, 3) for x in sisa_a][:12],
        "sisa_acuan_s": [round(x, 3) for x in sisa_b][:12],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicoba", nargs="+", required=True,
                    help="satu/lebih CSV anotasi manusia (per klip atau gabungan)")
    ap.add_argument("--acuan", default=os.path.join(PROJ, "segment_out", "batas.csv"),
                    help="CSV acuan (default batas.csv draf AI)")
    ap.add_argument("--tol", type=int, default=14,
                    help="toleransi pemasangan dalam frame (default 14 = 0,47 s)")
    ap.add_argument("--clip", default="",
                    help="paksa nama klip untuk berkas tanpa kolom `clip` "
                         "(mis. anotasi satu klip yang namanya bukan nama klip)")
    ap.add_argument("--json", default="",
                    help="tulis hasil lengkap ke berkas JSON")
    a = ap.parse_args(argv)

    acuan = baca(a.acuan)

    semua: list[dict] = []
    for path in a.dicoba:
        dicoba = baca(path, a.clip)
        print(f"\n=== {os.path.relpath(path, PROJ)} ===")
        for clip, seg_c in sorted(dicoba.items()):
            if clip not in acuan:
                print(f"  {clip}: tidak ada di acuan, dilewati")
                continue
            r = banding_clip(seg_c, acuan[clip], a.tol)
            r["clip"] = clip
            semua.append(r)
            d = r["delta_f"]
            print(f"  {clip:14s} batas coba {r['n_batas_coba']:3d} | acuan {r['n_batas_acuan']:3d} "
                  f"| pasangan {r['n_pasangan']:3d} (lebih {r['kelebihan_coba']}, kurang {r['kekurangan_acuan']}) "
                  f"| median {str(d['median']):>5s} f | <=14f {str(r['dalam_14f']):>5s} "
                  f"| label {r['label_cocok']} | F1 {r['f1']:.2f}")

    if not semua:
        print("\ntidak ada klip yang bisa dibandingkan")
        return 1

    print("\n=== RINGKASAN ===")
    tot_tp = sum(r["n_pasangan"] for r in semua)
    tot_fp = sum(r["kelebihan_coba"] for r in semua)
    tot_fn = sum(r["kekurangan_acuan"] for r in semua)
    pres = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 1.0
    rec = tot_tp / (tot_tp + tot_fn) if tot_tp + tot_fn else 1.0
    f1 = 2 * pres * rec / (pres + rec) if pres + rec else 0.0
    med = [r["delta_f"]["median"] for r in semua if r["delta_f"]["median"] is not None]
    d14 = [r["dalam_14f"] for r in semua if r["dalam_14f"] is not None]

    print(f"  klip dibandingkan      : {len(semua)}")
    print(f"  pasangan / lebih / kurang: {tot_tp} / {tot_fp} / {tot_fn}")
    print(f"  median |delta| semua klip: {st.median(med):.1f} f (per klip {min(med):.1f}-{max(med):.1f})" if med else "  median: -")
    print(f"  <= 14 f (per klip)     : {min(d14):.2f}-{max(d14):.2f}, rata-rata {st.mean(d14):.2f}" if d14 else "  <=14f: -")
    print(f"  presisi / recall / F1  : {pres:.3f} / {rec:.3f} / {f1:.3f}")

    print("\n  GERBANG (dari KEBUTUHAN-SEGMENTASI F0): >=80% batas sepakat +-14 f")
    if d14 and st.mean(d14) >= 0.80:
        print(f"  LULUS: rata-rata {st.mean(d14):.0%} batas sepakat dalam +-{a.tol} f")
    else:
        print(f"  GAGAL: rata-rata {st.mean(d14):.0%} < 80%" if d14 else "  GAGAL: tidak ada pasangan")
        print("  Artinya definisi 'satu gerakan' Anda BELUM sejalan dengan acuan.")
        print("  Jangan verifikasi 68 klip dulu -- baca sisa_coba_s/sisa_acuan_s di JSON")
        print("  untuk melihat di mana dua anotasi berbeda pendapat.")

    if not med:
        acuan_kosong = all(r["n_batas_acuan"] == 0 for r in semua)
        if acuan_kosong:
            print("\n  CATATAN: acuan tidak punya batas internal. Kalau klip hanya memuat")
            print("  SATU gerakan, ini wajar -- tidak ada yang bisa dibandingkan.")
        else:
            print(f"\n  CATATAN: acuan punya {tot_fn} batas internal tetapi tidak satu pun")
            print("  berpasangan. Itu BUKAN 'klip hanya satu gerakan' -- ini perbedaan")
            print("  definisi yang nyata, dan gerbang F0 belum lolos.")

    if a.json:
        with open(a.json, "w") as f:
            json.dump({"tol_f": a.tol, "fps": FPS,
                       "ringkasan": {"n_klip": len(semua), "tp": tot_tp, "fp": tot_fp,
                                     "fn": tot_fn, "presisi": round(pres, 3),
                                     "recall": round(rec, 3), "f1": round(f1, 3),
                                     "median_delta_f": round(st.median(med), 1) if med else None},
                       "per_klip": semua}, f, indent=2)
        print(f"\n  JSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
