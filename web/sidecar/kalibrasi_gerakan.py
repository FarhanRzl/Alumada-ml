#!/usr/bin/env python3
"""Kalibrasi ambang share deklarasi untuk model GERAKAN 16 kelas.

Sumber angka: `evaluasi` tersimpan di `model/lstm_body.json` -- `pred_per_clip`
per bagian (val/test) berisi label prediksi tiap klip GERAKAN. Klip digabung
kembali per BERKAS video memakai `clips_manifest.csv`, lalu durasi segmennya
dijumlahkan per SERI. Itu yang sebanding dengan `declaration.share_declared`
di Go (lihat `SharePerSeri`): durasi, bukan jumlah klip.

KENAPA PER BERKAS, BUKAN PER KLIP: deklarasi pengguna menyebut seri untuk satu
unggahan, bukan untuk satu gerakan. Mengukur share per klip akan menjawab
pertanyaan yang tidak pernah ditanyakan pengguna, dan pada klip yang hanya
memuat satu gerakan share-nya SELALU 1.0 -- tidak informatif.

Truth seri berkas = akhiran `_seriN` pada NAMA VIDEO, bukan kolom
`video_series` di manifest. Kolom itu menyimpan seri SEGMEN (nomor urut
potongan), bukan seri berkas -- pernah salah dibaca dan menghasilkan 0%
padahal modelnya benar.

Pemakaian:
    ../../.venv/bin/python kalibrasi_gerakan.py
    ../../.venv/bin/python kalibrasi_gerakan.py --json hasil.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))          # web/sidecar
WEB = os.path.dirname(HERE)
ROOT = os.path.dirname(WEB)
SCRATCH = os.path.expanduser("~/.hermes/cache/scratch/uji_pipeline")
EVAL = os.path.join(HERE, "model", "lstm_body_gerakan.json")
MANIFEST = os.path.join(SCRATCH, "output_batch", "metadata", "clips_manifest.csv")


def seri_dari_label(label: str) -> str:
    """`s2_g3` -> `seri2`; label non-gerakan -> ''."""
    if len(label) >= 4 and label[0] == "s" and label[1] in "1234" and label[2:4] == "_g":
        return "seri" + label[1]
    return ""


def agregat(eval_json: dict, by_clip: dict[str, dict], bagian: str) -> dict[str, dict[str, float]]:
    per_video: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for klip, d in (eval_json.get(bagian) or {}).get("pred_per_clip", {}).items():
        r = by_clip.get(klip + ".mp4")
        if not r:
            continue
        s = seri_dari_label(d["pred_name"])
        if s:
            per_video[r["video"]][s] += float(r["actual_seconds"])
    out = {}
    for video, per in per_video.items():
        tot = sum(per.values())
        if tot > 0:
            out[video] = {k: v / tot for k, v in per.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--bagian", default="val+test",
                    choices=["val", "test", "val+test", "train", "semua"])
    a = ap.parse_args()

    for p in (EVAL, MANIFEST):
        if not os.path.isfile(p):
            print(f"FATAL: tidak ada {p}\n"
                  "Jalankan pipeline penuh dulu (implementation/09-kaggle/uji_lokal_pipeline.py).")
            return 2
    ev = json.load(open(EVAL))
    by_clip = {r["clip"]: r for r in csv.DictReader(open(MANIFEST))}

    bagian = {"val": ["eval_val"], "test": ["eval_test"],
              "val+test": ["eval_val", "eval_test"], "train": ["eval_train"],
              "semua": ["eval_train", "eval_val", "eval_test"]}[a.bagian]
    agg: dict[str, dict[str, float]] = {}
    for b in bagian:
        agg.update(agregat(ev, by_clip, b))

    benar, salah, baris = [], [], []
    salah_lolos = []
    for video in sorted(agg):
        sh = agg[video]
        truth = "seri" + video.rsplit("_seri", 1)[-1]
        pred = max(sh, key=sh.get)
        share_truth = sh.get(truth, 0.0)
        (benar if pred == truth else salah).append(share_truth)
        for k in range(1, 5):
            cand = f"seri{k}"
            if cand != truth and sh.get(cand, 0.0) >= 0.40:
                salah_lolos.append((round(sh[cand], 3), video, cand, truth))
        baris.append({"video": video, "truth": truth, "pred": pred,
                      "benar": pred == truth,
                      "share_truth": round(share_truth, 4),
                      "share_pred": round(sh[pred], 4)})

    n = len(baris)
    if n == 0:
        print("FATAL: tidak ada berkas yang bisa diagregasi")
        return 1
    print(f"bagian {a.bagian}: {n} berkas")
    print(f"seri dominan benar: {len(benar)}/{n} = {len(benar)/n:.0%}")
    print(f"share seri BENAR : n={len(benar)} min {min(benar):.3f} "
          f"median {st.median(benar):.3f}")
    if salah:
        print(f"share seri SALAH : n={len(salah)} max {max(salah):.3f} "
              f"median {st.median(salah):.3f}")
        print(f"irisan: {max(salah):.3f} (salah) vs {min(benar):.3f} (benar) "
              f"-> {min(benar) - max(salah):+.3f}")
    else:
        print("share seri SALAH : tidak ada (semua berkas terprediksi benar)")

    # Deklarasi SALAH yang akan disebut 'ambiguous' pada berbagai ambang:
    # inilah satu-satunya hal yang benar-benar diatur ambang.
    semua_salah = []
    for video in sorted(agg):
        truth = "seri" + video.rsplit("_seri", 1)[-1]
        for k in range(1, 5):
            cand = f"seri{k}"
            if cand != truth:
                semua_salah.append(agg[video].get(cand, 0.0))
    print(f"\nalternatif deklarasi SALAH: {len(semua_salah)}")
    for th in (0.40, 0.45, 0.48, 0.50):
        na = sum(1 for s in semua_salah if s >= th)
        print(f"  ambang {th:.2f}: disebut ambiguous {na}/{len(semua_salah)} = {na/len(semua_salah):.1%}")
    if salah_lolos:
        print("\ncontoh deklarasi salah yang >= 0.40:")
        for s, v, c, t in sorted(salah_lolos, reverse=True)[:5]:
            print(f"  {v:22} deklarasi {c} (truth {t}) share {s:.3f}")

    if a.json:
        json.dump({"bagian": a.bagian, "n_berkas": n,
                   "seri_dominan_benar": len(benar),
                   "share_benar": {"min": round(min(benar), 4),
                                   "median": round(st.median(benar), 4)},
                   "share_salah": ({"max": round(max(salah), 4),
                                    "median": round(st.median(salah), 4)} if salah else None),
                   "baris": baris}, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())