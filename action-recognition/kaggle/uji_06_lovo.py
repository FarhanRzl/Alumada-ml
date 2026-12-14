"""Jalankan sel LOOCV/LOVO notebook 06 APA ADANYA terhadap hasil uji 05b.

Dua skenario, masing-masing di proses terpisah (sama seperti Kaggle: satu kernel
per notebook):

  A. meta `subjects` ADA   -> LOVO harus jalan, fold == 7 lokasi
  B. meta `subjects` HILANG -> LOVO harus DILEWATI dengan alasan tercetak,
     bukan menebak lokasi dari nomor seri

Skenario B adalah regresi yang penting: versi sebelumnya mengarang
`loc_{(series-1)//4+1}` sehingga LOVO tetap mencetak 7 angka palsu.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

AR = "/home/farharzl/Alumada/Machine Learning Project/action-recognition"
SRC = "/home/farharzl/.hermes/cache/scratch/uji05b/out"
BASE = "/home/farharzl/.hermes/cache/scratch/uji06"

SKENARIO = {
    "A_meta_ada": True,
    "B_meta_hilang": False,
}

HARNESS = r'''
import json, os, sys
import numpy as np, pandas as pd

OUT_DIR = sys.argv[1]
sys.path.insert(0, "''' + AR + r'''")
from mpstick.dataset import (SequenceConfig, load_sequences, rebuild_clip_samples,
                             build_sequences, split_clips, assert_no_clip_leak,
                             loocv_folds, lovo_folds, loocv_report)
from mpstick.lstm import TrainConfig, train_model, evaluate, pick_device

# --- muat partisi + meta (persis seperti sel 06.1 notebook) ----------------
bags, metas = {}, {}
for part in ("train", "val", "test"):
    p = os.path.join(OUT_DIR, f"seq_body_{part}.npz")
    if os.path.exists(p):
        bags[part], metas[part] = load_sequences(p)

meta = metas.get("train", {})
subject_of = {str(k): str(v) for k, v in (meta.get("subjects") or {}).items()}
print("subjects di meta:", len(subject_of))

# subjek dipasang pada sampel yang direkonstruksi (jalur partisi tersimpan)
smp = rebuild_clip_samples(bags["train"], subject_of=subject_of)
for part in ("val", "test"):
    if part in bags:
        smp += rebuild_clip_samples(bags[part], subject_of=subject_of)

# --- salin sel 06.4b: bagian LOVO saja -------------------------------------
TRAIN_CFG_FULL = TrainConfig(**{**TrainConfig().__dict__})
n_kls = len({s.label_name for s in smp if s.label_name})
peluang = 1.0 / n_kls
print(f"n_kelas={n_kls} peluang={peluang:.3f}")

try:
    v_folds = lovo_folds(smp, None)
except Exception as exc:
    v_folds = []
    print(f"LOVO dilewati: {exc}")

print("n_fold LOVO:", len(v_folds))
print("fold LOVO:", v_folds)
assert len(v_folds) in (0, 7), f"harus 7 atau 0 fold, dapat {len(v_folds)}"
if v_folds:
    # tiap fold: val harus utuh satu lokasi, train tidak memuatnya
    for held in v_folds:
        cfg = SequenceConfig(seq_len=48, stride=8, mode="body", val_frac=0.0,
                             test_frac=0.0, seed=42, lovo_holdout=held)
        sp = split_clips(smp, cfg)
        lok_val = {s.subject for s in sp["val"]}
        lok_tr = {s.subject for s in sp["train"]}
        assert lok_val == {held}, f"{held}: val={lok_val}"
        assert held not in lok_tr, f"{held} bocor ke train"
        tr = build_sequences(sp["train"], cfg)
        va = build_sequences(sp["val"], cfg)
        assert_no_clip_leak(tr, va, "LOVO")
        kelas = sorted({int(v) for v in tr.y if int(v) >= 0})
        assert len(kelas) == 4, f"{held}: train {len(kelas)} kelas"
    print("SEMUA FOLD LOVO SAH: val 1 lokasi, train 4 kelas, 0 kebocoran")
'''


def jalankan(nama, pakai_meta):
    d = os.path.join(BASE, nama)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for part in ("train", "val", "test"):
        for suf in (".npz", ".meta.json"):
            s = os.path.join(SRC, f"seq_body_{part}{suf}")
            if os.path.exists(s):
                shutil.copy(s, os.path.join(d, f"seq_body_{part}{suf}"))
    if not pakai_meta:
        # hapus `subjects` dari setiap meta, seperti meta versi lama
        for part in ("train", "val", "test"):
            p = os.path.join(d, f"seq_body_{part}.meta.json")
            m = json.load(open(p))
            m.pop("subjects", None)
            m.pop("unit_split", None)
            json.dump(m, open(p, "w"), ensure_ascii=False)
    r = subprocess.run([sys.executable, "-c", HARNESS, d],
                       capture_output=True, text=True)
    print(f"\n{'='*70}\nSKENARIO {nama}\n{'='*70}")
    print(r.stdout[-3000:])
    if r.returncode != 0:
        print("STDERR:", r.stderr[-2000:])
    return r.returncode == 0, r.stdout


hasil = {}
for nama, pakai in SKENARIO.items():
    ok, out = jalankan(nama, pakai)
    hasil[nama] = (ok, out)

print("\n" + "=" * 70)
cek = []
def c(n, ok, b=""):
    cek.append((n, ok, b)); print(f"  [{'OK ' if ok else 'GAGAL'}] {n:56s} {b}")

ok_a, out_a = hasil["A_meta_ada"]
c("A: LOVO jalan 7 fold", ok_a and "n_fold LOVO: 7" in out_a,
  "7 fold" if "n_fold LOVO: 7" in out_a else "TIDAK")
c("A: semua fold sah", "SEMUA FOLD LOVO SAH" in out_a)

ok_b, out_b = hasil["B_meta_hilang"]
c("B: LOVO dilewati (bukan ditebak)", ok_b and "n_fold LOVO: 0" in out_b,
  "0 fold" if "n_fold LOVO: 0" in out_b else "TIDAK")
c("B: alasan tercetak", "tidak punya `subject`" in out_b or "LOVO dilewati" in out_b)
c("B: TIDAK ada lokasi karangan", "loc_" not in out_b)

bad = [x for x in cek if not x[1]]
print(f"\n{len(cek)-len(bad)}/{len(cek)} cek lulus")
sys.exit(1 if bad else 0)
