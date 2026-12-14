"""Test LOVO (leave-one-LOKASI-out) + peluang tebak pada laporan LOOCV.

Dua hal yang dikunci di sini, keduanya bisa salah tanpa satu pun error:

1. `lovo_holdout` yang cocok ke `clip` (bukan `subject`) tetap "jalan" dan
   menghasilkan fold yang terlihat sah — hanya saja ia menahan satu klip dari
   lokasi yang sama dengan 3 klip lain di train, jadi angkanya mengukur hafalan
   ruangan. Diuji dengan memastikan SELURUH klip satu lokasi pindah ke val.

2. `loocv_report` dengan peluang 0.5 tetap membuat skema 4 kelas salah dibaca:
   0.30 dilaporkan sebagai "di bawah tebak acak" padahal 1.2x peluang, dan 0.75
   (hasil LOVO nyata di docs/HASIL-DATASET02-4KELAS.md) hanya dapat
   "INDIKATIF" padahal 3x peluang.

Jalankan: python tests/test_lovo.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
from mpstick.dataset import (  # noqa: E402
    ClipSample, SequenceConfig, loocv_report, lovo_folds, split_clips,
)
from mpstick import schema  # noqa: E402

DIM = schema.mode_width("body")   # 85: build_sequences memeriksa ini secara ketat

HASIL = []


def cek(nama, ok, bukti=""):
    HASIL.append((nama, ok, bukti))
    print(f"  [{'OK ' if ok else 'GAGAL'}] {nama:60s} {bukti}")


def buat_28():
    """Tiru dataset02: 7 lokasi x 4 seri, satu kelas = satu seri."""
    out = []
    n = 0
    for lok in range(1, 8):
        for seri in range(1, 5):
            n += 1
            out.append(ClipSample(
                clip=f"series_{n:02d}", series=n, fps=30.0,
                X=np.zeros((4, DIM), dtype=np.float32),
                label=seri - 1, label_name=f"seri{seri}",
                subject=f"Drill tongkat {lok}",
            ))
    return out


print("=== LOVO: tahan LOKASI, bukan klip ===")
smp = buat_28()
fold = lovo_folds(smp)
cek("7 lokasi -> 7 fold", len(fold) == 7, str(fold))
cek("urutan deterministik", fold == sorted(fold), str(fold[:3]))

cfg = SequenceConfig(val_frac=0.25, test_frac=0.25, seed=42,
                     lovo_holdout="Drill tongkat 3")
sp = split_clips(smp, cfg)
klip_val = {s.clip for s in sp["val"]}
klip_tr = {s.clip for s in sp["train"]}
subj_val = {s.subject for s in sp["val"]}
subj_tr = {s.subject for s in sp["train"]}

cek("val = SEMUA klip lokasi yang ditahan utuh (4)", len(klip_val) == 4, sorted(klip_val))
cek("val hanya berisi satu lokasi", subj_val == {"Drill tongkat 3"}, str(subj_val))
cek("lokasi itu tidak muncul di train", "Drill tongkat 3" not in subj_tr, str(sorted(subj_tr)))
cek("train = 24 klip", len(klip_tr) == 24, str(len(klip_tr)))
cek("test dikosongkan", len(sp["test"]) == 0, str(len(sp["test"])))
cek("0 kebocoran klip", not (klip_val & klip_tr), str(sorted(klip_val & klip_tr)))

# Stratifikasi TIDAK boleh menambah klip ke val. Kalau lovo ditaruh setelah
# stratifier, val akan mendapat tambahan dari lokasi lain.
cek("total klip val + train = 28", len(klip_val | klip_tr) == 28,
    f"{len(klip_val)} + {len(klip_tr)}")

print("\n=== LOVO: kesalahan pemanggil harus berhenti, bukan diam ===")
try:
    split_clips([ClipSample(clip=f"c{i}", series=i, fps=30.0,
                            X=np.zeros((4, DIM), dtype=np.float32),
                            label=0, label_name="a") for i in range(4)],
                SequenceConfig(lovo_holdout="Drill tongkat 3"))
    cek("tanpa subject -> ValueError", False, "tidak ada exception")
except ValueError as exc:
    cek("tanpa subject -> ValueError", True, str(exc)[:60])

try:
    lovo_folds([ClipSample(clip="a", series=1, fps=30.0, X=np.zeros((2, DIM), np.float32),
                           label_name="x"),
                ClipSample(clip="b", series=2, fps=30.0, X=np.zeros((2, DIM), np.float32),
                           label_name="x", subject="L1")])
    cek("lovo_folds: klip tanpa subjek ditolak", False, "tidak ada exception")
except ValueError as exc:
    cek("lovo_folds: klip tanpa subjek ditolak", True, str(exc)[:60])

print("\n=== loocv_report: peluang tebak mengikuti jumlah kelas ===")
def fold_row(held, acc, asli="seri1"):
    return {"held": held, "acc_window": acc, "acc_clip": acc, "benar": acc >= 0.5,
            "asli": asli}

# 4 kelas, model di 0.75 = lift 3x -> harus LAYAK (>= 1.8 * 0.25 = 0.45)
r4 = loocv_report([fold_row(f"L{i}", 0.75, f"seri{(i % 4) + 1}") for i in range(7)],
                  n_classes=4)
cek("4 kelas: peluang 0.250", r4["peluang_tebak"] == 0.25, str(r4["peluang_tebak"]))
cek("4 kelas: lift 3.0x", r4["lift_vs_peluang"] == 3.0, str(r4["lift_vs_peluang"]))
cek("4 kelas: mean 0.75 -> LAYAK", r4["verdict"].startswith("LAYAK"), r4["verdict"])

# 0.30 pada 4 kelas = 1.2x peluang. Bukan "di bawah tebak acak", juga bukan layak.
r4b = loocv_report([fold_row(f"L{i}", 0.30, f"seri{(i % 4) + 1}") for i in range(7)],
                   n_classes=4)
cek("4 kelas: mean 0.30 di atas peluang (1.2x)",
    r4b["lift_vs_peluang"] == 1.2, str(r4b["lift_vs_peluang"]))
cek("4 kelas: mean 0.30 -> TIDAK BERMAKNA", "TIDAK BERMAKNA" in r4b["verdict"],
    r4b["verdict"])
cek("4 kelas: di_bawah_tebak_acak = 7*0.25", r4b["di_bawah_tebak_acak"] == 1.75,
    str(r4b["di_bawah_tebak_acak"]))

# 2 kelas: ambang harus tetap persis 0.90 / 0.75 seperti versi lama.
r2 = loocv_report([fold_row(f"c{i}", 0.90) for i in range(6)], n_classes=2)
cek("2 kelas: peluang 0.5 (perilaku lama)", r2["peluang_tebak"] == 0.5,
    str(r2["peluang_tebak"]))
cek("2 kelas: 0.90 -> LAYAK", r2["verdict"].startswith("LAYAK"), r2["verdict"])
r2b = loocv_report([fold_row(f"c{i}", 0.80) for i in range(6)], n_classes=2)
cek("2 kelas: 0.80 -> INDIKATIF (ambang lama 0.75)",
    r2b["verdict"].startswith("INDIKATIF"), r2b["verdict"])
r2c = loocv_report([fold_row(f"c{i}", 0.70) for i in range(6)], n_classes=2)
cek("2 kelas: 0.70 -> TIDAK BERMAKNA", "TIDAK BERMAKNA" in r2c["verdict"], r2c["verdict"])

# Tanpa n_classes: kelas diturunkan dari label yang muncul, bukan ditebak 2.
r_auto = loocv_report([fold_row(f"L{i}", 0.50, f"seri{(i % 4) + 1}") for i in range(8)])
cek("tanpa n_classes: k diturunkan dari label = 4", r_auto["n_kelas"] == 4,
    f"n_kelas={r_auto['n_kelas']} peluang={r_auto['peluang_tebak']}")

print("\n=== rebuild_clip_samples membawa subject (LOVO dari partisi tersimpan) ===")
from mpstick.dataset import build_sequences, rebuild_clip_samples  # noqa: E402

tr = build_sequences([s for s in smp if s.subject != "Drill tongkat 3"],
                     SequenceConfig(seq_len=8, stride=4, mode="body"))
smp2 = rebuild_clip_samples(tr, subject_of={s.clip: s.subject for s in smp})
cek("subject ikut pulih", all(s.subject is not None for s in smp2),
    str(sorted({s.subject for s in smp2})[:2]))
cek("lovo_folds jalan dari hasil rebuild", len(lovo_folds(smp2)) == 6,
    str(len(lovo_folds(smp2))))

print()
gagal = [h for h in HASIL if not h[1]]
print(f"{len(HASIL) - len(gagal)}/{len(HASIL)} cek lulus")
if gagal:
    print("GAGAL:", [h[0] for h in gagal])
    sys.exit(1)
print("SEMUA LULUS")
