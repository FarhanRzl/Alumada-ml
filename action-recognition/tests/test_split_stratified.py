"""Test regresi: stratifikasi split + held-out wajib ada.

Dua bug nyata yang ditemukan lewat simulasi 40 seed, keduanya SENYAP:

1. `split_clips` mengacak grup secara global tanpa melihat label. Dengan 8 klip
   dua kelas, 40% seed menaruh semua klip satu kelas di val/test sehingga kelas
   itu lenyap dari train (eff=0). Model "belajar" dari satu kelas saja.
2. `int(round(n * frac))` pada 2 grup per kelas menghasilkan 0 dan 0
   (banker's rounding) -> val DAN test kosong, semua klip masuk train.
   Akurasi 1.0 dari hafalan, tanpa satu pun peringatan.

Keduanya tidak akan terlihat dari satu kali jalan; hanya lewat banyak seed.
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
from mpstick.dataset import ClipSample, SequenceConfig, split_clips  # noqa: E402

HASIL = []


def cek(nama, ok, bukti=""):
    HASIL.append((nama, ok, bukti))
    print(f"  [{'OK ' if ok else 'GAGAL'}] {nama:56s} {bukti}")


def buat(n_klip, kelas_per_klip=None):
    """n_klip klip, kelas seimbang kalau kelas_per_klip None."""
    out = []
    for i in range(n_klip):
        if kelas_per_klip is None:
            nama = "penangkis" if i % 2 == 0 else "pemukul"
        else:
            nama = kelas_per_klip[i]
        out.append(ClipSample(clip=f"series_{i+1:02d}", series=i + 1, fps=30.0,
                              X=np.zeros((4, 4), dtype=np.float32),
                              label=0 if nama == "penangkis" else 1,
                              label_name=nama))
    return out


def partisi(samples, seed, val=0.25, test=0.25):
    cfg = SequenceConfig(val_frac=val, test_frac=test, seed=seed)
    sp = split_clips(samples, cfg)
    return ({p: {s.clip for s in sp[p]} for p in ("train", "val", "test")}, sp)


print("=" * 78)
print("1. STRATIFIKASI: kedua kelas harus ada di train, di SEMUA seed")
print("=" * 78)
buruk = []
for seed in range(60):
    pt, _ = partisi(buat(8), seed)
    kelas_train = {s.label_name for s in []}  # placeholder
    # hitung kelas dari klip di train
    lab = {f"series_{i+1:02d}": ("penangkis" if i % 2 == 0 else "pemukul")
           for i in range(8)}
    ada = {lab[c] for c in pt["train"]}
    if ada != {"penangkis", "pemukul"}:
        buruk.append((seed, sorted(pt["train"])))
cek("8 klip: kedua kelas hadir di train (60 seed)", not buruk,
    f"gagal di {len(buruk)} seed" if buruk else "60/60 OK")

print()
print("=" * 78)
print("2. HELD-OUT: val DAN test harus tidak kosong")
print("=" * 78)
kosong = []
for seed in range(60):
    pt, _ = partisi(buat(8), seed)
    if not pt["val"] or not pt["test"]:
        kosong.append((seed, len(pt["val"]), len(pt["test"])))
cek("8 klip: val dan test tidak kosong (60 seed)", not kosong,
    f"gagal di {len(kosong)} seed" if kosong else "60/60 OK")

# 4 klip: satu klip per kelas -> secara jujur TIDAK BISA punya train+val+test
pt4, _ = partisi(buat(4), 0)
cek("4 klip: tidak memaksa val&test terisi sekaligus dengan train penuh",
    len(pt4["train"]) > 0 and (len(pt4["val"]) == 0 or len(pt4["test"]) == 0),
    f"train={len(pt4['train'])} val={len(pt4['val'])} test={len(pt4['test'])}")

print()
print("=" * 78)
print("3. TANPA KEBOCORAN: satu klip hanya di satu partisi")
print("=" * 78)
bocor = []
for seed in range(40):
    pt, _ = partisi(buat(20), seed)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if pt[a] & pt[b]:
            bocor.append((seed, a, b, sorted(pt[a] & pt[b])))
cek("20 klip: tidak ada klip di dua partisi (40 seed)", not bocor,
    f"{len(bocor)} kebocoran" if bocor else "40/40 OK")

print()
print("=" * 78)
print("4. SARANA: setiap klip masuk tepat satu partisi")
print("=" * 78)
hilang = []
for seed in range(40):
    pt, _ = partisi(buat(17), seed)   # jumlah ganjil = kasus sulit
    semua = set().union(*pt.values())
    if len(semua) != 17:
        hilang.append((seed, 17 - len(semua)))
cek("17 klip (ganjil): semua terpakai (40 seed)", not hilang,
    f"{len(hilang)} seed kehilangan klip" if hilang else "40/40 OK")

print()
print("=" * 78)
print("5. TANPA LABEL: perilaku lama dipertahankan")
print("=" * 78)
tanpa = [ClipSample(clip=f"c{i:02d}", series=i, fps=30.0,
                    X=np.zeros((4, 4), dtype=np.float32)) for i in range(10)]
pt, _ = partisi(tanpa, 0)
jumlah = sum(len(v) for v in pt.values())
cek("10 klip tanpa label: tetap terbagi semua", jumlah == 10,
    f"total {jumlah}/10")

print()
print("=" * 78)
print("6. KELAS TIDAK SEIMBANG: minoritas tetap masuk train")
print("=" * 78)
lab = ["pemukul"] * 12 + ["penangkis"] * 4      # 3:1
timpang = []
for seed in range(40):
    pt, _ = partisi(buat(16, lab), seed)
    ada = {lab[int(c.split("_")[1]) - 1] for c in pt["train"]}
    if "penangkis" not in ada:
        timpang.append(seed)
cek("12 pemukul + 4 penangkis: penangkis hadir di train (40 seed)",
    not timpang, f"gagal di {len(timpang)} seed" if timpang else "40/40 OK")

print()
print("=" * 78)
print("7. SUBJECT: grup per subjek tidak dipecah")
print("=" * 78)
s = []
for subj in ("orangA", "orangB", "orangC", "orangD"):
    for seri in range(1, 3):
        s.append(ClipSample(clip=f"{subj}_s{seri}", series=seri, fps=30.0,
                            X=np.zeros((4, 4), dtype=np.float32),
                            label=0 if subj in ("orangA", "orangC") else 1,
                            label_name=("penangkis" if subj in ("orangA", "orangC")
                                        else "pemukul"),
                            subject=subj))
pecah = []
for seed in range(20):
    pt, _ = partisi(s, seed)
    for subj in ("orangA", "orangB", "orangC", "orangD"):
        tempat = {p for p, ks in pt.items() if any(k.startswith(subj) for k in ks)}
        if len(tempat) > 1:
            pecah.append((seed, subj, tempat))
cek("subjek tidak dipecah antar partisi (20 seed)", not pecah,
    f"{len(pecah)} pelanggaran" if pecah else "20/20 OK")

gagal = sum(1 for _, ok, _ in HASIL if not ok)
print()
print("=" * 78)
print(f"LULUS {len(HASIL)-gagal} | GAGAL {gagal}")
print("=" * 78)
sys.exit(1 if gagal else 0)
