# Hasil Eksperimen LOVO 10 Fold — 40 Klip / 10 Lokasi (27 Nov 2026)

Semua angka dari eksekusi nyata di mesin lokal (CPU), bukan perkiraan.
Metrik: `acc_clip` (seluruh window satu klip dirata-rata jadi SATU prediksi),
peluang tebak 4 kelas seimbang = 0.250.

Data masukan: `~/.hermes/cache/scratch/uji02/full/pose_all.csv` (41.392 baris,
49 kolom) + `uji01b/out_batch/metadata/clips_manifest.csv` (40 klip, 10 lokasi).

## Hasil

| varian | model | early stop | acc_clip | sd | lift |
|---|---|---|---|---|---|
| **P_full** | hidden 32, causal, dropout 0.5 | tanpa val, 40 ep | **0.825** | 0.225 | **3.30x** |
| P_novis0 | sama, blok `body_vis` dinolkan | tanpa val | 0.775 | 0.236 | 3.10x |
| P_mirror | sama + cermin horizontal | tanpa val | 0.750 | 0.237 | 3.00x |
| A_baseline | hidden 96, 2 layer, bidirectional | val = 2 lokasi | 0.600 | 0.200 | 2.40x |
| B_kecil | hidden 32, causal | val = 2 lokasi | 0.550 | 0.218 | 2.20x |

Per fold lengkap: `~/.hermes/cache/scratch/lovo_ablation/*.json`,
`~/.hermes/cache/scratch/lovo_10fold/*.json`.

## Temuan utama: early stopping, bukan kapasitas

A dan P beda **hanya** pada val set. Di A/B `best_epoch` = 1-3 dari 9-11 di
10/10 fold: bobot nyaris inisialisasi yang menang, karena val hanya 2 lokasi
dan val-loss-nya bising. Di P, `best_epoch` = 36-40.

Selisih acc_clip: **0.550 -> 0.825** tanpa mengubah data atau arsitektur
selain mengecilkan model. Ini 2x lipat lebih besar dari efek perubahan
arsitektur apa pun yang diuji.

## Kontrol kejujuran

1. **Uji permutasi label** (5 seed, label diacak DALAM tiap lokasi sehingga
   4 kelas per lokasi dipertahankan dan baseline posisi tetap 1/4):
   null = **0.220 +- 0.053**, asli = 0.825. z = 11.4. Bukan artefak split.
2. **Binomial vs peluang**: P_full 33/40 benar, p = 3.6e-14.
3. **CONFOUND YANG BELUM TERTUTUP**: label mengikuti urutan rekam di
   kesepuluh lokasi (seri1 selalu direkam pertama, seri4 terakhir). Baseline
   "tebak seri = indeks klip dalam fold" = **1.000**. Jadi keunggulan model
   di atas *urutan rekam* belum terbukti, hanya di atas peluang dan label
   acak. Menutup ini butuh rekaman baru dengan urutan seri diacak.

## Yang TIDAK menolong (sudah diuji, p > 0.8 paired)

- Menghapus/menolkan `body_vis` -> 0.775. Dataset02 melaporkan vis hampir tak
  berkontribusi; di 40 klip ini selisihnya **tidak signifikan**.
- Augmentasi cermin horizontal (data 2x) -> 0.750, malah turun. Normalisasi
  bahu sudah membuat model invarian terhadap cermin, jadi data tambahan itu
  redundan dan mengencerkan 40 epoch.

## Belum bisa diuji di mesin ini

- **Mode `stick` / `both`.** `stick_all.csv` dan bobot YOLO `best.pt` TIDAK
  ADA di repo. Jalur ini tetap kandidat berdampak terbesar (tongkat = objek
  drill) tetapi butuh anotasi 40 klip dulu, bukan perubahan kode.
- LOVO penuh saat training (10x biaya; ~7 jam lokal).

## Skrip

| berkas | isi |
|---|---|
| `action-recognition/kaggle/lovo_banding.py` | varian A vs B (config saja) |
| `action-recognition/kaggle/lovo_ablasi.py` | P_full vs P_mirror |
| `action-recognition/kaggle/lovo_ablasi2.py` | P_novis0, P_mirror |
| `action-recognition/kaggle/uji_permutasi_lovo.py` | uji permutasi label |

Semua resumable: hasil per fold ditulis ke JSON, fold yang sudah ada dilewati.

## Catatan teknis yang sempat menyesatkan

`build_sequences(mode="body")` **menolak** data yang bukan 85 kolom
(`ValueError: mode 'body' seharusnya punya 85 kolom, tapi data punya 72`).
Ablasi "buang blok" harus **menol-kan** kolom, bukan membuangnya. `lovo_ablasi.py`
sudah diperbaiki; P_novis (buang kolom) dibatalkan dan diganti P_novis0.


## Tambahan: jalur nyata notebook 06 (split 24/8/8 dari partisi 05b)

LOVO di atas menahan 1 lokasi penuh sebagai val (4 klip). Notebook 06 memakai
val 8 klip (2 per kelas) dari `split_clips(val_frac=.25, test_frac=.25)`. Kedua
jalur diukur di sini, supaya angka 06 tidak ditebak.

Reproduksi `06_apa_adanya` **cocok** dengan `docs/HASIL-RANTAI-LOKAL-10LOKASI.md`:
acc_clip **0.375**, `best_epoch=1`/13, 364.420 parameter.

| varian | best_ep | params | val | acc_clip |
|---|---|---|---|---|
| 06 apa adanya (hidden 96, bi) | 1/13 | 364.420 | ada | **0.375** |
| 06 config kecil (hidden 32, causal) | 1/13 | 15.428 | ada | 0.500 |
| 06 besar **tanpa val** | 60/60 | 364.420 | tidak | 0.625 |
| 06 kecil **tanpa val** | 60/60 | 15.428 | tidak | **0.750** |

**Mengubah config saja TIDAK cukup**: `06_diperbaiki` masih `best_epoch=1`
(0.500). Penyebabnya bukan kapasitas model tetapi **val-loss naik monoton sejak
epoch 1** di kedua config:

```
06_diperbaiki:  ep1 val 1.293 -> ep13 val 2.686   (train 1.348 -> 0.345)
06_apa_adanya:  ep1 val 1.488 -> ep13 val 3.953   (train 1.373 -> 0.092)
```

Early stopping pada `val_loss` karena itu selalu memilih epoch 1. Menghapus val
dari training (bukan dari evaluasi) membuat 60 epoch benar-benar terpakai:
0.375 -> 0.750.

Catatan kejujuran: test hanya 8 klip, jadi 0.750 = 6/8. Satu klip beda = 0.875
atau 0.625. Angka ini indikatif, bukan final.
