# Hasil Rantai Lokal 40 Klip / 10 Lokasi (26 Nov)

Semua angka di sini keluar dari eksekusi nyata di mesin lokal, bukan perkiraan.
Tujuannya satu: membuktikan jalur Kaggle (01b → 02 → 05b → 06) berjalan pada
data baru **sebelum** diunggah, dan supaya keburukan hasilnya terbaca sekarang,
bukan setelah kuota Kaggle terpakai.

## Ringkasan

| Tahap | Hasil | Bukti |
|---|---|---|
| 01b potong klip | **LULUS** | 40 klip, 40 segmen, 10 lokasi, drift maks 0.0161s, 0 rotasi, `batch_clips.zip` 735.9 MB |
| 02 ekstraksi pose | **LULUS** | `pose_all.csv` 41392 baris × 49 kolom, detection rata-rata 0.995 (min 0.925), 0 klip hilang |
| 05b window + split | **LULUS** | 2506/1333/1157 window; LOVO: train 6 lokasi, val 2, test 2 — **irisan kosong** |
| 06 training body | **LULUS (teknis) / GAGAL (ilmiah)** | acc test **0.322** vs peluang tebak 0.25; train acc 0.96 |

Tiga tahap pertama bersih. Tahap keempat melaporkan dirinya sukses secara
teknis — model tersimpan, `lstm_report.json` ditulis — tetapi angkanya buruk.
Dua hal itu harus dibaca terpisah.

## Angka training yang sebenarnya

`TrainConfig` default: hidden 96, 2 layer, dropout 0.3, bidirectional, lr 3e-3,
60 epoch, patience 12, `class_weight=True`.

| epoch | train loss | train acc | val loss | val acc |
|---|---|---|---|---|
| 1 | 1.377 | 0.385 | 1.418 | 0.400 |
| 3 | 0.728 | 0.687 | 1.679 | 0.470 |
| 5 | 0.441 | 0.829 | 1.918 | 0.503 |
| 8 | 0.231 | 0.907 | 3.101 | 0.519 |
| 13 | 0.109 | 0.961 | 3.342 | 0.536 |

**Ini overfit klasik, bukan kebetulan**: val loss naik monoton setelah epoch 1
sementara train loss turun ke 0.109. Rentang train/val akhir 0.96 vs 0.54.

| evaluasi | n | acc window | acc klip |
|---|---|---|---|
| train | 2506 | 0.506 | 0.667 |
| val | 1333 | 0.400 | 0.625 |
| **test** | 1157 | **0.322** | 0.375 |

Peluang tebak 4 kelas seimbang = 0.250. **Selisih test di atas tebakan cuma
0.072**, dan acc klip test 0.375 = 3 dari 8 klip benar.

Per klip test (prediksi vs label):

| klip | lokasi | n window | pred | true | agreement |
|---|---|---|---|---|---|
| series_17 | tongkat 5 | 219 | seri4 | **seri1** | 0.40 |
| series_18 | tongkat 5 | 158 | seri4 | **seri2** | 0.53 |
| series_19 | tongkat 5 | 178 | seri3 | seri3 | 0.59 |
| series_20 | tongkat 5 | 188 | seri4 | seri4 | 0.64 |
| series_33 | tongkat 6 | 148 | seri3 | **seri1** | 0.59 |
| series_34 | tongkat 6 | 84 | seri3 | **seri2** | 0.57 |
| series_35 | tongkat 6 | 89 | seri3 | seri3 | 0.45 |
| series_36 | tongkat 6 | 93 | seri3 | seri4 | 0.65 |

Pola yang terbaca: di lokasi 5 model memprediksi seri4/seri3 untuk hampir
semua, di lokasi 6 memprediksi seri3 untuk semuanya. **Model menghafal lokasi,
bukan gerakan.** Itu persis yang diukur LOVO, dan jawabannya negatif.

## Kenapa ini masuk akal, dan apa artinya

Jumlah data efektif per kelas sangat kecil: 10 klip/kelas, dan di test hanya
2 klip/kelas. Dengan 364.420 parameter dan 2506 window train, hafalan adalah
solusi termurah. Empat hal yang menekan generalisasi:

1. **Sinyal yang dipakai hanya `body`** (85 kolom), padahal tongkat adalah objek
   utama drill. Mode `stick`/`both` belum pernah dijalankan pada data ini.
2. **Satu klip per kelas per lokasi.** Tidak ada variasi dalam-ruangan untuk
   mengajari model bahwa gerakan itu invarian terhadap kamera.
3. **Dropout 0.3 + bidirectional + hidden 96** terlalu besar untuk 40 klip.
4. **Val loss dipakai untuk early stopping** dengan hanya 2 lokasi val; itu
   estimator yang bising, sehingga `best_epoch=1` (bobot awal) bisa menang —
   dan memang menang di run terakhir.

**Jangan menyimpulkan "data baru jelek".** Yang terbukti adalah: konfigurasi
sekarang tidak mampu memakai data baru untuk generalisasi ruangan. Verdict itu
jujur dan bisa diuji ulang dengan perubahan yang terpisah satu per satu.

## Yang belum dijalankan, dan urutannya

| # | Percobaan | Alasan | Risiko |
|---|---|---|---|
| 1 | mode `stick` dan `both` | tongkat = objek drill; `body` membuangnya | butuh 02 versi stick (belum ada di rantai ini) |
| 2 | `hidden` 96→32, `dropout` 0.3→0.5 | 40 klip tidak menopang 364k parameter | underfit kalau terlalu kecil |
| 3 | `bidirectional=False` | causal tidak dibutuhkan untuk klasifikasi offline; menambah parameter | bisa menurunkan akurasi window |
| 4 | LOVO penuh 10 fold | satu split 6/2/2 bisa beruntung/apes | 10× biaya training |
| 5 | frame-level augmentation | variasi kamera tanpa data baru | belum ada di `mpstage` |

Urutan itu sengaja: (1) menambah informasi, (2) mengecilkan model, (3) memangkas
parameter, (4) mengukur ulang dengan sampel lebih banyak, (5) baru augmentasi.
Mengubah semuanya sekaligus akan menghasilkan angka baru tanpa tahu penyebabnya.

## Berkas bukti

| berkas | isi |
|---|---|
| `~/.hermes/cache/scratch/uji01b/out_batch/metadata/clips_manifest.csv` | 40 baris, kolom `location`, `end == actual_seconds` |
| `~/.hermes/cache/scratch/uji02/full/pose_all.csv` | 41392 baris × 49 kolom |
| `~/.hermes/cache/scratch/uji02/full/pose_summary.json` | ringkasan detection per klip |
| `~/.hermes/cache/scratch/uji05/out/seq_body_{train,val,test}.npz` | window + `start` + label |
| `~/.hermes/cache/scratch/uji05/out/seq_body_*.meta.json` | `subjects` = peta klip→lokasi (dasar verifikasi kebocoran) |
| `~/.hermes/cache/scratch/uji05/out/lstm_report.json` | history 13 epoch + evaluasi per klip |
| `~/.hermes/cache/scratch/uji05/out/lstm_loss.png` | kurva loss |

Runner yang dipakai (semuanya menjalankan sel notebook apa adanya, hanya
mengganti nilai lingkungan):

```bash
python action-recognition/kaggle/uji_01b_lokal.py dataset02b
python action-recognition/kaggle/uji_02_lokal.py <dir_klip> <dir_out>
python action-recognition/kaggle/uji_05b_lokal.py <dir_pose> <dir_npz>
python action-recognition/kaggle/uji_06_lokal.py <dir_npz>
```

## Perubahan yang dibuat agar rantai ini bisa jalan

| berkas | perubahan | alasan |
|---|---|---|
| `scripts/stage8_segment_helper.py` | `probe()` kembalikan `dur_video` (durasi stream, bukan kontainer) + `floor` 3 desimal | 01b menolak `end > duration_video`; `round()` bisa membulatkan KE ATAS |
| `scripts/gabung_config_video.py` | jepit `end` ke durasi stream saat menggabung | config dari helper versi lama tetap aman dipakai |
| `kaggle/02_extract_pose_landmarks.ipynb` | `roi_enabled=False` | ROI memotong tongkat: 53% frame lewat recheck, frame-penuh 0.0% di luar bingkai; 86.1s → 70.8s per klip dengan keluaran identik |
| `kaggle/patch_02_roi.py` | penyuntik idempoten untuk perubahan di atas | nilai yang mengubah hasil harus ikut terunggah, bukan hanya berlaku di runner lokal |
| `kaggle/uji_0{1b,2,5b,6}_lokal.py` | runner + verifikasi artefak | "tidak ada traceback" bukan bukti |

`verify_notebooks.py`: **161 pemeriksaan LULUS** setelah semua perubahan.
