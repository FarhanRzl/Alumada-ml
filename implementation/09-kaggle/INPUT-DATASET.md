# Input dataset untuk `09-kaggle/00_pipeline_dataset03.ipynb`

Notebook itu butuh **dua** dataset Kaggle. Tidak ada yang lain: seluruh
hasil antara (klip, pose, sequence, model) dihitung di dalam notebook dan
tinggal di `/kaggle/working`, jadi tidak perlu diunggah ulang antar tahap.

| # | dataset | sumber lokal | ukuran | tahap | mount |
|---|---|---|---|---|---|
| 1 | `mpstick-src` | `dist/mpstick-src.zip` | 0.12 MB | 0-9 | `/kaggle/input/mpstick-src` |
| 2 | `ds03` | `~/.hermes/cache/scratch/kaggle_upload/ds03.zip` | 545.0 MB | 3-4 | `/kaggle/input/ds03` |

Input per tahap — yang **dibaca** masing-masing sel, bukan yang dibutuhkan
folder:

| tahap | input dari Kaggle | dibaca jadi |
|---|---|---|
| 0 | mpstick-src | mpstick, arn, schema |
| 1 | ds03 (hanya literal path_glob) | daftar 68 berkas + RUANGAN |
| 3 | ds03 | 68 mp4, dibaca properti (durasi/rotasi/fps) |
| 4 | ds03 | potong 368 klip + manifest |
| 5 | (tanpa input Kaggle) clips/*.mp4 | pose_all.csv |
| 6 | (tanpa input Kaggle) pose_all.csv + clips_manifest.csv | seq_body_*.npz |
| 6b-7 | (tanpa input Kaggle) seq_body_*.npz | model + evaluasi_berkelompok.json |
| 8-9 | (tanpa input Kaggle) feats di memori | uji_kebocoran_latar.json + bundel |

## 1. Dataset kode (`mpstick-src`)

```bash
cd "/home/farharzl/Alumada/Machine Learning Project"
python action-recognition/kaggle/siapkan_paket_kode.py
cd dist && zip -r mpstick-src.zip mpstick-src/
```

Unggah `dist/mpstick-src.zip` di **kaggle.com/datasets -> New Dataset**.
Kalau isi paket berubah, unggah ULANG: Kaggle memakai versi lama dan hasil
tidak bisa dibandingkan (`VERSI.txt` mencetak sidik isi di sel Tahap 0).

## 2. Dataset video (`ds03`, 571 MB)

```bash
python scripts/siapkan_upload_ds03.py --zip
```

Zip sudah berbentuk `<sesi>/<berkas>.mp4` untuk 17 sesi. **Folder sesi wajib
ikut**: nama berkas WhatsApp berulang di 4 seri, dan `path_glob` di notebook
memakai `<sesi>/<berkas>` supaya tiap entri menunjuk tepat satu berkas.
Zip tanpa folder sesi membuat glob mengembalikan 4 kandidat dan notebook
berhenti dengan `glob ambigu`.

## 3. Setelah kedua dataset ter-attach

Panel kanan notebook -> **Add Input** -> pilih kedua dataset ->
**Settings** -> Accelerator **GPU T4 x2** (GPU baru dipakai mulai Tahap 6).
Internet **On** (mediapipe mengunduh model pose ~9 MB).

## Yang TIDAK perlu diunggah

- pose_all.csv (dihitung Tahap 5 di notebook ini)
- clips_manifest.csv (dihitung Tahap 4)
- seq_*.npz (dihitung Tahap 6)

Itu semua dihitung notebook ini. Mengunggahnya justru berbahaya: Tahap 6
memakai glob, dan pose_all.csv dari sesi lain akan terpilih sebagai sumber
label yang berbeda dari klip yang sedang diproses.

## Biaya waktu (terukur di mesin lokal, Kaggle lebih lambat ~1.5x)

| tahap | terukur |
|---|---|
| 0-4 potong 368 segmen (68 berkas) | 4 menit |
| 5 ekstraksi pose (1116 s video) | 39 menit (CPU lokal) |
| 6 fitur + sequence | 3 detik |
| 6b latih smoke + holdout | 30 detik |
| 7 LOBO 14 fold | 21 menit (CPU lokal) |
| 8 uji kebocoran (200 permutasi) | 1 detik |

Tahap 5 didominasi mediapipe (CPU-only, tidak memakai GPU); laju terukur
**2.1x durasi video**. Mode `gerakan` hanya mengekstrak durasi segmen, jadi
**1116 s** dari 2481 s total.

## Hasil uji lokal

Rantai ini sudah dijalankan end-to-end 68 klip di mesin lokal; angka dan
gerbangnya ada di `docs/HASIL-UJI-LOKAL-PIPELINE-DS03.md`. Ringkasnya:
LOBO-14 `acc_clip` **0.821 +- 0.199** (lift 3.29x), tetapi uji kebocoran
latar **GAGAL gerbang** — fitur masih menebak ruangan **0.515 vs 0.071**
(7.2x). Selama itu belum turun, angka LOBO belum boleh disebut akurasi
pengenalan gerakan.