# 09 — Satu notebook Kaggle untuk pipeline dataset03

Satu notebook, dua input dataset. Semua hasil antara (klip, pose, sequence,
model) dihitung di dalam notebook dan tinggal di `/kaggle/working`, jadi tidak
ada unggah-ulang antar tahap dan tidak ada kesempatan mengambil `pose_all.csv`
dari sesi lain.

| berkas | isi |
|---|---|
| `00_pipeline_dataset03.ipynb` | notebook yang dijalankan di Kaggle |
| `INPUT-DATASET.json` / `INPUT-DATASET.md` | daftar input per tahap + cara bangun |
| `build_notebook_gabungan.py` | sumber kebenaran notebook; regenerasi dari sini |
| `uji_lokal_pipeline.py` | menjalankan notebook apa adanya di mesin lokal |

## Rantai tahap

Dua mode unit sampel, dipilih lewat `--segmen` saat build:

| mode | sampel | kelas | dipakai untuk |
|---|---|---|---|
| `seri` (jalur lama) | 68 klip, satu berkas = satu seri | 4 (`seri1..seri4`) | reproduksi LOBO-14 **0.821** |
| `gerakan` (default) | 368 gerakan dari anotasi manual | 16 (`sN_gM`) | model penilaian per gerakan (F3) |

| tahap | notebook asal | keluaran |
|---|---|---|
| 0-4 | `01b_batch_videos.ipynb` | `output_batch/clips/` (68 atau 368 klip) + `metadata/clips_manifest.csv` |
| 5 | `02_extract_pose_landmarks.ipynb` | `out/pose_all.csv` |
| 6 | `05b_body_only_sequences.ipynb` | `out/seq_body_{train,val,test}.npz` |
| 6b | `06_train_lstm.ipynb` | latih smoke + `lstm_report.json` |
| 7 | **baru** | LOBO 14 fold ruangan -> `evaluasi_berkelompok.json` |
| 8 | **baru** | uji kebocoran latar -> `uji_kebocoran_latar.json` |
| 9 | **baru** | ringkasan + bundel `hasil_dataset03.zip` |

Tahap 0-6b bukan tulisan ulang: selnya dipindahkan apa adanya dari notebook
teruji, dan `PATCHES` di builder gagal keras kalau satu penggantian tidak
menyentuh tepat satu tempat.

## Perbedaan yang disengaja dari notebook asal

1. **Split holdout per KELOMPOK RUANGAN**, bukan per sesi. `SESSIONS` tetap
   disimpan untuk LOVO. Tanpa ini D02 bisa di train dan D04 di test — satu
   ruangan, dua "lokasi".
2. **Tahap 7 hanya LOBO.** `JALANKAN_LOVO=False`, `JALANKAN_LOOCV=False`.
   LOVO-17 masih membocorkan latar; LOOCV-68 mengukur hafalan klip.
3. **LOBO memakai `feats` penuh**, bukan partisi `.npz` — partisi hanya berisi
   sepertiga klip, sehingga fold yang "menahan ruangan" masih bisa punya klip
   ruangan itu di train.
4. **Tahap 8 memakai `schema.FEATURE_SETS[MODE]`**, bukan blok hardcoded, agar
   uji kebocoran mengukur fitur yang sama dengan yang dilatih model.
5. **`LEWATI_KALIBRASI=True`** diwarisi dari 01b: kalibrasi A2/A3/A4 hanya
   menghasilkan CARD_RUNS/PAUSES/MARK_COLORS yang tidak dipakai jalur ini, dan
   biayanya 1111 s untuk 40 video.
6. **Mode `gerakan`: `MIN_CLIP_SECONDS=0.9`, `MIN_COVERAGE_RATIO=0`.** Dua segmen
   anotasi manual panjangnya tepat 1,000 s (30 frame); batas 1,0 s menolaknya
   hanya karena pembulatan potong. Cakupan per berkas memang 0.19-0.50 karena
   hanya gerakan yang dipertahankan — peringatan 0.50 akan selalu menyala.
7. **`seq_len=128`, `stride=16` di mode gerakan** (jalur lama 48/8). Median
   gerakan 81 frame; window 48 f hanya memuat 1,4% gerakan utuh. Angka ini
   menggantikan hardcode 48/8 di sel 05b dan 06.
8. **`RUANGAN` dibaca dari `annotasi/dataset03/ruangan.json`**, bukan dihitung
   dari cache scratch. Dulu builder melakukan union-find pada `latar_sesi.json`
   di `~/.hermes/cache/scratch`; berkas itu terhapus saat prune dan build mati
   dengan `FileNotFoundError`. Klaster sekarang hasil putusan yang tercatat.
9. **`path_glob` mode gerakan diambil dari config v1** (`videos_config.json`)
   dicocokkan lewat `name`, karena config v2 tidak menyimpannya — tanpa glob,
   Tahap 1 tidak bisa menemukan berkas di Kaggle.

## Uji lokal (sebelum menyentuh Kaggle)

`uji_lokal_pipeline.py` menjalankan sel notebook apa adanya; yang diganti hanya
nilai lingkungan: `/kaggle/input` -> folder unggah lokal, `/kaggle/working` ->
folder kerja lokal, kandidat paket `mpstick-src` -> `dist/mpstick-src`.

```bash
# cepat: 2 sesi pertama (8 klip)
.venv/bin/python implementation/09-kaggle/uji_lokal_pipeline.py --sesi 2

# penuh: 68 klip (~40 menit untuk ekstraksi pose)
.venv/bin/python implementation/09-kaggle/uji_lokal_pipeline.py

# lanjutkan dari sel ke-N tanpa mengulang potong/pose
.venv/bin/python implementation/09-kaggle/uji_lokal_pipeline.py --dari 33 --simpan
```

Snapshot namespace disimpan per sel (`_state.pkl`), jadi `--dari` tidak
mengulang tahap mahal. Yang dibuang dari snapshot hanya modul dan fungsi —
keduanya tidak bisa di-pickle — dan dipasang ulang saat melanjutkan.

## Angka yang boleh dikutip

Hanya **LOBO atas 14 kelompok ruangan**, dan hanya kalau Tahap 8 lulus: akurasi
tebak-ruangan harus turun dari **0.650** (fitur lama) sebelum akurasi kelas
disebut mengenali gerakan. Setiap angka selalu disertai peluang tebak `1/4` dan
lift-nya.