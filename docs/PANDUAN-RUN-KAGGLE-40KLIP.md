# Panduan Run Kaggle — 40 Klip / 10 Lokasi

Jawaban singkat untuk "tinggal run Kaggle?": **belum — tiga hal belum siap**,
tapi dua di antaranya sudah ditutup sejak run 40 klip di Kaggle memberi bukti.
Satu masih tersisa: upload manual.

## Yang dipelajari dari run Kaggle pertama

Notebook hasil unduhan Kaggle (`notebookf30e5b5730.ipynb`) dipakai sebagai bukti.
Eksekusinya berhenti di sel A2 — belum ada klip terpotong — tapi A1 sudah
menghasilkan 40/40 baris, dan itu cukup untuk dua temuan:

### 1. A2/A3/A4 membakar ~18 menit untuk hasil yang tidak dipakai

`CARD_RUNS` (A2), `PAUSES` (A3), dan `MARK_COLORS` (A4) **tidak dibaca** Tahap B
maupun C — sudah diperiksa dengan pencarian di kelima sel hilir, nol kemunculan.
Batas seri dataset ini sudah ditetapkan di sel konfigurasi (satu segmen penuh
per berkas), jadi kalibrasi panel judul tidak diperlukan.

Terukur di mesin lokal, 40 video:

| sel | waktu | dipakai hilir? |
|---|---|---|
| A1 | 0.8 s | ya (`siap`, `INFO`) |
| A2 | 289.6 s | tidak |
| A3 | 727.8 s | tidak |
| A4 | 93.4 s | tidak (hanya menulis `previews/`) |
| **A2+A3+A4** | **1111 s** | — |

Ditutup dengan `LEWATI_KALIBRASI = True` di sel konfigurasi + gerbang
`if not LEWATI_KALIBRASI:` membungkus loop `for v in siap:` di A2/A3/A4.
Definisi fungsi tidak diubah, jadi kalibrasi masih bisa dijalankan dengan
menyetel `False`.

Hasil: Tahap A **1112 s → 1.1 s**. Konsekuensi: `previews/` tidak dibuat (54 MB
di zip 01b). Tidak ada notebook hilir yang membacanya — 02, 05b, 06 nol
kemunculan `previews`.

### 2. A1 menampilkan lokasi 3 seolah landscape — itu salah baca

A1 melaporkan `1024x576` untuk lokasi 3 seri 1..3. Ketiganya sebenarnya **potret**
(display-matrix rotation=90) dan klipnya benar 576x1024 — ffmpeg menerapkan
autorotate saat memotong. A1 membaca `info.width/height` dari stream mentah.

Tanpa kolom penanda, mudah disimpulkan "ada 3 klip landscape di lokasi 3, datanya
campur arah". Ditutup dengan kolom `rot` + satu baris ringkasan orientasi di A1.

## Yang masih tersisa

### Upload video (315 MB) — zip sudah siap, tinggal unggah

`kaggle` CLI tidak terpasang, `~/.kaggle/kaggle.json` tidak ada, dan tidak ada
API token di environment. Upload dilakukan manual lewat web.

**zip siap unggah:**

```
~/.hermes/cache/scratch/kaggle_upload/drill40.zip   315 MB
~/.hermes/cache/scratch/kaggle_upload/drill40/      40 berkas, 10 folder
```

Dibuat oleh `kaggle/siapkan_upload_kaggle.py --zip`, yang menyusun ulang daftar
dari sel konfigurasi 01c (bukan dari isi folder lama — folder lama sempat
menyimpan nama `serii 4.mp4` yang sudah tidak ada, dan itu akan membuat 01c
berhenti di Kaggle karena `path_glob` tidak cocok).

Verifikasi yang dijalankan skrip itu, dan diuji dengan tiga kegagalan buatan:

| uji | hasil |
|---|---|
| 40 `path_glob` resolve tepat 1 berkas | **40/40**, 0 ambigu, 0 salah nama |
| berkas tidak ada | terdeteksi ("0 berkas cocok") |
| `path_glob` tanpa folder induk | terdeteksi ("10 berkas cocok (ambigu)") |
| glob memberi berkas lain | terdeteksi ("glob memberi seri 2, diharapkan seri 1") |
| isi zip | 40 entri .mp4, **semuanya berfolder induk** |

Cara unggah:
1. https://www.kaggle.com/datasets → New Dataset
2. Upload `drill40.zip` (Kaggle mengekstraknya otomatis)
3. Judul: `drill-40klip-10lokasi` (slug apa saja; `path_glob` memakai `**`)
4. **Private**, lalu Create
5. Di notebook 01c: Add Input → dataset itu

Nama folder induk (`Drill tongkat N`) **wajib** ikut, karena `path_glob` memakainya
untuk membedakan `Drill tongkat seri 1.mp4` di sepuluh lokasi berbeda. Zip yang
dibuat skrip ini sudah memastikan itu.

### 2. Config `dataset02` menunjuk ke `~/Downloads` — harus disetel ke Kaggle

28 dari 40 entri masih menunjuk berkas di luar proyek:

```
28  /home/farharzl/Downloads/Video/Drill tongkat dataset/Drill tongkat N/
12  annotasi/dataset02b/video/Drill tongkat N/
```

`path_glob` sudah `/kaggle/input/**/...` untuk semuanya, jadi **di Kaggle tidak
masalah** — 01b memakai glob, bukan path lokal. Yang perlu dijaga: saat menjalankan
`uji_01b_lokal.py` di mesin ini, `~/Downloads` harus tetap ada. Kalau folder itu
dihapus, regenerate config akan gagal.

Kalau ingin semuanya mandiri di dalam proyek, salin dulu 28 berkas ke
`annotasi/dataset02/video/` (sekarang kosong) lalu regenerate. Belum dilakukan
karena tidak dibutuhkan untuk run Kaggle.

### 3. ~~Saklar `DATASET` harus disetel manual~~ — TIDAK BERLAKU, pakai 01c

Sel 2 notebook 01b punya saklar `DATASET`. Default-nya `dataset01`. Setel ke
`dataset02b` sebelum Run All, atau seluruh notebook memotong dataset yang salah.

**Tidak berlaku kalau memakai `01c_dataset_40klip.ipynb`** — notebook itu tidak
punya saklar tersebut. Ini alasan 01c dibuat: satu kelas bug yang tidak perlu
ada.

## Urutan run di Kaggle

| # | Notebook | Input | Output yang harus benar | Waktu kasar (T4) |
|---|---|---|---|---|
| 1 | **`01c_dataset_40klip.ipynb`** | dataset `drill40` | 40 klip, 10 lokasi, drift < 0.15s | 20–30 mnt (Tahap A kini 1 s, bukan 18 mnt) |
| 2 | `02_extract_pose_landmarks.ipynb` | output 01c | `pose_all.csv` 41392 baris, 49 kolom | 40–60 mnt |
| 3 | `05b_body_only_sequences.ipynb` | `pose_all.csv` + manifest 01c | 2506/1333/1157 window | 2 mnt |
| 4 | `06_train_lstm.ipynb` | `seq_body_*.npz` | `lstm_report.json` | 5–10 mnt |

Saat menjalankan Tahap A, perhatikan baris ringkasan orientasi di bawah tabel A1:
`orientasi: 3 video bertanda rotasi`. Itu normal dan benar. Kalau angkanya bukan 3,
berkas yang diunggah berbeda dari yang dipakai lokal — hentikan, jangan potong.

**Pakai 01c, bukan 01b.** 01c adalah dataset tetap: 40 entri, satu blok `VIDEOS`,
tanpa saklar `DATASET`. Di 01b, lupa menyetel `DATASET = "dataset02b"` berarti
memotong `dataset01` (default) tanpa satu pun peringatan. Helper Tahap A/B/C di
01c diambil byte-identik dari 01b oleh `kaggle/build_01c.py`, jadi keduanya
memotong dengan aturan yang sama — dan `verify_notebooks.py` gagal kalau
keduanya mulai berbeda.

01b masih sah untuk dataset lain (`dataset01`, `dataset02`); jangan dihapus.

Antar-sesi: hasil tiap tahap perlu dijadikan Kaggle Dataset (atau dijalankan
dalam satu sesi). 01b sudah membuat `batch_clips.zip` (736 MB); 02 membuat
`pose_bundle.zip` (~10 MB) — yang terakhir ini yang perlu diunggah ke tahap 3.

## Yang HARUS dibaca sebelum percaya angka tahap 4

Akurasi test di mesin lokal: **0.322** (peluang tebak 4 kelas seimbang = 0.250).
Train acc 0.961, val loss naik monoton sejak epoch 1. Rincian di
`HASIL-RANTAI-LOKAL-10LOKASI.md`.

Artinya: run Kaggle dengan konfigurasi sekarang akan mereproduksi ~0.32, bukan
memberi angka baru yang lebih baik. GPU hanya mempercepat, tidak memperbaiki.

Kalau tujuannya **mengukur perbaikan**, ubah satu variabel per run dan catat
di `lstm_report.json` mana yang berubah. Urutan yang paling masuk akal:

1. mode `stick` / `both` — tongkat adalah objek drill, dan mode `body` membuangnya
2. `hidden` 96 → 32, `dropout` 0.3 → 0.5 — 364k parameter untuk 40 klip
3. `bidirectional=False`
4. LOVO 10 fold penuh — satu split 6/2/2 belum bisa memisahkan "model buruk"
   dari "split kebetulan apes"

## Perbaikan yang sudah masuk agar run Kaggle tidak salah diam-diam

| berkas | perubahan | akibat kalau tidak diperbaiki |
|---|---|---|
| `kaggle/02_...ipynb` (`_cari_dir_clip`) | pilih folder dengan klip TERBANYAK, gagal bila ambigu | dataset lama 12 klip bisa terpilih, notebook memproses 12 sementara laporan menyebut 40 |
| `kaggle/02_...ipynb` (`PoseConfig`) | `roi_enabled=False` | 53% frame lewat recheck, 18% lebih lambat, tongkat terpotong |
| `kaggle/patch_02_dir_klip.py`, `patch_02_roi.py` | penyuntik idempoten | dua sumber kebenaran bila notebook disunting tangan |
| `scripts/stage8_segment_helper.py` | `dur_video` + floor 3 desimal | "end melebihi durasi video" untuk seluruh klip |
| `kaggle/uji_0{1b,2,5b,6}_lokal.py` | runner + verifikasi artefak | "tidak ada traceback" disalahartikan sebagai bukti |

`verify_notebooks.py`: **161 pemeriksaan LULUS**.
