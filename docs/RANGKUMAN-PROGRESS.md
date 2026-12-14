# Rangkuman Progress — Stick-Drill Action Recognition

Periode: 16–20 November 2026. Lokasi: `/home/farharzl/Alumada/Machine Learning Project/`.
Dibandingkan dengan gambaran 9 tahap (lingkungan → integrasi). Semua klaim di bawah
punya bukti di repo / dokumen yang dirujuk.

---

## Status per tahap

| # | Tahap | Status | Bukti utama |
|---|---|---|---|
| 1 | Persiapan lingkungan & struktur proyek | SELESAI | `.venv` Python 3.13; paket `arn` (14 modul, ±3.100 baris), `mpstick` (9 modul, ±4.400 baris), `posecore` (paket pose mandiri) |
| 2 | Dataset simulasi / sumber video | SELESAI (data nyata, bukan simulasi) | Video asli "Drill Tongkat POLRI" 144 s; dipotong 4 klip via preprocessing |
| 3 | Video preprocessing | SELESAI + terverifikasi di Kaggle | `Mediapipe-LSTM/ANALISIS-run-kaggle.md`: run Kaggle sukses 9/9 kriteria, drift 0.000 s |
| 4 | Pose estimation | SELESAI | `mpstick/pose.py` (862 baris) + paket `posecore`; `pose_all.csv` 49 kolom, 13 titik tubuh |
| 5 | Stick detection & tracking | PROTOTIPE — selesai di pipeline, data terbatas | `mpstick/annotate.py` (server anotasi manual), `stick.py` (training YOLO keypoint), `tracking.py` (tracking + laporan konsistensi) |
| 6 | Feature extraction | SELESAI | `mpstick/features.py` (914 baris): sudut sendi, posisi relatif, polar tongkat, kecepatan, despike, imputasi; kontrak dimensi body=85 / stick=13 / both=98 |
| 7 | Temporal analysis | SELESAI | `mpstick/dataset.py` (751 baris): window temporal, split stratified per kelas, LOOCV + verdict otomatis |
| 8 | Assessment engine | SEBAGIAN | Penilaian lewat LSTM + verdict eksplisit (`TIDAK BERMAKNA` / `INDIKATIF` / `LAYAK`); belum ada pencocokan rule-based terhadap kriteria gerakan simulasi |
| 9 | Evidence report & visualisasi | SEBAGIAN | Plot loss, tabel perbandingan mode, timeline segmen (web demo); belum ada video beranotasi landmark + lintasan tongkat |
| 10 | Integrasi aplikasi | SEBAGIAN (Go, bukan FastAPI) | Web demo lengkap dengan backend Go; sidecar model nyata (W6) belum tersambung |

---

## 1. Persiapan lingkungan & struktur proyek

- Device lokal CPU-only: kode ditulis + parse-check di sini, semua inferensi/training di Kaggle T4.
- Tiga paket kode:
  - `action-recognition/arn` — pipeline action recognition umum (PyAV I/O lintas format, window temporal, 6 backend model).
  - `action-recognition/mpstick` — pipeline spesifik drill tongkat (pose, tongkat, fitur, LSTM).
  - `pose-core/posecore` — ekstraksi pose saja, dipisah untuk server: tanpa torch, terverifikasi **angka identik 0.000000 px** dengan `mpstick` pada video yang sama.
- 8 file tes di `action-recognition/tests/` + 2 tes di `pose-core/tests/`.
- Documentasi: RUNBOOK notebook Kaggle, PRD action recognition, PRD web demo, analisis run.

## 2. Dataset (bukan simulasi — video asli)

- Sumber: `Drill tongkat dataset.mp4`, 144.133 s, 720x1280, 30 fps.
- Struktur 4 seri diverifikasi visual + ffprobe (`SEGMEN-TERVERIFIKASI.md`):
  SERI 1 & 3 = **penangkis**, SERI 2 & 4 = **pemukul**.
- Segmen final cakupan **83.9%** vs konfigurasi lama 42.3%; klip 1 lama ternyata
  dimulai di dalam judul utama, klip 4 lama berhenti 79 detik terlalu cepat.
- Pembagian kelas: 2 kelas (pemukul / penangkis), 12 klip.

## 3. Video preprocessing — SUDAH DIJALANKAN DI KAGGLE

- Notebook `01-preprocess-series` mendeteksi panel overlay via std-crop sudut kanan atas.
- Run Kaggle 17 Nov 2026: 4/4 klip lolos QA, drift **0.000 s** per klip
  (`reencode` terbukti: |error| 0.0000 s vs stream-copy 2.4667 s).
- Verifikasi silang lokal vs Kaggle: semua metrik identik (durasi, celah_rasio 8.305, 5 panel).

## 4. Pose estimation

- MediaPipe PoseLandmarker (tasks API), output `pose_all.csv` 49 kolom, koordinat piksel.
- Gate koordinat berbasis **fraksi** (>1% baris >0.5x frame = fatal), bukan max —
  karena MediaPipe sah mengekstrapolasi (terukur: siku hingga 3.09x frame pada run sehat).
- Bound frame dibaca **per baris** (`frame_w`/`frame_h`) — satu CSV bisa memuat
  beberapa resolusi sekaligus.
- Ringkasan visibilitas difilter ke `pose_detected == 1` (bug lama menghitung
  baris NaN sebagai "semua terlihat": 340 dari 13.189 baris).
- Diekstrak jadi paket mandiri `posecore` untuk kebutuhan server web.

## 5. Stick detection & tracking (prototipe)

- Jalur lengkap ada: sampling frame → anotasi manual (server HTTP lokal di
  `mpstick/annotate.py`, aturan: klik A dulu lalu B, ujung <8 px ditolak) →
  training YOLO-pose keypoint `kpt_shape=(2,3)` → tracking.
- Tracking: assignment biaya berbasis sudut, isi celah (interpolasi), smoothing,
  laporan konsistensi 3 pemeriksaan (CV panjang >0.30, lompatan sudut >120°,
  detection_rate <70%).
- Status: kode terverifikasi kontraknya di lokal; jalur `body`-only dipakai
  karena data tongkat belum menempel di 12 klip.

## 6. Feature extraction

- Fitur body: normalisasi terhadap pinggul, sudut 10 sendi (sin+cos), kecepatan,
  audit sebelum imputasi, imputasi lubang deteksi (max gap), despike **hanya tongkat**.
- Keputusan terukur: despike body dinonaktifkan karena uji menunjukkan ia
  menghancurkan 60% sinyal pembeda kelas (68% "spike" body adalah gerakan asli
  pada visibilitas >0.5).
- Fitur stick: polar terhadap pinggul, kanonikalisasi sudut.
- Kontrak dimensi ditegakkan: `body=85`, `stick=13`, `both=98`.

## 7. Temporal analysis

- Window bergerak (seq_len 48, stride 8) per klip.
- Split **stratified per kelas** — bug lama (global shuffle) menyebabkan 40%
  seed kehilangan satu kelas penuh dari train; dikirim sebagai nama kelas (str),
  bukan indeks, karena indeks diam-diam mematikan stratifikasi (terukur: 21%
  kelas hilang dari test).
- LOOCV leave-one-clip-out: kelas dihitung dari train saja, fold satu-kelas
  dilewati dengan alasan, laporan memisahkan `dipakai`/`dilewati` + `acc_min`.
- Rebuild sampel dari `.npz` memakai `rebuild_clip_samples` (bug lama menumpuk
  `batch.X` menghasilkan 86% window palsu dengan lompatan waktu).

## 8. Assessment engine (sebagian)

- Yang ada: verdict otomatis dari angka — `loocv_report` dan `_loocv_verdict`
  (aturan ef<2 TIDAK BERMAKNA / <5 INDIKATIF SAJA / >=5 LAYAK), verdict tracking,
  perbandingan 3 mode LSTM.
- Hasil training nyata (12 klip, 2 kelas): LOOCV mean 0.6563, std 0.2911,
  **min 0.0745** → verdict **TIDAK BERMAKNA**; 8 klip = INDIKATIF (eff 2), 20 klip = LAYAK.
- Yang belum: pencocokan observasi terhadap kriteria penilaian gerakan simulasi
  (rule-based per fase/urutan) — belum diimplementasikan.

## 9. Evidence report & visualisasi (sebagian)

- Ada: kurva loss, tabel perbandingan mode, laporan LOOCV JSON, timeline segmen,
  stempel kualitas per segmen.
- Web demo (`web/`) menyajikan: halaman Analisis (pemutar + timeline + panel
  probabilitas), Galeri 6 klip contoh, halaman Evaluasi yang menampilkan angka
  LOOCV apa adanya termasuk `acc_min` dan daftar klip yang tertukar.
- Belum: video beranotasi (landmark + lintasan tongkat + timestamp ter-burn).

## 10. Integrasi aplikasi (Go, bukan FastAPI)

- Backend **Go 1.24** (chi): 1.475 baris — upload, validasi media (ffprobe),
  mock analyzer, samples, evaluation. Frontend React 19 + TS (1.384 baris),
  build statis disajikan server Go, tanpa CDN (bisa demo offline).
- Kontrak API dibekukan di `contracts/openapi.yaml`; titik tukar mock → model
  nyata hanya satu paket (`internal/infer`), UI tidak berubah.
- **Semua prediksi berlabel demo**: stempel `mock_v1` / `is_demo`, tidak bisa
  dimatikan dari UI. Mock dibangun dari pola gigi nyata + hasil tersimpan galeri,
  bukan angka acak.
- Sidecar model nyata (memanggil mpstick via HTTP) = tahap W6, **belum dikerjakan**.

---

## Yang belum dikerjakan (sisa pekerjaan)

1. **Data tongkat** — 12 klip belum punya `stick_all.csv`; anotasi manual + training
   YOLO (notebook 03/04) perlu dijalankan agar mode `stick`/`both` aktif.
2. **Lebih banyak klip** — verdict butuh efektif >=5 klip per kelas untuk LAYAK;
   saat ini 20 klip baru mencapai itu, dan LOOCV 12 klip masih TIDAK BERMAKNA.
3. **Assessment rule-based** — pencocokan kriteria gerakan simulasi (fase, urutan,
   repetisi) belum ada; penilaian saat ini murni klasifikasi LSTM.
4. **Video beranotasi** — render landmark + lintasan tongkat ke video sebagai bukti visual.
5. **Sidecar model nyata** (W6) — hubungkan `internal/infer` ke pipeline mpstick;
   setelah itu `is_demo` jadi false.

## Prinsip yang dipertahankan sepanjang proyek

- Tidak ada klaim akurasi tanpa syarat "N klip, M kelas" — angka buruk ditampilkan
  apa adanya (halaman Evaluasi memimpin dengan verdict TIDAK BERMAKNA).
- Setiap gerbang notebook punya angka yang bisa diperiksa, bukan sekadar "tidak error".
- Setiap keputusan teknis (gate fraksional, despike tongkat saja, split stratified)
  didukung pengukuran, bukan opini.
