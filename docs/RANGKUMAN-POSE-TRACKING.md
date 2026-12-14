# Rangkuman Progress — Pose Tracking (Rencana Pengembangan v1)

Dokumen rencana: `/home/farharzl/Downloads/Rencana_Pengembangan_Pose_Tracking.pdf`.
Periode: 17–18 November 2026 (eksperimen pose) — diperbarui setelah audit Stage 0.

## Status per tahap

| Stage | Fokus | Status | Bukti |
|---|---|---|---|
| 0 | Baseline Audit | SEBAGIAN — konfigurasi terdokumentasi, laporan JSON belum | Audit kode + CSV 12 klip (2026-11-23), lihat §0 |
| 1 | VIDEO mode | **DIUJI — VIDEO unggul di 4/4 klip** | `docs/HASIL-STAGE1-MODE.md`: pose 1.000 vs 0.929, jitter 0.92 vs 3.35 px |
| 2 | Lite/Full/Heavy | **DIUJI — full dipertahankan** | `docs/HASIL-STAGE2-MODEL.md`: selisih antar model kecil, heavy 2x lebih lambat tanpa untung konsisten |
| 3 | Temporal Consistency | **SELESAI 4 klip — DIREVISI** | `docs/HASIL-STAGE3-TEMPORAL.md`: logika v2; bug fatal `isolation<=1.0` ditemukan & diperbaiki (klaim lama "0 spike keras" = artefak). Jitter 0.09–0.78 px vs lantai noise 0.095–0.187. 700 kandidat; `spike_terisolasi` (46) 15.2% keluar silhouette vs baseline ≤1.1% → cacat nyata di s03 left_elbow (run 35 frame) & s02 |
| 4 | Adaptive Filtering | **MULAI — terkontrol** | `scripts/stage4_filter_bench.py`: Raw vs One Euro vs Savitzky-Golay pada klip tersulit (s02/s03); ukur peak timing shift + retensi event berbalik-arah |
| 5 | Missing Landmark | **SELESAI 4 klip** | `docs/HASIL-STAGE5-FLAGS.md`: flags per frame×landmark, raw md5 tak berubah; 95 anomali (1.32%) terverifikasi piksel 8–40× kontrol; 259 vis_rendah; 562 kandidat_lemah |
| 6 | Pose Quality Evaluation | **SELESAI — DIKOREKSI Stage 7** | `docs/HASIL-STAGE6-QUALITY.md`: angka B2 (0,05–0,09/frame) ternyata ARTEFAK `median_fill` mengganti seluruh baris pose → ditarik. `docs/HASIL-STAGE7-FINAL.md` §4 |
| 7 | Final Pose Pipeline | **SELESAI — konfigurasi beku** | `docs/HASIL-STAGE7-FINAL.md`: ekstraksi penuh 4 klip (3.627 frame, pose_rate 1.0000), determinisme 0.000 px vs baseline, sumber utuh (sha256/md5), LSTM compat 435 sekuens 0 NaN; koordinat RAW + flag metadata; `annotasi/exp/stage7_final/FROZEN_CONFIG.json` sha256 `2da6d04e…` |

---

## §0 Hasil Audit Baseline (Stage 0, dilakukan 23 Nov 2026)

Sumber: `annotasi/pose_series_01..04.csv` (3.627 baris) + `annotasi/pose_final/pose_all.csv`,
diproduksi lokal oleh `posecore` pada 4 klip `annotasi/dataset01/clips/series_0*.mp4`
(pemotongan hasil run Kaggle, drift 0.000 s).

**Konfigurasi aktif (terbaca dari kode, bukan asumsi):**

| Item | Nilai | Lokasi |
|---|---|---|
| Backend | MediaPipe **Tasks API** (`PoseLandmarker`) | `posecore/pose.py:_build_tasks_pose` |
| Running mode | **IMAGE** (satu frame per panggilan) | idem |
| Model | `pose_landmarker_full.task` (float16) — padanan model_complexity 1 | `_download_pose_model` |
| Landmark | 33 MediaPipe, 13 disimpan (`BODY_POINTS`) | `posecore/schema.py` |
| CSV | 49 kolom, koordinat piksel + `*_v` visibility | idem |
| Timestamp | `t` = detik sejak awal klip, monoton naik per klip | audit CSV |
| ROI | auto: mode statis → frame penuh; gerak → ROI pinggul + `ROI_RECHECK` | `build_roi`, `measure_static_shift` |
| Env model | `POSECORE_POSE_MODEL` (warisan `MPSTICK_POSE_MODEL` masih dibaca) | `pose.py:368` |
| Versi lokal | mediapipe 0.10.35, av 19.0.2, numpy 2.5.4, pandas 3.1.1 | `.venv` |

**Nomor acuan: pakai `annotasi/pose_final/pose_all.csv`** (run final, backend `POSE`
penuh, tanpa ROI crop — detection rate 0.9468, wrist 0.633/0.648). Run per-seri
17 Nov (`annotasi/pose_series_0*.csv`, detection 0.9134) memakai ROI aktif
(`ROI_RECHECK` 562, `POSE_ROI` 174 baris di seri 01) dan hasilnya berbeda —
jangan campur dua run ini dalam satu baseline.

Metrik baseline **pose_final** (4 klip, 3.627 frame) — hasil
`scripts/baseline_report.py annotasi/pose_final/pose_all.csv --out annotasi/baseline`:

| Metrik | Nilai |
|---|---|
| Detection rate | **0.9468** (3.434 / 3.627) |
| Timestamp monoton | OK (semua klip) |
| Kolom koordinat hilang pada frame terdeteksi | **0.0** (tidak ada pengisian diam-diam) |
| vis ≥ 0.5 — bahu / pinggul | 0.947 / 0.947 |
| vis ≥ 0.5 — **siku kiri / kanan** | **0.778 / 0.768** |
| vis ≥ 0.5 — **pergelangan kiri / kanan** | **0.633 / 0.648** |
| Per klip — det | s01 0.932, s02 0.997, s03 0.913, s04 0.952 |

Dua run berbeda pada video sama (bukti baseline sensitif terhadap konfigurasi —
alasan laporan harus dibuat otomatis): pose_series_01 0.891 vs pose_final 0.932
di klip yang sama; koordinat wrist beda hingga 4.3 px median karena ROI crop.


**Temuan penting untuk prioritas rencana:**

1. Wrist adalah titik terlemah (visibility 0.58–0.60 vs bahu 0.91) — sesuai dugaan
   dokumen bahwa wrist+elbow perlu perhatian khusus karena menghubungkan tubuh ke tongkat.
2. Detection rate 0.913 **bukan** bukti akurasi posisi (prinsip dokumen §8) —
   penurunan visibility saat wajah menghadap jauh memang disengaja (confidence
   dihitung dari bahu+pinggul, bukan seluruh 33 titik).
3. Mode IMAGE dipilih sadar: VIDEO mode butuh timestamp_ms monoton dan state
   reset antar video; IMAGE lebih aman dan deterministik. Perubahan ke VIDEO
   harus lewat eksperimen Stage 1, bukan dianggap peningkatan otomatis.
4. Laporan `baseline_pose_report.json` + `baseline_landmark_analysis.csv`
   **sudah otomatis** via `scripts/baseline_report.py` (tanpa torch/mediapipe,
   hanya membaca CSV): keluaran ada di `annotasi/baseline/`.
5. Baseline sensitif konfigurasi: run per-seri 17 Nov (ROI aktif, det 0.913)
   vs run final (tanpa ROI, det 0.947) berbeda deteksi DAN koordinat wrist
   (median 4.3 px) pada video sama. Baseline harus selalu diregenerasi dengan
   skrip setiap kali konfigurasi ekstraksi berubah.

## Yang sudah ada dari rencana (sebelum dokumen ini)

- Ekstraksi pose sudah berjalan ujung-ke-ujung pada 12 klip dan teruji di Kaggle.
- `posecore` — paket pose terpisah tanpa torch, angka **identik 0.000000 px**
  dengan `mpstick` (terverifikasi `tests/test_identik.py`), siap dipakai server.
- Penanganan missing: baris tanpa pose = NaN semua kolom `*_v`, dipisah dari
  visibility rendah; imputasi gap pendek ada di tahap fitur (`max_gap`), bukan di ekstraksi.
- Data raw tidak pernah ditimpa filter — smoothing hanya pada lintasan tongkat
  (keputusan terukur: despike body menghancurkan 60% sinyal pembeda kelas).

## Yang belum (sisa pekerjaan, urutan sesuai roadmap)

1. Stage 0 selesai: `scripts/baseline_report.py` menulis `baseline_pose_report.json`
   + `baseline_landmark_analysis.csv` dari CSV pose (tanpa torch/mediapipe).
2. Stage 1 **selesai 4/4 klip** (`docs/HASIL-STAGE1-MODE.md`): VIDEO unggul
   pose_rate 1.000 vs 0.929, jitter 0.92 vs 3.35 px, fps 30.5 vs 21.6.
3. Stage 2 **selesai 4 klip** (`docs/HASIL-STAGE2-MODEL.md`): full dipertahankan;
   heavy 2.1x lebih lambat tanpa keunggulan konsisten; lite tercepat tapi
   kehilangan pose di s01.
4. Stage 3: analisis temporal (kecepatan, akselerasi, missing streak) — **berikutnya**.
   Wajib sebelum memutuskan filter, dan wajib untuk memastikan jitter rendah
   VIDEO bukan penghalusan yang membunuh gerakan cepat.
5. Stage 4: **selesai** (`docs/HASIL-STAGE4-FILTER.md`) — raw dipertahankan;
   trade-off filter monoton, perbaikan harus terarah.
6. Stage 5: **selesai** (`docs/HASIL-STAGE5-FLAGS.md`) — quality flags per
   frame×landmark; 95 anomali terverifikasi piksel; bukti keras WAJIB piksel
   (kelas spike_terisolasi saja terbukti 0% off-body).
7. Stage 6: laporan evaluasi komparatif + (opsional) ground truth manual sampel frame.
8. Stage 7: bekukan konfigurasi final, jalankan seluruh klip, bandingkan baseline.

Catatan cakupan: replikasi 12 klip penuh butuh sesi Kaggle — hanya 4 klip
(`annotasi/dataset01/clips/`) yang ada di device ini; semua angka di atas
berasal dari 300 frame pertama tiap klip.

Estimasi dokumen: 7–12 hari kerja. Gerbang sebelum anotasi tongkat: seluruh
butir §5 dokumen — belum satu pun selesai secara formal (laporan/ambang belum ada).
