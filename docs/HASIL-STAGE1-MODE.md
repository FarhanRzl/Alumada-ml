# Hasil Eksperimen Pose — Stage 1: IMAGE vs VIDEO mode

Tanggal: 23 November 2026. Alat: `scripts/compare_pose_config.py`.
Model: `pose_landmarker_full.task` (float16), `max_side=720`, `stride=1`,
**ROI dimatikan** (`roi_enabled=False`) di kedua konfigurasi, klip sama,
300 frame pertama per klip, ambang visibility 0.5.

## Perubahan kode yang memungkinkan eksperimen

`posecore/posecore/pose.py`:

1. `PoseConfig` dapat dua tombol baru: `model_variant` (lite/full/heavy) dan
   `running_mode` (IMAGE/VIDEO). Default tetap `full` + `IMAGE` — konfigurasi
   lama tidak berubah.
2. `_TasksPoseAdapter` mendukung `detect_for_video(image, timestamp_ms)`:
   timestamp dari waktu frame NYATA (`t * 1000`), dan kalau tidak naik
   (frame duplikat), dinaikkan 1 ms daripada gagal — monoton tetap terjaga.
3. Pada VIDEO mode, ROI recheck dimatikan otomatis (ia memproses ulang frame
   lama dan akan melanggar monoton timestamp).
4. `_download_pose_model(variant)` — semua varian bisa diunduh; env
   `POSECORE_POSE_MODEL` hanya berlaku untuk varian `full` agar tidak menunjuk
   model yang salah.

## Hasil terukur — 4 klip × 300 frame

| klip | cfg | pose_rate | wrist L/R | elbow L/R | jitter px | spike | fps |
|---|---|---|---|---|---|---|---|
| s01 | IMAGE | 0.843 | 0.818 / 0.901 | 0.854 / 0.905 | 3.71 | 0.057 | 21.0 |
| s01 | VIDEO | **1.000** | 0.927 / 0.980 | 0.923 / 0.983 | **0.97** | 0.148 | 31.3 |
| s02 | IMAGE | 0.997 | 0.759 / 0.993 | 0.789 / 0.997 | 3.04 | 0.041 | 24.6 |
| s02 | VIDEO | **1.000** | 0.800 / 1.000 | 0.793 / 1.000 | **1.09** | 0.162 | 36.3 |
| s03 | IMAGE | 0.923 | 0.924 / 0.888 | 0.913 / 0.866 | 3.67 | 0.099 | 18.5 |
| s03 | VIDEO | **1.000** | 0.993 / 0.980 | 0.987 / 0.977 | **0.98** | 0.174 | 21.8 |
| s04 | IMAGE | 0.953 | 0.937 / 0.920 | 0.829 / 0.888 | 2.99 | 0.113 | 22.3 |
| s04 | VIDEO | **1.000** | 1.000 / 0.970 | 0.847 / 0.937 | **0.65** | 0.168 | 32.4 |

**Rata-rata 4 klip:**

| cfg | pose | wrist L | wrist R | elbow L | elbow R | jitter | spike | fps |
|---|---|---|---|---|---|---|---|---|
| IMAGE | 0.929 | 0.860 | 0.926 | 0.846 | 0.914 | 3.35 | 0.078 | 21.6 |
| VIDEO | **1.000** | **0.930** | **0.983** | **0.888** | **0.974** | **0.92** | 0.163 | **30.5** |

## Interpretasi (dan yang belum bisa disimpulkan)

1. **VIDEO mode unggul konsisten di semua metrik terukur**: pose_rate 100%
   di 4/4 klip, visibility wrist +7 poin (L) dan +6 poin (R), elbow +4/+6,
   jitter turun ~3.6x (3.35 → 0.92 px), dan proses ~40% lebih cepat di CPU
   (30.5 vs 21.6 fps).
2. **Spike rate VIDEO lebih tinggi (0.163 vs 0.078)** — perlu dibaca hati-hati.
   Jitter median VIDEO sangat kecil, sehingga ambang 6x median jadi ketat;
   distribusi kecepatan wrist menunjukkan IMAGE justru punya langkah ekstrem
   lebih besar (s02: p99 IMAGE 137 px/frame vs VIDEO 107; s01: max 186 vs 71).
   Lonjakan IMAGE lebih besar, lonjakan VIDEO lebih sering-tapi-kecil. Ini
   hipotesis yang harus diuji di Stage 3, bukan kesimpulan.
3. **Koordinat beda antar mode**: median selisih wrist IMAGE vs VIDEO 2–5 px,
   p95 hingga 40–108 px pada frame tertentu. Semua koordinat VIDEO berada
   dalam bingkai (1.000 di 4/4 klip). Selisih ini berarti hasil mode lama dan
   baru TIDAK bisa dicampur dalam satu dataset.
4. **Belum bisa disimpulkan**: akurasi posisi. Semua angka di atas adalah
   deteksi/visibilitas/konsistensi. Klaim akurasi tetap butuh anotasi landmark
   manual pada sampel frame (prinsip dokumen §8).

## Kesimpulan sementara Stage 1

VIDEO mode adalah kandidat kuat pengganti IMAGE sebagai konfigurasi default,
dengan dua syarat sebelum diputuskan:

- Replikasi pada 12 klip penuh (bukan 300 frame pertama), termasuk klip dengan
  pose sulit — s01 dan s03 adalah tempat IMAGE paling rapuh (0.843, 0.923).
- Stage 3 (analisis temporal) memastikan jitter rendah VIDEO bukan smoothing
  yang menghilangkan gerakan cepat asli — lihat poin 2 di atas.

## Artefak

```
annotasi/exp/stage1_mode/
├── tracking_comparison.json      # s02 (folder root) + ringkasan
├── pose_full_image.csv / pose_full_video.csv
├── landmark_visibility.csv
├── s01/ s03/ s04/                # pola sama per klip
```

Cara mengulang:

```bash
POSECORE_POSE_MODEL=/home/farharzl/.cache/posecore/pose_landmarker_full.task \
python scripts/compare_pose_config.py \
  --clip annotasi/dataset01/clips/series_01.mp4 \
  --mode IMAGE --mode VIDEO --variant full --max-frames 300 \
  --out annotasi/exp/stage1_mode/s01
```
