# Hasil Eksperimen Pose — Stage 2: Model Lite vs Full vs Heavy

Tanggal: 23 November 2026. Alat: `scripts/compare_pose_config.py`.
`max_side=720`, `stride=1`, ROI dimatikan, 300 frame pertama per klip,
ambang visibility 0.5.

Bukti model: semua varian diunduh dari repositori resmi MediaPipe
(`pose_landmarker_{lite,full,heavy}.task`, float16) dan di-cache di
`/home/farharzl/.cache/posecore/` + `/tmp/`. Ukuran: lite 5.8 MB, full 9.4 MB,
heavy 30.7 MB.

## Hasil VIDEO mode (jalur yang direkomendasikan Stage 1) — 3 klip

| klip | cfg | pose | wrist L/R | elbow L/R | jitter | fps |
|---|---|---|---|---|---|---|
| s01 | lite | 0.990 | 1.000 / 0.973 | 1.000 / 0.990 | 1.18 | 34.9 |
| s01 | full | 1.000 | 0.927 / 0.980 | 0.923 / 0.983 | 0.97 | 32.4 |
| s01 | heavy | 1.000 | 1.000 / 0.957 | 0.997 / 1.000 | 0.90 | 15.5 |
| s03 | lite | 1.000 | 1.000 / 0.980 | 1.000 / 0.980 | 1.11 | 34.8 |
| s03 | full | 1.000 | 0.993 / 0.980 | 0.987 / 0.977 | 0.98 | 32.1 |
| s03 | heavy | 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.83 | 15.4 |
| s04 | lite | 1.000 | 0.947 / 0.947 | 0.887 / 0.830 | 0.78 | 34.7 |
| s04 | full | 1.000 | 1.000 / 0.970 | 0.847 / 0.937 | 0.65 | 32.1 |
| s04 | heavy | 1.000 | 0.930 / 0.927 | 0.807 / 0.843 | 0.68 | 15.1 |

Rata-rata 3 klip VIDEO:

| cfg | pose | wrist L | wrist R | elbow L | elbow R | jitter | fps |
|---|---|---|---|---|---|---|---|
| lite | 0.997 | **0.982** | 0.967 | **0.962** | 0.933 | 1.02 | **34.8** |
| full | 1.000 | 0.973 | 0.977 | 0.919 | **0.966** | 0.87 | 32.2 |
| heavy | 1.000 | 0.977 | 0.961 | 0.935 | 0.948 | **0.80** | 15.1 |

## Hasil IMAGE mode (pembanding, hanya s01)

| cfg | pose | wrist L/R | elbow L/R | jitter | fps |
|---|---|---|---|---|---|
| lite | 0.853 | 0.957 / 0.926 | 0.941 / 0.949 | 4.28 | 26.0 |
| full | 0.843 | 0.818 / 0.901 | 0.854 / 0.905 | 3.71 | 24.4 |
| heavy | 0.873 | 0.847 / 0.882 | 0.889 / 0.897 | 3.54 | 13.1 |

## Interpretasi

1. **Selisih antar model kecil; selisih antar mode besar.** Pada VIDEO mode
   ketiga varian hampir setara (pose 1.000 di semua klip kecuali lite/s01;
   visibility wrist–elbow berada di 0.83–1.00 untuk semua varian). Pilihan
   running mode (Stage 1) memberi dampak jauh lebih besar daripada pilihan model.
2. **Tidak ada varian yang menang mutlak pada wrist+elbow:**
   - lite: wrist L tertinggi (0.982), tercepat (34.8 fps), tapi pose_rate 0.990
     (1 klip punya frame tanpa pose) dan elbow R terendah di s04 (0.830).
   - full: paling stabil — pose 1.000 di 3/3, elbow R tertinggi (0.966).
   - heavy: jitter terendah (0.80), tapi 2x lebih lambat (15 fps) dengan
     keuntungan visibilitas yang tidak konsisten (elbow L/R di s04 justru
     terendah dari ketiganya: 0.807/0.843).
3. **Biaya vs manfaat heavy tidak sebanding** untuk kasus ini: 2.1x lebih lambat
   dari full, visibility tidak lebih baik secara konsisten, jitter hanya lebih
   baik 0.07 px. Di CPU lokal heavy bahkan di bawah realtime.
4. **Keputusan berbasis angka (kriteria Stage 2):** pertahankan **full** sebagai
   default. lite adalah kandidat kedua jika throughput jadi kebutuhan utama —
   tapi perlu dicek dulu kenapa ia satu-satunya yang kehilangan pose di s01.

## Yang belum selesai

- Uji model hanya di 300 frame pertama; replikasi ke 12 klip penuh menyusul.
- Lite vs full pada klip di mana lite kehilangan pose perlu diperiksa frame-nya
  (s01, apakah di awal gerakan atau pola oklusi tertentu).
- Semua catatan tetap: detection/visibility ≠ akurasi posisi.

## Artefak

```
annotasi/exp/stage2_model/
├── tracking_comparison.json          # s01 IMAGE (lite/full/heavy)
├── pose_{lite,full,heavy}_image.csv
├── landmark_visibility.csv
└── video_s01/ video_s03/ video_s04/  # per klip, mode VIDEO
```

Cara mengulang:

```bash
python scripts/compare_pose_config.py \
  --clip annotasi/dataset01/clips/series_01.mp4 \
  --variant lite --variant full --variant heavy --mode VIDEO \
  --max-frames 300 --out annotasi/exp/stage2_model/video_s01
```
