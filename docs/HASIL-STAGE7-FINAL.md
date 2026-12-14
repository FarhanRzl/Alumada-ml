# Hasil Stage 7 — Finalisasi Pipeline (4 klip penuh)

Tanggal: 2026-11-24 · Konfigurasi beku: `annotasi/exp/stage7_final/FROZEN_CONFIG.json`
`config_sha256 = 2da6d04e407037adc03e7625d4fdaedbbd483e88f5aab73d9a190a62e7660c0b`

## 1. Yang dijalankan

Ekstraksi **durasi penuh** (bukan 300 frame pertama) dengan konfigurasi beku:
`stride=1, max_frames=None, max_side=720, model_variant=full, running_mode=VIDEO,
camera=static, roi_enabled=False` — MediaPipe 0.10.35, Python 3.13.15.

| klip | frame | pose_rate | waktu |
|---|---|---|---|
| series_01 | 879 | 1.0000 | ~28 s |
| series_02 | 744 | 1.0000 | ~24 s |
| series_03 | 882 | 1.0000 | ~28 s |
| series_04 | 1122 | 1.0000 | ~35 s |

Total 3.627 frame, ~32 fps CPU. Artefak: `annotasi/exp/stage7_final/pose_series_0N.csv`
+ `extract_manifest.json` (hash video sumber, hash CSV keluaran, peringatan).

**Determinisme terbukti**: 300 frame pertama tiap klip identik dengan baseline
Stage 1 (selisih median/p95 = 0,000 px pada 6 landmark) — pipeline bisa
direproduksi byte-per-byte.

**Sumber tidak tersentuh**: sha256 video sebelum/sesudah ekstraksi sama; md5
semua CSV Stage 1/3/5 masih OK (`md5sum -c /tmp/raw_md5_before.txt`).

## 2. Kompatibilitas pipeline LSTM — LULUS

`mpstick.features.build_clip_features` → `assemble_matrix('body')` →
`build_sequences(seq_len=48, stride=8)`:

- dim = 85 sesuai `mode_width('body')`
- 435 sekuens dari 4 klip, panjang rata-rata valid konsisten
- **0 NaN** pada seluruh tensor sekuens

Pipeline siap diintegrasikan tanpa perubahan skema.

## 3. Temuan utama: 300 frame pertama TIDAK representatif

Flag penuh (`annotasi/exp/stage7_flags/quality_flags.csv`, 21.762 baris):
ok 79,5% · vis_rendah 13,8% · kandidat_lemah 5,2% · anomali 1,5%.
`vis_rendah` melonjak 3,6% → **13,8%** dibanding sampel 300 frame; distribusi
tidak merata (lonjakan konsentrasi di segmen tertentu, lihat bin per 100 frame).
Putusan berbasis 300 frame saja bias — Stage 8+ wajib pakai durasi penuh.

## 4. KOREKSI PENTING: hasil Stage 6 (B2 "terbaik") ternyata artefak

Pengujian ulang pada data penuh **membatalkan** kesimpulan Stage 6:

1. **`median_fill` (B2) mengganti SELURUH baris** (13 landmark) dengan satu pose
   median yang sama. Panjang tulang baris terimputasi = panjang tulang pose
   median → pelanggaran tulang turun ke ~0 **secara konstruksi**, bukan karena
   kualitas naik. Bukti: repro satu baris, `out[f]==median(tetangga)` persis.
2. **Metrik Stage 6 satu arah** (`bone > p99.5`). Frame anomali off-body justru
   membuat tulang **memendek** (s03 upper_arm_L: p50 0,367 vs p99.5 bersih
   0,531) — mustahil tertangkap metrik satu arah.
3. Uji dua arah per-landmark (|z|>4, MAD dari frame bersih): rasio
   flag:bersih ≈ 1 (median z_flag 0,86 vs z_clean 0,67) — **tidak ada sinyal**
   perbaikan dari imputasi B2 pada panjang tulang.
4. Perbandingan varian pada data penuh (median 4 klip):

| varian | sudut tersedia | tulang buruk (2 arah) |
|---|---|---|
| B0 raw | 0,8547 | 0,0632 |
| B2 imputasi | 0,8547 | **0,0690 (memburuk)** |
| B2 mask vis | 0,8477 | 0,0632 (netral) |

**Kesimpulan revisi**: pada data penuh, B2-imputasi tidak memberi manfaat dan
sedikit merugikan; B2-mask (nol-kan visibility, koordinat utuh) netral. Angka
Stage 6 lama (B2 0,093 vs plasebo 0,297) tidak boleh dikutip lagi.

Yang **tetap valid** dari Stage 5/6:
- Flag `anomali` tetap prediktif non-sirkular: frame ter-flag punya laju sudut
  NaN 0,99 vs 0,36 bersih (rasio 2,4×); `vis_rendah` prediksi sempurna tapi
  tautologis (definisi vis<0,5 = ambang sudut NaN).
- Flag menunjuk frame yang lebih sering tidak tersedia bagi fitur sudut.

## 5. Konfigurasi final yang dibekukan

- **Koordinat: RAW tanpa imputasi** (B0). Tidak ada bukti manfaat B2 di data
  penuh; prinsip Stage 3/4 (jangan ubah raw) terkonfirmasi ulang.
- **Mekanisme yang dipertahankan**: quality flag sebagai **metadata** (kolom
  boolean per frame×landmark), bukan sebagai pengubah koordinat. Konsumen
  fitur boleh mask berdasarkan flag jika perlu.
- Ekstraksi: VIDEO + full + max_side 720 + stride 1 + ROI mati (lihat §1).

## 6. Batasan yang tetap berlaku

1. **4 klip, bukan 12** — 8 klip lain hanya tersedia via Kaggle; pembekuan ini
   berlaku untuk pipeline, belum untuk seluruh dataset.
2. **Akurasi LSTM belum terbukti naik** — evaluasi di sini adalah kualitas
   fitur, bukan hasil training.
3. **Validasi anatomis manual belum final** — montase Stage 6 menunggu
   pemeriksaan mata manusia; temuan s03 left_elbow bercampur (f240/f250 off-body,
   f225/230/260/266 dalam tubuh) masih terbuka.
4. Klip adalah video dataset web (640×360), bukan drill asli beresolusi tinggi.

## 7. Berkas Stage 7

- `annotasi/exp/stage7_final/pose_series_0{1..4}.csv` — ekstraksi penuh
- `annotasi/exp/stage7_final/extract_manifest.json` — hash + statistik
- `annotasi/exp/stage7_final/FROZEN_CONFIG.json` — konfigurasi beku
- `annotasi/exp/stage7_temporal/` — Stage 3 penuh (1.816 kandidat diuji, 104 off-body)
- `annotasi/exp/stage7_flags/quality_flags.csv` — flag penuh (21.762 baris)
- `annotasi/exp/stage7_final/{flag_vs_clean_raw,flag_landmark_bone_2sided,flag_angle_nan_predictive,b2_variant_eval}.csv` — bukti evaluasi
- `scripts/stage7_finalize.py` — extract/compare/freeze (reproduksibel)
