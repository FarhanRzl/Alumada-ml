# Stage 5 — Landmark Quality Flags (raw tetap utuh)

Tanggal: 24 November 2026. Alat:
`scripts/stage5_quality_flags.py` (penandaan) +
`scripts/stage5_verify_flags.py` (verifikasi piksel independen).

Sumber: 4 klip × 300 frame, CSV pose Stage 1 (VIDEO + Full, raw),
kandidat & run Stage 3 (`spike_analysis.csv`), bukti piksel Stage 3
(`candidate_pixel_validation.csv`).

**Koordinat raw TIDAK diubah** — md5 keempat CSV sumber diverifikasi identik
sebelum dan sesudah Stage 5. Cacat ditandai, bukan diperbaiki; keputusan
pakai/buang/imputasi diserahkan ke konsumen data.

## Desain

**Unit cacat = run (klaster), bukan frame tunggal.** Dasar: anomali s03
left_elbow berbentuk satu run 35 frame (dev p50 12.8 px di dalam vs 0.9 px
di luar). Kalau satu anggota run terbukti cacat di piksel, seluruh run
dicurigai — dipropagasi ke semua framenya.

**Keyakinan sebagai kolom boolean terpisah** (`flag_*`), bukan satu label
paksaan, supaya konsumen bisa membobot sendiri. `quality_flag` hanya label
ringkas dengan prioritas:

| label | arti |
|---|---|
| `tidak_terdeteksi` | koordinat NaN / pose_detected ≠ 1 |
| `anomali` | anggota run terbukti DI LUAR siluet (bukti piksel) |
| `vis_rendah` | visibility < 0.5 meski terdeteksi |
| `kandidat_lemah` | kandidat Stage 3 tanpa bukti piksel |
| `ok` | sisanya |

## Hasil (7.200 baris = 4 klip × 300 frame × 6 landmark)

| label | n | % |
|---|---|---|
| ok | 6.284 | 87,28 |
| kandidat_lemah | 562 | 7,81 |
| vis_rendah | 259 | 3,60 |
| anomali | **95** | **1,32** |
| tidak_terdeteksi | 0 | 0,00 |

8 run berbukti piksel — top-3:

| klip | landmark | run | frame | anggota off-body |
|---|---|---|---|---|
| s03 | left_elbow | 6 (35 f) | 225–266 | 12 |
| s04 | right_wrist | 48 (24 f) | 201–232 | 2 |
| s02 | right_elbow | 32 (9 f) | 285–295 | 1 |

`vis_rendah` tervalidasi silang terhadap CSV: hitungan langsung `(v < 0.5)`
identik dengan flag di semua klip × landmark (paling terlihat s02: left_elbow
62, left_wrist 54 dari 300 frame).

## Verifikasi piksel INDEPENDEN (bukan sirkular)

`stage5_verify_flags.py` membangun ulang latar dari video (tidak memakai
keluaran Stage 3) dan mengukur laju off-body di dalam wilayah flag vs kontrol
(frame sama, tanpa flag):

| wilayah | off-body | kontrol |
|---|---|---|
| s02 left_wrist (flag) | 3/11 = **27,3%** | 2/289 = 0,7% |
| s02 right_elbow (flag) | 2/15 = **13,3%** | 1/285 = 0,4% |
| s03 left_elbow (flag) | 12/35 = **34,3%** | 15/265 = 5,7% |
| s04 right_wrist (flag) | 2/24 = **8,3%** | 0/276 = 0,0% |
| s01 right_elbow (flag) | 1/5 = 20,0% | 0/295 = 0,0% |

Semua wilayah flag **8–40× laju kontrol** → flag menangkap cacat nyata,
bukan noise.

## Temuan yang mengubah kriteria (penting untuk Stage 6)

1. **Kelas `spike_terisolasi` saja TIDAK cukup sebagai bukti keras.** Versi
   awal flag menandai run berdasar keanggotaan kelas itu (46 frame).
   Verifikasi piksel independen membongkarnya: run s03 left_wrist f225–262
   (22 anggota `spike_terisolasi`) = **0/37 off-body** saat diuji langsung.
   Kriteria diperketat ke bukti piksel saja → 95 frame `anomali`, semua
   terverifikasi 8–40× di atas kontrol.
2. **Koreksi terhadap Stage 3:** anomali s03 f225–262 mencakup left_elbow
   DAN left_wrist di spike_analysis, tapi hanya left_elbow yang terbukti
   off-body di piksel. left_wrist bergerak tidak wajar di wilayah sama
   (run 37 frame, dev tinggi) namun tetap di dalam tubuh — diklasifikasi
   `kandidat_lemah`, bukan `anomali`.
3. `run_id` Stage 3 dihitung **per klip × landmark** (bukan unik global) —
   kunci join wajib tiga kolom. Versi awal yang mengelompokkan per run_id
   saja menghasilkan 7,88% outlier_run (false positive masif), dibuang.

## Implikasi untuk Stage 6

- 95 frame `anomali` (1,32%) adalah kandidat eksklusi/imputasi terarah —
  persis klaster yang Stage 4 tunjukkan tidak boleh diperbaiki filter global.
- 259 frame `vis_rendah` terkonsentrasi di wrist/elbow kiri s02 (62+54) —
  cocok dengan baseline visibility wrist 0.63/0.65.
- Karena `tidak_terdeteksi` = 0 (VIDEO mode, pose_rate 1.000), pipeline
  Stage 6 tidak perlu menangani gap — cukup flag piksel + visibility.

## Artefak

```
annotasi/exp/stage5_flags/
├── quality_flags.csv              (7.200 baris: 4 flag boolean + run info + label)
├── quality_summary.csv            (per klip × landmark × label)
├── quality_report.json            (ambang, sumber bukti, 8 run keras)
└── flag_pixel_verification.json   (verifikasi independen per klip × landmark)
```

Cara mengulang:

```bash
python scripts/stage5_quality_flags.py \
  --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
         annotasi/exp/stage1_mode/s01/pose_full_video.csv \
         annotasi/exp/stage1_mode/s03/pose_full_video.csv \
         annotasi/exp/stage1_mode/s04/pose_full_video.csv \
  --spikes annotasi/exp/stage3_temporal/spike_analysis.csv \
  --pixel annotasi/exp/stage3_temporal/candidate_pixel_validation.csv \
  --out annotasi/exp/stage5_flags

python scripts/stage5_verify_flags.py \
  --flags annotasi/exp/stage5_flags/quality_flags.csv \
  --clips-dir annotasi/dataset01/clips \
  --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
         annotasi/exp/stage1_mode/s01/pose_full_video.csv \
         annotasi/exp/stage1_mode/s03/pose_full_video.csv \
         annotasi/exp/stage1_mode/s04/pose_full_video.csv \
  --out annotasi/exp/stage5_flags
```

## Batasan

- 4 klip × 300 frame pertama — bukan seluruh 12 klip (butuh sesi Kaggle).
- `flag_anomali` bergantung pada cakupan validasi piksel Stage 3 (700
  kandidat diuji); kandidat di luar itu tidak punya bukti dan hanya
  `kandidat_lemah`. Kalau Stage 6 memvalidasi lebih banyak frame, flag
  bisa diperketat ulang dengan cara yang sama.
- Verifikasi piksel mengukur "di dalam/keluar siluet", bukan "posisi
  benar" — titik di dalam tubuh tapi salah tempat tetap butuh anotasi manual.
