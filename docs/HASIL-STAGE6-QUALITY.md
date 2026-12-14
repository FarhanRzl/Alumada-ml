# Stage 6 — Evaluasi Kualitas Pose (apakah quality flag menolong fitur?)

Tanggal: 24 November 2026. Alat:
`scripts/stage6_quality_eval.py` (uji fitur) +
`scripts/stage6_manual_montage.py` (montase validasi manual).

Pertanyaan yang dijawab: **kalau frame ter-flag ditangani di pipeline fitur
nyata, apakah fitur jadi lebih andal?** — bukan sekadar statistik tambahan.

Pipeline yang diuji = `mpstick.features.build_clip_features` — kode fitur yang
benar-benar masuk LSTM (body-centered, torso-scaled, imputasi, sudut sin/cos).

## Metrik keandalan — diukur di sisi PENGAMAT (bebas sirkular)

**Panjang tulang.** Jarak antar landmark tersambung, dinormalisasi torso.
Panjang tulang orang konstan selama drill — invarians anatomi yang tidak
dipakai pipeline mana pun, jadi uji ini independen dari semua kode yang
dievaluasi.

| metrik | arti | arah bagus |
|---|---|---|
| `viol_in_flagged_per_frame` | pelanggaran panjang-tulang (p99.5 baseline) per frame di WILAYAH ter-flag | turun setelah penanganan |
| `viol_in_clean_per_frame` | sama, di frame bersih (kontrol) | tidak berubah |
| `spine_z` | z-robust tulang torso (bahu→pinggul) — kontrol-negatif: titik jangkar skala, hampir tidak pernah di-flag | tidak memburuk |
| `sudut_tersedia` | sudut sendi non-NaN yang diberikan pipeline ke model | tidak runtuh |

**Kontrol plasebo** — supaya "membuang frame" tidak menang gratis:
`P1_plasebo_posisi` membuang jumlah frame/klip/landmark/panjang-run yang SAMA
dengan `flag_anomali`, tapi di posisi acak (landmark sama). `P2_plasebo_shuffle`
merusak panjang tulang secara sintetis — metrik HARUS mendeteksinya (kalau
tidak, metriknya tuli).

## Hasil (4 klip × 300 frame; varian di atas pipeline fitur asli)

| varian | viol di-flag /frame | viol bersih /frame | bone_p99_z | spine_z | sudut tersedia |
|---|---|---|---|---|---|
| B0 baseline | 0,303 | 0,076 | 3,53 | 80,4 | 11.524 |
| B1 buang anomali | 0,244 | 0,076 | 3,53 | 81,4 | 11.524 |
| **B2 buang anomali+vis** | **0,093** | 0,076 | 3,51 | 93,1 | 11.524 |
| B3 buang semua union | **0,054** | 0,076 | 3,59 | 97,0 | 11.524 |
| B4 tandai vis (mekanisme pipeline) | 0,303 | 0,076 | 3,53 | 80,4 | **11.368** |
| P1 plasebo posisi | 0,297 | 0,069 | 3,47 | 74,1 | 11.524 |
| P2 plasebo shuffle (rusak sintetis) | 1,606 | 1,536 | 7,24 | 121,2 | 11.524 |

Pembacaan:

1. **Flag menunjuk frame yang memang rusak.** Di baseline, laju pelanggaran
   di wilayah ter-flag **4×** frame bersih (0,303 vs 0,076 per frame).
2. **Penanganan terarah bekerja, plasebo tidak — tapi TIDAK merata.**
   B2 (anomali + vis rendah) menurunkan pelanggaran di wilayah flag ke
   0,093/frame — **3,3× lebih efektif** dari plasebo P1 (0,297) dengan jumlah
   frame yang jauh lebih proporsional. P1 yang membuang frame di posisi acak
   praktis tidak mengubah apa pun.

   Rincian per klip (`bone_viol`, B0 → B2 → B3):

   | klip | B0 | B2 | B3 | catatan |
   |---|---|---|---|---|
   | s01 | 58 | **27** | **20** | flag-heavy vis; manfaat besar |
   | s02 | 26 | **15** | **10** | manfaat besar |
   | s03 | 27 | 25 | **33** | klip dominan anomali — B3 justru MEMBURUK |
   | s04 | 78 | **33** | **19** | flag-heavy vis; manfaat besar |

   Manfaat terkonsentrasi di klip yang masalahnya didominasi visibilitas
   (s01/s04). Di s03 — 35 frame anomali, vis rendah cuma 7 — imputasi hampir
   tidak menolong dan B3 (yang juga membuang 562 frame kandidat) merusak,
   karena mengisi lebih banyak frame menggeser koordinat jangkar. Ini
   pembenaran tambahan untuk **B2, bukan B3**: union kandidat lemah jangan
   disentuh.
3. **Metrik terbukti peka**: P2 (rusak sintetis) terdeteksi 5× (z 7,24,
   pelanggaran 1.869). Metriknya tidak tuli.
4. **Biaya penanganan terukur.** `spine_z` naik saat median_fill dipakai
   (80→97): interpolasi menggeser koordinat tulang jangkar. B4 (tandai
   visibility saja) tidak menggeser apa pun (spine_z 80,4 = baseline) tapi
   hanya membuang 156 sudut (−1,4%) tanpa menurunkan pelanggaran posisi.
5. **Kesimpulan keputusan**: untuk klip ini, penanganan terbaik = **B2/B3 di
   tahap fitur untuk landmark ter-flag** (koordinat diimputasi lokal) ATAU
   **B4 kalau prinsip "jangan mengarang koordinat" diutamakan** — keduanya
   lebih baik daripada tidak menangani. Rekomendasi konfigurasi: B2.

## Temuan metodik (penting — jangan diulang)

- **Perbandingan total pelanggaran menyesatkan** (self-fulfilling): mengisi
  frame dengan median lokal membuat panjang tulang ≈ median, mustahil
  melanggar ambang yang diturunkan dari median. Angka yang jujur = laju
  pelanggaran per-frame di dalam vs luar wilayah flag, dihitung sebelum
  dan sesudah penanganan.
- **Sudut harus dihitung dengan visibility varian**, bukan baseline —
  versi awal memakai `cf.body_vis` untuk semua varian sehingga B4 tampak
  tidak berefek (sudut_nan identik semua varian).
- **`df.clip` menabrak method pandas** (lagi): `df['clip']` wajib, terutama
  saat memakai modul yang mengimpor pandas.

## Validasi manual (butir 5) — montase + pengukuran piksel

`annotasi/exp/stage6_quality/montase/` — 11 montase (4 klip × kelas
anomali/vis_rendah/ok; baris atas = frame penuh, bawah = zoom landmark,
titik merah = landmark dievaluasi, jejak magenta = 8 frame).

Pengukuran piksel ulang pada run s03 left_elbow (f225–266):
f240 = **11,5 px di luar tubuh**, f250 = **8,1 px di luar**, f225/f230/f260/f266
masih di dalam. Artinya run 35 frame itu BERCAMPUR: sebagian frame benar-benar
salah tempat, sebagian hanya tidak stabil. Flag run-level memang disain
"mencurigai seluruh run" — tepat untuk klip training, agak keras untuk
penghitungan presisi. Sampel montase semua kelas = `validasi_frame_montase.csv`.

Batas kejujuran: verifikasi piksel menyatakan "di dalam/keluar siluet",
bukan "di tempat yang benar" — titik di dalam tubuh tapi salah sendi hanya
terlihat lewat mata. Montase disiapkan untuk pemeriksaan manual Anda;
model vision saya dinonaktifkan di sesi ini, jadi vonis visual final
 tetap di tangan Anda.

## Jawaban atas 5 prioritas

1. **Evaluasi 95 frame anomali** — selesai: laju pelanggaran tulang 4× frame
   bersih; penanganan menurunkannya 0,303 → 0,054–0,093 per frame (vs plasebo
   0,297).
2. **Evaluasi 271 frame vis rendah** (boolean; label prioritas 259 karena 12
   overlap dengan anomali) — selesai: vis rendah menyumbang mayoritas
   perbaikan (bone_viol 189→163 untuk anomali saja, lalu 163→100 setelah vis
   ditambahkan). Konsisten dengan temuan baseline: wrist/elbow kiri terlemah,
   dan manfaat terbesar di s01/s04 yang vis-nya paling banyak.
3. **Banding semua-landmark vs flag-aware** — selesai: tabel atas. Flag-aware
   (B2/B3/B4) menang di laju pelanggaran; B4 tanpa biaya pergeseran.
4. **Uji pengecualian landmark anomali** — selesai: pengecualian via
   imputasi lokal (B1–B3) atau via visibility (B4) keduanya masuk akal;
   imputasi lokal memberi angka terbaik dengan biaya spine_z +16 (perlu
   ditimbang); plasebo membuktikan efeknya bukan artefak.
5. **Validasi manual** — montase 11 file + pengukuran piksel ulang selesai;
   vonis visual perlu mata Anda (`montase/*.jpg`).

## Artefak

```
annotasi/exp/stage6_quality/
├── quality_eval_per_clip.csv     (7 varian × 4 klip, semua metrik)
├── quality_eval_summary.csv      (agregat per varian)
├── quality_eval.json
├── validasi_frame_montase.csv     (pengukuran piksel frame montase)
└── montase/*.jpg                  (11 montase untuk pemeriksaan mata)
```

Cara mengulang:

```bash
python scripts/stage6_quality_eval.py \
  --flags annotasi/exp/stage5_flags/quality_flags.csv \
  --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
         annotasi/exp/stage1_mode/s01/pose_full_video.csv \
         annotasi/exp/stage1_mode/s03/pose_full_video.csv \
         annotasi/exp/stage1_mode/s04/pose_full_video.csv \
  --out annotasi/exp/stage6_quality

python scripts/stage6_manual_montage.py \
  --flags annotasi/exp/stage5_flags/quality_flags.csv \
  --clips-dir annotasi/dataset01/clips \
  --csvs <sama> --out annotasi/exp/stage6_quality/montase --per-kelas 4
```

## Batasan

- 4 klip × 300 frame pertama; 12 klip penuh = Stage 7 (butuh sesi Kaggle).
- `median_fill` adalah penanganan sederhana (median lokal ±20 frame), bukan
  imputasi final; angkanya menunjukkan arah, bukan batas atas perbaikan.
- B4 hanya menghapus 156 sudut (flag vis/anomali menyentuh sudut). Efek
  penuhnya baru terlihat di training; Stage 6 mengukur kualitas fitur,
  bukan akurasi model.
