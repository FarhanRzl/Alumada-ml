# Stage 3 — Analisis Temporal (konfigurasi: VIDEO + Full, data raw)

Tanggal: 23 November 2026. Alat: `scripts/stage3_temporal.py` (logika **v2**, diperbaiki).
Validator piksel: `scripts/stage3_validate_frames.py`.
Sumber: 4 klip × 300 frame, `pose_full_video.csv` dari `annotasi/exp/stage1_mode/`.
Data **raw** — tidak ada smoothing, tidak ada imputasi, CSV tidak diubah.

> **PERINGATAN: dokumen ini menggantikan versi sebelumnya.** Laporan Stage 3
> pertama menyimpulkan "tidak ada satu pun spike keras". Kesimpulan itu
> **artefak rumus**, bukan temuan data — lihat §3.0. Seluruh keluaran sudah
> diregenerasi. Versi lama disimpan di `annotasi/exp/stage3_temporal_v1_old/`.

---

## 3.0 Audit: bug yang ditemukan dan diperbaiki

Sepuluh cacat ditemukan. Yang paling menentukan satu:

**`isolation` lama tidak mungkin melewati 1.0 (bug fatal).**

```python
# lama
isol = |p[i+1] - mid(p[i], p[i+2])| / (0.5*(|p[i+1]-p[i]| + |p[i+2]-p[i+1]|))
```

Karena `|p[i+1] - mid(p[i],p[i+2])| = |step_in - step_out| / 2`, maka pembilang
selalu `<= (step_in + step_out)/2 = penyebut`. Jadi **isolasi ≤ 1.0 selalu**
(ketaksamaan segitiga). Kriteria keras `isolation > 1.0` **tidak pernah bisa
menyala**. Laporan lama menyebut "isolasi maksimum 1.000" — itu batas
matematis, bukan hasil pengukuran.

Denom diganti `median_step` klip×landmark (rasio simpangan terhadap langkah
khas). Contoh sintetis: spike 40 px pada baseline 5 px → isolasi lama **0.883**
(tidak lolos), isolasi baru **4.00** (lolos). Di data nyata isolasi baru
mencapai **74.1**. Diverifikasi `--self-test`.

Bug lain yang diperbaiki:

| # | Masalah | Akibat | Perbaikan |
|---|---|---|---|
| 2 | koherensi dari indeks `d[i]` (blet), bukan indeks frame | geser 1 frame | semua seri berpusat indeks frame |
| 3 | akselerasi menulis `a[i-1]` untuk langkah `(i, i+1)` | label salah 1, frame terakhir hilang | akselerasi berpusat `a[i-1]→a[i]` pada indeks frame |
| 4 | `monoton` dihitung tapi tak dipakai; `dt<=0` → velocity negatif | tak terdeteksi | divalidasi + fallback ke `frame/fps` |
| 5 | `t` dipercaya begitu saja | galat timestamp tak terlihat | divergensi `t` vs `frame/fps` diukur & dilaporkan |
| 6 | visibilitas pakai `vis[i]` untuk langkah `i→i+1` | visibilitas salah frame | `vis_pair = min(vis[i], vis[i+1])` |
| 7 | ambang "diam" untuk jitter tanpa dasar absolut | tak dapat diaudit | rumus eksplisit + `n_quiet` + `noise_floor_px` |
| 8 | durasi missing streak dari median dt | rapuh | dari fps & kolom `frame` |
| 9 | `main()` memakai global `out_rows_metric` yang tak ada | **skrip crash** saat dijalankan | state lokal eksplisit |
| 10 | referensi pinggul/bahu pakai `nan_to_num` (missing→0) | memalsukan "tubuh diam" | nan-aware |

Kesalahan metrik yang juga diperbaiki: **frame vs indeks langkah**. Dulu baris
spike `frame=1` menjawab "disp di frame 1", padahal `disp_px` adalah langkah
**0→1**. Kini ada `frame` (awal) + `landing_frame` (akhir), konsisten.

---

## 3.1 Timestamp dan kontinuitas

| klip | frame | kontigu | monoton | dt sumber | fps | max\|t − frame/fps\| |
|---|---|---|---|---|---|---|
| series_01..04 | 300 masing-masing | True | True | `kolom_t` | 30.03 | 0.010 s |

Tidak ada gap, duplikat, atau frame mundur. Kolom `t` konsisten dengan
`frame/fps` (simpangan ≤ 0.01 s = 1/3 frame). Semua kecepatan boleh dibagi `dt`.

## 3.2 Displacement dan velocity (px/detik)

Wrist, gabungan 4 klip:

| landmark | p50 | p90 | p99 | max |
|---|---|---|---|---|
| wrist L | 55.5 | 570.8 | 2707.6 | 3674.7 |
| wrist R | 43.6 | 345.9 | 1544.7 | 2701.8 |

Identik dengan hitungan independen pada audit ZIP (s01 55.3/403.4/1004;
s03 62.9/857.1/3269). Pipeline tervalidasi silang.

## 3.3 Jitter (deviasi |p[i+1] − mid(p[i], p[i+2])| saat landmark diam)

Set "diam": langkah masuk, keluar, dan saat ini semuanya ≤ 1.5× median, dan
`vis_pair ≥ 0.5`. `n_quiet` dilaporkan agar dapat diaudit.

| klip | wrist L | wrist R | elbow L | elbow R | bahu L / R | n_quiet |
|---|---|---|---|---|---|---|
| s01 | 0.33 | 0.27 | 0.19 | 0.26 | 0.16 / 0.21 | 183–214 |
| s02 | 0.63 | 0.78 | 0.70 | 0.36 | 0.16 / 0.15 | 164–217 |
| s03 | 0.46 | 0.37 | 0.47 | 0.32 | 0.19 / 0.18 | 197–215 |
| s04 | 0.22 | 0.17 | 0.12 | 0.15 | 0.09 / 0.10 | 179–213 |

**Lantai noise bahu (referensi landmark yang tidak di-drill): 0.095–0.187 px.**
Jadi jitter wrist 0.12–0.78 px hanya 1.2–4.2× lantai noise. Sebagian besar
adalah noise deteksi, bukan "getaran" yang bisa dihilangkan filter tanpa
mengorbankan sinyal. **Kesimpulan lama "jitter sub-piksel, filter tak berguna"
tetap berlaku** — dan kini punya dasar absolut.

## 3.4 Kandidat spike (kriteria keras yang benar-benar bisa menyala)

Kriteria: `dev > max(6×σ_MAD, 2 px)` **DAN** `vis_pair ≥ 0.5`
**DAN** bukan pergeseran kaku seluruh tubuh.

Hasil: **700 kandidat** dari 7.176 langkah (9.8%).

| klasifikasi | jumlah | arti |
|---|---|---|
| `spike_berkelompok` | **494** | berbalik arah (ret < 1) dengan landmark lain ikut bergerak |
| `gerakan_cepat_berlanjut` | 102 | bergerak cepat tapi tetap di garis lintasan (`sharpness < 0.35`) |
| `kandidat_spike_vis_rendah` | 58 | `vis_pair < 0.5` |
| `spike_terisolasi` | **46** | berbalik arah, tanpa dukungan landmark tetangga |

> Bandingkan laporan lama: "**0** spike keras". Angka itu berasal dari ambang
> yang mustahil. Dengan ambang yang berfungsi, ada 540 kandidat berbalik-arah.

Konsekuensinya untuk keputusan: **tidak benar bahwa data ini bersih dari
anomali.** Yang benar: mayoritas (102) adalah gerakan cepat asli, dan 540
sisanya butuh pemeriksaan piksel (§3.6).

## 3.5 Signature yang menonjol

Semua kandidat teratas punya pola sama: `dev ≈ disp`, `return_ratio ≈ 0.05–0.3`,
`koherensi ≈ −1.0`. Artinya titik balik arah penuh — osilasi cepat (sparring),
bukan titik terlempar tunggal. Contoh s03 left_wrist f240: dev 95.4 px, disp
100.4 px, ret 0.052, koh −1.0.

Tapi satu klaster menyimpang dari penjelasan "gerakan asli":

**Anomali s03 `left_elbow`, frame 225–266 (satu run, 35 frame).**
`dev` p50 = 12.8 px di dalam run, **0.9 px di luarnya**. Instabilitas elbow p95:
s03 left = **26.7 px** vs s03 right = 4.6 px, s01 = 5.3, s04 = 5.1. Ini cacat
**kiri-saja** di satu klip — bukan karakter gerakan.

## 3.6 Validasi terhadap piksel (bukan mata)

Validator siluet: latar = median klip; landmark harus berada di dalam
foreground. Pembanding: frame acak.

| kelompok | di luar siluet | jarak |
|---|---|---|
| baseline (frame acak) | 0 – 1.1 % | — |
| `gerakan_cepat_berlanjut` | 0.98 % | — |
| `spike_berkelompok` | 1.8 % | — |
| `spike_terisolasi` | **15.2 %** | 4–14 px dari tepi tubuh |

`spike_terisolasi` **15× lebih sering** keluar dari silhouette dibanding kelas
"gerakan cepat". Ini konfirmasi kuantitatif pertama (dari piksel, bukan
asumsi) bahwa label `spike_terisolasi` menangkap cacat nyata, terkonsentrasi
di s03 left_elbow dan s02.

Sifat cacat: 8–14 px **di luar tepi tubuh** — anomali tepi/limb, bukan
kehilangan tracking total (bukan lompatan ratusan px ke latar). Terkonfirmasi
di piksel untuk f240/f244 (jarak 11.2/13.0 px).

**Batas kejujuran:** validator ini mengukur "di dalam/keluar silhouette", bukan
"apakah itu benar-benar pergelangan tangan". Titik bisa berada di dalam tubuh
tapi salah tempat. Vonis akhir tetap butuh anotasi manual. Montase untuk
diperiksa mata ada di `annotasi/exp/stage3_temporal/overlays/` dan
`review_overlays_offbody/`.

## 3.7 Uji aliran optik — dan mengapa TIDAK dipakai

Lucas-Kanade pada patch landmark **saturasi** untuk perpindahan besar:

- korelasi CSV vs aliran hanya **r = 0.72**;
- pada lompatan CSV 41.7 px, LK melaporkan 15.8 px (under-report);
- template matching global memberi 372 px tetapi terkonfundasi tekstur
  (pola berulang tongkat ditandai di tempat salah, `peak` 0.52).

Akibatnya "aliran kecil" **bukan** bukti artefak: LK gagal justru pada gerak
besar. Karena itu aliran dilaporkan sebagai informasi, **bukan filter**
(`--no-flow` untuk melewatinya).

## 3.8 Missing streak

`missing_streak_analysis.csv` **kosong** — tidak ada landmark tanpa koordinat
di 4×300 frame. Konsisten pose_rate VIDEO 1.000. Stage 5 belum punya data gap
nyata dari klip ini.

---

## Kesimpulan untuk Stage 4

1. **Jitter bukan masalah utama**, sekarang dengan dasar absolut: 0.09–0.78 px
   vs lantai noise 0.095–0.187 px. Ruang perbaikan kecil; risiko kehilangan
   gerakan lebih besar.
2. **ADA anomali nyata**, kebalikan dari laporan lama: `spike_terisolasi` (46)
   keluar silhouette pada laju 15.2 % (baseline ≤ 1.1 %), terkonsentrasi di
   **s03 left_elbow** (satu run 35 frame) dan **s02**.
3. **Prioritas perbaikan bukan filter global**, melainkan penanganan klaster
   s03 left_elbow — filtering difus akan menggeser seluruh lintasan untuk
   memperbaiki satu landmark.
4. **Wajib sebelum mengklaim hasil:** anotasi manual 10–15 frame dari
   `spike_frames_for_review.csv`. Tanpa itu, semua klasifikasi tetap kandidat.
5. **Stage 4 terkontrol:** bandingkan Raw / One Euro / Savitzky-Golay pada klip
   paling menantang (s02, s03), dan ukur **pergeseran waktu puncak** dan
   **apakah event berbalik-arah dipertahankan** — bukan sekadar penurunan jitter.

## Artefak

```
annotasi/exp/stage3_temporal/
├── temporal_metrics.csv          (per frame × landmark: x,y,vis,step,v,a,dev,ret,coh,…)
├── velocity_analysis.csv         (persentil + konteks per klip×landmark)
├── acceleration_analysis.csv
├── jitter_analysis.csv           (jitter px + n_quiet + noise_floor)
├── spike_analysis.csv            (700 kandidat + isolasi/sharpness/ret + skor_kecurigaan)
├── spike_frames_for_review.csv   (48 kandidat prioritas untuk validasi manual)
├── candidate_pixel_validation.csv(basil uji siluet per kandidat)
├── baseline_offbody_rate.csv     (laju baseline)
├── visibility_vs_spike.csv
├── missing_streak_analysis.csv   (kosong = tidak ada gap)
├── temporal_report.json          (integritas timestamp per klip)
├── overlays/                     (montase frame untuk diperiksa mata)
├── review_overlays_offbody/      (montase kandidat di luar silhouette)
└── plots/ wrist_velocity.png, wrist_acceleration.png,
           landmark_trajectory.png, visibility_vs_spike.png
annotasi/exp/stage3_temporal_v1_old/   (keluaran lama, untuk pembanding)
```

Cara mengulang:

```bash
python scripts/stage3_temporal.py \
  annotasi/exp/stage1_mode/pose_full_video.csv \
  annotasi/exp/stage1_mode/s01/pose_full_video.csv \
  annotasi/exp/stage1_mode/s03/pose_full_video.csv \
  annotasi/exp/stage1_mode/s04/pose_full_video.csv \
  --out annotasi/exp/stage3_temporal

python scripts/stage3_temporal.py --self-test        # verifikasi invarian

python scripts/stage3_validate_frames.py \
  --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
         annotasi/exp/stage1_mode/s01/pose_full_video.csv \
         annotasi/exp/stage1_mode/s03/pose_full_video.csv \
         annotasi/exp/stage1_mode/s04/pose_full_video.csv \
  --clips-dir annotasi/dataset01/clips \
  --candidates annotasi/exp/stage3_temporal/spike_analysis.csv \
  --out annotasi/exp/stage3_temporal --overlays 2 --no-flow
```
