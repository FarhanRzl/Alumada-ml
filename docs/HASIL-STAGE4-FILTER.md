# Stage 4 — Perbandingan Filter Terkontrol (klip tersulit: s02, s03)

Tanggal: 23 November 2026. Alat: `scripts/stage4_filter_bench.py`.
Klip: **series_02, series_03** — dipilih karena karakter gerakan paling
menantang (jitter wrist tertinggi 0.63/0.78 px, event berbalik-arah terbanyak,
anomali s03 left_elbow terverifikasi piksel di Stage 3).
Landmark: left/right **wrist** dan **elbow**. Data raw, tanpa modifikasi berkas.

## Protokol

Filter diuji pada sumbu x dan y secara terpisah, lalu velocity/akselerasi
dihitung ulang dengan `dt` dari kolom `t` (sama seperti Stage 3).

**Set "diam" diambil dari RAW dan dipakai sama untuk semua filter.** Ini krusial:
kalau set diam ditentukan ulang per filter, filter yang lebih halus akan memilih
lebih banyak frame "diam" dan tampak menang secara curang.

Metrik (bukan sekadar "jitter turun"):

| metrik | arti | arah bagus |
|---|---|---|
| `jitter_ratio` | jitter filter / jitter raw pada set diam | **< 1** |
| `peak_shift_frames` | lag korelasi-silang velocity vs raw | **0** |
| `shape_corr` | korelasi bentuk sinyal velocity vs raw | **→ 1** |
| `peak_amp_ratio` | puncak velocity filter / raw | **→ 1** |
| `event_retention` | fraksi event berbalik-arah yang amplitudonya masih ≥50% | **→ 1** |

## Hasil (rata-rata 2 klip × 4 landmark)

| filter | jitter_ratio | peak_shift | shape_corr | peak_amp | event_retention |
|---|---|---|---|---|---|
| raw | 1.000 | — | — | 1.000 | 1.000 |
| One Euro (min_cut 1.0, β 0.007) | **0.221** | 0 | 0.803 | 0.542 | **0.166** |
| One Euro (min_cut 1.5, β 0.010) | 0.283 | 0 | **0.853** | **0.612** | **0.265** |
| Savitzky-Golay w7 o3 | 0.474 | 1 | 0.775 | 0.632 | 0.202 |
| Savitzky-Golay w11 o3 | 0.370 | 0 | 0.705 | **0.500** | 0.058 |

## Interpretasi

**1. Jitter turun drastis, tapi itu bukan kemenangan.**
One Euro memotong jitter sampai 78% (ratio 0.22). Namun Stage 3 sudah
menunjukkan jitter raw hanya **0.46–0.78 px** terhadap lantai noise
**0.15–0.18 px** — yang dipotong mostly noise deteksi, bukan getaran bermakna.

**2. Biayanya besar dan sistematis.**

- **Puncak gerakan dipotong 39–50%.** `peak_amp_ratio` 0.50–0.61 berarti
  kecepatan puncak wrist yang asli ~1000–3600 px/s dilaporkan sebagai
  ~500–2200 px/s. Untuk klasifikasi aksi, amplitudo adalah sinyal, bukan noise.
- **Event berbalik-arah hampir hilang.** `event_retention` **0.17** (One Euro)
  dan **0.06** (SG w11). Artinya dari 6 event berbalik-arah yang terbukti ada
  di data, filter hanya menyisakan ~1. Ini persis titik balik arah sparring —
  komponen paling informatif untuk membedakan kelas gerakan.
- **Timing puncak justru terjaga** (`peak_shift` 0–1 frame). Jadi cacat filter
  di sini **bukan penundaan**, melainkan **peredaman amplitudo**.

**3. Tidak ada filter yang menang.** Trade-off-nya monoton: makin banyak noise
dipangkas, makin banyak gerakan ikut hilang. One Euro 1.5/0.010 adalah kompromi
terbaik yang tersedia (retention 0.27, shape 0.85) — tetap kehilangan 3 dari 4
event berbalik-arah.

## Kesimpulan

**Untuk 4 klip ini: raw dipertahankan.** Filter apa pun akan menghapus sinyal
yang justru dibutuhkan klasifikasi. Ini konsisten dengan temuan Stage 3 —
jitter bukan masalah utama.

**Yang berubah dari rencana awal:** Stage 3 lama menyimpulkan raw aman karena
"tidak ada spike". Alasan itu salah. Alasan yang benar sekarang: **ada anomali,
tapi anomali itu terlokalisasi (s03 left_elbow, run 35 frame), dan filter difus
global justru merusak gerakan yang sah di seluruh klip** untuk memperbaiki satu
landmark.

**Langkah berikutnya yang dibenarkan data:** perbaikan **terarah**, bukan filter
global —

1. Deteksi klaster anomali per landmark (bukan per frame), mis. dev p95 per
   klip×landmark; s03 left_elbow = 26.7 px vs 4.6–5.5 px di tempat lain.
2. Untuk klaster itu saja: ganti/interpolasi dari lintasan tetangga, atau
   tandai `quality_flag` (Stage 5) dan biarkan model mengabaikannya.
3. Uji ulang dengan `stage3_validate_frames.py`: apakah laju "di luar silhouette"
   turun dari 15.2% ke level baseline ≤1.1%.

Filter global baru dipertimbangkan bila ada klip dengan jitter **di atas** lantai
noise secara merata — itu belum terlihat di 4 klip ini.

## Artefak

```
annotasi/exp/stage4_filter/
├── filter_comparison.csv    (per klip × landmark × filter, semua metrik)
├── filter_summary.csv       (agregat per filter)
├── filter_report.json
└── filter_<klip>_<landmark>.png   (velocity raw vs filter)
```

Cara mengulang:

```bash
python scripts/stage4_filter_bench.py \
  --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
         annotasi/exp/stage1_mode/s01/pose_full_video.csv \
         annotasi/exp/stage1_mode/s03/pose_full_video.csv \
         annotasi/exp/stage1_mode/s04/pose_full_video.csv \
  --clips series_02 series_03 \
  --landmarks left_wrist right_wrist left_elbow right_elbow \
  --events-from annotasi/exp/stage3_temporal/spike_analysis.csv \
  --out annotasi/exp/stage4_filter
```

## Batasan

- 4 klip, 300 frame pertama — bukan seluruh 12 klip (butuh sesi Kaggle).
- `event_retention` dihitung pada ~6 event berbalik-arah per klip×landmark;
  sampel kecil, jadi baca sebagai indikasi kuat, bukan angka presisi.
- One Euro hanya diuji 2 setelan; setelan lain bisa lebih baik, tapi
  trade-off noise-vs-amplitudo sudah terbukti monoton.
