# Hasil model per gerakan (F3) — dataset03

**Tanggal:** 3 Des 2026
**Perintah:** `implementation/09-kaggle/uji_lokal_pipeline.py` (rantai 0-9 penuh, 68 berkas, mesin lokal CPU)
**Durasi:** 2822 s (47 menit), Tahap 5 pose 368 klip ±39 menit

## Yang diukur

| besaran | nilai |
|---|---|
| gerakan | **368** (dari 68 berkas, anotasi manual `segment_out/batas.csv`) |
| kelas | **16** (`s1_g1`..`s4_g4`), 23 segmen/kelas, seimbang 1.00x |
| sesi / ruangan | 17 / **14** (LOBO-14) |
| potong | 368/368 klip, drift maks **0.067 s** (batas 0.15), 0 rotasi |
| segmen per kelas | min 23, max 23 |
| panjang gerakan | min 29 f, median **81 f**, p90 149 f, max 254 f |
| muat satu window L=128 | **85.6%** gerakan utuh |
| window per gerakan | median 1.0 |
| fitur | 85 dim (`body`), 41392 → pose_all 11.3 MB |
| uji kebocoran latar | ruangan ditebak **0.070** vs peluang 0.071 = **1.0x — LULUS** |

## LOBO-14 ruangan

```
                R01 0.594   R02 0.555   R03 0.812   R04 0.562
                R05 0.562   R06 0.938   R07 1.000   R08 0.812
                R09 0.812   R10 0.625   R11 1.000   R12 0.750
                R13 0.812   R14 0.875
```

| metrik | nilai |
|---|---|
| `acc_clip_mean` | **0.765** |
| `acc_clip_std` | 0.155 |
| `acc_clip_min` / max | 0.555 / 1.000 |
| `acc_klip_total` | **0.685** (252/368 klip) |
| peluang tebak | 0.062 (16 kelas) |
| lift | **12.24x** |
| gerbang F3 (`acc_clip >= 0.375`) | **LULUS** (0.765) |

Pembanding yang diminta dirancang:
- **0.573** — k-NN 4-indeks, leave-one-sesi-out (ukur, bukan LSTM)
- **0.288** — fitur drift-dihapus
- **0.250** — baseline struktural (gerbang = 1.5x baseline)

Model melewati 0.573, jadi pendekatan sequence tidak kalah dari k-NN sederhana.

`verdict` otomatis: **TIDAK KONSISTEN: mean 0.77 tetapi std 0.16 — ada fold hancur.**
Penyebab terukur: R02 (4 sesi, 128 klip) 0.555 dan R04/R05 0.562, sementara R07/R11
sempurna 1.000. Fold yang menahan ruangan terbesar paling sulit — pola yang
konsisten dengan jumlah sesi per ruangan, bukan dengan kebocoran.

## Temuan penting: kebocoran latar hilang

Model 4 kelas (`seri`) lama gagal gerbang kebocoran: fitur menebak ruangan
**0.515 vs 0.071 (7.2x)**. Model 16 kelas ini **lulus**: **0.070 vs 0.071 (1.0x)**.

Artinya memotong per gerakan (bukan per berkas penuh) menghapus sidik ruangan
dari fitur: satu klip seri penuh memuat latar, posisi kamera tetap, dan urutan
rekam; satu gerakan 2.7 detik hanya memuat tubuh yang bergerak. Ini alasan
teknis — bukan kebetulan — untuk memakai unit sampel per gerakan.

Centroid pembanding (bukan LSTM): LOBO-ruangan **0.602** vs peluang 0.062
(lift 9.62x), z terhadap label acak **34.9**. Sinyal kelas nyata, terpisah dari
sinyal ruangan.

## Gerbang yang dipasang di notebook

Sel 40 sekarang mencetak blok `GERBANG KELAYAKAN` dan menolak angka yang tidak
memenuhi syarat, dengan alasan eksplisit:

```
  body_LOBO      0.765  gerbang 0.375  LULUS
Catatan: lulus gerbang di sini BUKAN izin mengutip angka. Tahap 8 masih
menguji apakah fitur menebak ruangan; kalau gagal di sana, angka kelas
belum boleh disebut akurasi pengenalan gerakan.
```

Untuk 2 sesi (smoke test) gerbang mencetak `GAGAL: acc_clip 0.234 < 0.375;
hanya 2 fold (butuh >= 5)` — angka kecil tidak bisa lolos hanya karena kebetulan.

## Yang belum dikerjakan

1. **Rubrik G5 masih DRAF** → `technical_score` tetap null; `assessment_mode=technical_quality`
   ditolak 422 di backend.
2. **Model 16 kelas belum dipasang di sidecar** — `web/sidecar/model/lstm_body.pt`
   masih 4 kelas `seri1..seri4`. Artefak baru ada di
   `out/model/lstm_body.pt` (0.10 MB) + `evaluasi_berkelompok.json`.
3. **Deteksi batas otomatis** untuk unggahan baru: F1@14f 0.327 vs gerbang 0.90.
   Tanpa ini gerakan belum bisa diisi otomatis dari video mentah.
4. **5 segmen seri4 berdurasi 30-39 f** (1.0-1.3 s) belum dikonfirmasi anotator.
   Dua di antaranya tepat 1.000 s dan tetap dilatih (batas QA 0.9 s), jadi
   keputusan membuang/mempertahankan harus dicatat sebelum angka dikutip di laporan akhir.

## Artefak

| berkas | ukuran |
|---|---|
| `output_batch/metadata/clips_manifest.csv` | 0.06 MB (368 baris) |
| `out/pose_all.csv` | 11.29 MB |
| `out/seq_body_train.npz` / `val` / `test` | 9.11 / 3.83 / 1.61 MB |
| `out/model/lstm_body.pt` | 0.10 MB |
| `out/evaluasi_berkelompok.json` | 0.01 MB |
| `out/uji_kebocoran_latar.json` | 0.00 MB |
| `hasil_dataset03.zip` | 23.6 MB |

Semua di `~/.hermes/cache/scratch/uji_pipeline/` — cache scratch, terhapus
setelah 24 jam idle. Untuk dijalankan ulang: `uji_lokal_pipeline.py --simpan`
atau jalankan notebook di Kaggle.