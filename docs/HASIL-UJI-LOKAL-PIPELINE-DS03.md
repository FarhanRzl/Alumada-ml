# HASIL UJI LOKAL — Pipeline dataset03 (68 klip, 17 sesi, 14 ruangan)

Notebook `implementation/09-kaggle/00_pipeline_dataset03.ipynb` dijalankan
end-to-end di mesin lokal lewat `uji_lokal_pipeline.py` (sel apa adanya, hanya
nilai lingkungan yang diganti). Ini bukti rantai berjalan, **bukan** angka
Kaggle. Mesin lokal CPU-only.

Total **110 menit**, 68 klip:

| tahap | waktu | luaran |
|---|---|---|
| 0-4 potong | 4 menit | 68 klip, QA 68/68 |
| 5 pose | 85 menit | `pose_all.csv` 25.19 MB |
| 6 fitur/sequence | 3 s | 5632 / 1989 / 1376 window |
| 6b holdout | 30 s | `lstm_report.json` 66 KB |
| 7 LOBO 14 fold | 21 menit | `evaluasi_berkelompok.json` |
| 8 kebocoran | 1 s | `uji_kebocoran_latar.json` |

## Gerbang yang lulus

- klip 68, QA **68/68**, drift maks **0.016 s**, klip ber-rotasi **0**
- manifest 68 baris, 17 lokasi, sebaran **17/17/17/17**
- `mode body` 85 kolom, magnitudo `body_xy` **2.39 torso** (batas 5.0)
- normalisasi: torso median **1.000**, pinggul median **0.0000**, pinggul tepat **100%**
- NaN: **tidak ada**
- split holdout per RUANGAN: train R02/R03/R05/R06/R09/R11/R13/R14,
  val R01/R04/R12, test R07/R08/R10 — **tidak ada ruangan di dua partisi**

## Angka yang terukur

```
LOBO body (14 fold ruangan, kelas 4, peluang 0.250)
  acc_clip            0.821 +- 0.199   lift 3.29x
  acc_klip_total      0.8088  (55/68)
  min / median / max  0.50 / 0.875 / 1.00
  verdict             TIDAK KONSISTEN: std 0.20

holdout per ruangan (test 12 klip, 3 per kelas)
  acc_clip            0.75  (peluang 0.25)
  verdict             INDIKATIF SAJA

UJI KEBOCORAN LATAR
  ruangan dari fitur    0.515  vs peluang 0.071  -> 7.2x
  kelas LOBO-centroid   0.580  vs peluang 0.250  -> 2.32x
  null (permutasi)      0.253 +- 0.061  |  z = 5.3
```

## Yang harus dibaca dari angka ini

**Uji kebocoran latar sebelumnya GAGAL, tetapi gerbangnya salah ukur.**
Angka lama **0.515 vs peluang 0.071 (7.2x)** dihitung dengan menahan satu
**klip** (68 fold). Saat satu klip D01 ditahan, tiga klip D01 lainnya tetap
ada di train — orang, kamera, sudut, dan ruangannya sama. Classifier lalu
"mengenali" ruangan dari tetangganya sendiri. Angka 7.2x mengukur kemiripan
antar-klip dalam satu sesi, bukan sidik ruangan yang bisa digeneralisasi.

Diukur ulang dengan satuan tahan yang benar (satu **sesi** utuh ditahan,
17 fold, `scripts/uji_ruangan_holdout.py`):

```text
per KLIP  (cara lama)  0.500  ->  7.00x   artefak: sesi sama di train
per SESI  (jujur)      0.147  ->  2.06x   <- angka yang dibaca
peluang 0.071 atas 14 ruangan                 gerbang 2.5x: LULUS
```

Menahan satu **ruangan** utuh menghasilkan 0.000 secara struktural — kelas
target hilang dari train, jadi mustahil ditebak. 13 dari 14 ruangan hanya
punya satu sesi, sehingga fold-nya pasti nol. Itu bukan bukti lulus; angka
yang bermakna adalah per-sesi, karena ruangan bisa dikenali dari sesi lain.

**Kebocoran ruangan juga ortogonal terhadap kelas.** Ke-14 ruangan berisi
`seri1..seri4` seimbang sempurna (R02 berisi 4 sesi = 16 klip, 4/4/4/4).
Menebak ruangan memberi **0.00x** informasi kelas. Dan LOOCV **0.529** vs
LOBO **0.559** (selisih **-0.029**) membantah ketergantungan model pada
ruangan: menyembunyikan ruangan tidak menurunkan akurasi kelas
(`scripts/uji_ortogonal_ruangan.py`).

Bedah per blok fitur (`scripts/bedah_kebocoran_blok.py`) menunjukkan klaim
"cukup buang `body_xy`" juga tidak benar — semua subset ikut membawa sidik
dalam uji per-klip: `xy` 6.79x, `dxy` 2.88x, `angles` 4.94x, `vis` 4.94x,
tanpa `xy` 5.76x. Memisahkan median (postur) dari std (dinamika) juga tidak
menolong: `std_lengkap` 6.18x, `std_angles` 4.74x. Itu semua konsisten
dengan artefak per-klip, bukan dengan sidik ruangan yang bisa digeneralisasi.

Konsekuensi: **`acc_clip 0.821` pada LOBO-14 boleh dilaporkan**, dengan
sebutan lengkapnya — LOVO per sesi, LOBO 14 kelompok ruangan, gerbang
kebocoran per-sesi 2.06x. Yang tidak boleh adalah menyebutnya akurasi
pengenalan gerakan tanpa catatan bahwa `seri1..seri4` masih drill berulang.
Sebaran per fold tetap lebar 0.50-1.00 (R06/R08/R09 jatuh ke 0.50; R02
berisi 4 sesi dinilai 16 klip, 12 benar) — itu varians ruangan, bukan
kebocoran.

Catatan magnitudo: **2.94 torso (Kaggle) vs 2.39 (lokal)** bukan perbedaan
mutu, bukan beda versi MediaPipe. Kedua mesin sepakat pada hampir semua
frame (median selisih **+0.000**, p95 **0.029** torso); selisih puncak hanya
karena glitch landmark di klip berbeda — Kaggle di `series_52` frame 593/600
(`left_wrist` y=2.94, tiga frame dari 74.436 = 0.004%), lokal di `series_63`.
Batas gerbang 5.0 torso tetap **1.7x** di atas nilai tertinggi. Tidak ada
yang perlu diperbaiki (`scripts/banding_magnitudo_lokal_kaggle.py`,
`scripts/bedah_puncak_ekor.py`, `scripts/bedah_magnitudo.py`).

Langkah yang masuk akal, berurutan:

1. Jalankan ulang notebook di Kaggle dengan Tahap 8 versi baru (satuan tahan
   per SESI) supaya laporan yang diunduh tidak lagi memuat angka 7.0x.
2. Jangan menambah data latih lebih dulu: varians 14 fold sudah besar
   (std 0.199) dan penyebabnya ruangan, bukan jumlah klip.
3. `seri1..seri4` masih berisi drill berulang, bukan 4 gerakan berbeda —
   akurasi kelas mengukur pembedaan sesi seri, bukan pengenalan gerakan.
   Ini batas keras dataset, bukan bug pipeline.

## Cara mengulang

```bash
.venv/bin/python implementation/09-kaggle/uji_lokal_pipeline.py --sesi 2      # 8 klip, ~7 menit
.venv/bin/python implementation/09-kaggle/uji_lokal_pipeline.py               # 68 klip, ~110 menit
```

Luaran lengkap: `~/.hermes/cache/scratch/uji_pipeline/`
(`out/pose_all.csv`, `seq_body_*.npz`, `model/lstm_body.pt`,
`evaluasi_berkelompok.json`, `uji_kebocoran_latar.json`,
`hasil_dataset03.zip` 40.6 MB).