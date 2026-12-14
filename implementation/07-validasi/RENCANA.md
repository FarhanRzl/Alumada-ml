# 07 — Validasi terhadap asesor

Pekerjaan #7. **Kontraknya harus disiapkan SEKARANG, walau pengujiannya terakhir.**

## Mengapa sekarang, bukan nanti

Kontrak asesor sekarang (`scripts/stage9_human_validation.py`) menilai **per klip**:

```
clip,label_asesor,skor_asesor,catatan
series_01,penangkis,4,"sikap awal jelas"
skor_asesor: 1..5
```

Rancangan menilai **per gerakan**. Kalau asesor menilai per klip dulu lalu rubrik
ditetapkan per gerakan, seluruh penilaian itu harus diulang. Biaya mengulang
penilaian asesor jauh lebih besar daripada biaya menyiapkan kolom tambahan
sekarang.

Kontrak baru yang harus dipakai sejak penilaian pertama:

```
clip,movement_id,label_asesor,skor_asesor,catatan,asesor_id,tanggal
series_01,1,seri1,4,"tangkisan pertama, siku kurang tekuk",A1,2026-12-05
series_01,2,seri1,3,"tempo terlalu cepat",A1,2026-12-05
```

`movement_id` kosong/`0` = penilaian tingkat klip (kompatibel dengan berkas lama).

## Perubahan yang diperlukan di `stage9_human_validation.py`

| sekarang | menjadi | alasan |
|---|---|---|
| wajib `clip,label_asesor,skor_asesor` | tambah `movement_id` (boleh kosong) | penilaian per gerakan |
| `skor_asesor` 1..5 | tetap 1..5, **tapi** laporkan peta ke 0..100 | target `MAE <= 5 dari 100` di rancangan tidak bisa dibandingkan dengan skala 1..5 |
| tidak ada `asesor_id` | wajib bila ada >= 2 asesor | ICC butuh dua penilai |
| satu uji: akurasi label | tiga uji tetap, plus per gerakan | akurasi label tidak lagi metrik utama |

### Peta 1..5 -> 0..100 dan mengapa tidak boleh linear buta

Peta linear (1->0, 5->100) mengasumsikan jarak antar tingkat sama. Untuk rubrik
teknik itu hampir pasti salah: beda 4->5 biasanya lebih kecil daripada 2->3.

Yang benar: **laporkan MAE pada skala asli (1..5)** dan hitung MAE 0..100 hanya
setelah peta yang disetujui instruktur ada. Jangan mengarang peta untuk memenuhi
target di dokumen.

## Metrik yang wajib, dan pembandingnya

| metrik | rumus | pembanding yang wajib ikut |
|---|---|---|
| MAE skor per gerakan | mean(\|skor_ai - skor_asesor\|) | skala asli 1..5; n per gerakan |
| RMSE | sqrt(mean(d^2)) | sama |
| ICC(2,1) | butuh >= 2 asesor pada klip yang sama | jumlah klip berpasangan |
| Bland-Altman | bias + limit of agreement | **bias harus dilaporkan, bukan hanya LoA** |
| Weighted Kappa | kategori (compliant/needs_improvement) | matriks kategori, bukan satu angka |
| akurasi kategori | per gerakan | peluang tebak dari sebaran kategori |

Bland-Altman tanpa bias adalah setengah laporan: LoA lebar bisa berarti tidak ada
kesepakatan **atau** ada offset sistematis. Keduanya butuh tindakan berbeda.

## Jumlah minimum sebelum angka apa pun boleh dilaporkan

| besaran | minimum | mengapa |
|---|---|---|
| klip berpasangan | 30 | di bawah itu ICC tidak stabil |
| asesor | 2 | ICC butuh dua penilai independen |
| gerakan per seri | 30 penilaian | 4 gerakan x ~8 klip = 32 |
| praktisi berbeda | 3 | kalau semua klip satu orang, yang diukur hafal orang |

Angka-angka ini tidak ada di rancangan. Tanpa mereka, "ICC >= 0.75" adalah target
tanpa cara mencapainya.

## Uji yang sudah ada di skrip lama dan tetap dipakai

`stage9_human_validation.py` sudah punya tiga uji yang semuanya bisa gagal:

1. **Sepakat label** per klip — akurasi model vs label asesor.
2. **Koheren skor** — Spearman antara confidence model dan skor asesor. Model yang
   benar harus lebih yakin pada klip bernilai tinggi.
3. **Distribusi prediksi** — satu kelas untuk semua = WASPADA bias kelas.

Ketiganya tetap berguna untuk tahap 01 (deklarasi seri). Untuk tahap 05 (skor
teknik), uji nomor 2 **harus diubah**: confidence model LSTM tidak lagi
berhubungan dengan skor teknik, karena model tidak memberi masukan ke skor.
Menggantinya: korelasi antara **coverage** dan selisih skor AI-asesor. Kalau
selisih besar hanya terjadi saat coverage rendah, sistemnya sehat. Kalau selisih
besar terjadi pada coverage tinggi, engine-nya yang salah.

## Berkas di folder ini

`kontrak-asesor.csv` — template kosong dengan kepala kolom dan dua baris contoh.
Kirim ke asesor dalam bentuk ini (atau Excel dengan kolom sama persis).

## Uji penerimaan tahap ini

| uji | syarat |
|---|---|
| berkas asesor lama (tanpa `movement_id`) | tetap terbaca, dilaporkan sebagai penilaian tingkat klip |
| `asesor_id` hilang padahal ada 2 asesor | tolak dengan pesan, jangan diam-diam pakai satu |
| skor di luar 1..5 | dibuang DAN dilaporkan jumlahnya |
| `movement_id` di luar 1..4 | dibuang dan dilaporkan |
| korelasi coverage vs selisih | dilaporkan beserta n |
| MAE 0..100 tanpa peta sah | ditolak; hanya MAE 1..5 yang sah |

## Yang tidak boleh diklaim sebelum semua ini ada

- "sistem setara asesor" — butuh ICC + MAE
- "akurasi 84%" — butuh asesor pembanding pada data uji yang tidak dipakai melatih
- "model mengenali teknik" — butuh MAE per gerakan, bukan akurasi label seri

Ketiganya akan menggantung sampai ada 30 klip berpasangan dan 2 asesor.