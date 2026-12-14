# 08 — Data baru (opsi A)

Ringkasan pekerjaan: merekam ulang dataset dalam format **satu berkas = satu
gerakan**, dengan urutan diacak, kamera bervariasi, dan tiga praktisi.

Protokol lengkap: `PROTOKOL-REKAM.md` di folder ini. Baca itu sebelum merekam.

## Kapan tahap ini dikerjakan

Tidak sekarang. Urutannya:

```
04 rubrik disahkan instruktur
   -> definisi gerakan & durasi resmi ada
   -> baru rekam, karena jumlah gerakan per seri harus pasti
```

Merekam sebelum rubrik sah berisiko: kalau SOP ternyata menetapkan 5 gerakan, atau
satu gerakan 5 detik bukan 2 detik, rekaman yang sudah dibuat harus diulang.

Yang **bisa** disiapkan sekarang tanpa menunggu rubrik:

- protokol ini (sudah ada)
- manifest kosong dengan kolom lengkap
- uji penskalaan pada 1 klip lama, untuk memastikan skor tidak bergantung resolusi
  sebelum dipakai menilai rekaman baru

## Mengapa bukan "tambah 40 klip lagi"

| kalau hanya menambah jumlah klip | akibat |
|---|---|
| 10 kamera yang sama | sidik lokasi tetap 0.650; akurasi tidak bisa diklaim generalisasi |
| urutan seri tidak diacak | baseline "tebak = urutan" tetap 1.000 |
| satu praktisi | model belajar identitas, bukan gerakan |
| semua pelaksanaan benar | tidak ada data untuk menilai "seri2 tapi salah" |

Empat baris itu adalah alasan kenapa 40 klip sekarang menghasilkan LOVO 0.825 yang
tidak bisa dikutip sebagai bukti generalisasi.

## Alternatif opsi B, dan mengapa tetap perlu opsi A

Opsi B (unit = siklus) memakai data lama tanpa rekam ulang, dan bisa jalan dalam
hari. Itu berguna untuk menguji reference matching dan DTW lebih awal.

Tetapi opsi B **tidak** menutup confound:

- siklus tetap direkam di 10 lokasi yang sama, urutan yang sama, satu orang;
- unit siklus tidak sesuai rubrik yang berisi empat gerakan;
- produk tetap menuntut "empat skor gerakan" di laporan.

Jadi B adalah jembatan untuk menguji mekanisme, bukan pengganti A.

## Komposisi minimum

| kondisi | gerakan | praktisi | lokasi | klip | durasi rekaman |
|---|---|---|---|---|---|
| inti | 4 seri x 4 gerakan | 3 | 3 | 144 | ~7 menit bersih |
| minimum layak | 4 seri x 4 gerakan | 2 | 2 | 64 | ~3 menit bersih |
| tidak layak | < 4 gerakan/seri | 1 | 1 | < 32 | — |

`PROTOKOL-REKAM.md` §5 menambahkan: untuk setiap gerakan, 3 pelaksanaan benar + 2
pelaksanaan dengan satu kesalahan disengaja. Itu bagian dari 144, bukan tambahan.

## Uji yang menentukan dataset baru layak

Empat angka ini harus **bergerak** dibanding dataset lama. Kalau tidak, rekaman
baru hanya menambah volume, bukan bukti.

| uji | angka lama | target |
|---|---|---|
| akurasi tebak lokasi | 0.650 | mendekati 0.100 |
| baseline "tebak = urutan rekam" | 1.000 | < 0.5 |
| skor pada 3 resolusi berbeda | `seri1 (0.463)` -> `seri2 (0.420)` | sama dalam toleransi |
| irisan praktisi train/holdout | tidak dapat dihitung (1 orang) | kosong |

## Berkas terkait

| berkas | isi |
|---|---|
| `PROTOKOL-REKAM.md` | aturan rekam, komposisi, kolom manifest, pipeline setelah rekam |
| `manifest-kosong.csv` | kerangka manifest dengan kolom lengkap |

## Yang tidak dikerjakan di sini

- rekaman itu sendiri (butuh instruktur dan praktisi)
- pelabelan skor asesor (dikerjakan setelah rekam, lihat folder 07)
- pelatihan model baru (di Kaggle, bukan mesin ini)