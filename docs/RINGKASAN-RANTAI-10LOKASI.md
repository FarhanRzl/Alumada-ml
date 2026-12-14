# Rantai 40 Klip / 10 Lokasi — Ringkasan untuk Sesudah Baca Angka

Berkas pendamping: `HASIL-DATASET02B-10LOKASI.md` (asal data, konflik label),
`HASIL-RANTAI-LOKAL-10LOKASI.md` (angka mentah tiap tahap).

## Satu paragraf

Pipeline 01b → 02 → 05b → 06 sekarang berjalan penuh di mesin lokal pada data
baru (40 klip, 10 lokasi, 4 kelas seimbang), dan tiga tahap pertama bersih
secara terukur: 40 klip terpotong dengan drift maks 0.0161s tanpa rotasi,
41392 baris pose dengan detection 0.995, dan split LOVO yang terbukti tidak
bocor (train 6 lokasi / val 2 / test 2, irisan kosong). Tahap keempat berjalan
secara teknis tetapi **gagal secara ilmiah**: akurasi test 0.322 di atas
peluang tebak 0.250, sementara akurasi train 0.961 — overfit berat dengan val
loss naik monoton sejak epoch 1. Model memprediksi satu kelas dominan per
lokasi, artinya yang dihafal adalah ruangan, bukan gerakan.

## Yang harus dilakukan sebelum menyentuh Kaggle

1. **Jangan unggah untuk "lihat hasilnya".** Hasilnya sudah diketahui: 0.322.
   Kalau tujuannya mengukur efek perubahan, ubah satu variabel per run.
2. **Mode `body` saja belum cukup.** Tongkat adalah objek drill dan mode body
   membuangnya. Jalur stick/both belum pernah dijalankan pada data ini — itu
   percobaan paling menjanjikan, dan paling mahal (butuh 02 versi stick).
3. **Model terlalu besar untuk 40 klip.** 364.420 parameter untuk 2506 window,
   dengan 2 klip per kelas di test. `hidden` 96 → 32 dan `dropout` 0.3 → 0.5
   adalah perubahan termurah yang bisa diuji.
4. **Satu split 6/2/2 tidak cukup untuk verdict.** LOVO 10 fold baru bisa
   memisahkan "model buruk" dari "split kebetulan apes". Sekarang belum bisa
   dibedakan.

## Yang sudah aman dan tidak perlu diulang

- Data baru bebas duplikat (md5 + sidik 8-frame), bebas kebocoran train/test.
- `end` segmen dijepit ke durasi stream; masalah "end melebihi durasi video"
  tidak akan muncul lagi untuk config mana pun yang lewat `gabung_config_video.py`.
- `roi_enabled=False` ada **di dalam notebook**, jadi ikut terunggah ke Kaggle.
  Sebelumnya hanya berlaku di runner lokal — itu bug yang sudah ditutup.
- `verify_notebooks.py`: 161 pemeriksaan LULUS.

## Satu hal yang masih terbuka

Folder `Drill tongkat 6` dulu dibuang karena md5 identik dengan folder 3. Berkas
sekarang berbeda md5 tetapi **ukuran byte-nya identik** dan sidik 8-frame-nya
berbeda. Itu membuktikan "bukan berkas yang sama", tidak membuktikan "gerakan
berbeda". Kalau ternyata isinya gerakan yang sama, lokasi 6 bukan lokasi baru,
dan angka LOVO akan terlalu optimistis. Cek ini butuh mata manusia pada dua
video berdampingan — bukan sesuatu yang bisa saya simpulkan dari md5.
