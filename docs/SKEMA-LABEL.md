# Skema Label — Kosakata Kelas dan Aturannya

Dokumen ini mengikat kosakata label. Setiap penambahan kelas harus lewat sini
dulu, karena label menentukan arti seluruh laporan downstream.

## Kosakata terdaftar

| kelas | arti | status |
|---|---|---|
| `penangkis` | tongkat sebagai alat penangkis (defensif) | terverifikasi dari teks on-screen, 4 klip lokal |
| `pemukul` | tongkat sebagai alat pemukul (ofensif) | terverifikasi dari teks on-screen, 4 klip lokal |
| `seri1` | drill seri 1 (varian penangkis) | dataset02, 7 klip / 7 lokasi |
| `seri2` | drill seri 2 (varian pemukul) | dataset02, 7 klip / 7 lokasi |
| `seri3` | drill seri 3 (varian penangkis) | dataset02, 7 klip / 7 lokasi |
| `seri4` | drill seri 4 (varian pemukul) | dataset02, 7 klip / 7 lokasi |

Skema `seri1..seri4` dipakai untuk dataset02 (8 folder rekaman lapangan,
folder 6 duplikat dibuang). Kelayakannya terukur: LSTM LOVO 4 kelas 0.750
(peluang 0.250, lift 3.0×, uji permutasi p=0.000, z=9.67) — lihat
`docs/HASIL-DATASET02-4KELAS.md`. Skema `penangkis/pemukul` tetap kosakata
dataset01; `borgol`/`lalulintas` masih tanpa data.

## Mengapa `borgol` dan `lalulintas` bukan sekadar "tambah label"

Menambah kelas mengubah **arti** angka akurasi, dan itu harus dilaporkan
bersama angkanya:

| jumlah kelas | peluang tebak | akurasi 0,60 berarti |
|---|---|---|
| 2 | 0,500 | 1,2× tebakan — **tidak bermakna** |
| 3 | 0,333 | 1,8× tebakan — lemah |
| 4 | 0,250 | 2,4× tebakan — mulai bermakna |

Karena itu `stage8c_lstm_full.py` sekarang menulis `n_kelas`, `peluang_tebak`,
dan `lift_vs_peluang` di setiap ringkasan LOOCV, dan verdict
`TIDAK LEBIH BAIK DARI PELUANG` muncul bila `mean < 1.5 × peluang`. Tanpa
pembanding itu, akurasi 0,60 pada 3 kelas akan terbaca "di atas 50%" padahal
hanya sedikit di atas menebak.

Pembanding yang lebih ketat lagi adalah **akurasi selalu-tebak-kelas-terbanyak**
(dilaporkan `stage8_label_audit.py`). Untuk sebaran timpang, angka ini lebih
tinggi dari `1/n_kelas`, dan model harus melampaui angka itu — bukan hanya
melampaui peluang.

## Aturan penamaan

1. **Huruf kecil, tanpa spasi, tanpa tanda hubung.** `lalulintas`, bukan
   `lalu lintas` / `lalu-lintas` / `Lalulintas`. Alasan: label masuk ke nama
   berkas, nama kolom CSV, dan JSON `--labels`; spasi memecah argumen shell.
2. **Satu kelas = satu gerakan drill**, bukan satu subjek dan bukan satu lokasi.
   Kalau dua rekaman gerakan sama dari orang berbeda, labelnya **sama**.
3. **Jangan menamai kelas dengan nama orang atau lokasi** (`borgol_pak_budi`).
   Itu membuat model bisa memisahkan kelas dari identitas, bukan gerakan.
4. **Label di luar daftar ditolak keras** oleh 01b (dan dilaporkan/dibuang oleh
   skrip audit). Ini disengaja: salah tulis yang lolos menjadi kelas hantu
   yang tidak pernah muncul di laporan.
5. **Kelas tidak boleh ditambahkan setelah split dibuat.** Menambah kelas
   mengubah `n_classes` model yang sudah dilatih; seluruh hasil lama menjadi
   tidak sebanding dan harus dijalankan ulang.

## Perangkap utama: kelas bercampur lokasi

Ini risiko terbesar pada skema baru. Kalau `borgol` direkam di lapangan A dan
`lalulintas` di jalan B, model bisa mencapai akurasi tinggi dengan **mengenali
latar**, bukan gerakan. Gerakannya tidak perlu dipelajari sama sekali.

Uji awal pada 9 berkas WhatsApp menunjukkan risiko ini nyata: delapan berkas
berwarna kecoklatan (median RGB ~140/130/95, kecerahan 118–145), sementara
`13.01.41.mp4` menonjol terang dan netral (RGB 176/176/169, kecerahan 165,
variansi antar-frame 9,18 vs 13,5–41,8 pada yang lain). Dua kelompok latar yang
berbeda sejelas itu cukup untuk model memisahkan kelas tanpa melihat gerakan.

Yang harus dilakukan:

- **Setiap kelas sebaiknya muncul di lebih dari satu lokasi.** Kalau tidak
  mungkin, minimal catat bahwa hasilnya tidak dapat memisahkan "mengenali
  gerakan" dari "mengenali tempat".
- `stage8_label_audit.py` memeriksa apakah ada dua kelas yang berbagi video
  sumber. Tidak berbagi = peringatan.
- Uji pembanding yang layak: latih ulang dengan **latar di-blur atau di-crop
  ketat ke tubuh**. Kalau akurasi tidak turun, model memang memakai gerakan.
  Kalau turun drastis, model memakai latar. Ini uji yang murah dan meyakinkan;
  belum dijalankan.

## Cara memisahkan gerakan — pisahkan SEGMEN, bukan berkas

Koreksi penting sebelum memotong berkas secara manual: **pemisahan terjadi di
tingkat segmen, bukan tingkat berkas.** Satu berkas boleh menghasilkan beberapa
klip dengan label berbeda, dan itu justru cara yang benar untuk rekaman berisi
lebih dari satu gerakan.

### Kalau dataset SUDAH berupa satu video per seri

Ini kasus yang paling mudah: tidak ada batas di dalam berkas yang perlu
ditandai. Yang perlu diketahui hanya **label tiap berkas**, dan setiap berkas
menjadi satu segmen penuh `{start: 0, end: durasi, label: ...}`.

```
python scripts/stage8_segment_helper.py --apply <folder-video> \
    --map peta_labels.csv --out segment_out \
    --classes penangkis pemukul borgol lalulintas
```

`peta_labels.csv` hanya butuh dua kolom (file bisa juga tanpa ekstensi):

```
file,label
WhatsApp Video ....38 (1).mp4,lalulintas
WhatsApp Video ....38 (2).mp4,lalulintas
WhatsApp Video ....38.mp4,borgol
```

Skrip membaca `ffprobe` tiap berkas untuk mengisi `expect_seconds` dari durasi
sebenarnya (gerbang anti-tertukar), membentuk satu segmen penuh per berkas, lalu
langsung memvalidasi. Keluarannya `videos_config.json` — isi `videos`-nya
disalin ke `VIDEOS` di 01b. Berkas tanpa label dilaporkan eksplisit; label di
luar daftar kelas ikut dilaporkan, bukan diteruskan.

### Kalau satu berkas berisi beberapa gerakan sekaligus

```
sesi_03.mp4 (121.95s, berisi 3 gerakan)
  -> 01b memotong jadi:
       series_07.mp4  8.00- 40.00  penangkis
       series_08.mp4 40.00- 70.00  pemukul
       series_09.mp4 70.00- 92.00  penangkis
       series_10.mp4 92.00-115.60  pemukul
```

Memotong berkas manual lebih dulu **tidak salah**, tetapi menambah kerja dan
satu risiko: potongan manual tidak dinormalkan `fps` ke 30 dan tidak
menerapkan display-matrix, jadi potongan itu masih harus lewat 01b — dua kali
kerja untuk hasil yang sama. Yang benar-benar perlu dipisahkan adalah
**penandaan batas waktunya**.

### Prosedur (berkas berisi beberapa gerakan)

**1. Buat contact sheet + kerangka konfigurasi**

```
python scripts/stage8_segment_helper.py --dir ~/video_baru --out segment_out
```

Menghasilkan:
- `<nama>.jpg` per berkas — 16 frame bertimestamp, untuk Anda lihat
- `segments_skeleton.json` — kerangka entri `VIDEOS` 01b, tiap berkas satu
  segmen penuh dengan label `ISI_LABEL_INI`

Ringkasannya sekaligus melaporkan durasi, ukuran, dan `rot_display` per berkas.

**2. Tandai batas gerakan**

Buka contact sheet, tentukan pada detik berapa tiap gerakan mulai dan selesai.
Pecah entri berkas itu menjadi beberapa segmen, masing-masing dengan labelnya
sendiri. Batas yang wajar adalah **jeda**: momen gerak turun mendekati nol.

Tanda batas hasil pengukuran bisa dipakai sebagai titik mula. Untuk 9 berkas
WhatsApp yang diperiksa, profil kecepatan sendi memberi jeda dalam-berkas
(mis. `13.01.41.mp4` punya 24 jeda ≥0,4s), tetapi **jeda ≠ batas kelas** — banyak
jeda adalah jeda antar-pengulangan gerakan yang sama. Batas kelas harus dari
pengamatan visual Anda.

**3. Validasi sebelum 01b**

```
python scripts/stage8_segment_helper.py --validate segment_out/segments_skeleton.json \
    --classes penangkis pemukul borgol lalulintas
```

Memeriksa: nama duplikat, `expect_seconds` kosong, label belum diisi, label di
luar kelas, `start >= end`, `end` melebihi durasi, tumpang tindih segmen, dan
cakupan di bawah ambang. Sekaligus melaporkan **kekuatan bukti yang bisa
diharapkan**: peluang tebak, akurasi selalu-tebak-terbanyak, dan jumlah fold.
Exit code 1 bila ada kesalahan — jangan lanjut ke 01b.

**4. Salin `videos` hasil validasi ke `VIDEOS` di 01b**, jalankan 01b.

### Yang harus dihindari

- **Jangan mencampur dua kelas dalam satu segmen.** Label per segmen, bukan per
  berkas. Kalau borgol dan lalu lintas berada di berkas yang sama tanpa batas
  yang ditandai, latihan akan mempelajari campurannya dan akurasinya tidak
  berarti apa pun.
- **Jangan menamai ulang berkas dengan pola `series_NN`.** Nomor seri dibuat
  01b secara global; nama manual akan bertabrakan.
- **Jangan menyalin `segments` `drill_03` ke berkas yang durasinya kebetulan
  mirip.** Sudah diuji: `13.01.41.mp4` (121,95s) bukan `drill_03` (121,758s);
  batas segmen `drill_03` justru jatuh di wilayah gerak 2,20× lebih tinggi dari
  rata-rata.
- **Jangan memakai `AUTO_DISCOVER` sebagai pengganti pelabelan.** Video yang
  ditemukan otomatis masuk dengan `segments=[]` dan tidak dipotong sampai
  labelnya diisi manusia.

## Urutan kerja saat kelas bertambah

1. **Isi `CLASSES` di 01b** dengan kosakata final (mis. 4 kelas).
2. **Daftarkan video** ke `VIDEOS`, satu entri per berkas, dengan
   `expect_seconds` dan `segments` per segmen gerakan. Satu berkas boleh
   menghasilkan beberapa segmen dengan label berbeda — itu justru yang
   diharapkan untuk rekaman yang berisi 3 gerakan.
3. **Jalankan 01b** → `clips_manifest.csv` berisi label per klip.
4. **Jalankan audit skema sebelum training**:
   ```
   python scripts/stage8_label_audit.py --manifest output_batch/metadata/clips_manifest.csv \
       --classes penangkis pemukul borgol lalulintas
   ```
   Jangan lanjut kalau verdict `BELUM LAYAK`.
5. **Jalankan notebook 08** dengan `--labels` dari manifest.
6. **Baca `peluang_tebak` dan `lift_vs_peluang`** di setiap ringkasan, bukan
   hanya `acc_window_mean`.

## Batasan yang harus ikut dilaporkan

- Empat kelas dengan <3 klip/kelas = tidak dapat dinilai, apa pun angka
  akurasinya.
- LOOCV dengan <5 fold = `INDIKATIF SAJA`.
- Akurasi tanpa `peluang_tebak` dan `lift_vs_peluang` bukan klaim yang sah.
- Kelas yang hanya ada di satu lokasi = generalisasi tidak teruji.
