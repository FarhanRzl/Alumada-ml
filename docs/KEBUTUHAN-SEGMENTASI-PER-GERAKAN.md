# Kebutuhan Segmentasi per Gerakan

**Status: draf kerja, 2 Des 2026.** Semua angka di sini berasal dari pengukuran pada
repo ini; tiap tabel menyebut berkas sumbernya. Angka yang belum terukur ditandai
`[belum terukur]`. Dokumen melengkapi `docs/AUDIT-RANCANGAN-PENILAIAN.md` §2.1 dan
menggantikan `implementation/04-segmentasi/RENCANA.md` sebagai rujukan keputusan.

> **PEMBARUAN 2 Des 2026 — anotasi manual seri1-4 lengkap.** Anotasi manual
> keempat seri (**68 klip, 453 batas di grid 0,1 s**) menggantikan seluruh angka
> turunan detektor di dokumen ini. Hasil ukur ulang ada di
> **`docs/HASIL-ANOTASI-BATAS-MANUAL.md`**; yang berubah: median gerakan
> **51 f -> 81 f**, jumlah unit **970 -> 368** (detektor 2,64x terlalu banyak),
> duty gerakan **83,6% -> 45,0%**, dan L=48 f **hampir tidak memuat gerakan utuh**
> (1,9% geser bebas, 1,4% grid; dokumen lama 40,8%). Siklus 1-2-3-4 **terdukung lemah**
> dengan fitur lintasan (**p=0,035**) dan hanya di seri2/seri3, bukan postur.
> Angka detektor di bawah dipertahankan sebagai riwayat dan pembanding, bukan
> sebagai kebenaran.

---

## 0. Ringkasan — dan satu koreksi yang mengubah kesimpulan

Sistem sekarang memberi **satu label per klip** (`seri1..seri4`). Yang dibutuhkan
penilaian adalah **satu label per gerakan**, karena rubrik, temuan ber-timestamp, dan
kontrak asesor semuanya memakai `movement_id`.

Waktu skrip pengukurnya pertama ditulis, detektor batas memakai jarak-minimum **12
frame (0,40 s)** dan menghasilkan **2.240 puncak** untuk 68 klip. Angka itu membuat
kesimpulan "satu gerakan = 0,53 s, window 1,6 s = 3x gerakan, model tidak akan pernah
belajar". Itu **salah**, dan §0.1 mencatat kenapa — supaya kesalahan yang sama tidak
terulang di dokumen lain.

### 0.1 Yang membongkar angka lama

| bukti | angka | sumber |
|---|---|---|
| anotasi `puncak_gerak` di manifest | **950** puncak / 68 klip | `annotasi/dataset03/manifest_ds03.csv` |
| onset audio (hop 50 ms, p97), independen dari pose | **1.204** onset = **1,27x** anotasi; IPI median **1,39 s** | `scripts/uji_onset_audio.py --hop-ms 50` |
| detektor jarak 12 f | 2.240 puncak → **2,4x** anotasi | diukur ulang |
| detektor jarak 45 f | **902** puncak, **MAE 2,9** puncak/klip | `hasil_unit_vs_window_ds03.json` |

Kesimpulan yang benar: **12 frame memecah satu gerakan menjadi ~2,4 puncak.** Yang
terdeteksi adalah lecutan pergelangan **di dalam** satu gerakan, bukan batas gerakan.
Dengan detektor terkalibrasi, segmen antar-puncak **inti** berdurasi **median 51 frame
= 1,70 s** (p10 45 f = 1,50 s, p90 **117 f = 3,90 s**, terpanjang 480 f = 16,0 s) —
praktis **sama** dengan window 48 frame. Kalau seluruh 970 segmen dihitung (ekor
termasuk), median **52 f** dan p90 **131 f**: ekor itu yang membuat 83,6% durasi
terlihat "gerakan".

**Tetapi batas manual sekarang ada, dan angka itu masih salah.** Gerakan sebenarnya
berdurasi **median 81 f = 2,70 s**, hanya **368** untuk 68 klip; detektor memberi
970 untuk 68 klip yang sama. Detektor masih **2,64x** terlalu banyak meski sudah
dikalibrasi terhadap `puncak_gerak` — karena `puncak_gerak` sendiri menghitung
lecutan. Laju puncak terukur **0,50/s di dalam** gerakan vs **0,26/s di luar**,
hanya 1,9x beda, jadi kalibrasi terhadap `puncak_gerak` tidak bisa memperbaikinya.
Rincian: `docs/HASIL-ANOTASI-BATAS-MANUAL.md`.

Jadi masalahnya bukan "window terlalu panjang 3x". Masalahnya tiga lain:

1. **Batas gerakan tidak ada** — sampai 2 Des 2026, ketika 68 klip dianotasi manual.
   Tanpa itu `movement_id`, `timestamp_start`, dan skor per gerakan tidak bisa diisi.
2. **Window 48 f tidak memuat gerakan.** Dengan batas manual: hanya **1,9%** gerakan
   muat penuh di geser bebas (**1,4%** pada grid stride); cakupan median **0,593**.
   Angka lama (p90 117 f, 59% lebih panjang) berasal dari segmen detektor yang lebih
   pendek. Sebaran manual lebih sempit: **p10 60 f .. p90 150 f**, max 255 f.
3. **Resolusi alat anotasi 2,45 s/panel** di atas toleransi. **Sudah teratasi**:
   anotasi manual berada 453/453 pada grid 0,1 s (3 f), sementara toleransi sebenarnya
   **0,47 s** pada segmen median 81 f — grid 4,7x lebih halus.

### 0.2 Keputusan yang diminta (bukan pekerjaan teknis)

1. **Unit** = gerakan atau siklus-4? **Terjawab sebagian**: unit anotasi = gerakan
   (`sN_gM`), dan 16 kelas gerakan terukur terpisah **0,440 LO-sesi** terhadap
   **baseline struktural 0,250** (bukan 1/16 = 0,062, karena nomor `g` sudah ditentukan
   urutan). Siklus-4 lemah (p=0,035) dan hanya di seri2/3, periodenya 15,5 s, jadi
   bukan unit label. Skor rubrik tetap per gerakan.
2. **Batas** = manual penuh, atau usulan mesin + konfirmasi? **Detektor gagal gerbang**
   (F1@14f 0,327 dari syarat 0,90), jadi usulan mesin tidak layak. Batas manual sudah
   lengkap untuk seri1-4 (68 klip). Klaim "biaya turun 4x" **dicabut** (§7).
3. Apakah skor boleh terbit dari batas yang belum diverifikasi? Usulan: **tidak**
   (§5.5). Ini **naik prioritas** karena detektor tidak bisa dipakai sebagai usulan.

---

## 1. Definisi unit — tiga kandidat

Kolom "manual" adalah angka terukur dari batas anotasi seri1-4 (68 klip).
Kolom "detektor" adalah angka lama yang dipertahankan sebagai pembanding.

| kandidat | manual | detektor lama | kelas | masalah |
|---|---|---|---|---|
| **gerakan** | median **2,70 s** (81 f; p10 2,00 s, p90 5,00 s, p95 5,43 s, max 8,50 s)<br>**368** gerakan / 68 klip = **5,41**/klip<br>duty **45,0%** | median 1,70 s (51 f)<br>970 segmen / 68 klip = 14,3/klip<br>duty 83,6% | 16 (`s1_g1`..`s4_g4`) | detektor 2,64x terlalu banyak unit; batas harus presisi ±14 f |
| **siklus-4** | periode median **15,50 s** (p10 11,90, p90 19,20)<br>24 klip berisi 8 gerakan = 24 pengulangan penuh (96 pengukuran periode) | ~6,8 s `[belum terukur]` | 4 mekanik | siklus = 4 gerakan **berbeda**, bukan pengulangan cepat; efek identitas **-3,8%**, hanya di seri2/3 (§1.1) |
| **seri** (sekarang) | median **36,9 s** | idem | 4 (`seri1..4`) | skor per gerakan mustahil |

Angka manual: `docs/HASIL-ANOTASI-BATAS-MANUAL.md`, keluaran
`implementation/04-segmentasi/uji_batas_manual.py`. Angka detektor:
`hasil_sensus_segmen_ds03.json`, batas = `[0] + puncak + [n]` dari 902 puncak
terkalibrasi → 970 segmen (834 inti + 136 ekor).

**Kenapa angka detektor tetap ditulis:** ia yang dipakai seluruh dokumen lain, dan
selisihnya harus terlihat, bukan dihapus. Yang **tidak** boleh: mengutip 51 f atau
14,3 segmen/klip sebagai "panjang gerakan" setelah anotasi manual ada — itu
lecutan pergelangan, bukan gerakan.

**Catatan angka manual:** 368 gerakan dari 68 klip (**5,41x** dari 68 label klip;
521 baris kalau persiapan/transisi/penutupan ikut dihitung). Per seri tepat
**92 gerakan** (11 klip 4 gerakan + 6 klip 8 gerakan). Rincian: 44 klip 4 gerakan,
24 klip 8 gerakan.

### 1.1 Siklus 4 gerakan: dari "tidak terbukti" ke **terdukung lemah**

`annotasi/dataset03/skema_gerakan.json` menyatakan "gerakan diulang dalam siklus
1-2-3-4". Itu klaim dari PDF silabus (KEP/54/I/2023), bukan dari data. Diuji tiga kali:

| uji | hasil |
|---|---|
| `scripts/uji_siklus4_nyata.py` (50 klip, detektor lama 12 f) | **0/50** klip punya `mirip_4 > mirip_1`; median selisih **-0,056**, rentang -0,177..-0,008 |
| ulang dengan detektor terkalibrasi (67 klip, fitur pose 12 titik, jarak kosinus) | **42/67** klip `d(i+4) < d(i+1)`; median selisih **0,019** |
| **batas manual + fitur lintasan pergelangan** (24 klip 8 gerakan) | d(lag4) **19,37** vs kontrol **20,14** = **-3,8%**; permutasi 2000x (seed 11): null median 0,0%, p95 +3,3%, **p=0,035**; tanpa g4 **-7,3%** |
| dipecah per seri | seri1 **+0,9%** (p=0,884), seri2 **-7,3%** (p=0,017), seri3 **-6,8%** (p=0,035), seri4 **-0,0%** (p=0,991); tanpa seri4 = **-5,6%** |

Dua uji pertama memakai **postur rata-rata** dan/atau detektor yang salah, sehingga
hasilnya berlawanan arah dan keduanya lemah:

- uji pertama memakai detektor 2,4x terlalu banyak puncak, sehingga "i+1" bukan
  gerakan berikutnya;
- uji kedua selisihnya 0,019 pada skala jarak ~1,0 → **2% lebih mirip**, jauh di
  dalam derau;
- uji postur (diukur ulang pada batas manual) bahkan memberi arah **berlawanan**:
  d(lag4) **+8%** lebih jauh. Postur mencampur posisi tubuh dengan bentuk gerakan.

Yang benar adalah **lintasan**: bentuk perpindahan tangan relatif bahu. Dengan itu
efeknya kecil (**-3,8%**) dan **tidak seragam antar-seri**: seri2 -7,3% (p=0,017)
dan seri3 -6,8% (p=0,035) menunjukkan efek; seri1 +0,9% (p=0,884) dan seri4
-0,0% (p=0,991) tidak. Dengan 6 klip per seri uji itu berdaya rendah, tetapi
arahnya jelas. `g4` (gaya ekor panjang) menutupi efek: tanpa `g4` efeknya -7,3%.
Periode siklus terukur **median 15,50 s** (p10 11,90, p90 19,20) — 2,3x lebih
panjang dari taksiran "~6,8 s".

Kesimpulan: **siklus-4 boleh dipakai sebagai unit di seri yang menunjukkan efek**,
ukurannya ~15,5 s, bukan 4 gerakan cepat. Klaim "siklus nyata" **tidak boleh
digeneralisasi ke semua seri**. Siklus tetap bukan pengganti label per gerakan,
karena skor rubrik memakai `movement_id` per gerakan.

**Pelajaran metodologis (jangan diulang):** uji "gerakan sama" harus memakai
bentuk lintasan, bukan postur rata-rata, dan null-nya harus permutasi urutan
dalam klip — bukan `d(i+1)` mentah, karena `d(i+1)` ikut terpengaruh autokorelasi
waktu.

---

## 2. Mengapa segmentasi per gerakan penting

### 2.1 Satu label per klip mencampur 4-8 gerakan menjadi satu kelas

Dengan batas manual, setiap klip berisi **4 gerakan (44 klip) atau 8 gerakan
(24 klip)** — total **368** untuk 68 klip, median **4**. Skema lama "bagi 4 rata"
(`RENCANA.md`) memang kebetulan pas untuk 44 klip, tetapi **salah total untuk 24 klip
yang berisi 8 gerakan**: satu segmen paksa memuat **2 gerakan** yang berbeda. Pada
anotasi detektor angkanya lebih buruk (median 13 puncak/klip → 3,25 gerakan per
segmen paksa), tetapi sumber kesalahannya sama: **jumlah segmen tidak boleh dipaksa
dari durasi**.

### 2.2 Tanpa batas gerakan, tiga hal tidak bisa ada

- **Skor per gerakan.** Rubrik 16 indikator (`implementation/03-rubric/`) memakai
  `movement_id`; tanpa batas, id itu tidak punya rujukan.
- **Temuan ber-timestamp.** Format temuan (`implementation/05-assessment/RENCANA.md`)
  memakai `timestamp_start`/`timestamp_end`; isinya harus jatuh di dalam **satu**
  gerakan.
- **Kalibrasi DTW → skor.** `implementation/07-validasi/kontrak-asesor.csv` butuh
  **≥30 pasangan** (jarak, skor asesor) dari `movement_id` yang sama. Tanpa segmen,
  kolom itu kosong dan kalibrasi tidak bisa jalan.

Rantainya: **segmentasi → kontrak asesor per gerakan → kalibrasi DTW → penilaian.**
Segmentasi adalah gerbang pertama, bukan pekerjaan kosmetik.

### 2.3 Jumlah sampel naik 5,41x, tetapi bukan 5,41x independen

Anotasi manual memberi **368 gerakan dari 68 klip** (**5,41x**; 521 baris kalau
persiapan/transisi/penutupan ikut dihitung). Angka lama 970/68 klip = 14,26x
berasal dari detektor dan tidak dipakai lagi. Tetapi 68 klip itu berasal dari
**17 sesi**. Satuan tahan yang benar tetap sesi/ruangan: LOBO-17 (bukan 14 — DS03
punya 17 sesi, `docs/HASIL-UJI-LOKAL-PIPELINE-DS03.md` mencatat 0,795-0,821 dengan
konfound ruangan). Jangan kutip "n=368" sebagai ukuran independen — itu kesalahan
yang sama dengan 7,00x per-klip yang sudah dibongkar.

Efek ke keterpisahan kelas (terukur, `HASIL-ANOTASI-BATAS-MANUAL.md` §6): **0,440**
pada leave-one-SESI-out untuk 16 gerakan, terhadap **baseline struktural 0,250**
(bukan 1/16, karena nomor `g` sudah diketahui dari urutan). Itu **1,76x** baseline,
cukup untuk dilatih tetapi jauh dari "lift 7x" yang dikutip sebelumnya. **17 sesi
tetap batas atas** jumlah bukti independen.

---

## 3. Dampak ke model — yang berubah, dan yang **tidak** perlu diubah

### 3.1 Arsitektur tidak perlu diubah

`dist/mpstick-src/mpstick/lstm.py` sudah memakai `pack_padded_sequence` +
`pad_packed_sequence` dan `lengths`; head `mean` membagi dengan jumlah langkah
**sah**, bukan `seq_len`. Model **sudah bisa** menerima segmen dengan panjang berbeda
tanpa resampling. Yang berubah hanya **cara sampel dibentuk**.

### 3.2 Komentar di kode harus diperbaiki karena menyesatkan

`dist/mpstick-src/mpstick/dataset.py:45`:

```
DEFAULT_SEQ_LEN = 48        # ~1.6 detik pada 30 fps: cukup untuk satu gerakan drill
```

Dengan batas manual, angka ini **jauh di bawah** gerakan: median 81 f, p90 150 f,
dan hanya **1,9%** gerakan muat penuh di 48 f (1,4% pada grid stride). Komentar itu
**salah** dan harus diganti. Usulan teks: "48 f = 1,6 s, terlalu pendek untuk satu gerakan (median
81 f); dipakai hanya sebagai jendela minimum, dan sampel harus diambil di dalam
segmen dengan `length` = panjang segmen."

### 3.3 Yang membatasi akurasi: **cakupan** window, bukan panjangnya

> Angka di subbagian ini berasal dari **detektor terkalibrasi** (riwayat). Untuk batas
> manual, lihat tabel §3.4 kolom "manual" — kesimpulannya berbalik: cakupan jatuh ke
> 0,593 sementara purity naik ke 1,000.

Diukur pada 8.938 window (68 klip, L=48, S=8, batas = titik tengah antar-puncak
terkalibrasi). Sumber: `hasil_unit_vs_window_ds03.json`, bukan perhitungan ulang:

| ukuran | angka | arti |
|---|---|---|
| `purity` window median | **0,953** | window mewakili satu gerakan mayoritas — kabar baik |
| `purity` p10 (median antar klip) | **0,600** | 10% window terburuk masih campuran |
| window `purity` ≥ 0,90 | **56,0%** | baru separuh window benar-benar bersih |
| window dengan ≥1 batas di dalamnya | **53,5%** | separuh window melintasi batas |
| window dengan ≥2 batas | **0,0%** | tidak ada window yang memuat 3 gerakan |

Bandingkan dengan detektor lama yang salah (`jarak_min=12 f`): `purity` median 0,646,
≥0,90 hanya 32,7%. Perbedaan ini **seluruhnya** berasal dari detektor, bukan dari data.
Pelajaran: **setiap angka purity harus menyebut `jarak_min` dan `ambang_rel`.**

Bacaan yang benar: masalahnya bukan "window terlalu panjang", tetapi **window 48 f
yang dipotong seragam**. Dari 8.938 window (detektor), hanya 56% bersih; sisanya
melintasi batas karena gerakan p90 = 3,90 s tidak muat di dalam 1,6 s. Dengan batas
manual angkanya lebih ekstrem: p90 **5,00 s**, dan hanya **1,9%** gerakan muat utuh
di geser bebas.

### 3.4 Cakupan segmen per window — angka yang paling menentukan

Untuk tiap segmen gerakan, berapa porsi segmen yang bisa dilihat **satu window
terbaik**? Diukur ulang dengan batas manual (L=48, S=8, 8.938 window, 68 klip):

| ukuran | manual (L=48) | detektor lama (L=48) |
|---|---|---|
| cakupan window terbaik per segmen (median) | **0,593** | 0,923 |
| cakupan p10 | **0,320** | 0,366 |
| segmen yang muat penuh di satu window | **1,4%** (1,9% geser bebas) | 40,8% |
| segmen lebih panjang dari 48 f | **97,8%** | 59,2% |
| window yang menyentuh satu segmen (median) | **16,0** (min 5, max 37) | 12,0 |
| total window ÷ total gerakan | **17,0** | 9,2 |
| window lintas batas | **29,3%** | 53,5% |
| `purity` window median | **1,000** | 0,953 |
| `purity` p10 | **0,667** | 0,600 |
| `purity` ≥ 0,90 | **75,9%** | 56,0% |

Dua angka bergerak berlawanan arah, dan itu masuk akal: **purity naik** (gerakan
lebih jarang, sehingga window 48 f lebih kecil peluangnya memuat dua batas)
tetapi **cakupan jatuh** (gerakan lebih panjang dari window). Artinya window 48 f
sekarang "bersih" karena hanya melihat potongan kecil satu gerakan yang panjang —
bersih tetapi tidak lengkap. Ini lebih buruk untuk klasifikasi daripada campuran,
karena label gerakan tidak bisa dikenali dari 41% isinya.

Panjang window yang dibutuhkan (geser bebas, `HASIL-ANOTASI-BATAS-MANUAL.md` §4):
L=96 f muat 72,6%, L=128 f muat 84,8%, L=150 f muat 92,7%. Dengan stride yang
disesuaikan, L=128/S=16 memberi **61 window/klip** (79,6% muat penuh pada grid) —
**kurang dari separuh** 131 sekarang.

### 3.5 Konsekuensi untuk pelatihan

| perubahan | alasan terukur |
|---|---|
| sampling **di dalam** segmen, `length` = panjang segmen | 97,8% gerakan lebih panjang dari 48 f; muat penuh 1,4% |
| larang window melintasi batas (`assert`) | 29,3% window sekarang melintasi ≥1 batas |
| `seq_len` = 128-150 f, atau sampling per-segmen dengan `length` asli | p90 = 150 f; `MIN_SEQ_LEN = 8` sudah ada |
| split per **sesi**, laporkan `n_sesi_efektif` | 368 gerakan dari 17 sesi (5,41/klip) |
| laporkan cakupan per segmen di evaluator | kriteria yang bisa gagal; sekarang median 0,593 |
| buang segmen < 8 f | **0** dari 368 gerakan manual (terpendek 1,0 s = 30 f, di seri4) |

### 3.6 Jumlah kelas: 16 gerakan, tetapi baseline-nya 0,250 bukan 1/16

Dengan seri4 dianotasi, label gerakan lengkap: **16** (`s1_g1`..`s4_g4`), tiap
kelas tepat **23** segmen. Plus 3 label non-gerak = **19**. `videos_config.json` v2
memuat 19 kelas itu dan lolos `--validate`.

**Penting: baseline keterpisahan 16 kelas BUKAN 1/16 = 0,062.** Label gerakan
berurut `g1..g4` berulang, jadi nomor `g` sudah ditentukan oleh urutan di dalam
klip; yang perlu ditebak hanya seri (1/4). Diukur langsung dengan **hanya indeks
dalam klip**: **0,250** untuk 16 gerakan, 0,250 untuk 12 gerakan, 0,250 untuk
4 seri (`implementation/04-segmentasi/kontrol_knn.py`). Karena itu angka "lift 6,1x"
pada versi sebelumnya **dicabut** — ia membandingkan 0,507 dengan 1/12.

**Bug yang menggelembungkan angka lama.** `uji_batas_manual.py` menyimpan `segs`
hanya dengan label, lalu mengambil baris pertama berlabel sama. Pada 24 klip berisi
8 gerakan, siklus kedua memakai fitur siklus pertama (92 segmen duplikat). Setelah
diperbaiki (`segs` menyimpan `index`), angkanya turun dan sekarang cocok dengan
jalur independen `kontrol_knn.py` (fitur identik, selisih 0,0).

| uji keterpisahan (leave-one-SESI-out) | n | kelas | akurasi | baseline struktural | rasio |
|---|---|---|---|---|---|
| 16 gerakan | 368 | 16 | **0,440** | **0,250** | 1,76x |
| 12 gerakan (tanpa g4) | 276 | 12 | **0,442** | 0,250 | 1,77x |
| 4 indeks gerakan | 368 | 4 | **0,573** | 0,250 | 2,29x |
| 4 seri | 368 | 4 | 0,549 | 0,250 | 2,20x |
| seri1 vs seri3 | 184 | 2 | **0,777** | 0,500 | 1,55x |
| g4 vs g1..g3 (kontrol) | 368 | 2 | **0,829** | 0,500 | 1,66x |
| g4 vs g1..g3 (seri1-3) | 276 | 2 | **0,880** | 0,500 | 1,76x |
| 16 gerakan, drift klip dihapus | 368 | 16 | **0,288** | 0,250 | 1,15x |
| 12 gerakan tanpa g4, drift dihapus | 276 | 12 | **0,322** | 0,250 | 1,29x |

Kontrol "drift dihapus" penting: tiap segmen dikurangi rata-rata klipnya sendiri,
jadi lokasi/kamera/posisi tubuh tidak bisa dipakai. Angka turun dari 0,440 ke
**0,288**, hanya 1,15x baseline — artinya **sebagian besar** sinyal 16 gerakan
berasal dari konteks klip, bukan bentuk gerakan murni. Sisa sinyal tetap di atas
null permutasi (p95 0,076 untuk 16 gerakan, 0,101 untuk 12), tetapi kecil.

Usulan yang direvisi: **label 16 gerakan boleh dilatih**, tetapi laporkan **tiga
pembanding sekaligus** — baseline struktural 0,250, 4-indeks 0,573, dan angka
drift-dihapus 0,288. Kalau model 16 kelas tidak melampaui baseline struktural,
ia tidak memakai identitas seri. Catatan: 368 segmen dari 17 sesi bukan 368 sampel
independen.

---

## 4. Yang sudah terukur vs yang belum

### 4.1 Sudah terukur

Baris berlabel **manual** adalah kebenaran sekarang. Baris berlabel *detektor*
dipertahankan sebagai riwayat dan pembanding, bukan angka yang boleh dikutip
sendiri.

| hal | angka | berkas/alat |
|---|---|---|
| **Batas manual** | **453 batas / 68 klip, 100% grid 0,1 s (3 f)** | `segment_out/batas.csv`, `uji_batas_manual.py` |
| **Panjang gerakan (manual)** | median **81 f = 2,70 s**; p10 60 f, p90 150 f, p95 163 f, max 255 f | `hasil_batas_manual.json` |
| **Gerakan per klip (manual)** | **5,41**; total **368** (44 klip 4 gerakan, 24 klip 8 gerakan); 92 per seri | idem |
| **Duty gerakan (manual)** | **45,0%**; persiapan median **10,9 s** / 37% durasi | idem |
| **Cakupan window L=48 (manual)** | median **0,593**; p10 0,320; muat penuh **1,4%** (grid S=8) / **1,9%** (geser bebas); lintas batas 29,3% | idem |
| **Purity window L=48 (manual)** | median **1,000**; p10 0,667; ≥0,90 pada **75,9%** | idem |
| **Keterpisahan 16 gerakan** | **0,440** leave-one-SESI-out (0,432 leave-one-CLIP-out); **baseline struktural 0,250** -> 1,76x | idem + `kontrol_knn.json` |
| **Keterpisahan 4 indeks** | **0,573** leave-one-SESI-out (0,576 LO-clip); baseline 0,250 -> 2,29x | idem |
| **Siklus-4** | periode median **15,50 s**; efek identitas **-3,8%**, p=0,035; hanya seri2/3 (§1.1) | idem + `siklus_per_seri.json` |
| **Dead-head g1/g2** | 0,05-0,17 tergantung ambang; g3/g4 nol | `dead_time_sensitivitas.json` |
| Puncak anotasi *(detektor)* | 950 / 68 klip; median **13** (min 4, max 28) | `annotasi/dataset03/manifest_ds03.csv` |
| Detektor terkalibrasi *(detektor)* | 902 puncak; `jarak_min=45`, `ambang_rel=0,30`, `halus=5`; MAE **2,9** | `hasil_unit_vs_window_ds03.json` |
| Sapuan parameter *(detektor)* | 32 kombinasi; MAE terbaik 2,85; terburuk >19 | idem, `sapuan_parameter` |
| Panjang segmen detektor *(detektor)* | median **51 f = 1,70 s**; p10 45 f, p90 117 f, max 480 f | `hasil_sensus_segmen_ds03.json` |
| Lead-in + ekor *(detektor)* | median 61 f; terpanjang 853 f (28,4 s) — **bukan gerakan** | idem |
| Purity window *(detektor)* | median **0,953**, p10 0,600, ≥0,90 pada **56,0%** | `hasil_unit_vs_window_ds03.json` |
| Cakupan segmen *(detektor)* | median 0,923; p10 0,366; 40,8% muat penuh | `hasil_sensus_segmen_ds03.json` |
| Segmen per klip *(detektor)* | median **14,3**; total **970** (834 inti + 136 ekor) | idem |
| Duty gerakan *(detektor)* | **83,6%**; lead-in+ekor **16,4%** | idem |
| Biaya deteksi | **0,10–0,13 s** untuk 68 klip (**1,5–2,0 ms/klip**, 4 run) | idem |
| Job sidecar | **45,9 s** untuk klip 29,3 s (879 f, 105 window) | `analyze.py` dijalankan |
| Onset audio | tidak melokalisasi batas: jarak median 0,175 s vs null geser 0,158 s, **p=0,907**; kepadatan 2,08 onset/s | `uji_batas_manual.py --audio` |
| Segmentasi DP 4-segmen (lama) | `IoU_min` 0,735 / **0,241** / 0,943 / 0,641; galat batas max **20,25 s** | `hasil_uji_stabilitas_4klip.json` |
| Detektor vs batas manual | F1@14f maks **0,327** (gerbang 0,90); F1@9f 0,194; median \|d\| 7-17 f; IoU 0,32-0,53 | `hasil_batas_manual.json` |

Catatan soal `IoU_min` 0,241 dan galat 20,25 s: itu metode **DP N_SEGMEN=4** yang
memaksa 4 segmen. Dengan batas manual, klip berisi **4 gerakan (44 klip) atau 8
gerakan (24 klip)**, jadi memaksa 4 segmen salah untuk 24 klip (2 gerakan per
segmen) dan kebetulan benar untuk 44 klip. Angka buruknya bukan bukti deteksi batas
mustahil, melainkan bukti bahwa **jumlah segmen tidak boleh dipaksa**.

**Batas manual membalik kesimpulan §3.3-3.4.** Window 48 f sekarang *lebih bersih*
(purity 1,000 vs 0,953) tetapi *jauh lebih tidak lengkap* (cakupan 0,593 vs 0,923).
Alasannya: gerakan manual 1,6x lebih panjang dari segmen detektor, jadi window 48 f
hanya melihat potongan. Untuk klasifikasi, cakupan yang hilang lebih merusak
daripada campuran yang kecil.

### 4.2 Belum terukur (tidak boleh diisi tebakan)

| celah | akibat |
|---|---|
| Kesepakatan antar-anotator pada batas | tidak diketahui; kolom `asesor` masih `ai_draft`, `keyakinan` `sedang` di keempat CSV |
| 5 segmen seri4 < 45 f (terpendek 30 f) | apakah gerakan sah atau potongan? perlu konfirmasi anotator |
| Akurasi model setelah segmentasi (LOBO-17) | belum dijalankan; butuh training di Kaggle |
| Panjang window & stride final | kandidat terukur: L=128/S=16 (79,6%, 61 window/klip) atau L=150/S=25 (84,8%, 38 window/klip) (`HASIL-ANOTASI-BATAS-MANUAL.md` §4) |
| Apakah dead-head `g1`/`g2` disengaja | perlu konfirmasi anotator; angkanya 0,05-0,17 tergantung ambang |
| Mengapa siklus hanya terlihat di seri2/3 | tidak diketahui; 6 klip/seri berdaya rendah; seri4 juga dead-head 0,00 pada semua ambang |
| `movement_id` di kontrak asesor | kolom ada, isi belum |

Sudah **tidak** termasuk celah (sebelumnya kosong, sekarang terukur):
label batas manual untuk **seluruh 68 klip** ✓ (453 batas), durasi siklus-4 ✓
(median 15,50 s), keterpisahan 16 gerakan ✓ (0,440 LO-sesi terhadap baseline
struktural 0,250).

---

## 5. Rencana implementasi ke sistem terintegrasi

Prinsip: **jangan bangun ulang pipeline.** 01b sudah menerima `segments[]` lebih dari
satu per berkas (satu berkas = beberapa klip, `series_NN` global), dan sidecar + Go +
frontend sudah berjalan. Yang ditambahkan adalah lapisan segmentasi di antara pose dan
window.

### 5.1 F0 — Alat anotasi berpresisi frame (blocker sebenarnya)

Kalau satu batas antara dua segmen sepanjang `L` bergeser δ, segmen kanan menjadi
`L+δ` dan yang kiri menyusut. `IoU` tiap segmen dihitung terhadap pasangan aslinya:

```
segmen kanan: irisan L-δ, gabungan L+δ  ->  IoU = (1-x)/(1+x),  x = δ/L      <- ketat
segmen kiri : irisan L-δ, gabungan L    ->  IoU = 1-x
syarat IoU_min >= 0,70  ->  x <= 0,1765  ->  δ <= 0,1765 x L
```

Diperiksa dengan angka, bukan dipercaya (`L`=16 f):

| δ | IoU kiri | IoU kanan | `IoU_min` |
|---|---|---|---|
| 1 f (0,033 s) | 0,941 | 0,938 | 0,938 |
| 2 f (0,067 s) | 0,889 | 0,875 | 0,875 |
| **3 f (0,100 s)** | 0,842 | **0,812** | **0,812** |
| 4 f (0,133 s) | 0,800 | 0,750 | 0,750 |
| 5 f (0,167 s) | 0,762 | **0,688** | **0,688 (gagal)** |

Toleransi untuk segmen **manual median 81 f** (bukan lagi 51 f):

| kriteria | δ maksimum |
|---|---|
| `IoU_min ≥ 0,70` pada segmen median **81 f** | **14 f = 0,47 s** |
| `IoU_min ≥ 0,70` pada segmen p10 **60 f** | 10 f = 0,34 s |
| `IoU_min ≥ 0,70` pada segmen p90 **150 f** | **26 f = 0,87 s** |
| `IoU_min ≥ 0,70` pada segmen lama 51 f (riwayat) | 9 f = 0,30 s |

Alat sekarang (`scripts/stage8_segment_helper.py`, `contact_sheet(..., n=16)`) memberi
satu panel tiap `durasi/15` = **2,45 s** pada durasi median 36,9 s → **~5x lebih kasar**
daripada toleransi 0,47 s (sebelumnya dilaporkan 8x karena memakai segmen 51 f).
Setiap gerakan hanya kebagian ~1,1 panel; batas tidak bisa ditandai, hanya ditebak.

**Kabar baik dari anotasi manual:** 453 batas dari 68 klip berada **100% pada grid
0,1 s** (3 f). Itu berarti anotator — yang kemungkinan memakai pemutar 0,1 s —
mencapai resolusi **0,1 s**, jauh di dalam toleransi 0,34-0,47 s. Jadi F0 (alat
frame-per-frame) **tidak wajib** untuk mendapat batas yang berguna; yang wajib
adalah alat yang memaksa pemilihan pada grid tetap dan menyimpan hasilnya
tersegmen. F0 tetap berguna untuk kenyamanan, tetapi bukan blocker lagi.

Karena itu F0:

- `scripts/anotasi_batas_gerakan.py` (baru): pemutar frame-per-frame (←/→ = ±1 frame =
  33 ms) dengan grid snap 0,1 s. **Tanpa usulan mesin** — detektor gagal gerbang F1,
  jadi usulan hanya akan menggeser keputusan anotator. Ekspor
  `batas.csv` (`clip,index,mulai_s,selesai_s,label,asesor,keyakinan`);
- onset audio **tidak** dipakai sama sekali. Diukur ulang terhadap batas manual: onset
  tidak melokalisasi batas (jarak median 0,175 s vs null geser 0,158 s, p=0,907;
  kepadatan 2,08/s; porsi ≤0,1 s 34,8% teramati vs 36,6% null). Bahkan sebagai penanda
  navigasi ia lebih buruk dari grid 0,1 s;
- **gerbang F0**: 3 klip dari 3 sesi berbeda, ditandai 2 orang. Lulus bila **≥80% batas
  sepakat dalam ±0,47 s (±14 f, toleransi segmen median 81 f)**. Gagal → definisi
  "satu gerakan" belum sah dan rencana berhenti di sini.
  **Status: belum dijalankan** — anotasi yang ada satu anotator per seri.

### 5.2 F1 — Usulan batas + harness evaluasi

- `implementation/04-segmentasi/usulan_batas_v2.py`: keluarkan **semua** batas usulan
  dengan skor kedalaman valley. Parameter **wajib dibaca dari JSON hasil kalibrasi**
  (`jarak_min`, `ambang_rel`, `halus`), tidak di-hardcode — §3.3 menunjukkan mengubah
  satu konstanta membalik kesimpulan.
- **Pensiunkan** DP `N_SEGMEN=4`: `IoU_min` 0,241 dan galat batas 20,25 s sudah cukup
  sebagai bukti ia salah target.
- `implementation/04-segmentasi/evaluasi_batas.py`: `boundary_F1@τ` (τ = 14, 20, 30 f),
  median |Δ|, `IoU` median & minimum **per klip**, CI bootstrap **per klip** (bukan per
  segmen — 368 gerakan dari 17 sesi).
- **Gerbang F1**: median |Δ| ≤ 14 f dan `F1@14f ≥ 0,90` pada ≥8 klip berlabel.
- **Status: GAGAL terukur.** `uji_batas_manual.py` §7 menguji gerbang ini sekarang
  juga: F1@14f maksimum **0,327** (F1@9f 0,194), median |Δ| 7-17 f, IoU segmen 0,32-0,53 di 5 set
  parameter. Detektor tidak boleh menjadi usulan mesin dengan bobot apa pun; kalau
  dipakai, ia hanya penanda visual seperti audio (dan itu pun tidak terbukti
  membantu).

### 5.3 F2 — Dataset per gerakan lewat 01b, tanpa mengubah 01b

**Status: selesai 2 Des 2026, mencakup seri1-4.** `stage8_segment_helper.py
--from-batas` sudah ada dan jalan; `segment_out/v2/videos_config.json` berisi
**68 video / 521 segmen / 19 kelas** dan lolos `--validate`. Peta
`series_NN` -> (sesi, gerakan ke-n) ditulis ke `segment_out/v2/peta_series.csv`
(521 baris).

```
python scripts/stage8_segment_helper.py --from-batas segment_out/batas.csv --out segment_out/v2
```

Keluaran tetap `videos_config.json` dengan `segments[]` (banyak per berkas). 01b sudah
memotong satu segmen = satu `series_NN` global dan menulis satu baris
`clips_manifest.csv` per segmen → **tidak ada perubahan di 01b**, dan 02 (pose) sama.

Dua konsekuensi yang harus diterima:

- `clips_manifest.csv` bertambah **521 baris** (68 → 521; 368 di antaranya gerakan).
  Angka 14,3x yang lama berasal dari detektor.
- pemetaan `series_NN` -> (sesi, gerakan ke-berapa) **sudah disimpan** di
  `peta_series.csv`; tanpa itu satu gerakan tidak bisa dilacak balik ke video asal.

Gerbang: `stage8_label_audit.py` wajib lulus (peluang tebak, selalu-tebak-terbanyak,
n per kelas, lokasi per kelas) sebelum training.

### 5.4 F3 — Model: sampel = segmen, panjang bervariasi

| perubahan | berkas | alasan terukur |
|---|---|---|
| sampling di dalam segmen, `length` = panjang segmen | `mpstick/dataset.py` | 97,8% gerakan lebih panjang dari 48 f |
| larang window melintasi batas (`assert`) | `dataset.py` | 29,3% window melintasi ≥1 batas |
| `seq_len` jadi batas atas (128-150) | `SequenceConfig` | p90 = 150 f |
| buang segmen < 8 f | `dataset.py` | 0 segmen manual < 30 f |
| split per sesi, laporkan `n_sesi_efektif` | evaluator | 368 gerakan dari 17 sesi |
| laporkan cakupan per segmen | evaluator | muat penuh 1,4%; median 0,593 |

Arsitektur tidak berubah. Yang harus diuji ulang: apakah 16 kelas gerakan mencapai
**≥1,5x baseline struktural 0,250** (yaitu ≥0,375) pada **LOBO-17**, dengan
`n_segmen` dan `n_sesi` dilaporkan bersama. Bandingkan terhadap baseline 4-indeks
(0,573) — kalau 16 kelas tidak melampaui itu, identitas seri tidak terpakai.

### 5.5 F4 — Sidecar mengeluarkan `movements`, bukan menebak batas

`web/sidecar/analyze.py` tambah argumen dan blok JSON:

```
--segmentation {off,propose,manual}      (default off = perilaku hari ini)
--batas <batas.json>                     (wajib untuk manual)
```

```json
"segmentation": {
  "unit": "gerakan",
  "method": "propose",
  "boundary_source": "proposed",
  "params": {"jarak_min": 45, "ambang_rel": 0.30, "halus": 5, "fps": 30.0},
  "movements": [
    {"movement_id": 1, "start": 0.30, "end": 2.03, "label": "s1_g1",
     "observability": 0.93, "edge_margin_f": 9, "confidence": 0.81,
     "boundary_status": "proposed"}
  ]
}
```

Aturan keras:

- **LSTM tidak boleh menentukan batas.** Share dominan sekarang 0,42-0,62; label
  berganti karena tempo, bukan pergantian gerakan (`docs/AUDIT-RANCANGAN-PENILAIAN.md`
  §5). Batas datang dari sinyal gerak + manusia.
- `boundary_source: "proposed"` **tidak boleh** menghasilkan skor teknik. Skor hanya
  terbit bila `boundary_source == "verified"`.
- `params` disimpan per job. Tanpa itu hasil tidak bisa direproduksi setelah konstanta
  diubah — dan §3.3 menunjukkan dampaknya besar.
- `purity` **tidak** dipakai per gerakan: segmen gerakan selalu "murni" terhadap
  dirinya sendiri, jadi angkanya selalu 1,0 dan tidak mengukur apa pun. Penggantinya:
  - `observability` = porsi frame segmen dengan seluruh landmark yang dibutuhkan
    ber-`visibility ≥ 0,5` → menentukan `assessment_confidence`;
  - `edge_margin_f` = jarak ke batas tetangga terdekat; < 3 f → segmen tidak boleh
    dinilai, karena geser 3 f sudah keluar dari toleransi `IoU_min ≥ 0,7`.

### 5.6 F5 — Go, kontrak, penyimpanan, UI

```go
type Movement struct {
    MovementID     int     `json:"movement_id"`
    Start          float64 `json:"start"`
    End            float64 `json:"end"`
    Label          string  `json:"label"`
    Observability  float64 `json:"observability"`
    EdgeMarginF    int     `json:"edge_margin_f"`
    Confidence     float64 `json:"confidence"`
    BoundaryStatus string  `json:"boundary_status"` // proposed | verified
}

type SegmentationBlock struct {
    Unit           string     `json:"unit"`
    Method         string     `json:"method"`
    BoundarySource string     `json:"boundary_source"`
    Params         map[string]any `json:"params"`
    Movements      []Movement `json:"movements"`
}
```

Validasi di Go (**bukan** di frontend), tolak `422` bila:

| invariant | alasan |
|---|---|
| `start < end` untuk semua | segmen terbalik tidak bisa di-seek |
| tidak ada tumpang tindih | tumpang tindih sudah pernah terukur (1,3 s pada `series_01`) |
| `Σ(end-start)` = durasi klip ±2 frame | segmen hilang/berlebih menyembunyikan bagian video |
| `movement_id` unik dan berurutan | kontrak asesor memakai id ini |
| setiap `finding.timestamp` di dalam satu `movement` | temuan tanpa gerakan tidak bisa ditindaklanjuti |
| `boundary_status=proposed` + `assessment_mode=technical_quality` → tolak | skor dari batas tebakan |
| `edge_margin_f < 3` → `observability` segmen itu `null` | batas lebih dekat dari toleransi tidak bisa dinilai |

Status job tambahan (bukan HTTP error, sama seperti `series_mismatch`):

- `segmentation_unverified` → `classification` terbit, `assessment` `null`, UI
  menampilkan badge "batas gerakan belum diverifikasi" + jumlah gerakan;
- `segmentation_failed` → jumlah segmen 0, atau >50% segmen < 8 f; UI menyarankan
  rekam ulang, bukan menampilkan skor 0.

Penyimpanan per job:

```
<workdir>/jobs/<jobID>/
├── movements.json       segmen + boundary_source + params
├── batas_sha256         hash DICT (json.dumps sort_keys), bukan hash berkas
└── ...                  (source.mp4, pose_context.json, classification.json)
```

UI:

- timeline dua lapis: label model (sekarang) dan batas gerakan (baru); klik batas →
  seek ke frame itu;
- panel per gerakan: `N/A` bila `observability` `null` atau < ambang rubrik, **bukan 0**;
- editor batas (reviewer): geser ±1 frame, simpan `batas.csv` yang bisa langsung dipakai
  `--segmentation manual`.

### 5.7 Urutan kerja dan gerbang

| # | pekerjaan | butuh manusia | gerbang yang harus bisa gagal | status |
|---|---|---|---|---|
| F0 | alat anotasi presisi frame + uji antar-anotator | 2 anotator | ≥80% batas sepakat ±14 f; gagal → hentikan | **tidak lagi blocker**: anotasi manual sudah 100% grid 0,1 s, tapi uji 2-anotator belum jalan |
| F1 | usulan batas v2 + harness `boundary_F1` | tidak | median \|Δ\| ≤ 14 f, F1@14f ≥ 0,90 | **GAGAL terukur**: F1@14f maks 0,327 pada 5 set parameter |
| F2 | `--from-batas` + audit skema 16 kelas | anotasi lengkap (selesai) | `stage8_label_audit.py` bukan `BELUM LAYAK` | **selesai**: config v2 **68 video/521 segmen/19 kelas**, `--validate` exit 0 |
| F3 | dataset per segmen + LOBO-17 ulang | tidak (Kaggle) | tidak ada sampel < 8 f; ≥1,5x baseline struktural 0,250 (yaitu ≥0,375), `n_sesi` dilaporkan | belum: butuh training di Kaggle |
| F4 | sidecar `--segmentation` + `movements` | tidak | `proposed` tidak pernah menghasilkan skor | belum |
| F5 | Go + UI + invariant + uji negatif | tidak | 7 invariant di §5.6 menolak payload salah | belum |

Urutan lama ("alat anotasi dulu") **sudah tidak berlaku**: anotasi manual 453 batas
menunjukkan anotator mencapai grid 0,1 s tanpa alat frame-per-frame. Yang tersisa
adalah **uji antar-anotator** (F0), dan itu tetap penting — bukan untuk presisi,
tetapi untuk mengetahui apakah definisi "satu gerakan" disepakati.

Alasan kedua urutan lama ("toleransi 0,30 s hanya bisa dicapai kalau anotator melihat
frame") juga gugur: toleransi sebenarnya **0,47 s** pada segmen median 81 f, dan
grid 0,1 s sudah 4,7x lebih halus dari itu.

---

## 6. Uji penerimaan (semua harus punya kasus yang menolak)

| uji | syarat | bukti uji bisa gagal | status |
|---|---|---|---|
| kesepakatan anotator | ≥80% batas ±14 f pada 3 klip, 2 orang | hitung sendiri dari `batas.csv` | belum dijalankan |
| `boundary_F1` | ≥0,90 @14 f, ≥8 klip | sisipkan batas palsu +0,5 s → F1 turun terbaca | **GAGAL**: 0,327 @14 f |
| detektor tidak boleh diubah tanpa laporan | jumlah puncak selalu dilaporkan bersama parameternya | jalankan `jarak_min` 12 vs 45 → 2.240 vs 902; angka tanpa parameter = cacat | berlaku |
| sampel tidak melintasi batas | 100% sampel di dalam satu segmen | `assert` + hitung dari manifest; sekarang **29,3%** melanggar | berlaku |
| cakupan minimum | median cakupan ≥0,95 setelah sampling ulang | sekarang **0,593** mentah | berlaku |
| segmen terlalu pendek | 0 segmen < 8 f masuk dataset | **0** dari 368 gerakan manual (terpendek 30 f, seri4) | **lulus** |
| label gerakan cocok serinya | 0 pelanggaran | **0** dari 368 (`uji_batas_manual.py` §1) | **lulus** |
| batas pada grid anotasi | 100% batas pada grid 0,1 s | **453/453** (100%) | **lulus** |
| kontigu & ujung == durasi | 0 galat | **0** dari 68 klip, toleransi 1e-6 (13 ujung seri4 dijepit <=0,25 s, tercatat) | **lulus** |
| invariant Go | payload tumpang tindih → 422 | kirim dua gerakan 1,0-2,0 s | belum |
| skor dari batas usulan | `technical_score = null` | `propose` + `technical_quality` → 422 | belum |
| UI `N/A` | `observability` rendah → `N/A` | uji di DOM, bukan di JSON | belum |
| jalur HTTP = sidecar | satu unggahan asli, JSON identik | bandingkan `movements` setelah sort | belum |

---

## 7. Biaya

| item | angka | status |
|---|---|---|
| usulan batas (komputasi) | **1,5–2,0 ms/klip**; ≈0,10–0,13 s untuk 68 klip (4 run) | **terukur** |
| tambahan waktu job | <1% dari 45,9 s | **terukur** (porsi komputasi) |
| konfirmasi manusia, accept/shift/reject | ~2 s/batas → **453 batas (terukur, bukan 950) ≈ 0,25 jam** | estimasi waktu, jumlah batas terukur |
| anotasi manual dari nol | ~8 s/batas → 453 batas ≈ **1,0 jam** | estimasi waktu |
| panel yang harus dilihat anotator | 521 baris segmen × ~10 panel | konsekuensi alat 2,45 s/panel |

Angka jumlah batas sekarang **terukur: 453** (bukan 950). Angka 950 berasal dari
`puncak_gerak` detektor, yang 2,64x terlalu banyak. Waktu per batas tetap estimasi —
belum ada pengukuran stopwatch.

Kalimat "anotasi mesin 4x lebih murah" yang muncul di ringkasan versi lama **dicabut**:
tidak ada pengukuran waktu untuk keduanya, dan detektor sekarang **gagal** gerbang F1
(F1@14f 0,327), jadi tidak ada dasar untuk menyebutnya lebih murah.

Angka konfirmasi lebih rendah dari versi dokumen sebelumnya (1,2 jam → 0,25 jam) karena
jumlah batas yang benar adalah **453**, bukan 2.240 — kesalahan yang berasal dari
detektor yang salah, bukan dari pekerjaan anotasi.

---

## 8. Risiko

1. **Detektor mengubah kesimpulan.** Versi pertama dokumen ini menyimpulkan "window 3x
   terlalu panjang" dari detektor yang memecah satu gerakan jadi 2,4 puncak. Mitigasi:
   setiap angka puncak/purity wajib menyebut `jarak_min` dan `ambang_rel`; sapuan
   parameter disimpan di JSON hasil. **Sekarang terbukti:** dengan batas manual,
   detektor masih 2,64x terlalu banyak dan F1@14f hanya 0,327.
2. **Batas "gerakan" mungkin tidak well-defined.** Kalau 2 anotator tidak sepakat ±14 f,
   unit harus diturunkan ke siklus/seri dan skor per gerakan ditunda. Itu hasil yang
   sah, bukan kegagalan proyek. **Belum diuji** — satu anotator per seri.
3. **Serial dependence.** 368 gerakan dari 17 sesi; split per segmen menghasilkan angka
   artefak — pola 7,00x per-klip. Mitigasi: leave-one-SESI-out, bukan k-fold acak;
   angka 0,440 sudah diukur dengan protokol itu.
4. **Kelas 16 terlalu tipis?** Terukur sekarang: 23 segmen/kelas untuk 16 kelas,
   tetapi hanya dari **17 klip/kelas** (klip 8 gerakan menyumbang label sama dua kali),
   dan leave-one-SESI-out memberi **0,440** terhadap **baseline struktural 0,250**
   (1,76x). Cukup untuk dilatih, tetapi jangan kutip lift 7x; setelah drift klip
   dihapus tinggal **0,288** (1,15x). Bandingkan dengan baseline 4-indeks (0,573).
   **Bug `segs` sudah diperbaiki** — angka 0,507/0,497 yang beredar berasal dari
   pemilihan baris yang salah dan tidak boleh dikutip.
5. **Batas usulan dipakai diam-diam.** Mitigasi: `boundary_source` wajib ada di setiap
   respons dan ditampilkan UI. Tanpa field itu, "skor dari batas tebakan" tidak bisa
   dibedakan dari "skor dari batas terverifikasi". **Detektor gagal gerbang**, jadi
   ini bukan risiko teoretis.
6. **Sebaran panjang gerakan manual 60-210 f.** Sampling di dalam segmen harus
   memutuskan: satu sampel per segmen (panjang asli) atau beberapa sampel per segmen
   panjang — dan yang kedua membuat satu gerakan dihitung berkali-kali saat evaluasi.
   Keputusan ini **belum dibuat**.
7. **Dead-head `g1`/`g2`.** Fungsinya ambang: 0,05-0,08 (ambang p85, floor 0,5),
   0,08-0,13 (p90, floor 1,0), 0,16-0,17 (p95). Angka 0,22 lama hanya muncul pada
   seri1-3 dengan ambang p90+floor 1,0 dan **tidak boleh dikutip sebagai universal**.
   `g3`/`g4` nol di semua ambang. Perlu konfirmasi anotator apakah disengaja.
8. **Rubrik masih draf.** Segmentasi per gerakan tidak membuat skor sah; G5
   (`status_pengesahan == disahkan_instruktur`) tetap berlaku.

---

## 9. Yang tidak dikerjakan di dokumen ini

- menilai mutu teknik (butuh rubrik sah);
- memutuskan isi SOP (milik instruktur);
- rekam ulang format 4-gerakan (keputusan produk);
- modul tongkat (3 titik) — tetapi catat: tanpa tongkat, sebagian indikator rubrik akan
  `unobservable`, dan itu harus tampil sebagai `N/A`, bukan 0.

---

## 10. Cara memeriksa angka di dokumen ini

```bash
cd "Machine Learning Project"
source .venv/bin/activate

# ---- ANGKA SEKARANG (batas manual) ----------------------------------------
# gabungkan 4 CSV anotasi manual -> segment_out/batas.csv (7 pemeriksaan, hard-fail)
python scripts/gabung_batas_manual.py --json scripts/hasil_gabung.json

# seluruh angka di docs/HASIL-ANOTASI-BATAS-MANUAL.md
python implementation/04-segmentasi/uji_batas_manual.py \
    --json implementation/04-segmentasi/hasil_batas_manual.json
python implementation/04-segmentasi/uji_batas_manual.py --audio   # +2 menit

# baseline struktural + kontrol drift (pembanding yang benar untuk angka k-NN)
python implementation/04-segmentasi/kontrol_knn.py
python implementation/04-segmentasi/knn_drift.py

# sebaran panjang + tabel window 68 klip
python implementation/04-segmentasi/sebaran_dan_window.py
python implementation/04-segmentasi/periode_siklus.py
python implementation/04-segmentasi/siklus_per_seri.py
python implementation/04-segmentasi/deadtime_sensitivitas.py

# config segmentasi banyak-segmen + validasi
python scripts/stage8_segment_helper.py --from-batas segment_out/batas.csv --out segment_out/v2
python scripts/stage8_segment_helper.py --validate segment_out/v2/videos_config.json \\
    --classes persiapan transisi penutupan s1_g1 s1_g2 s1_g3 s1_g4 \\
              s2_g1 s2_g2 s2_g3 s2_g4 s3_g1 s3_g2 s3_g3 s3_g4 \\
              s4_g1 s4_g2 s4_g3 s4_g4

# ---- ANGKA RIWAYAT (detektor) --------------------------------------------
# tabrakan unit vs window + kalibrasi detektor terhadap anotasi (68 klip DS03)
python implementation/04-segmentasi/uji_unit_vs_window.py \
    --json implementation/04-segmentasi/hasil_unit_vs_window_ds03.json

# stabilitas segmentasi 4-segmen lama (G4: gagal di series_02)
python implementation/04-segmentasi/uji_stabilitas.py --n-klip 4 \
       --json implementation/04-segmentasi/hasil_uji_stabilitas_4klip.json

# onset audio vs anotasi — 4 rezim parameter; angkanya bergeser 4,2x
python scripts/uji_onset_audio.py --persentil 97 --hop-ms 50 --json scripts/hasil_onset_audio_hop50.json
python scripts/uji_onset_audio.py --persentil 97 --json scripts/hasil_onset_audio_p97.json
python scripts/uji_onset_audio.py --persentil 99 --json scripts/hasil_onset_audio_p99.json
python scripts/uji_onset_audio.py --persentil 99.5 --json scripts/hasil_onset_audio_p99.5.json

# apakah siklus 1-2-3-4 nyata (uji lama, postur)
python scripts/uji_siklus4_nyata.py
```

Berkas hasil: `implementation/04-segmentasi/hasil_batas_manual.json` (sekarang),
`hasil_unit_vs_window_ds03.json` (riwayat; memuat `sapuan_parameter`),
`hasil_sensus_segmen_ds03.json` (riwayat), `hasil_uji_stabilitas_4klip.json`,
`scripts/hasil_onset_audio_*.json`, `scripts/hasil_uji_siklus4.json`,
`annotasi/dataset03/manifest_ds03.csv`.

Semua skrip di atas memakai pose cache `ds03_pose.csv`
(`/home/farharzl/.hermes/cache/scratch/ds03_pose.csv`, 25 MB, tidak ada di repo);
override dengan `DS03_POSE=/path/pose.csv`. Tanpa pose, angka tidak bisa
direproduksi — tetapi semuanya sudah tertulis di JSON hasil, jadi dokumen tetap
bisa diperiksa tanpa menjalankan ulang.

Semua angka audio di §4.1 bisa dijalankan ulang dari repo. Angka **1.204 onset /
1,27x** yang sempat saya sebut "dicabut" ternyata **benar** — proses latar
mereproduksinya persis dengan hop 50 ms. Yang salah adalah anggapan bahwa hanya ada
satu rezim parameter: dengan data yang sama, hop 20 ms p97 memberi 2.639 (2,78x) dan
hop 20 ms p99.5 memberi 625 (0,66x). Rentang **4,2x** itu bukan galat ukur, melainkan
sifat ambangnya. Karena itu setiap angka audio di dokumen ini menyebut hop + persentil.

**Tetapi jumlah onset bukan bukti lokalisasi.** Uji yang benar (null geser-sirkular)
menunjukkan onset tidak lebih dekat ke batas manual daripada pergeseran acak
(0,175 s vs 0,158 s, p=0,907). Audio bukan alat segmentasi.
