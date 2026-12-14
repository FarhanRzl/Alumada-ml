# Hasil Anotasi Batas Gerakan Manual (Seri 1-4)

**Status: terukur, 2 Des 2026.** Seluruh angka di dokumen ini berasal dari skrip di
`implementation/04-segmentasi/` (`uji_batas_manual.py`, `kontrol_knn.py`,
`kontrol_biner.py`, `sebaran_dan_window.py`, `siklus_per_seri.py`,
`periode_siklus.py`, `knn_drift.py`, `deadtime_sensitivitas.py`,
`deadtime_per_subset.py`) yang dijalankan atas `segment_out/batas.csv` (gabungan
empat berkas anotasi manual). Tidak ada angka yang diestimasi; keluarannya JSON di
direktori yang sama (`hasil_batas_manual.json`, `kontrol_knn.json`, dst).

Empat berkas sumber: `segment_out/batas_seri1_D02_D03.csv`,
`segment_out/batas_seri2.csv`, `segment_out/batas_seri3.csv`,
`segment_out/batas_seri4.csv`.

Cakupan: **68 klip** (17 sesi x 4 seri) — seluruh klip `dipakai` di manifest.
Seri 4 sudah dianotasi dan sudah tergabung.

---

## 0. Ringkasan — angka lama yang harus diganti

| angka lama (dari detektor) | sumber lama | angka manual | selisih |
|---|---|---|---|
| median gerakan **51 f = 1,70 s** (segmen inti) | `hasil_sensus_segmen_ds03.json` | **81 f = 2,70 s** | **+59%** |
| **970** segmen / 68 klip (**14,26**/klip) | idem (`n_segmen`) | **368** gerakan / 68 klip (**5,41**/klip) | detektor **2,64x** lebih banyak |
| gerakan **83,6%** durasi klip (`duty_median`) | idem | **45,0%** (1.116,4 s dari 2.481,2 s) | detektor menghitung lecutan, bukan gerakan |

Karena seri4 sudah masuk, perbandingan 2,64x sekarang **setara klip**: 970 segmen
untuk 68 klip vs 368 gerakan untuk 68 klip yang sama (14,26 vs 5,41 per klip =
970/368 = 2,64). Tidak ada lagi koreksi "pada 51 klip yang sama" seperti versi
sebelumnya. Catatan angka: median segmen detektor **51 f** adalah median segmen
**inti**; median seluruh 970 segmen (termasuk ekor) **52 f**, dan p90 seluruhnya
**131 f** karena ekor memuat segmen sampai 853 f (28,4 s).

Penyebab tunggalnya: `puncak_gerak` dan detektor kecepatan pergelangan menghitung
**lecutan di dalam** gerakan. Laju puncak terukur **0,50/s di dalam** gerakan vs
**0,26/s di luar** gerakan (persiapan/penutupan) — hanya **1,9x** beda, sehingga
detektor tidak bisa memisahkan gerakan dari persiapan.

Konsekuensi paling tajam ada di §4: window 48 f **hampir tidak pernah** memuat
gerakan utuh — **1,9%** pada geser bebas, **1,4%** pada grid stride (dokumen lama:
40,8%, karena segmen detektor lebih pendek).

---

## 1. Struktur — lolos, nol galat

| pemeriksaan | hasil |
|---|---|
| kontigu (`selesai[i] == mulai[i+1]`) | lolos, 68/68 klip |
| ujung akhir == `durasi_s` manifest | lolos, toleransi 1e-6 (setelah penjepitan, §1.1) |
| indeks berurutan 1..N | lolos |
| mulai pertama == 0 | lolos |
| label sesuai skema | lolos; **0** label gerakan yang tidak cocok serinya |
| urutan siklus `g1..g4` utuh | lolos, 68/68 |
| grid 0,1 s (3 f) | **453/453 batas** (100%) |
| grid 0,5 s | 46,8% (acak 20%) |
| grid 1,0 s | 29,1% (acak 10%) |

Distribusi: **44 klip berisi 4 gerakan, 24 klip berisi 8 gerakan** (dua siklus).
Pola itu sama rata di setiap seri: 11 klip 4 gerakan + 6 klip 8 gerakan per seri.
Total 521 baris = **368 gerakan** + 68 persiapan + 31 transisi + 54 penutupan.

| seri | klip | gerakan | 4g / 8g | durasi | gerak | duty | median gerak |
|---|---|---|---|---|---|---|---|
| seri1 | 17 | 92 | 11 / 6 | 777,4 s | 282,3 s | 36,3% | 84 f |
| seri2 | 17 | 92 | 11 / 6 | 531,7 s | 278,8 s | 52,4% | 78 f |
| seri3 | 17 | 92 | 11 / 6 | 611,5 s | 271,8 s | 44,4% | 78 f |
| seri4 | 17 | 92 | 11 / 6 | 560,6 s | 283,6 s | 50,6% | 84 f |

Semua 68 klip dibuka `persiapan`; 54 ditutup `penutupan`, 14 ditutup `sN_g4`
(tanpa penutupan). Persiapan median **10,9 s** (total 916,7 s = 37% durasi).

### 1.1 Penjepitan ujung seri4 — dicatat, bukan digeser diam-diam

Anotator seri4 memakai durasi **kontainer** (audio) sebagai ujung berkas. Pada
**13 dari 17** klip seri4, audio lebih panjang dari stream video, sehingga ujung
anotasi melewati durasi video:

| klip | durasi video (stream) | ujung anotasi | kelebihan |
|---|---|---|---|
| D08_seri4 | 16,035 s | 16,254 s | **+0,219 s** |
| WA_2026-11-26_1910_seri4 | 20,063 s | 20,107 s | +0,044 s |
| D05_seri4 | 51,438 s | 51,461 s | +0,023 s |
| WA_2026-11-28_0743_seri4 | 27,775 s | 27,797 s | +0,022 s |
| D02_seri4 | 28,061 s | 28,081 s | +0,020 s |

(lima terbesar; `durasi_s` dari `manifest_ds03.csv`, ujung anotasi dari
`batas_seri4.csv`, daftar penuh 13 klip di `scripts/hasil_gabung.json:ujung_dijepit`)

01b membandingkan `end` dengan `duration_video` dan akan menolak segmen seperti
itu ("end melebihi durasi video"). Karena ujung segmen terakhir **bukan**
keputusan batas (selalu = akhir berkas), `gabung_batas_manual.py` menggeser ujung
itu ke durasi manifest, dengan batas maksimum 0,25 s; kelebihan lebih besar
dianggap salah kolom dan membuat skrip **gagal**. Hasil: 13 klip dijepit, median
geseran 0,008 s, maksimum **0,219 s** (D08_seri4). Batas gerakan yang
diputuskan anotator **tidak satu pun** berubah.

## 2. Panjang gerakan

| ukuran | nilai |
|---|---|
| n | **368** gerakan |
| min | 30 f = 1,00 s |
| p10 | 60 f = 2,00 s |
| median | **81 f = 2,70 s** |
| p90 | 150 f = 5,00 s |
| p95 | 163 f = 5,43 s |
| p99 | 203 f = 6,77 s |
| max | 255 f = 8,50 s |
| > 48 f | **97,8%** segmen |

Persentil dihitung dengan `np.percentile` (interpolasi linear), sama seperti skrip
yang menulis `hasil_batas_manual.json`. Nearest-rank memberi p95 **165 f** dan p99
**210 f** — selisih 2-7 f karena beberapa gerakan tepat 5,5 s / 7,0 s. Keduanya sah;
yang wajib disebut adalah metodenya.

Per kelas (n=23 tiap kelas, satu kelas per sel):

| kelas | median | p10 | p90 | max |
|---|---|---|---|---|
| s1_g1 | 90 | 75 | 96 | 150 |
| s1_g2 | 75 | 60 | 96 | 99 |
| s1_g3 | 78 | 60 | 99 | 114 |
| s1_g4 | 135 | 66 | 171 | 201 |
| s2_g1 | 78 | 66 | 126 | 144 |
| s2_g2 | 72 | 60 | 96 | 120 |
| s2_g3 | 78 | 60 | 96 | 129 |
| s2_g4 | 150 | 60 | 174 | 210 |
| s3_g1 | 78 | 66 | 105 | 150 |
| s3_g2 | 72 | 60 | 102 | 114 |
| s3_g3 | 69 | 54 | 90 | 114 |
| s3_g4 | 114 | 66 | 174 | 210 |
| s4_g1 | 75 | 54 | 120 | 138 |
| s4_g2 | 75 | 51 | 108 | 120 |
| s4_g3 | 69 | 39 | 111 | 129 |
| s4_g4 | 132 | 85 | 186 | 255 |

**Sebaran antar-kelas jauh lebih sempit dari dugaan detektor** (45..480 f).
Median kelas yang sama antar-seri berselisih **15 f** untuk `g1` (0,50 s), **3 f**
untuk `g2`, **9 f** untuk `g3`; hanya `g4` yang lebar (**36 f = 1,20 s**, seri3
114 f vs seri2 150 f) — sesuai §3 bahwa `g4` menyerap gerakan penutup.

Ekor pendek nyata di seri4: **5 segmen < 45 f**, semuanya di tiga klip
`D02_seri4` (`g2`/`g3` siklus kedua, masing-masing 30 f = 1,00 s),
`WA_2026-11-27_0931_seri4` (`g3` 39 f dan 36 f), dan `WA_2026-11-26_1910_seri4`
(`g4` 38 f, berakhir tepat di ujung klip). Seri1-3 tidak punya segmen < 45 f. Ini bukan galat grid (semua kelipatan 0,1 s), tetapi gerakan
1 detik terlalu cepat untuk rubrik — perlu konfirmasi anotator apakah dua
gerakan tergabung/terpotong.

## 3. `g4` — label sah, bukan artefak pembulatan

`g4` adalah satu-satunya segmen yang **lebih panjang** dari tiga gerakan sebelumnya:
median **4,35 s** vs **2,60 s**. Rasio itu dihitung **per klip** lalu diambil median
(**1,61x** pada klip 8 gerakan, **1,43x** pada klip 4 gerakan); rasio dua median
(4,35/2,60 = 1,67) sedikit berbeda karena median tidak komutatif dengan pembagian.
Panjangnya bergantung pada apa yang mengikutinya:

| diikuti | n | median g4 |
|---|---|---|
| `penutupan` | 47 | **5,00 s** |
| `transisi` | 31 | 3,80 s |
| ujung video | 14 | 3,02 s |

Yang **tidak** terbukti: hipotesis "`g4` dipadatkan ke 5,0 s". Hanya **12 dari 92**
segmen `g4` yang panjangnya tepat 5,00 s (13%). Angka 5,0 s muncul sebagai median
kelompok yang diikuti `penutupan`, bukan aturan anotator. Artinya anotator
mengakhiri `g4` ketika gerakan benar-benar selesai lalu penutupan dimulai.

## 4. Window 48 f tidak muat — ini gerbang model

Dengan batas manual (geser bebas, tanpa grid, resolusi 0,05 s):

| panjang window | cakupan median | gerakan muat penuh | biaya vs L=48 |
|---|---|---|---|
| **48 f (sekarang)** | **0,593** | **1,9%** | 1,00x |
| 64 f | 0,790 | 16,6% | 1,33x |
| **81 f (median gerakan)** | 0,970 | **49,5%** | 1,69x |
| 96 f | 1,000 | 72,6% | 2,00x |
| 112 f | 1,000 | 80,2% | 2,33x |
| 128 f | 1,000 | 84,8% | 2,67x |
| 150 f | 1,000 | **92,7%** | 3,12x |
| 160 f | 1,000 | 94,0% | 3,33x |
| 210 f | 1,000 | 99,7% | 4,38x |

Dokumen lama melaporkan cakupan median 0,923 dan 40,8% muat penuh untuk L=48.
Itu **tidak bisa dibandingkan**: angka lama memakai segmen antar-puncak detektor
(median 51 f), angka baru memakai gerakan manual (median 81 f).

Dengan grid stride (kondisi yang benar-benar dipakai pipeline):

| L / stride | window total | window/klip | muat penuh | cakupan median |
|---|---|---|---|---|
| 48 / 8 | 8.938 | 131 | **1,4%** | 0,593 |
| 96 / 16 | 4.280 | 63 | 60,6% | 1,000 |
| **128 / 16** | 4.144 | 61 | **79,6%** | 1,000 |
| 128 / 32 | 2.084 | 31 | 76,6% | 1,000 |
| **150 / 25** | 2.606 | 38 | **84,8%** | 1,000 |
| 150 / 30 | 2.181 | 32 | 86,4% | 1,000 |
| 160 / 16 | 4.008 | 59 | 89,4% | 1,000 |

Seluruh baris tabel di atas dibaca dari `sebaran_dan_window.json`, yang memasukkan
start terakhir yang masih penuh (`start <= n-L`). Dua JSON lama — `window_v3.json`
dan `window_tambahan.json` — memakai batas eksklusif, jadi angkanya sedikit lebih
kecil: L=48/S=8 **1,1%** (bukan 1,4%), L=128/S=16 **79,3%** (bukan 79,6%),
L=150/S=25 **84,2%** (bukan 84,8%), jumlah window kurang 2-5 per set. Selisihnya
kecil dan tidak mengubah kesimpulan, tetapi **jangan mencampur ketiga sumber**
dalam satu tabel; yang berlaku adalah `sebaran_dan_window.json`.

`purity` pada L=48/S=8: median **1,000**, p10 0,667, ≥0,90 pada **75,9%** window;
**29,3%** window melintasi minimal satu batas. Tiap gerakan disentuh median
**16,0** window (min 5, max 37), **17,0** window per gerakan.

**L=128, stride 16** adalah titik seimbang: **79,6%** gerakan muat penuh pada grid
(84,8% geser bebas) dengan **61 window/klip** — kurang dari separuh 131 sekarang —
dan biaya per window 2,67x. Kalau anggaran komputasi jadi prioritas, **L=150,
stride 25**: **84,8%** muat penuh, **38 window/klip**, biaya 3,12x.

Catatan penting: menaikkan L menaikkan cakupan tetapi menurunkan **purity** —
window panjang lebih mudah memuat dua gerakan. Trade-off itu harus diukur dengan
model, bukan diasumsikan.

## 5. Siklus 1-2-3-4 — didukung, tetapi hanya di seri2 dan seri3

Dokumen lama menyimpulkan siklus tidak terbukti. Uji itu memakai **postur rata-rata**,
yang mencampur posisi tubuh dengan bentuk gerakan. Diukur ulang dengan **lintasan
pergelangan rel-bahu** (K=24, + kecepatan), batas manual, 24 klip 8 gerakan:

d(lag4) **19,37** vs kontrol **20,14** = **-3,8%**. Permutasi 2000x (acak urutan
gerakan tiap klip, `default_rng(11)`): null median 0,0%, p95 **+3,3%**, **p = 0,035**.
Tanpa `g4`: efek menguat jadi **-7,3%**.

Dipecah per seri, efeknya **tidak seragam** dan ini bagian yang paling penting:

| seri | klip | efek | null p5 | p |
|---|---|---|---|---|
| seri1 | 6 | **+0,9%** | -7,5% | 0,884 |
| seri2 | 6 | **-7,3%** | -5,4% | **0,017** |
| seri3 | 6 | **-6,8%** | -5,4% | **0,035** |
| seri4 | 6 | **-0,0%** | -4,9% | 0,991 |

Tanpa seri4 (18 klip): **-5,6%**. Artinya angka pooled -3,8% berasal dari
**seri2 + seri3**; seri1 tidak menunjukkan efek sama sekali dan seri4 nol.
Dengan 6 klip per seri, uji per-seri berdaya rendah, tetapi arahnya jelas:
**klaim "siklus-4 nyata" tidak boleh digeneralisasi ke semua seri.**

Periode siklus (jarak mulai gerakan `i` ke `i+4`, 96 pengukuran pada 24 klip):
median **15,50 s** (p10 11,90, p90 19,20). Per seri: 15,75 / 15,00 / 16,40 / 14,70 s.

Jadi: struktur `1-2-3-4` **boleh dipakai sebagai unit**, tetapi sebagai **siklus
4-gerakan** yang panjangnya ~15,5 s, bukan 4 gerakan cepat, dan buktinya lemah
serta bergantung seri.

## 6. Keterpisahan kelas — lift terhadap peluang menyesatkan

k-NN k=1, fitur lintasan, dua protokol ketat (seluruh klip / seluruh sesi uji dibuang):

| label | kelas | acc LO-clip | acc LO-sesi | peluang buta | baseline struktural |
|---|---|---|---|---|---|
| 4 indeks gerakan | 4 | **0,576** | **0,573** | 0,250 | 0,250 |
| 4 kategori seri | 4 | 0,535 | 0,549 | 0,250 | 0,250 |
| 16 gerakan | 16 | **0,432** | **0,440** | 0,062 | **0,250** |
| 12 gerakan (tanpa g4) | 12 | — | **0,442** | 0,083 | **0,250** |
| seri1 vs seri3 | 2 | — | **0,777** | 0,500 | 0,500 |
| g4 vs g1..g3 | 2 | — | **0,829** | 0,500 | 0,500 |

**Baseline struktural 0,250 adalah pembanding yang benar.** Label gerakan berurut
`g1..g4` berulang, jadi indeks gerakan di dalam klip sudah menentukan nomor `g`
untuk 44 klip (4 gerakan) dan setengahnya untuk 24 klip (8 gerakan); yang tersisa
hanya menebak seri (1/4). Diukur langsung: **hanya indeks** memberi **0,250**
untuk 16 gerakan, 0,250 untuk 12 gerakan, 0,250 untuk 4 seri (`kontrol_knn.py`).
Karena itu:

- 16 gerakan **0,440** vs baseline struktural 0,250 = **1,76x**, bukan 7,0x
  terhadap peluang buta 1/16;
- 12 gerakan **0,442** vs 0,250 = **1,77x**, bukan 5,3x terhadap 1/12;
- 4 indeks **0,573** vs 0,250 = **2,29x**;
- 4 seri **0,549** vs 0,250 = **2,20x** — artinya identitas seri hampir sama
  mudah dibaca dari lintasan dibanding nomor gerakan, dan itu sebagian besar
  berasal dari gaya per-anotator/sesi, bukan isi gerakan (lihat §6.2).

Angka "lift 6,1x" pada versi dokumen sebelumnya **dicabut**: itu membandingkan
0,507 dengan 1/12, padahal nomor `g` gratis dari urutan.

### 6.1 Bug yang menggelembungkan angka lama

Versi sebelumnya melaporkan 12 gerakan **0,507** dan 16 gerakan **0,497**. Keduanya
terlalu tinggi karena kesalahan pengambilan baris: `segs` hanya menyimpan label,
lalu `next(x for x in rs if x["label"] == lab)` mengambil **`g1` pertama** setiap
kali. Pada 24 klip berisi 8 gerakan, siklus kedua memakai **fitur siklus pertama**,
jadi 92 segmen duplikat. Perbaikan: `segs` menyimpan `index`, dan baris diambil
dengan `x["index"] == idx`. Setelah perbaikan, **0,440** (16 gerakan) — sama dengan
hasil jalur independen `kontrol_knn.py` (0,440), yang dipakai sebagai verifikasi
silang. Fitur kedua jalur terbukti identik (selisih 0,0).

### 6.2 Kontrol drift

Tiap segmen dikurangi rata-rata klipnya sendiri, sehingga lokasi/kamera/posisi
tubuh tidak bisa dipakai:

| label | acc LO-sesi | baseline struktural |
|---|---|---|
| 16 gerakan | **0,288** | 0,250 |
| 12 gerakan (tanpa g4) | **0,322** | 0,250 |
| 4 seri | 0,457 | 0,250 |

Setelah drift dibuang, keunggulan atas baseline struktural tinggal **1,15x**
(16 gerakan) dan **1,29x** (12 gerakan). Ini mengecilkan klaim sebelumnya (4,5x):
**sebagian besar** sinyal 16 gerakan memang berasal dari konteks klip, bukan bentuk
gerakan murni. Sisa sinyal tetap di atas null permutasi — null p95 **0,076**
(16 gerakan) dan **0,101** (12 gerakan), sedangkan teramati 0,288 / 0,322 — tetapi
selisihnya kecil.

Kontrol negatif: **hanya durasi** memberi 0,128 (16 kelas) dan 0,402 (4 kelas).
Kontrol biner (`kontrol_biner.py`): seri1 vs seri3 **0,777** (n=184), g4 vs g1..g3
**0,829** (n=368) dan **0,880** pada seri1-3. Diagonal itu membuktikan label bisa
dipelajari; yang menekan angka 16 kelas adalah kedekatan antar-gerakan dan konteks
klip, bukan label yang acak.

Catatan untuk pelatihan: 368 segmen dari 17 sesi tetap **bukan** 368 sampel
independen. Tiap kelas berisi **23 segmen dari hanya 17 klip** (11 klip 4 gerakan
+ 6 klip 8 gerakan per seri): pada klip 8 gerakan satu label muncul **dua kali**
dalam klip yang sama, jadi 23 segmen itu bukan 23 bukti terpisah — batas atasnya
**17**, dan yang benar-benar berbeda antar-ruangan tetap **17 sesi**.

## 7. Detektor vs batas manual — gagal

Gerbang: median |galat| <= 14 f **dan** F1@14f >= 0,90. Toleransi 14 f = IoU 0,70
pada segmen **manual** median 81 f; 9 f berasal dari segmen detektor 51 f.

| jarak-min | ambang | F1@9f | F1@14f | median \|d\| | <=9f | <=14f | IoU segmen |
|---|---|---|---|---|---|---|---|
| 45 | 0,30 | 0,173 | 0,286 | 17 f | 30% | 44% | **0,533** |
| 45 | 0,20 | 0,185 | 0,270 | 16 f | 31% | 46% | 0,533 |
| 30 | 0,30 | 0,186 | **0,327** | 12 f | 38% | 57% | 0,468 |
| 20 | 0,25 | 0,194 | 0,297 | 9 f | 52% | 69% | 0,364 |
| 12 | 0,30 | 0,168 | 0,234 | 7 f | 56% | 66% | 0,320 |

**Gagal di semua parameter.** F1@14f maksimum **0,327** (gerbang 0,90); jumlah
segmen per klip hanya cocok di **0-1 dari 68** klip. Trade-off-nya jahat:
mengecilkan jarak-min memperbaiki |d| (median 7-9 f) tetapi **menurunkan IoU**
sampai 0,32 — puncak yang lebih padat memecah gerakan. Detektor boleh dipakai
sebagai **penanda visual**, tidak boleh menjadi label, usulan berbobot, atau gerbang.

## 8. Audio tidak memberi informasi batas

Onset log-energi (hop 10 ms, p97, floor 0,15) di 68 klip, kepadatan **2,08 onset/s**:

| ukuran | teramati | null geser-sirkular 2000x |
|---|---|---|
| jarak batas -> onset terdekat, median | 0,175 s | 0,158 s (p5 0,137) |
| porsi <= 0,3 s | 71,2% | 71,3% |
| porsi <= 0,1 s | 34,8% | 36,6% |

**p = 0,907** (satu sisi, teramati lebih kecil). Dengan 2 onset/detik, waktu acak
pun selalu punya onset dalam 0,3 s; baseline "acak" di uji lama karena itu
menyesatkan. Null yang benar adalah geser-sirkular, dan hasilnya: **onset tidak
melokalisasi batas**. Karena itu audio **tidak** dipakai di pipeline.

## 9. Dead-head `g1`/`g2` — bergantung ambang, jangan dikutip sebagai satu angka

Porsi awal segmen tanpa gerakan pergelangan (smoothing 9 f), disapu pada empat ambang:

| ambang | g1 | g2 | g3 | g4 |
|---|---|---|---|---|
| p85 x 0,35, floor 0,5 | 0,05 | 0,11 | 0,00 | 0,00 |
| p90 x 0,35, floor 1,0 | 0,08 | 0,13 | 0,00 | 0,00 |
| p95 x 0,35, floor 1,0 | 0,17 | 0,16 | 0,00 | 0,00 |
| p85 x 0,25, floor 0,5 | 0,00 | 0,00 | 0,00 | 0,00 |

Angka **0,22 / 0,21** di versi sebelumnya hanya dapat direproduksi **pada seri1-3**
dengan ambang p90 x 0,35 + floor 1,0 (terukur ulang: g1 **0,22**, g2 **0,23**);
pada 68 klip dengan ambang yang sama hasilnya **0,08 / 0,13**. Yang menentukan
bukan ambangnya saja tetapi **seri4**: pada semua ambang, seri4 memberi **0,00**
untuk g1-g4. Jadi kesimpulan "seperlima isi `g1` adalah ancang-ancang" **terlalu
kuat**; yang benar: `g1`/`g2` memuat dead-head **0-0,17** pada 68 klip
(0,22-0,26 kalau hanya seri1-3), `g3`/`g4` nol, dan seri4 bersih total.

Kontrol `implementation/04-segmentasi/deadtime_per_subset.py` menyapu ketiga ambang
di tiga subset (s1-s4 / s1-s3 / s4); hasilnya di JSON `deadtime_per_subset.json`.
Angka 0,22/0,21 bukan artefak: ia benar untuk seri1-3 tetapi tidak untuk 68 klip.

Dampaknya tetap nyata: label `g1`/`g2` lebih bising daripada `g3`/`g4`. Dua pilihan
sah: (a) biarkan — model belajar ancang-ancang sebagai bagian gerakan; (b) geser
batas ~10-20 f. Pilihan (b) **tidak** dikerjakan karena mengubah anotasi manusia
tanpa persetujuan anotator.

## 10. Integrasi pipeline — sudah jalan

| langkah | hasil |
|---|---|
| `scripts/gabung_batas_manual.py` (7 pemeriksaan, hard-fail) | exit 0 |
| `segment_out/batas.csv` | **521 baris, 68 klip** |
| `stage8_segment_helper.py --from-batas` | exit 0 |
| `segment_out/v2/videos_config.json` | **68 video, 521 segmen, 19 kelas** |
| `--validate` | exit 0, "konfigurasi sah" |
| `segment_out/v2/peta_series.csv` | **521 baris**, `series_NN` -> (sesi, gerakan ke-n) |

Tahap 01b dan 02 **tidak diubah**: 01b sudah menerima `segments[]` lebih dari satu
per berkas. Kelas: `persiapan`, `transisi`, `penutupan` + **16 gerakan**
(`s1_g1`..`s4_g4`) = **19**. Tiap kelas gerakan berisi tepat **23** segmen.

## 11. Cara mengulang

```bash
cd dalam direktori .venv, lalu:
python scripts/gabung_batas_manual.py --json scripts/hasil_gabung.json
python implementation/04-segmentasi/uji_batas_manual.py \
    --json implementation/04-segmentasi/hasil_batas_manual.json
python implementation/04-segmentasi/uji_batas_manual.py --audio   # +2 menit
python implementation/04-segmentasi/kontrol_knn.py                 # baseline struktural + drift
python implementation/04-segmentasi/sebaran_dan_window.py          # panjang + tabel window
python implementation/04-segmentasi/periode_siklus.py              # periode 24 klip 8 gerakan
python implementation/04-segmentasi/siklus_per_seri.py             # siklus dipecah per seri (2 menit)
python implementation/04-segmentasi/deadtime_sensitivitas.py       # dead-head vs ambang
python implementation/04-segmentasi/knn_drift.py                   # k-NN setelah drift dibuang
python scripts/stage8_segment_helper.py --from-batas segment_out/batas.csv --out segment_out/v2
```

Semua skrip memakai pose cache `ds03_pose.csv`; override dengan
`DS03_POSE=/path/pose.csv` bila cache hilang. Cache itu tidak ada di repo (25 MB,
dihasilkan `pose-core`), jadi angka tidak bisa direproduksi tanpa pose terlebih dulu.

Setiap skrip menulis JSON di `implementation/04-segmentasi/`; angka di dokumen ini
dibaca dari JSON itu, bukan dari stdout.

## 12. Yang belum terukur (jangan diisi tebakan)

| celah | akibat |
|---|---|
| kesepakatan antar-anotator | tidak diketahui; `asesor` di keempat CSV masih `ai_draft`, `keyakinan` `sedang` |
| 5 segmen < 45 f di seri4 | apakah gerakan sah atau potongan? perlu konfirmasi anotator |
| akurasi model dengan batas manual (LOBO-17) | belum dijalankan; butuh training di Kaggle |
| panjang window final | §4 memberi rentang, bukan satu angka |
| perilaku seri4 yang berbeda (dead-head 0,00 dan siklus 0,0%) | tidak diketahui; bisa tempo rekaman atau cara anotator seri4; perlu konfirmasi |
| apakah dead-head `g1`/`g2` disengaja | perlu konfirmasi anotator |
| mengapa siklus hanya terlihat di seri2/3 | tidak diketahui; 6 klip/seri berdaya rendah |