# E4 — baseline OpenCV klasik: hasil dan keputusan

Tiket **T02**, Gelombang 1. Semua angka di bawah berasal dari menjalankan
skrip di folder ini, bukan dari perkiraan.

## Ringkas keputusan

**E4 tidak cukup sebagai pengukur orientasi tongkat.** Dua alasan terukur:

1. Terhadap anotasi manual — **belum bisa dihitung** karena belum ada satu
   berkas anotasi pun di repo. Ini blocker, bukan angka nol.
2. Terhadap injeksi sintetis dengan sudut yang diketahui: dark-stick **MAE 1.5°
   pada kasus bersih**, Hough **28.0°** — dan Hough tetap melaporkan deteksi
   pada 99.1% frame berpose. Deteksi tinggi + sudut salah adalah mode kegagalan
   paling berbahaya, karena tidak terlihat tanpa acuan.

Kesepakatan antar metode pada 4.086 frame menengah: selisih sudut **median
39.2°**, hanya **21.9%** frame yang kedua metode sepakat dalam 15°. Keduanya
tidak bisa sama-sama benar pada 78.1% frame itu.

## Berkas hasil

| berkas | isi |
|---|---|
| `hasil/E4_per_frame.csv` | 15.219 baris, satu per frame tersampel (stride 5), 24 kolom mentah |
| `hasil/E4_kondisi_per_frame.csv` | sama + kolom `kondisi` dan `panjang_rasio` |
| `hasil/E4_kontras_rendah.json` | 1.522 frame / 25 klip |
| `hasil/E4_oklusi_tangan.json` | 650 frame / 58 klip |
| `hasil/E4_motion_blur.json` | 1.522 frame / 27 klip |
| `hasil/E4_dekat_batas_frame.json` | 668 frame / 53 klip |
| `hasil/E4_dua_orang.json` | 167 frame / 32 klip |
| `hasil/E4_latar_bertekstur.json` | 3.830 frame / 38 klip |
| `hasil/E4_ringkasan.json` | ambang kondisi + rekap enam kondisi |
| `hasil/E4_pengukuran.json` | laju deteksi total + per klip |
| `hasil/E4_kesepakatan.json` | kesepakatan antar metode, kestabilan antar frame |
| `hasil/E4_orientation_mae.json/.csv` | MAE sintetis + status MAE anotasi |
| `hasil/E4_optical_flow.json/.csv` | uji LK, saturasi per varian |
| `hasil/E4_latar_praproses.json` | uji median-frame sebagai pra-proses |

## Cakupan pengukuran

68 klip, 14 lokasi. Total 75.976 frame video; 15.219 tersampel (stride 5 =
20.0%), 15.214 di antaranya berpose (99.97%), 5 frame tanpa pose.

Reproduksi:

```
python e4_harness.py --stride 5      # ~20 menit, 68 klip
python e4_kondisi.py                 # <1 detik dari CSV
python e4_banding.py                 # <1 detik
python e4_mae.py                     # 5 detik
python e4_optflow.py                 # 25 detik
python e4_latar.py                   # ~7 menit, 12 klip
```

## Enam kondisi — hasil

| kondisi | frame | klip | Hough terdeteksi | dark terdeteksi |
|---|---|---|---|---|
| kontras_rendah | 1.522 | 25 | 0.954 | 0.083 |
| oklusi_tangan | 650 | 58 | 0.992 | 1.000 |
| motion_blur | 1.522 | 27 | 0.924 | 0.072 |
| dekat_batas_frame | 668 | 53 | 0.958 | 0.244 |
| dua_orang | 167 | 32 | 0.958 | 0.323 |
| latar_bertekstur | 3.830 | 38 | 1.000 | 0.356 |

**Kolom itu bernama "terdeteksi", bukan "recall".** Recall = terdeteksi /
yang benar-benar ada; keberadaan tongkat per frame belum pernah dianotasi di
dataset ini. Menyebutnya recall akan mengklaim lebih dari yang diukur.

### Ambang kondisi diturunkan dari data

Percobaan pertama memakai ambang mutlak (kontras < 12, blur < 60). Hasilnya
kondisi `kontras_rendah` berisi **0 frame**, karena kontras lokal terendah di
seluruh dataset adalah **17.5**. Itu bukan bukti dataset bebas kontras rendah;
itu bukti ambangnya salah. Ambang sekarang diambil dari kuantil dan dicetak
di setiap JSON:

| kondisi | kolom | aturan | nilai |
|---|---|---|---|
| kontras_rendah | `kontras_lokal` (std ROI) | desil 10, bawah | 41.97 |
| motion_blur | `blur_lap` (varian Laplacian ROI) | desil 10, bawah | 19.20 |
| latar_bertekstur | `n_kandidat_hough` di ROI | kuartil 75, atas | 84 |
| dekat_batas_frame | `jarak_tepi_rel` | tetap, bawah | 0.12 |
| oklusi_tangan | `panjang_rasio` vs median klip | tetap, bawah | 0.55 |
| dua_orang | `n_pose` MediaPipe | >= 2 | — |

Ambang dari kuantil berarti kondisi "kontras terendah 10%" bukan "kontras di
bawah N". Untuk membandingkan dataset lain, ambang ini **tidak** boleh
dipakai apa adanya.

## MAE orientasi

### Terhadap anotasi manual — BELUM ADA

`e4_mae.py` mencari `anotasi/anotasi-tongkat/*.json`. Ditemukan **0 berkas**.
Gerbang E4 mensyaratkan **>= 5 klip**. Angka tidak diisi, karena MAE tanpa
acuan hanya bisa dikarang.

Alat anotasi sudah disiapkan: `e4_anotasi.py` (2 klik per frame, klik
`grip_end` lalu `tip_blade`, sesuai `../DATASET-ANOTASI.md`, keluaran JSON per
klip). Yang dibutuhkan: operator menjalankan alat itu pada >= 5 klip, ~30
frame per klip.

### Injeksi sintetis (sudut diketahui)

12 sudut x 3 latar x 4 degradasi = 144 uji per metode. Ini mengukur galat
estimator pada kasus yang sudutnya **pasti**, bukan MAE pada footage nyata.

| degradasi | Hough MAE | Hough p90 | dark MAE | dark p90 |
|---|---|---|---|---|
| bersih | 27.99° | 74.78° | **1.50°** | 2.28° |
| noise s10 | 25.62° | 71.17° | 1.81° | 2.49° |
| blur gerak 11 px | 10.92° | 46.15° | 1.26° | 2.12° |
| blur gerak 21 px | 4.25° | 1.50° | 0.91° | 1.86° |

Rincian penting: Hough **0.0°** pada latar dinding polos, tetapi **56.6°** pada
latar aspal dan **27.4°** pada keramik. Jadi Hough bukan "buruk secara umum" —
ia buruk justru pada latar bertekstur, yang merupakan latar seluruh footage
drill ini. Angka MAE blur yang *turun* (27.99 -> 4.25) bukan perbaikan: pada
blur 21 px Hough gagal di 24 dari 36 kasus, dan MAE hanya dihitung pada sisa
yang berhasil.

### Kestabilan antar frame (footage nyata)

Median selisih sudut frame bertetangga (0.167 s):

| metode | delta median per klip | IQR | klip dengan delta > 30° |
|---|---|---|---|
| Hough | 12.01° | 1.7–20.6° | 6 / 68 |
| dark | 3.64° | 1.7–8.9° | 2 / 65 |

Ini derau, bukan akurasi: estimator bisa stabil dan tetap salah 20°.

### Kesepakatan antar metode

4.086 frame di mana kedua metode mendeteksi:

- selisih sudut median **39.16°**, IQR 17.12–66.79°
- dalam 10°: **15.5%**; dalam 15°: **21.9%**; di luar 45°: **46.0%**

Batas bawah galat salah satu metode = 39.16/2 = **19.58°**. Dengan toleransi
rubrik 15°, ini sudah melewati batas sebelum anotasi manual dijalankan.

## Optical flow Lucas-Kanade

Diuji pada perpindahan yang **diketahui** (patch bertekstur digeser dengan
`warpAffine`), 14 jarak x 4 arah x 4 varian parameter.

Temuan yang mengoreksi dokumen lama: pada uji sintetis dengan tekstur yang
cukup, LK **tidak saturasi** sampai 80 px, termasuk varian default
`winSize 21, maxLevel 3` (rasio estimasi/sebenarnya = 1.000 pada semua 56 uji).
`maxLevel=5` memberi angka identik persis — piramida tidak menambah apa pun
kalau objeknya sudah tertangkap di level 0.

Yang benar-benar saturasi adalah varian jendela kecil:

| varian | perpindahan maks benar | gagal mulai | rasio median pada > 30 px |
|---|---|---|---|
| default w21 L3 | 80 px | tidak gagal s.d. 80 | 1.000 |
| piramida L5 | 80 px | tidak gagal s.d. 80 | 1.000 |
| jendela besar w41 L4 | 80 px | 40 px (8/56 gagal) | 0.437 (min) |
| **kecil w11 L2** | **41.7 px** | **35 px** | **0.704** |

Pada footage nyata (`series_03`, patch 30x30 di pergelangan, acuan = pose
MediaPipe) dengan 83 kejadian > 30 px:

| rentang perpindahan | n | default: berhasil / rasio | w41: berhasil / rasio |
|---|---|---|---|
| 0–10 px | 463 | 0.96 / 0.91 | 0.97 / 0.95 |
| 10–20 px | 132 | 0.84 / 0.56 | 0.96 / 0.69 |
| 20–30 px | 46 | 0.70 / 0.32 | 0.91 / 0.41 |
| 30–40 px | 28 | 0.71 / 0.31 | 0.86 / 0.37 |
| 40–50 px | 16 | 0.62 / **0.16** | 0.75 / 0.32 |
| 50–80 px | 21 | 0.71 / 0.21 | 0.95 / 0.26 |
| > 80 px | 18 | 0.44 / 0.13 | 0.89 / 0.16 |

Kasus 41.7 px yang disebut dokumen lama terkonfirmasi pada footage: frame 10
(perpindahan pose 42.2 px) dilaporkan LK **2.38 px** — rasio **0.056**, jauh
lebih buruk daripada 15.8 px yang tercatat sebelumnya. Frame 840 (41.1 px)
dilaporkan 3.12 px. Jadi masalahnya bukan "LK meleset 15.8 dari 41.7", tapi
bahwa LK bisa melaporkan perpindahan **7–18x lebih kecil** saat patch-nya
didominasi tekstur latar, bukan tekstur tongkat.

Kesimpulan praktis: parameter LK bukan penyebab utama saturasi pada footage
ini. Yang menentukan adalah **isi patch**. Patch 30x30 di pergelangan memuat
lebih banyak latar daripada tongkat, dan latar bergerak berbeda dari tongkat.
Memperbesar jendela membantu (0.16 -> 0.32) tetapi tidak memperbaiki masalahnya.
Karena itu LK tetap tidak dipakai sebagai filter, sama seperti kesimpulan Stage 3.

## `scripts/latar_cluster.py` sebagai pra-proses

Dua pengujian, dua jawaban berbeda:

**1. Fungsi aslinya (pengelompokan ruangan).** Dijalankan pada dataset yang
ada: kemiripan latar antar folder seri **0.181–0.209**, jauh di bawah ambang
0.90 untuk "ruangan sama". Kesimpulan: 68 klip memang dari ruangan berbeda.
Tetap berguna untuk split LOVO, **tidak** relevan untuk deteksi tongkat.

**2. Sebagai pra-proses deteksi** (median frame per klip -> piksel mirip latar
diputihkan -> dark-stick). Pada 12 klip pertama, 471 frame:

```
terdeteksi tanpa pra-proses : 0.3758
terdeteksi dengan pra-proses: 0.4756   (+0.0998)
selisih sudut median        : 2.2 deg
```

Recall naik ~10 poin persentase. Tetapi ini **tidak** menjawab apakah deteksi
yang bertambah itu benar: tanpa anotasi, pra-proses bisa saja menambah deteksi
palsu. Efek sampingnya juga nyata — tongkat yang relatif diam di satu klip
akan masuk median frame, lalu dihapus sebagai "latar".

## Keterbatasan tiap metode (dinyatakan, bukan disimpulkan)

**Hough + ROI pergelangan**
- Memilih segmen terpanjang di ROI. Pada latar bertekstur (nat keramik, garis
  lantai, tiang) segmen latar lebih panjang dan lebih lurus daripada tongkat.
  Terukur: 99.1% frame berpose menghasilkan deteksi, MAE sintetis 28°.
- Hukuman tepi-ROI hanya menekan garis yang memotong seluruh crop; nat yang
  berhenti di tengah tidak tertekan.
- Lacak-sudut antar frame menolak lompatan > 25°, sehingga kegagalan muncul
  sebagai *frame hilang*, bukan sebagai sudut salah. Itu menyembunyikan galat.
- Tidak bisa membedakan tongkat terpotong tepi frame dari tongkat pendek.

**dark-stick (ambang intensitas + PCA)**
- Ambang **mutlak** 70. Footage yang lebih terang dari kalibrasi (D02: rerata
  184.6 vs D01: 99.9) gagal total: laju deteksi 0.27 keseluruhan.
- Elongasi >= 2.0 menolak komponen bulat. Blur gerak membuat komponen menyatu
  dan lebih bulat, jadi deteksi ditolak — recall jatuh ke 0.072 pada motion
  blur. Detektor "tahu" ia tidak tahu, dan itu lebih baik daripada melaporkan
  sudut salah.
- ROI radius 130 px memotong tongkat di sisi lain tangan. Panjang tidak bisa
  dipakai sebagai ukuran tongkat tanpa mengoreksi oklusi.
- Membutuhkan pose. Bila MediaPipe gagal (5 frame dari 15.219), tidak ada ROI
  dan tidak ada deteksi.

**Keduanya**
- ROI datang dari `num_poses=2` tetapi hanya orang indeks 0 dipakai. Pada 167
  frame dua orang, tidak ada penugasan identitas.
- Tidak ada keluaran keyakinan yang terkalibrasi. `skor` Hough dan `elongasi`
  dark bukan probabilitas; menggunakannya sebagai ambang berarti menetapkan
  sendiri skalanya tanpa data.
- Tidak ada satu pun yang bisa menyatakan "tidak ada tongkat di frame ini".
  Yang ada hanya "tidak menemukan kandidat". Perbedaan itu penting untuk
  presisi, dan presisi tidak bisa diukur tanpa anotasi keberadaan.

## Gerbang E4 -> E3 (dari `../RENCANA.md`)

| syarat gerbang | status terukur |
|---|---|
| orientation MAE <= 10° | **tidak dapat dihitung** (0 anotasi); sintetis: dark 1.5°, Hough 28° |
| recall >= 0.8 pada >= 4 kondisi | **tidak dapat dihitung** (recall butuh anotasi); laju deteksi Hough >= 0.92 di 6 kondisi, dark 0.07–1.00 |

Gerbang ini **tidak lulus dan tidak gagal** — ia belum bisa dievaluasi. Yang
bisa dikatakan dengan angka: metode klasik mencapai batasnya pada latar
bertekstur, dan tidak ada cara memperbaikinya tanpa menambah informasi
(keypoint ber-anotasi atau model terlatih). Rekomendasi: E3 tetap dijalankan,
dengan prioritas anotasi **5 klip untuk MAE** lebih dulu, karena tanpa angka
itu keputusan E4/E3 hanya berdasarkan intuisi.

## Yang tidak dikerjakan

- Tidak melatih model tongkat.
- Tidak mengubah `stick_hough.py` / `stick_dark.py` selain satu perbaikan bug
  (`stick_dark.py` baris 202: kunci `"thr"` merujuk variabel yang sudah
  diganti nama menjadi `ambang_gelap` -> `NameError` pada setiap deteksi
  berhasil).
- Tidak mengukur presisi (butuh anotasi keberadaan per frame).
- Uji `latar` hanya pada 12 klip pertama, bukan 68.
