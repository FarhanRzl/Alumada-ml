# 02 — Eksperimen deteksi & tracking tongkat

Pekerjaan #2. **Tidak butuh rubrik, tidak butuh instruktur. 2-3 hari untuk E4.**

## Mengapa ini ada, dan angka yang memicunya

Setiap seri punya indikator yang menuntut orientasi tongkat. Kondisi nyata:

| fakta | sumber |
|---|---|
| `schema.STICK_POINTS = ("stick_a","stick_b")` — hanya **2 titik** | `action-recognition/mpstick/schema.py` |
| `block_width("stick")` = 13 kolom (4+3+3+2+1) | `schema.block_width` |
| `stick_all.csv` **tidak ada** di repo | dicek 29 Nov 2026 |
| bobot YOLO `best.pt` **tidak ada** di repo | dicek 29 Nov 2026 |
| model produksi hanya jalur `body`, 85 kolom | `web/sidecar/model/lstm_body.pt` |

Jadi seluruh indikator bersumber `stick` di rubrik akan selalu `unobservable`
sampai modul ini selesai. Itu disengaja: rubrik tidak boleh menyembunyikan
keterbatasan observasi.

## Keputusan yang harus diambil SEBELUM anotasi dimulai

**Jumlah titik tongkat.** Rancangan §5.3 menyebut tongkat berbentuk T dan bahwa
dua titik ujung mungkin tidak cukup. Itu benar.

| skema titik | cukup untuk | tidak cukup untuk |
|---|---|---|
| 2 titik (sekarang) | posisi, panjang, sudut sumbu tongkat | bentuk T, sisi pegangan, arah ujung badan |
| 3 titik | + ujung badan, pertemuan T, ujung pegangan | lengkung bilah, ketebalan |
| 4+ titik | kontur | tidak perlu untuk rubrik sekarang |

**Rekomendasi: 3 titik.** Bobot YOLO lama tidak ada, jadi tidak ada yang perlu
dimigrasi. Setelah 40 klip dianotasi dengan 2 titik, mengubah ke 3 titik berarti
anotasi ulang — dan itu biaya yang tidak perlu.

Konsekuensi teknis yang harus ikut diubah bersamaan:

```
schema.STICK_POINTS                     2 -> 3 titik
schema.STICK_CSV_COLUMNS                6 kolom per titik -> 9
schema.block_width("stick_xy")          4 -> 6
schema.block_width("stick_polar")       3 -> 5  (panjang batang, panjang pegangan, sin, cos, rasio)
schema.block_width("stick_dpolar")      3 -> 5
schema.block_width("stick_vis")         2 -> 3
mode_width("both")                      85+13 -> 85+20
```

Angka 20 di atas adalah usulan, bukan hasil hitung final — `block_width` harus
diperbarui bersama `FEATURE_SETS` dan diperiksa lewat `X.shape[1] == out["dim"]`.
Kalau keduanya tidak cocok, `assemble_matrix` menolaknya, dan itu memang
perilaku yang diinginkan.

## Urutan eksperimen: E4 dulu, bukan E1

Rancangan §9.1 menaruh lima metode sejajar. Itu keliru dari sisi biaya:

| ID | metode | butuh anotasi | bisa jalan hari ini |
|---|---|---|---|
| E1 | YOLO bounding box | bbox | **tidak** — bobot tidak ada |
| E2 | YOLO segmentation | mask per frame | tidak |
| **E4** | **OpenCV klasik** | **nol** | **ya** |
| E3 | YOLO keypoint (3 titik) | 3 titik x frame | tidak |
| E5 | hybrid deteksi+tracking | E1/E3 dulu | tidak |

**E4 dijalankan lebih dulu** karena ia menjawab pertanyaan yang menentukan apakah
anotasi E3 layak dibayar: *seberapa jauh ambang klasik gagal?* Proyek sudah punya
benihnya — `annotasi/stick_hough.py`, `annotasi/stick_dark.py`,
`scripts/latar_cluster.py`.

### E4 — cakupan minimum yang harus diukur

| kondisi | kenapa masuk daftar |
|---|---|
| tongkat di depan tubuh, kontras cukup | kasus terbaik; kalibrasi atas |
| tongkat sebagian tertutup tangan | kasus paling sering di drill |
| gerakan cepat (motion blur) | puncak pukulan; di sinilah deteksi klasik biasanya mati |
| tongkat dekat batas frame | ujung terpotong; panjang terbaca salah |
| dua tongkat / dua orang di frame | penugasan identitas |
| latar bertekstur mirip tongkat | Hough gagal karena garis palsu |

Untuk tiap kondisi, laporkan **deteksi per frame + galat orientasi**, bukan hanya
"berhasil/gagal":

```
recall_ada_tongkat   = frame dengan tongkat terdeteksi / frame berisi tongkat
precision_ada        = frame terdeteksi benar / frame terdeteksi
orientation_MAE_deg  = median |sudut_estimasi - sudut_anotasi| pada frame cocok
length_error_rel     = median |panjang_estimasi - panjang_anotasi| / panjang_anotasi
fraksi_frame_hilang  = frame tanpa deteksi (untuk continuity)
```

`orientation_MAE` adalah metrik yang menentukan, bukan recall. Deteksi 100% dengan
galat sudut 25 derajat tidak dapat membedakan toleransi 15 derajat di rubrik.

### Gerbang keputusan E4 -> E3

| hasil E4 | keputusan |
|---|---|
| orientation MAE <= 10 deg dan recall >= 0.8 pada >= 4 kondisi | E4 cukup; E3 ditunda, anotasi fokus ke validasi |
| MAE 10-20 deg | E4 dipakai sebagai tracker pendamping; E3 dibutuhkan untuk sudut |
| MAE > 20 deg atau recall < 0.5 | E4 hanya penanda keberadaan; E3 wajib |

Ambang ini usulan; yang penting adalah **angka dilaporkan sebelum memutuskan**,
bukan sesudah.

## E3 — anotasi keypoint, standar minimum

Lihat `DATASET-ANOTASI.md` di folder ini. Ringkasnya: 3 titik, urutan penamaan
tetap, oklusi ditandai eksplisit, dan **jangan** menamai titik menurut sisi tubuh
(kiri/kanan di gambar berubah kalau praktisi berputar — nama titik mengikuti
objek, bukan layar).

## Tracking (bagian dari E5, tapi bisa diuji lebih awal)

| metode | cocok bila | risiko |
|---|---|---|
| kedekatan posisi (nearest) | deteksi stabil, gerakan lambat | tertukar saat dua objek berdekatan |
| Kalman filter | ada model gerak halus | melompat saat gerakan berbalik cepat |
| Optical Flow | tekstur tongkat jelas | saturasi pada gerak besar (terukur di Stage 3: LK melaporkan 15.8 px pada lompatan 41.7 px) |
| ByteTrack | butuh detektor ber-confidence | format detektor sekarang (2 titik) belum cocok |

Pelajaran yang sudah terukur di proyek ini dan berlaku di sini: **jangan pakai
Lucas-Kanade untuk gerak besar.** Sudah diuji pada pelacakan landmark dan gagal
karena saturasi. Kalau E5 memakai optical flow, uji pada lompatan > 30 px/frame
lebih dulu.

## Metrik yang TIDAK boleh jadi dasar pemilihan

`mAP`. Rancangan §9.2 sendiri menulis "dipilih berdasarkan kontribusinya terhadap
fitur penilaian teknik, bukan mAP saja". Itu perlu dipertegas: mAP mengukur
deteksi kotak/titik, bukan kemampuan mengukur sudut 15 derajat. Metode dengan mAP
tertinggi bisa kalah karena `orientation_MAE`-nya buruk.

## Status T02 (E4) — diukur 14 Des 2026

Hasil lengkap: `E4-opencv/README.md`, angka mentah `E4-opencv/hasil/`.

| uji penerimaan | status |
|---|---|
| E4 dijalankan pada >= 6 kondisi | **LULUS** — 68 klip, 15.219 frame, enam kondisi berisi 167–3.830 frame |
| hasil disimpan ke `hasil/` sebagai JSON + CSV per frame | **LULUS** — `E4_per_frame.csv` + enam `E4_<kondisi>.json` |
| keputusan E3 diambil dengan angka di depan | **BELUM** — MAE terhadap anotasi tidak bisa dihitung (0 berkas anotasi) |
| `block_width("stick")` diperbarui bila titik berubah | tidak berlaku (skema titik belum diubah) |
| tidak ada jalur `mode="both"` memakai data tongkat kosong | tidak berubah (dijaga `features.build_clip_features`) |

Angka yang menutup gerbang E4 secara jujur:

- laju deteksi Hough **0.991** keseluruhan, tetapi kesepakatan dengan dark-stick
  hanya **median 39.2°** pada 4.086 frame bersama -> minimal satu metode
  meleset >= 19.6°;
- MAE sintetis (sudut diketahui): dark **1.5°**, Hough **28.0°** — dan Hough
  paling buruk tepat pada latar aspal/keramik, yaitu latar seluruh footage ini;
- LK tidak saturasi pada uji sintetis (80 px, rasio 1.000), tetapi pada footage
  nyata patch pergelangan melaporkan **2.38 px** untuk lompatan **42.2 px**
  (rasio 0.056) — penyebabnya isi patch, bukan parameter.

Blocker yang tersisa untuk gerbang: **anotasi sudut >= 5 klip**. Alatnya sudah
ada (`E4-opencv/e4_anotasi.py`), operator belum menjalankannya.

## Uji penerimaan tahap ini

| uji | syarat |
|---|---|
| E4 dijalankan pada >= 6 kondisi di atas | tiap kondisi punya recall + MAE |
| hasil E4 disimpan ke `hasil/` sebagai JSON + CSV per frame | bisa dijalankan ulang, bukan hanya angka di laporan |
| keputusan E3 diambil dengan angka di depan | gerbang E4 di atas |
| `block_width("stick")` diperbarui bila titik berubah | `X.shape[1] == out["dim"]` lulus |
| tidak ada jalur `mode="both"` yang memakai data tongkat kosong | `assemble_matrix` menolak NaN, bukan mengisinya 0 |

Poin terakhir sudah dijaga di `features.build_clip_features`: bila `avail` nol
sepanjang klip, blok tongkat dibiarkan NaN supaya `samples_from_features`
menolaknya, bukan melatih nol sebagai gerakan.

## Yang tidak dikerjakan di sini

- melatih model `stick`/`both` sampai data tongkat ada
- mengubah `lstm_body.pt` yang sekarang
- menaikkan jumlah landmark tubuh (13 sudah sesuai rancangan)