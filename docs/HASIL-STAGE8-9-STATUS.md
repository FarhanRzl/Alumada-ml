# Stage 8–9 — Status & Cara Menjalankan

Dokumen ini memisahkan **yang sudah teruji di lokal** dari **yang harus
dijalankan di Kaggle** dan **yang menunggu dokumen asesor**. Stage 9 tidak bisa
dimulai tanpa rubrik resmi; itu fakta, bukan penundaan.

## Ringkasan status

| tahap | status | bukti / penghalang |
|---|---|---|
| 8A jalankan notebook di Kaggle | **BELUM DIJALANKAN** | 12 klip hanya ada di Kaggle; notebook + kit siap, belum dieksekusi di sana |
| 8B RAW vs FLAG_MASK | **SELESAI di 4 klip lokal** | koordinat tetap 0.000, vis berubah 3318 sel 1:1, sudut hilang 190 sel (maks 0,975%/klip) |
| 8C LSTM anti-kebocoran | **SELESAI di 4 klip lokal** | 0 FAIL kebocoran (3 lapis), LOOCV 4 fold, verdict INDIKATIF |
| 8D generalisasi | **SELESAI di 4 klip lokal** | LOVO 2 subjek acc_clip 0.75 |
| 9 validasi vs asesor | **KERANGKA SIAP, MENUNGGU RUBRIK** | rubrik resmi tidak ada di repo (`RANGKUMAN-PROGRESS.md` §8: assessment rule-based belum ada) |

## 8B — apa yang berubah, dan apa yang harus tidak berubah

Diukur dengan `scripts/stage8b_feature_diff.py` pada 4 klip durasi penuh:

| komponen | harapan | hasil |
|---|---|---|
| koordinat `body_xy` | **tetap** | **0 sel berubah** di 4/4 klip |
| visibility `body_vis` | berubah tepat 1:1 dengan flag | **3318 sel = 3318 flag**, aktif di 4/4 klip |
| sudut `body_angles` | berkurang bila landmark penyusun ter-flag | 190 sel hilang (0,32 / 0,38 / 0,98 / 0,43 % per klip) |
| `angle_available` | **belum ada di mpstick** | dihitung skrip; tersedia turun 0,8734→0,8702 (s01) dst |

Risiko yang dilaporkan skrip: **0**. Artinya tidak ada landmark skala
(pinggul/bahu) yang ter-flag sehingga normalisasi tidak ikut bergeser.

Konsentrasi terbesar: **s03 left_elbow** — 44% sel sudut di frame ter-flag
kehilangan informasi. Ini konsisten dengan temuan Stage 3/5 bahwa s03
left_elbow adalah kasus terburuk, dan sekarang terlihat dampaknya di tingkat
fitur.

**Konsekuensi desain yang harus diputuskan sebelum training final**: karena
`features.py` mengganti NaN sudut dengan 0 dan 0 adalah sudut sah,
`FLAG_MASK` menambah 0 yang tidak bisa dibedakan model dari "sudut 0 derajat".
Kanal `angle_available` belum ada. Kalau nanti terbukti model membaik, itu
indikasi kanal ini perlu ditambahkan — bukan bukti bahwa masking bekerja.

## 8C — anti-kebocoran tiga lapis

`scripts/stage8c_lstm_full.py` memeriksa dan **berhenti** kalau gagal:

1. **Window-klip**: klip tidak boleh muncul di train dan test → 0 FAIL.
2. **Temporal**: dicatat N/A — split per klip berarti jarak temporal antar klip
   tidak bermakna. Laporan menyebut ini eksplisit supaya split per klip tidak
   keliru diklaim sebagai proteksi temporal.
3. **Subjek**: kalau `--subjects` diberikan, subjek di kedua sisi dilaporkan
   (status CAMPUR, bukan PASS) karena itu membatasi klaim generalisasi.

Hasil lokal (4 klip, 12 epoch, TIDAK untuk dikutip sebagai hasil final):

| varian | LOOCV acc_window | acc_clip | LOVO acc_clip |
|---|---|---|---|
| RAW | 0,731 ± 0,423 | 0,75 | 0,75 |
| FLAG_MASK | 0,670 ± 0,396 | 0,75 | 0,75 |

Verdict keduanya: **INDIKATIF SAJA — hanya 4 fold**. Std 0,42 berarti fold
berkisar dari 0,0 sampai 1,0: angka rata-rata ini tidak stabil dan tidak boleh
disimpulkan sebagai "RAW lebih baik dari FLAG_MASK" (selisih 0,06 jauh di
dalam simpangan).

## 8D — generalisasi dua tingkat

Dilaporkan terpisah karena artinya berbeda:

- `acc_window` — akurasi per cuplikan 48 frame. Tinggi karena banyak window
  mirip; **bukan** ukuran pemakaian nyata.
- `acc_clip` — probabilitas dirata-rata seluruh window satu klip, satu prediksi
  per video. Ini yang mendekati pemakaian.
- LOVO `acc_clip` — seluruh rekaman subjek tidak pernah dilihat model. Ini
  pengukur generalisasi paling jujur yang tersedia.

Pada 4 klip nilai `acc_clip` dan LOVO sama (0,75) karena test hanya berisi
satu klip per fold — batasan data, bukan temuan.

## 9 — apa yang dibutuhkan agar bisa dijalankan

`scripts/stage9_human_validation.py` siap, tapi **rubrik resmi tidak ada di
repo**. Yang tersedia hanya template:

- `docs/RUBRIK-TEMPLATE-12KLIP.csv` — 12 baris, kolom `label_asesor` dan
  `skor_asesor` KOSONG. Harus diisi asesor.
- `docs/contoh-rubrik-4klip.csv` — contoh bentuk, bukan data asli.

Kontrak rubrik:

```
clip,label_asesor,skor_asesor,catatan
series_01,penangkis,4,"fase sikap - tangkapan - selesai terlihat"
```

- `label_asesor` wajib salah satu label data; baris lain dibuang dan dilaporkan
- `skor_asesor` 1–5; di luar itu dibuang dan dilaporkan
- skrip **tidak** membuat rubrik, hanya menguji model terhadapnya

Tiga uji, semuanya bisa gagal:

1. **Sepakat label** — akurasi per klip terhadap label asesor.
2. **Kohren skor** — Spearman antara confidence model dan skor asesor. Model
   yang benar harus lebih yakin pada klip yang asesor nilai tinggi.
3. **Distribusi** — kalau model memprediksi satu kelas untuk semua klip,
   akurasi tinggi bisa jadi bias kelas; dilaporkan WASPADA.

Prediksi memakai **LOOCV**: setiap klip dinilai model yang tidak pernah
melihatnya. Prediksi in-sample dilarang karena hanya mengukur hafalan.

Uji pada rubrik contoh 4 klip (data palsu, hanya untuk membuktikan skrip
berjalan): sepakat 1/4, Spearman **−0,95**, verdict "BELUM DAPAT DINILAI".
Angka itu **tidak bermakna** dan tidak boleh dikutip — yang terbukti hanya
bahwa ketiga uji menyala dan bias kelas terdeteksi.

## Urutan eksekusi yang disarankan

1. Kaggle: jalankan `08_validate_and_lstm.ipynb` dari `dist/stage8_kit.zip`
   (8A). Semua audit harus PASS; kalau `flag_audit.json` FAIL, berhenti.
2. Kaggle: `stage8b_feature_diff.py` pada 12 klip → verifikasi koordinat tetap
   0 sel berubah. Kalau berubah > 0, ada jalur normalisasi yang bergeser dan
   itu harus diperbaiki sebelum training.
3. Kaggle: `stage8c_lstm_full.py` pada 12 klip → LOOCV 12 fold (bukan 4).
   Baru angka ini yang boleh dipertimbangkan untuk sertifikasi.
4. Asesor mengisi `RUBRIK-TEMPLATE-12KLIP.csv` dengan skor 1–5 per klip.
5. `stage9_human_validation.py` dengan rubrik terisi.

## Yang tetap tidak boleh diklaim

- akurasi naik karena quality flag — belum ada bukti; selisih 4 klip ada di
  dalam noise
- generalisasi ke atlet/gerakan baru — LOVO 2 subjek tidak cukup
- penilaian gerakan — Stage 9 menguji kecocokan label & skor, bukan rubrik
  penjurian resmi; dan penjurian itu belum ada dokumennya
