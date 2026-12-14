# T03/T06 — Segmentasi: mengapa pemulusan tidak menolong, dan gerbang yang mengunci

Status per 14 Des 2026. Semua angka dari eksekusi, ambang dicetak di JSON.

## Ringkasan dalam satu paragraf

Detektor batas gerakan (puncak kecepatan pergelangan, `uji_batas_manual.py`)
mencapai **F1@14f 0,327** dan menghasilkan **1.195 batas untuk 453 batas manual**
(2,64x berlebih). Empat puluh enam konfigurasi pemulusan dan penyeleksian puncak
dicoba (T03); **tidak satu pun** mengalahkan baseline. Diagnosa (T03b/T03c)
menemukan sebabnya: plafon teoretis bagi setiap penyeleksian puncak berbasis
ketinggian hanya **0,200** — di bawah baseline. Baseline lebih tinggi bukan
karena lebih benar, tetapi karena menghasilkan puncak berlebih sehingga recall
naik. Batas manual hanya **13,9%** jatuh di persentil sinyal ≥ 0,90 (acak
10%), dan **40,8%** justru di bawah median. Kesimpulan: batas gerakan drill
bukan puncak kecepatan pergelangan, sehingga pemulusan tidak akan pernah
menutup jarak ke gerbang 0,90.

## 1. Baseline terukur (T03_baseline_batas_manual.json)

| Metrik | Nilai | Gerbang |
|---|---|---|
| F1@9f median | 0,185 | – |
| F1@14f median (terbaik dari 5 parameter) | **0,327** | 0,90 |
| IoU segmen median | 0,533 | – |
| Median \|Δbatas\| | 12 f | ≤14 f |
| Klip dengan jumlah segmen sama | **1** dari 68 | – |

Struktur anotasi manual (dasar semua perbandingan): 68 klip, 521 baris, **368
gerakan**, 453 batas internal, median gerakan 81 f (2,70 s), pangsa gerak 45,0%.

## 2. Sapuan pemulusan (T03_pemulusan.json) — 46 konfigurasi

| Kelompok | Konfigurasi terbaik | F1@14f | vs baseline |
|---|---|---|---|
| Baseline MA5, jm30, rel0,30 | – | **0,327** | – |
| Pemulusan (MA/gauss/savgol) | gauss 6,0 | 0,250 | −0,077 |
| Jarak minimum tetap | jm30 | 0,327 | ±0,000 |
| Jarak minimum adaptif | 0,6×81 f | 0,302 | −0,025 |
| Prominence | prom=None | 0,327 | ±0,000 |
| Hysteresis | hi0,50/lo0,20 | 0,286 | −0,041 |
| Kombinasi | gauss4 jm0,7×81 prom0,30 | 0,211 | −0,116 |

Tidak ada yang melebihi 0,327. Yang perlu dibaca: semua konfigurasi berbagi
satu masalah — rasio jumlah segmen tetap ≥ 1,2× dan klip dengan jumlah segmen
sama tetap ≤ 1.

## 3. Diagnosa plafon (T03b, T03c)

Plafon = F1 maksimum bila jumlah batas **dipaksa sama** dengan manual dan
puncak terkuat dipilih.

| Sinyal | τ=14f | τ=30f | τ=60f | τ=120f |
|---|---|---|---|---|
| MA5, jm=1 | 0,183 | 0,275 | 0,422 | 0,600 |
| MA5, jm=15 | 0,200 | 0,400 | 0,600 | 0,789 |
| MA5, jm=30 | 0,200 | 0,400 | 0,700 | 0,800 |
| gauss5, jm=30 | 0,200 | 0,444 | 0,700 | 0,800 |

Plafon @14f = **0,200**, di bawah baseline 0,327. Menaikkan toleransi ke 120 f
(4,0 s) baru membawa plafon ke 0,800 — tetapi toleransi 4 detik tidak berguna
untuk penilaian per gerakan yang panjangnya 2,7 s.

Posisi batas manual di dalam sinyal (453 batas):

| Ukuran | Nilai | Acuan acak |
|---|---|---|
| Persentil 50 | 0,57 | 0,50 |
| Persentil 90 | 0,93 | 0,90 |
| Pangsa ≥ 0,90 | **13,9%** | 10% |
| Pangsa ≤ 0,50 | **40,8%** | 50% |
| Pangsa ≤ 0,25 | 17,9% | 25% |

Sebaran batas manual praktis tidak berbeda dari acak. Jarak ke puncak kuat
terdekat: median **12 f** vs acak **16 f** — hanya 0,8x, bukan pemisahan.

## 4. Gerbang T06 (T06_gerbang.json) — GAGAL, exit 1

| Gerbang | Nilai | Ambang | Hasil |
|---|---|---|---|
| G-IOU (IoU segmen minimum per klip) | **0,119** (D04_seri3) | ≥0,70 | GAGAL |
| G-F1 (F1@14f median) | **0,327** | ≥0,90 | GAGAL |
| G-JUMLAH (pangsa klip jumlah segmen sama) | **0,000** | ≥0,80 | GAGAL |

IoU median 0,470 menyembunyikan minimum 0,119 — alasan gerbang memakai
minimum per klip, bukan median antar-varian. Gerbang lama (median IoU ≥ 0,7)
diloloskan oleh varian yang tidak mengubah apa pun.

## 5. Keputusan yang diambil dari angka ini

1. **Segmentasi otomatis tidak dipakai sebagai sumber segmen penilaian.**
   Jalur sah: editor batas manual (T05). Detektor boleh mengusulkan, operator
   menetapkan. Ini sudah tercermin di rute `assessment`: segmen berlabel
   `ai_draft` tidak boleh menerbitkan skor.
2. **Gerbang T06 dipasang di `t06_gerbang.py` dengan exit code 1** sehingga CI
   berhenti bila segmentasi memburuk. Ambangnya dinaikkan dari "median IoU
   antar-varian" ke "IoU minimum per klip terhadap batas manual".
3. **Asumsi "batas gerakan = puncak kecepatan pergelangan" dicatat sebagai
   gugur**, bukan "perlu parameter lebih baik". Mengulang sapuan parameter
   adalah pekerjaan sia-sia sampai sinyalnya diganti.

## 6. Yang belum dicoba, dan kenapa tidak dikerjakan sekarang

| Arah | Kenapa belum |
|---|---|
| Sinyal dari sudut sendi, bukan kecepatan pergelangan | Butuh verifikasi bahwa batas manual sejalan dengan transisi postur, bukan sekadar gerak cepat |
| Deteksi perubahan rezim (segmentasi perubahan-varians / CUSUM) | Lebih tepat untuk "gerakan berganti", tetapi belum ada uji plafon; jangan dijanjikan tanpa angka |
| Model terlatih pada 368 segmen manual | 368 segmen terlalu sedikit untuk melatih detektor batas; akan menjadi overfit dan menghasilkan angka optimistis |
| Editor batas manual (T05) | Jalur yang paling cepat membuka blokir; tidak butuh model apa pun |

Yang **paling murah** untuk dicoba berikutnya: uji plafon memakai sinyal sudut
sendi (bukan kecepatan pergelangan) dengan skrip yang sama, supaya
perbandingannya setara. Skrip `t03c_plafon.py` sudah memisahkan sinyal dari
penyeleksian, jadi cukup menambah satu fungsi sinyal.

## Berkas

| Berkas | Isi |
|---|---|
| `t03_pemulusan.py` | sapuan 46 konfigurasi (pemulusan, jarak, prominence, hysteresis, kombinasi) |
| `t03b_diagnosa.py` | plafon oracle, posisi batas di sinyal, detektor ambang tunggal |
| `t03c_plafon.py` | plafon per toleransi (14/30/60/120 f), jarak ke puncak kuat vs acak |
| `t06_gerbang.py` | gerbang CI, exit 1 bila gagal |
| `hasil/T03_pemulusan.json` | 46 baris hasil lengkap |
| `hasil/T03b_diagnosa.json` | plafon, persentil posisi batas |
| `hasil/T03c_plafon.json` | tabel plafon per toleransi |
| `hasil/T06_gerbang.json` | nilai gerbang + 68 klip per klip |
| `hasil/T03_baseline_batas_manual.json` | keluaran penuh `uji_batas_manual.py` |

Reproduksi (butuh `.venv` proyek + pose 68 klip):

```
.venv/bin/python implementation/04-segmentasi/t03_pemulusan.py --json hasil/T03_pemulusan.json
.venv/bin/python implementation/04-segmentasi/t03b_diagnosa.py --json hasil/T03b_diagnosa.json
.venv/bin/python implementation/04-segmentasi/t03c_plafon.py --json hasil/T03c_plafon.json
.venv/bin/python implementation/04-segmentasi/t06_gerbang.py --json hasil/T06_gerbang.json   # exit 1
```
