# Analisis run nyata — `Mediapipe-LSTM/01-preprocess-series.ipynb`

Dianalisis dari output tersimpan di notebook (18.7 MB, dijalankan di Kaggle
sekitar 2026-11-17 14:20 WIB).

**Kesimpulan: run ini SUKSES.** 9/9 acceptance criteria LULUS, drift 0.000s,
4/4 klip lolos QA, ZIP 43.81 MB siap diunduh. Notebook `action-recognition/
kaggle/preprocess_series.ipynb` yang diperbaiki terbukti bekerja di Kaggle,
bukan hanya di lokal.

---

## 1. Verifikasi silang: lokal vs Kaggle

Angka deteksi panel dari Kaggle **identik** dengan pengukuran lokal:

| Metrik | Lokal (video asli) | Kaggle |
|---|---|---|
| durasi | 144.133 s | 144.133 s |
| resolusi | 720x1280 | 720x1280 |
| fps | 30.000 | 30.000 |
| celah_rasio | 8.305 | 8.305 |
| ambang_dipakai | 27.71 | 27.71 |
| rentang panel | 5 tempat | 5 tempat (sama persis) |
| SEGMENTS usulan | 4 segmen, 83.9% | 4 segmen, 83.9% |

Ini menghapus satu-satunya ketidakpastian yang tersisa dari pekerjaan lokal:
deteksi std-crop bekerja pada file yang sama di lingkungan Kaggle.

## 2. Hasil pemotongan

| seri | start | end | target | hasil | drift | frame | QA |
|---|---|---|---|---|---|---|---|
| 1 | 14.20 | 43.50 | 29.30 | 29.300 | +0.000 | 879 | OK |
| 2 | 46.00 | 70.80 | 24.80 | 24.800 | +0.000 | 744 | OK |
| 3 | 74.80 | 104.20 | 29.40 | 29.400 | −0.000 | 882 | OK |
| 4 | 106.70 | 144.10 | 37.40 | 37.400 | +0.000 | 1122 | OK |

Cakupan 120.90 s / 144.13 s = **83.9%**. Bandingkan konfigurasi lama: 42.3%.

`CUT_MODE="reencode"` terbukti tepat — rata-rata |error| **0.0000 s** vs
stream-copy **2.4667 s**. Stream-copy meleset hingga 4.8 detik pada satu
titik uji.

## 3. Temuan penting: panel di dalam klip, dan memang begitu seharusnya

Versi awal analisis saya menyatakan panel judul "menutupi ~5% frame, di sudut
kanan atas". **Itu tidak lengkap.** Verifikasi visual 18 tile dari contact
sheet padat (sel 04c) menunjukkan:

| Waktu | Isi | Kotak |
|---|---|---|
| 0.00 – 4.50 s | Judul utama "DRILL TONGKAT POLRI SERI 1 2 3 & 4" + lambang | kuning |
| 9.01 s | gerakan | — |
| 13.51 s | panel SERI 1, overlay di atas petugas | oranye |
| 18.02 – 40.54 s | gerakan | — |
| 45.04 s | panel SERI 2 | oranye |
| 49.55 – 67.56 s | gerakan | — |
| 72.07 s | panel SERI 3 | oranye |
| 76.57 – 99.09 s | gerakan | — |
| 103.60 s | panel SERI 4 | oranye |
| 108.10 – 144.13 s | gerakan | — |

Dua koreksi terhadap pemahaman sebelumnya:

**a. Panel bukan frame penuh, tapi juga bukan overlay kecil.** Petugas tetap
terlihat di belakang panel. Ini yang membuat `PANEL_CROP` bekerja: crop sudut
kanan atas menangkap panel bersih (std 39.6–70.8) sementara footage hanya
std 1.2–2.4.

**b. Panel muncul BERSAMAAN dengan petugas, bukan menggantikannya.** Artinya
kalau segmen diambil terlalu rapat ke panel, klip akan berisi gerakan yang
tertutup teks besar — mengganggu MediaPipe. Jeda 0.5 s yang dipakai di sel
04b sudah tepat untuk ini.

**c. Tidak ada tile tanpa petugas.** Contact sheet bawah: "None" untuk
pertanyaan apakah ada frame judul polos tanpa orang. Jadi video ini tidak
pernah menampilkan title card layar penuh — selalu ada footage di belakangnya.

## 4. `std_mean` menaik sepanjang seri — perlu diperhatikan

Dari sel 08c:

| seri | std_mean | std_min | card_like | verdict |
|---|---|---|---|---|
| 1 | 1.64 | 1.37 | 0/5 | OK |
| 2 | 13.92 | 1.39 | 1/5 | OK |
| 3 | 14.37 | 1.50 | 1/5 | OK |
| 4 | 19.34 | 1.51 | 1/5 | OK |

Tren naik 1.64 → 19.34. Penyebab paling mungkin: makin ke seri 4, petugas
makin sering bergerak cepat sehingga ada gerakan (blur) di crop sudut kanan
atas. **Bukan** panel judul — `std_min` stabil 1.37–1.51 di keempat seri,
artinya masih ada frame yang benar-benar bersih.

`card_like` 1/5 pada seri 2, 3, 4 adalah ambang yang konservatif. Tidak
menandakan masalah, tapi kalau nanti klip terlihat janggal, ini titik pertama
yang perlu diperiksa.

## 5. Bug: rasio "2466666666.7x"

Sel 07b mencetak:

```
rata-rata |error| reencode    : 0.0000s
rata-rata |error| stream-copy : 2.4667s
-> stream-copy 2466666666.7x kurang akurat.
```

Angkanya benar secara kebetulan (2.4667 / 1e-9), tapi ini artefak pembagian
dengan epsilon:

```python
print(f"-> stream-copy {cp_err / max(re_err, 1e-9):.1f}x kurang akurat. ...")
```

Ketika `re_err` tepat 0.0, hasilnya angka tak bermakna. Lebih baik: tulis
"stream-copy tidak terukur akuratnya" atau pakai selisih absolut saja.

## 6. Temuan: `arn` tidak terpasang di Kaggle dan tidak diperlukan

```
modul arn          : tidak (implementasi mandiri)
```

Notebook jalan penuh tanpa `arn`. Ini memverifikasi jawaban sebelumnya: `arn`
hanya mempercepat, bukan syarat. `git clone` di sel 06 gagal senyap
(`check=False`) tapi tidak menghentikan apa pun.

## 7. Detail lain yang terverifikasi

- **Durasi kontainer vs stream beda**: kontainer 144.252 s, stream video
  144.133 s. Notebook memakai stream video sebagai acuan — pilihan yang benar,
  karena itulah yang bisa dipotong ffmpeg.
- **Metadata `frame` = 0** (tidak dideklarasikan), jadi jumlah frame dihitung
  nyata: 879/744/882/1122. Total 3627 frame = 120.90 s x 30 fps. Konsisten.
- **Watermark "ALEX DELIS"** ada di footage (terlihat di contact sheet). Ini
  bukan bagian dari pipeline, tapi perlu diketahui: watermark ikut terpotong
  ke dalam dataset.
- **Detektor scene tetap 0** bahkan pada ambang 0.15. Transisi ke panel
  terlalu halus. Deteksi std-crop yang bekerja.
- **Jeda kandidat: 0.** Median gerak 0.0192 vs ambang 0.06 — video ini
  terus-menerus bergerak, tidak ada jeda sejati.
- **DeprecationWarning**: `Image.Image.getdata` deprecated, hilang di
  Pillow 14 (2027-10). Ada di sel 04b. Belum mendesak, tapi akan jadi error.
- **Path video Kaggle**: `/kaggle/input/datasets/faruqfarhan/video-dataset-drill-tongkat/Drill tongkat dataset.mp4`
  — slug ini BERBEDA dari yang tertulis di notebook
  (`video-dataset` vs `video-dataset-drill-tongkat`). `VIDEO_PATH = None`
  menyelamatkan run ini; kalau path eksplisit yang dipakai, AC-01 akan GAGAL.

## 8. Status acceptance criteria

```
AC-01 path video valid                   LULUS
AC-02 properti video terbaca             LULUS
AC-03 empat clip dibuat                  LULUS
AC-04 start<end divalidasi               LULUS
AC-05 rentang divalidasi                 LULUS
AC-06 overlap dicek                      LULUS
AC-07 clip dapat dibuka & berframe       LULUS
AC-08 preview tersedia                   LULUS
AC-09 CSV+JSON+ZIP tersedia              LULUS
```

Output: `clips/` 4 file 39.67 MB, `metadata/` 3 file,
`previews/` 5 sheet, ZIP 43.81 MB.

## 9. Yang belum terbukti

- Isi klip belum dilihat langsung (hanya std/edge + tidak ada black frame).
  Contact sheet per seri ada di `previews/series_0N/sheet.jpg` — **buka dan
  periksa dengan mata sebelum dipakai melatih model.**
- Pemeriksaan pose MediaPipe dilewati (`n/a`) karena mediapipe tidak ada di
  lingkungan run itu. Ini yang akan dijawab notebook 02.
- Kualitas label: 4 klip tapi hanya 2 kelas (SERI 1 & 3 penangkis,
  SERI 2 & 4 pemukul).

## 10. Langkah berikutnya

1. Buka `previews/series_0N/sheet.jpg` untuk keempat seri — pastikan tidak ada
   panel yang ikut terpotong dan petugas terlihat sepanjang klip.
2. Download ZIP (43.81 MB).
3. Upload sebagai Kaggle Dataset baru (mis. `drill-clips`).
4. Jalankan notebook 02 dengan dataset itu + dataset kode `action-recognition/`.

## Perbaikan yang disarankan (belum dikerjakan)

| Prioritas | Perbaikan | Alasan |
|---|---|---|
| rendah | ganti `max(re_err, 1e-9)` di sel 07b | menghasilkan "2466666666.7x" |
| rendah | ganti `getdata()` -> `get_flattened_data()` | deprecated, hilang di Pillow 14 |
| rendah | hapus parameter `label_series` di `contact_sheet` | tidak pernah dipakai |
