# Analisis hasil `01-preprocess-series.ipynb` — sebelum menjalankan notebook 02

**Kesimpulan utama: jangan jalankan notebook 02 dengan konfigurasi sekarang.
Segmen yang ada memotong video di tempat yang salah.**

Notebook 01 sendiri melaporkan **SEMUA KRITERIA TERPENUHI**, 4/4 clip lolos QA,
drift 0.000s. Semua benar secara teknis — pemotongan bekerja persis seperti yang
diminta. Masalahnya bukan pada pemotongan, tapi pada **angka batas yang
dimasukkan**: batas itu tidak cocok dengan isi video, dan tidak ada satu pun
pemeriksaan di notebook 01 yang dirancang untuk menangkapnya.

---

## 1. Apa yang sedang diproses

| Properti | Nilai |
|---|---|
| Video | `Drill tongkat dataset.mp4` (23.3 MB) |
| Durasi | **144.133 s** (stream video) |
| Resolusi | **720x1280** — vertikal (portrait) |
| FPS | 30.000 |
| Rotasi | 0° |
| Audio | ada (dipertahankan) |
| Contact sheet | `output/previews/source_sheet.jpg` |

Segmen yang dipakai:

| Seri | Start | End | Durasi | Frame |
|---|---|---|---|---|
| 1 | 0.000 | 15.000 | 15.00 | 0–450 |
| 2 | 16.500 | 32.000 | 15.50 | 495–960 |
| 3 | 33.000 | 48.000 | 15.00 | 990–1440 |
| 4 | 49.500 | 65.000 | 15.50 | 1485–1950 |

**Terpakai 61.00 s dari 144.13 s = 42.3%.**

---

## 2. Temuan

### T-01 — Video berisi title card seri 1–4; segmen memotong 79 detik setelah seri 4

Contact sheet 12 frame mengungkap struktur sebenarnya video:

| Frame | Waktu | Isi |
|---|---|---|
| 1 | 0.00 s | **Title card** "DRILL TONGKAT POLRI — SERI 1 2 3 & 4" |
| 2 | 13.10 s | **Title card** "SERI 1 — TONGKAT SEBAGAI ALAT PENANGKIS" |
| 3 | 26.21 s | Gerakan — blok tinggi, tongkat di atas kepala |
| 4 | 39.31 s | Gerakan — berputar, lengan terentang |
| 5 | 52.41 s | Gerakan — pegangan dua tangan silang dada |
| 6 | 65.52 s | Transisi — memunggungi kamera |
| 7 | 78.62 s | Gerakan — kuda-kuda lebar, tongkat horizontal |
| 8 | 91.72 s | Transisi — memunggungi kamera |
| 9 | 104.82 s | **Title card** "SERI 4 — TONGKAT SEBAGAI ALAT PEMUKUL" |
| 10 | 117.93 s | Gerakan — profil dekat, tongkat setinggi kepala |
| 11 | 131.03 s | Gerakan — tongkat diagonal silang dada |
| 12 | 144.13 s | Outro — berjalan menjauh |

Artinya: **empat seri tersebar di seluruh 144 detik**, masing-masing dibuka
title card. Batas 15 detik per seri di paruh awal video tidak memetakan ke
struktur itu.

Konsekuensi konkret, tiga-tiganya serius:

**(a) Segmen 1 dimulai di dalam title card.** Frame 0 adalah overlay logo +
teks "DRILL TONGKAT POLRI". MediaPipe akan menjalankan model pose pada grafik
dua dimensi ini dan menghasilkan landmark acak (atau tidak mendeteksi apa pun).
Empat belas detik berikutnya baru berisi gerakan nyata. Untuk klasifikasi,
ini memasukkan sampel yang isinya bukan gerakan sama sekali.

**(b) Segmen 4 berhenti di detik 65 dari 144.** Seri 4 — "tongkat sebagai alat
pemukul", yang justru seri paling penting — berada di sekitar detik 105–144.
Seluruhnya di luar cakupan. Notebook 02 hanya akan melihat sekitar 42% video,
dan sepertiga dari klip 1 berisi title card.

**(c) Label seri tidak nyambung dengan gerakan.** Nama file `series_01.mp4` …
`series_04.mp4` akan dibaca notebook 05 sebagai empat kelas. Tapi gerakan di
dalamnya tidak berkelompok: klip 1 berisi title card + sebagian gerakan blok,
klip 3–4 berisi gerakan dari seri yang tidak diketahui. Melatih LSTM pada label
ini melatihnya menghafal pemotongan, bukan gerakan.

### T-02 — Detektor jeda melaporkan 0 jeda, dan itu kontradiksi yang harus dijelaskan

```
sampel aktivitas  : 239 (setiap ~0.60s)
ambang gerak      : 0.0600 (PAUSE_THRESHOLD=0.06, median=0.0192, rata2=0.0217)
jeda kandidat (0):
transisi visual (scene>0.4): []
potongan hitam            : []
```

Tidak ada satu pun jeda terdeteksi, dan tidak ada transisi visual terdeteksi —
padahal contact sheet menunjukkan **empat title card** yang seharusnya
menghasilkan skor scene tinggi. Dua kemungkinan:

1. Transisi ke title card berlangsung halus (fade), sehingga `select='gt(scene,0.4)'`
   tidak melewati ambang.
2. Title card muncul sebagai overlay di atas video yang sedang berjalan, bukan
   sebagai potongan terpisah — jadi tidak ada lompatan frame.

Median gerak 0.0192 dengan rata-rata 0.0217 juga mencurigakan: pada video drill
yang isinya gerakan cepat, selisih median ke rata-rata yang sekecil itu berarti
**gerakan tersebar merata** — termasuk di bagian yang seharusnya statis. Ini
konsisten dengan kamera statis + subjek terus bergerak, tapi juga berarti
profil aktivitas tidak bisa dipakai untuk menemukan batas seri.

**Praktisnya: jangan mengandalkan sel 08b untuk menentukan batas.** Ia dirancang
untuk menemukan jeda, dan video ini tidak punya jeda bersih.

### T-03 — Celah antar segmen: 120 frame hilang di tiga tempat

| Antara | Celah |
|---|---|
| seri 1 → 2 | 1.5 s = 45 frame |
| seri 2 → 3 | 1.0 s = 30 frame |
| seri 3 → 4 | 1.5 s = 45 frame |

Total 120 frame (4 s) tidak masuk klip mana pun. Ini bukan masalah kalau celahnya
memang jeda; tapi karena segmennya sendiri tidak selaras dengan struktur video,
celah ini kemungkinan besar membuang gerakan nyata.

Dampak ke notebook 05: `load_clip` bekerja per klip dari file terpisah, jadi
celah ini tidak menimbulkan error — hanya data yang hilang tanpa jejak.

### T-04 — `CUT_MODE="copy"` terbukti 2.4667 s meleset; `reencode` tepat

```
   start  target   reencode      err       copy      err
  14.413    1.00      1.000   +0.000      3.433   +2.433
  28.827    1.00      1.000   +0.000      5.833   +4.833
  ...
rata-rata |error| reencode    : 0.0000s
rata-rata |error| stream-copy : 2.4667s
```

Ini temuan bagus dan terdokumentasi dengan benar. `reencode` memang satu-satunya
pilihan yang sah untuk dataset klip. Tidak ada tindakan yang diperlukan.

Satu catatan: file clip stream-copy tetap ditulis (`WRITE_COPY_CLIP=True`,
8 file di `clips/` untuk 4 seri). Sebelum notebook 02 dijalankan, pastikan
`find_clips` hanya menemukan empat `series_0X.mp4`. Kalau klip copy juga
bernama `.mp4` dengan pola angka, fungsi itu akan mengambil delapan file dan
menganggapnya delapan seri — tanpa error, dan urutan label menjadi kacau.

### T-05 — Semua clip lolos QA, dan itu memang benar

```
 seri  frame  ok     dur   drift black pts_mono audio  status
    1    450 True  15.000  +0.000     0     True  True  OK
```

Frame count tepat (450 = 15 × 30), drift nol, tidak ada frame hitam, PTS
monoton, audio ada. Pemotongan berjalan sempurna. Temuan T-01 sampai T-03
bukan kegagalan notebook 01 — itu kegagalan **spesifikasi batas** yang
dimasukkan manusia, dan tidak ada acceptance criteria di notebook 01 yang
memeriksa "apakah segmen berisi gerakan yang dimaksud".

---

## 3. Yang harus dilakukan sebelum notebook 02

### Langkah 1 — Tentukan batas dari video, bukan dari tebakan

Jalankan di Kaggle, di notebook 01, setelah video terpasang:

```python
# Sampling padat untuk menemukan title card dan awal tiap seri.
# 144 s / 2 s = 72 sampel; cukup untuk melihat struktur tanpa membaca semua frame.
import subprocess, re
FFPROBE = "/usr/bin/ffprobe"
VIDEO = VIDEO_PATH

out = subprocess.run(
    [FFPROBE, "-v", "error", "-f", "lavfi",
     "-i", f"movie={VIDEO},select='gt(scene,0.15)',showinfo",
     "-f", "null", "-"],
    capture_output=True, text=True, timeout=1800)

# Ambang diturunkan ke 0.15: 0.4 terlalu tinggi untuk fade title card,
# dan itulah alasan deteksi transisi di sel 08b mengembalikan [].
times = sorted({round(float(m), 2) for m in
                re.findall(r"pts_time:(\S+)", out.stdout + out.stderr)})
print(f"{len(times)} kandidat batas:")
for t in times:
    print(f"  {t:8.2f} s  ->  frame {int(round(t*30))}")
```

Lalu buat contact sheet **padat** di sekitar setiap kandidat, dan tetapkan batas
secara mata:

```python
# Contact sheet 1 frame per 6 detik sepanjang 144 s = 24 frame.
# Ini yang membedakan "gerakan seri 1" dari "title card seri 2".
contact_sheet(VIDEO_PATH, n=24, scale=380,
              out_png=os.path.join(OUTPUT_DIR, "previews", "dense_sheet.jpg"))
```

**Yang dicari di sheet padat:** frame yang seluruhnya teks/logo. Detik sebelum
title card adalah akhir seri sebelumnya; detik sesudahnya adalah awal seri
berikutnya.

### Langkah 2 — Buang title card dari segmen

Kalau title card "SERI 1" ada di detik 13.1, segmen 1 tidak boleh mulai di 0.0.
Mulai beberapa detik setelah title card menghilang.

### Langkah 3 — Perluas cakupan ke seluruh 144 detik

Dengan struktur yang terlihat (seri 1 ±13 s, seri 4 ±105 s), empat seri
mencakup hampir seluruh video. Target cakupan yang masuk akal: **> 85%**, bukan 42.3%.
Tambahkan pemeriksaan ini ke notebook 01, karena tidak ada saat ini:

```python
covered = sum(s["end"] - s["start"] for s in SEGMENTS)
ratio = covered / VIDEO_DURATION
print(f"cakupan: {ratio:.1%}")
if ratio < 0.80:
    print("PERINGATAN: cakupan < 80%.")
    print("Kalau memang ada jeda panjang, abaikan. Kalau tidak, batas seri")
    print("kemungkinan tidak memetakan ke struktur video — periksa dense sheet.")
```

### Langkah 4 — Periksa isi klip, bukan hanya propertinya

Notebook 01 memeriksa durasi, drift, dan frame hitam — semuanya properti
teknis. Ia tidak pernah memeriksa **apakah ada orang di dalam frame**. Satu
pemeriksaan murah yang menangkap title card:

```python
# Ambil 3 frame per klip, ukur standar deviasi kecerahan.
# Title card = bidang warna rata + teks -> std rendah dan sangat seragam.
# Gerakan di lapangan terbuka = std tinggi dan bervariasi antar frame.
```

Kalau ingin lebih langsung: jalankan deteksi MediaPipe pada 5 frame per klip
dan cetak `pose_detected`. Klip yang 5/5 gagal mendeteksi pose adalah klip
berisi title card.

---

## 4. Dampak ke notebook 02 kalau tetap dijalankan sekarang

Kalau notebook 02 dijalankan dengan 4 clip yang ada:

| Hal | Yang terjadi | Tingkat |
|---|---|---|
| Klip 1 (0–15 s) | MediaPipe dijalankan pada title card 13 detik pertama; `pose_detected=0` untuk sebagian besar frame | Tinggi — sampel kotor masuk dataset |
| Klip 4 (49.5–65 s) | Berisi gerakan seri yang tidak diketahui; seri 4 sebenarnya di detik 105+ | Tinggi — label salah |
| Dimensi fitur | 85/13/98 tetap benar, `load_clip` tetap jalan | Tidak ada masalah |
| Pose 720x1280 | `max_side=720` di default `PoseConfig` akan **menurunkan** resolusi ntuk sisi terpanjang 1280 → 405x720. Resolusi efektif untuk pose turun ~44% dibanding kalau `max_side=1280` | Sedang — presisi keypoint berkurang |
| Camera mode | Kamera statis (terbukti dari contact sheet) → `camera="static"` benar | Tidak ada masalah |
| Celah 120 frame | Tidak terlihat di notebook 02, hanya mengurangi data | Rendah |

Satu hal yang **tidak** bermasalah dan penting dicatat: `load_clip` memerlukan
rentang nomor frame yang rapat di dalam satu klip, dan itu terpenuhi karena
notebook 01 menggunakan `reencode` (frame count tepat). Kalau `CUT_MODE="copy"`
yang dipakai, ada kemungkinan frame terlewat dan `load_clip` akan gagal dengan
"nomor frame hilang" — jadi keputusan `reencode` di notebook 01 menyelamatkan
notebook 05.

---

## 5. Rekomendasi konkret

**Urutan yang saya sarankan:**

1. **Jalankan ulang sel 08b dengan ambang scene diturunkan ke 0.15.** Deteksi
   `[]` saat ini hampir pasti karena ambang terlalu tinggi, bukan karena tidak
   ada transisi. Ini satu angka, dan hasilnya langsung memberi kandidat batas.
2. **Buat contact sheet padat 24 frame** (1 per 6 detik) dan tetapkan batas seri
   dari melihat isinya.
3. **Update `SEGMENTS`** dengan batas baru, target cakupan > 85%.
4. **Jalankan ulang notebook 01** (pemotongan hanya ~1 menit dengan reencode).
5. **Baru jalankan notebook 02.**

Kalau ingin memvalidasi lebih cepat: jalankan notebook 02 hanya pada satu klip
yang Anda yakin isinya gerakan murni (mis. 78–92 s), dan lihat
`pose_detected`. Kalau di situ pose terdeteksi > 90%, konfigurasi notebook 02
sudah benar dan hanya batas segmen yang perlu diperbaiki.

**Jangan** mencoba memperbaiki ini dengan menambah klip. Empat klip dengan label
yang tidak sesuai isinya menghasilkan dataset yang terlihat lebih besar dan
tetap tidak bisa dipakai.

---

## 6. Yang harus dikoreksi di notebook 02 saat dijalankan

Terlepas dari perbaikan segmen, tiga hal ini perlu disesuaikan di sel 05
notebook 02:

```python
POSE_CFG = PoseConfig(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    static_image_mode=False,
    smooth_landmarks=True,
    max_side=1280,        # 720 default memangkas 1280 -> 720 pada frame portrait.
                          # Video sudah 720x1280; jangan turunkan lagi kalau
                          # presisi ujung tongkat penting di Tahap 3.
    camera="static",      # kamera terbukti statis dari contact sheet.
                          # "auto" akan memverifikasi sendiri, tapi menetapkan
                          # "static" melewati verifikasi dan melewati mode ROI.
    stride=1,
    roi_margin=0.25,
    roi_anchor="hips",
)
```

Catatan `max_side`: pada frame 720x1280, `max_side=720` menskalakan sisi
terpanjang (1280) menjadi 720, sehingga frame efektif menjadi **405x720**.
Untuk gerakan tongkat yang cepat, kehilangan lebih dari separuh piksel
horizontal itu mahal. `max_side=1280` mempertahankan resolusi asli apa adanya.
Biaya waktunya naik kurang lebih dua kali lipat — uji pada satu klip dulu.
