# Batas seri — diukur pada video asli

Sumber: `/home/farharzl/Downloads/Drill tongkat dataset.mp4`
Diukur: ffprobe + ekstraksi 145 frame (1/detik) + verifikasi visual.

## Properti video (ffprobe, terverifikasi)

| Properti | Nilai |
|---|---|
| Durasi | 144.133 s |
| Ukuran | 720 x 1280 (vertikal) |
| fps | 30.000 |
| Rotasi | 0° |
| Audio | ada |

## Struktur video — 5 panel overlay

Panel judul **bukan frame penuh**. Ia overlay kecil di **sudut kanan atas**,
menutupi ~5% luas frame (45% lebar x 18% tinggi). Sisa frame tetap footage
lapangan. Ini ditemukan lewat pengukuran, bukan asumsi.

| Panel | Waktu | Isi (terverifikasi visual) |
|---|---|---|
| 1 | 0.00 – 4.55 s | **JUDUL UTAMA** — lambang POLRI + "DRILL TONGKAT POLRI" |
| 2 | 10.62 – 13.65 s | **SERI 1** — TONGKAT SEBAGAI ALAT PENANGKIS (ikon 1 tongkat) |
| 3 | 44.00 – 45.52 s | **SERI 2** — TONGKAT SEBAGAI ALAT PEMUKUL (ikon 2 tongkat) |
| 4 | 71.31 – 74.34 s | **SERI 3** — TONGKAT SEBAGAI ALAT PENANGKIS (ikon 3 tongkat) |
| 5 | 104.69 – 106.20 s | **SERI 4** — TONGKAT SEBAGAI ALAT PEMUKUL (ikon 4 tongkat) |

Pola: **SERI 1 & 3 = penangkis** (defensif), **SERI 2 & 4 = pemukul** (ofensif).

## SEGMENTS final

```
SEGMENTS = [
    (  14.2,   43.5),   # 29.3s   SERI 1 - penangkis
    (  46.0,   70.8),   # 24.8s   SERI 2 - pemukul
    (  74.8,  104.2),   # 29.4s   SERI 3 - penangkis
    ( 106.7,  144.1),   # 37.4s   SERI 4 - pemukul
]
```

Cakupan **83.9%** (120.9 s dari 144.1 s). Bandingkan segmen asli notebook:
`(0,15), (16.5,32), (33,48), (49.5,65)` = **42.3%**, klip 1 dimulai di dalam
judul utama, klip 4 berhenti 79 detik sebelum SERI 4 sebenarnya.

### Verifikasi isi klip

20 frame disampel dari dalam keempat segmen (5 per segmen). Hasil:

- keempat segmen berisi petugas melakukan gerakan tongkat
- **tidak ada** panel overlay di sudut kanan atas keempat segmen
- latar konsisten (aspal, gedung, kerucut lalu lintas) — kamera statis

## Temuan pengukuran

### 1. std full-frame tidak berguna untuk video ini

| Pendekatan | Rentang | Celah | Hasil |
|---|---|---|---|
| std full-frame | 44.4 – 55.8 | 0.03 | unimodal → 0 panel |
| std crop sudut kanan atas | 1.25 – 64.18 | 16.88 (rasio 8.3x median) | bimodal → 5 panel |

Sebabnya: panel hanya menutupi ~5% luas frame. Pada full frame, latar
(langit terang + aspal gelap) mendominasi std sehingga panel tenggelam.

Ambang terpilih otomatis: **27.71** (di antara 19.26 dan 36.15).

### 2. Detektor scene tetap 0

`select='gt(scene,0.15)'` mengembalikan `[]`. Bahkan setelah ambang
diturunkan dari 0.4 ke 0.15. Transisi ke panel terlalu halus untuk detektor
scene. Deteksi berbasis std crop tetap bekerja.

### 3. `sharp` tidak dipakai

Rasio tepi tajam panel: 0.16207 – 0.34828. Tidak memisahkan (median = min).

## Konsekuensi untuk pelabelan

Video ini hanya punya **2 kelas untuk 4 klip**:

```
SERI 1 → penangkis        SERI 3 → penangkis
SERI 2 → pemukul          SERI 4 → pemukul
```

`clips_per_class` = 2. Notebook 06 akan menandai ini di bawah ambang 3, yang
berarti akurasi klasifikasi belum layak dilaporkan. Untuk klasifikasi yang
bermakna perlu rekaman tambahan, atau target diubah menjadi
*"kualitas gerakan"* alih-alih *"jenis seri"*.

## Yang sudah terbukti vs belum

**Terbukti** (dieksekusi pada file asli):
- ffprobe: durasi/fps/resolusi
- 145 frame diekstrak, statistik std crop dihitung
- ambang dicari dari celah distribusi → 27.71, celah 8.3x
- 5 panel terdeteksi di waktu yang cocok dengan pembacaan visual
- 20 frame dalam segmen final diverifikasi bebas panel

**Belum terbukti:**
- sel 04c (`dense_sheet`) belum dijalankan pada video asli — hanya 04b
- notebook 07b (uji seek) belum dijalankan
- pemotongan ffmpeg sebenarnya belum dijalankan end-to-end
- `min_detection_confidence` MediaPipe terhadap video ini belum diuji
