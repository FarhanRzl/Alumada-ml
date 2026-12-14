# Dataset 02 — Kelayakan Skema 4 Kelas (seri1–seri4)

Sumber: 8 folder rekaman lapangan (`Drill tongkat 1..8`, 32 berkas mp4,
portrait 478x850, total ~19,4 menit). Folder 6 dibuang — md5 identik dengan
folder 3 (anti-kebocoran train/test). Sisa **28 berkas = 28 klip**, 7 per kelas,
7 lokasi.

## Skema label

Empat kelas = empat SERI drill: `seri1 seri2 seri3 seri4`.
Koreksi dari pengamatan visual user: seri 1,3 = penangkis (2 varian gerakan),
seri 2,4 = pemukul (2 varian). Jadi dataset ini punya 4 gerakan berbeda dalam
2 label makna; skema 4 kelas memakai seri sebagai kelas.

## Bukti kelayakan (pose 12 titik tubuh, LOVO = leave-one-Lokasi-out)

| uji | angka | peluang |
|---|---|---|
| fitur gerakan → 4 seri (centroid) | 0.500 | 0.250 (lift 2.0×) |
| fitur statis → 4 seri (kontrol latar) | 0.429 | — |
| label acak (20×) | 0.230 | — |
| LSTM 4 kelas seri, LOVO | **0.750** | 0.250 (lift 3.0×) |
| LSTM 2 kelas label (penangkis/pemukul) | 0.821–0.839 | 0.500 |
| kontrol fitur statis → 2 label | 0.714 | 0.500 |
| label acak (LSTM) | 0.589 | 0.500 |

Uji permutasi (15 perm, sebaran kelas dipertahankan):
2 kelas asli 0.821 vs null 0.440±0.071 → z=5.36; 4 kelas asli 0.750 vs null
0.190±0.058 → z=9.67; **p=0.000** (batas resolusi 15 perm = 0.062).

Transfer lintas-variasi (latih varian A uji varian B, 2 kelas):
A(1,2)→B(3,4) = 0.643; B(3,4)→A(1,2) = 0.536 — label terabstraksi sebagian,
bukan hafalan varian.

Ablasi fitur (2 kelas): penuh 0.679 > posisi 0.643 > sudut 0.464 > vis 0.339 —
posisi relatif penyumbang utama; visibility hampir tak berkontribusi.

## Batasan yang wajib dilaporkan

- 4 kelas × 7 klip: LOOCV 28 fold LAYAK, tapi 1 lokasi = 1 subjek-rekam;
  generalisasi antar-subjek belum teruji.
- Folder 3 dan 6 duplikat persis — sudah dibuang; jangan dimasukkan lagi.
- Setiap kelas hanya muncul di kondisi rekamnya sendiri; kontrol statis 0.429
  menunjukkan confound latar ada tapi gerakan lebih kuat (0.500 vs 0.230 acak).
- 6 berkas folder 3 & 6 ber-display-matrix rot=-90 — wajib lewat 01b
  (ffmpeg menerapkan rotasi); PyAV langsung = koordinat tertranspos.
- FPS efektif bervariasi 25.0–30.0 → window 48 frame = 1.6–1.92s.

## Artefak

- `annotasi/dataset02/config/videos_config.json` — 28 entri, tervalidasi
  `stage8_segment_helper.py --validate` exit 0 (1 peringatan: tiap kelas satu
  lokasi). Salin isinya ke `VIDEOS` 01b, `CLASSES = ["seri1","seri2","seri3","seri4"]`.
- `annotasi/dataset02/pose/*.npz` — 28 pose (xy, vis, meta), hasil probe.
- `annotasi/dataset02/sheets/` — contact sheet per berkas.
- `annotasi/dataset02/analisis/` — semua skrip uji + JSON hasilnya
  (four_class, relabel, perm_test, ablation, align_dup, cross_old_new, dst).
- Video sumber: `/home/farharzl/Downloads/Video/Drill tongkat dataset/`
  (path di config sudah menunjuk ke sini; saat di Kaggle sesuaikan ke
  `/kaggle/input/...`).

## Langkah berikutnya

1. Unggah 28 video (tanpa folder 6) ke Kaggle Dataset, slug `drill-tongkat-8lokasi`.
2. Notebook 01b: set `DATASET = "dataset02"` di sel 2 (konfigurasi sudah
   disiapkan: VIDEOS_02 28 entri, CLASSES_02 seri1..4, AUTO_DISCOVER off),
   lalu jalankan → 28 klip series_01..series_28.
3. Audit: `stage8_label_audit.py --manifest ... --classes seri1 seri2 seri3 seri4`.
4. Notebook 08 dengan `--labels` dari manifest; baca `peluang_tebak` (0.250)
   dan `lift_vs_peluang`, bukan akurasi mentah.
