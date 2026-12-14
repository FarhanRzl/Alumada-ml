# Cara menjalankan notebook Kaggle — urutan, dependensi, dan titik serah

Dokumen ini menjawab satu pertanyaan: **sel mana dijalankan, dalam urutan apa,
dan artefak apa yang menyeberang dari satu notebook ke notebook berikutnya.**

Ringkas: tiga sesi, enam notebook. Notebook 04 butuh keluaran notebook 03,
dan notebook 03 butuh anotasi manual yang dikerjakan di luar Kaggle. Itu
satu-satunya tempat di mana Anda harus berhenti dan bekerja dengan tangan.

**Ada dua jalur dataset, dan yang dipakai sekarang adalah jalur B.**

| | jalur A (lama) | jalur B (aktif) |
|---|---|---|
| potong klip | `01_preprocess_series` | `01b_batch_videos` |
| sumber | 1 video, 4 seri | 28 berkas, 7 lokasi |
| klip | `series_01..04` | `series_01..28` |
| kelas | `penangkis` / `pemukul` (2) | `seri1..seri4` (4) |
| peluang tebak | 0.500 | **0.250** |
| evaluasi jujur | LOOCV per klip | **LOVO per lokasi** (7 fold) |

Jalur A masih jalan dan tidak dihapus. Notebook 02/05b/06/08 menerima keduanya;
yang tidak boleh adalah MENCAMPUR keduanya dalam satu sesi.

```
SESI 1 ──► 01   segmentasi      ──► output/clips/*.mp4        (4 klip)
      └──► 01b  batch video     ──► output_batch/clips/*.mp4  (28 klip, jalur B)
                │
                ├──► 02  pose ────────────► out/pose_all.csv
                │                              │
                │                              └──────────────┐
SESI 2 ──► 03  frame + anotasi + YOLO ──► runs/stick_k2/weights/best.pt
                │   ▲                                  │
                │   └── ANOTASI MANUAL (laptop) ────────┘
                │
                └──► 04  tracking ────────► out/stick_all.csv
                                               │
SESI 3 ──► 05  fitur + sequence ──► out/seq_{body,stick,both}.npz
                │
                └──► 06  LSTM ────────────► out/lstm_report.json + tabel
```

---

## Aturan yang berlaku di semua notebook

**Sel 0 dan Sel 1 selalu dijalankan lebih dulu, di setiap notebook.**
Sel 1 = `SETUP PAKET` (menambahkan `action-recognition/` ke `sys.path`), sel 2 =
pemasangan dependency. Tanpa keduanya, semua `from mpstick...` gagal.

**Paket `mpstick` diambil dari salah satu sumber, berurutan:**

1. `/kaggle/input/mpstick-src/action-recognition`  ← dataset yang Anda unggah
2. `/kaggle/input/action-recognition/action-recognition`
3. `/kaggle/working/src/action-recognition`
4. `git clone https://github.com/FarhanRzl/Visary-project.git` → `/kaggle/working/src/repo`

**Kode harus sudah di-push ke GitHub sebelum sesi dimulai.** Repo publik itu
satu-satunya cara notebook mengambil `mpstick`; tanpa itu, clone gagal dan
`import mpstick` mati. Alternatif yang lebih aman: buat dataset Kaggle berisi
folder `action-recognition/` dan namai `mpstick-src`.

**`/kaggle/working` hilang saat sesi berakhir.** Setiap notebook yang
menghasilkan artefak untuk notebook berikutnya menyediakan sel "Simpan".
Jalankan sel itu, unduh hasilnya, unggah sebagai Kaggle Dataset, lalu di sesi
berikutnya tambahkan dataset itu ke notebook.

**Semua jalur keluaran sepakat di `/kaggle/working/out`.** Kalau Anda mengubah
`OUT_DIR`, ubah juga di setiap notebook — tidak ada nilai yang dibagi otomatis.

---

## SESI 1 — segmentasi + pose

### `01_preprocess_series.ipynb` (sudah ada, bukan hasil build)

| | |
|---|---|
| Masukan | video mentah 2–3 menit (1 video, 4 seri) |
| Keluaran | `/kaggle/working/output/clips/series_01..04.mp4` |
| | `/kaggle/working/output/metadata/segments.csv` |

Jalankan seluruh sel dari atas. Notebook ini sudah ada sebelum pekerjaan enam
tahap; kontrak keluarannya yang dipakai notebook 02.

Kalau video mentah belum ada di Kaggle, unggah dulu sebagai dataset dan
sesuaikan jalur masuknya di sel konfigurasi notebook 01.

### `01b_batch_videos.ipynb` (jalur B — dipakai sekarang)

| | |
|---|---|
| Masukan | 28 berkas mp4 (`Drill tongkat 1..8`, folder 6 dibuang: md5 identik dengan folder 3) |
| Keluaran | `/kaggle/working/output_batch/clips/series_01..28.mp4` |
| | `output_batch/metadata/clips_manifest.csv` |

Set `DATASET = "dataset02"` di sel 2. Notebook lalu memakai `VIDEOS_02`
(28 entri, satu berkas = satu seri, `segments` satu segmen penuh) dan
`CLASSES = ["seri1","seri2","seri3","seri4"]`.

**Wajib lewat 01b, bukan ekstraksi pose langsung dari video mentah.** Enam
berkas (folder 3) membawa display-matrix `rot=-90`; 01b memotong lewat ffmpeg
yang MENERAPKAN rotasi, sedangkan PyAV mengabaikannya sehingga koordinat
landmark tertranspos tanpa satu pun error. Notebook 08 memeriksa ini di sel 2
dan berhenti kalau masih ada display-matrix.

Manifest keluaran 01b membawa kolom `location` = folder rekaman sumber. Kolom
itu yang dipakai LOVO. **Bukan** kolom `video`: di dataset02 satu entri video =
satu berkas per seri, jadi `video` unik per klip dan memakainya sebagai lokasi
membuat LOVO diam-diam berubah jadi LOOCV.

**Titik serah:** `output_batch/clips/` + `output_batch/metadata/clips_manifest.csv`
→ dipakai 02, 05b, 06, 08.

### `02_extract_pose_landmarks.ipynb` (Tahap 1)

Sel 0–13, berurutan. Enam sel yang perlu diperhatikan:

| Sel | Isi | Catatan |
|---|---|---|
| 2 | `SETUP PAKET` | memasang `mpstick`, memasang mediapipe |
| 4 | `INPUT & OUTPUT` | `CLIP_DIR` dicari otomatis (lihat di bawah), `OUT_DIR=/kaggle/working/out` |
| 5 | `POSE_CFG` + `POSE_CSV` | konfigurasi MediaPipe terlihat di output sebelum dipakai |
| 7 | uji satu klip | **baca keluarannya sebelum lanjut** |
| 9 | ekstraksi semua klip | menulis `pose_all.csv` |
| 11 | ringkasan kualitas | angka deteksi per klip |
| 13 | simpan | ZIP `pose_all.csv` untuk sesi berikutnya |

**`CLIP_DIR` tidak lagi di-hardcode.** Sel 4 mencoba berurutan
`output/clips`, `output_batch/clips`, lalu `/kaggle/input/*/[output_batch/]clips`,
dan mencetak folder mana yang terpilih. Hardcode ke `output/clips` membuat
notebook gagal `FileNotFoundError` pada jalur B walaupun 28 klipnya ada.

Sel 7 adalah gerbang biaya: memproses klip dengan konfigurasi salah
menghabiskan sisa kuota sesi (28 klip pada jalur B). Jalankan satu klip, periksa
`pose_detected`/`pose_confidence`, baru lanjut ke sel 9.

Kalau `camera="auto"` gagal memverifikasi frame diam, notebook jatuh ke mode
`moving` **dengan peringatan**. Peringatan itu bukan kesalahan — tapi kalau
muncul, mode ROI memakan waktu lebih lama dan hasil pose bisa lebih goyah.

**Titik serah:** `out/pose_all.csv` → dipakai notebook 05.

---

## SESI 2 — tongkat (dua notebook, satu jeda manual)

### `03_annotate_and_train_stick.ipynb` (Tahap 2 & 3)

Sel 0–7 dulu, lalu **berhenti di sel 8**.

| Sel | Isi | Catatan |
|---|---|---|
| 2–3 | setup paket | |
| 4 | `INPUT & OUTPUT` | sama seperti notebook 02 |
| 6 | `inspect.signature` | **cetak tanda tangan fungsi** sebelum memanggilnya |
| 7 | `export_frames` | sampling frame ke `out/stick_frames/` |
| 9 | contoh perintah anotasi | dibaca, bukan dijalankan |
| 10 | server anotasi | **jangan dijalankan di Kaggle** (port tidak terbuka) |
| 11 | pemeriksaan anotasi | membaca CSV hasil anotasi Anda |
| 13 | `build_dataset` | ekspor YOLO-pose, split per klip |
| 15 | `train_stick` | training YOLO keypoint, `kpt_shape=(2,3)` |
| 17 | `validate_stick` | mAP + **error sudut** |
| 19 | simpan | ZIP bobot `best.pt` |

**Jeda manual — kerjakan di laptop, bukan di Kaggle:**

```
# di laptop, dengan klip dan paket mpstick tersedia
python -m mpstick.annotate --clips <folder_klip> --out <dir_anotasi> --port 8765
```

Aturan anotasi yang menentukan kualitas seluruh pipeline:

- **Klik A dulu, lalu B.** Konsisten di seluruh dataset. Kalau tertukar, sudut
  tongkat melompat 180° antar frame dan fitur polar kehilangan artinya.
- **Dua ujung tidak boleh berimpit** (< 8 px ditolak alatnya). Tongkat yang
  terlihat sebagai titik tidak punya sudut.

Setelah selesai, unggah CSV anotasi sebagai Kaggle Dataset. Sel 11 akan
mencarinya di `/kaggle/input/**/annotations.csv` bila tidak ada di `out/annot/`.

Sel 17 satu-satunya angka yang menentukan apakah lanjut: **`angle_err_median_deg`**.
Di atas 15° berarti fitur polar di Tahap 5 lebih banyak derau daripada gerakan.
Perbaiki anotasi pada frame blur, jangan lanjut ke notebook 04.

**Titik serah:** `best.pt` → dipakai notebook 04.

### `04_extract_stick_tracking.ipynb` (Tahap 4)

| Sel | Isi | Catatan |
|---|---|---|
| 2–3 | setup + ultralytics | |
| 4 | `INPUT & OUTPUT` | |
| 5 | `STICK_WEIGHTS` | jalur ke `best.pt`; `None` = lewati tongkat |
| 7 | `TrackingConfig` | `tracker`, ambang konsistensi |
| 9 | `track_series` | menulis `stick_all.csv` per klip selesai |
| 11 | validasi konsistensi | tiga pemeriksaan independen |
| 13 | simpan laporan | |

Sel 5 bisa diarahkan ke `/kaggle/input/**/best.pt` bila dataset bobot sudah
ditambahkan. Kalau dibiarkan `None`, notebook tetap berjalan dan menghasilkan
`stick_all.csv` berisi NaN — Tahap 5 akan melaporkan mode `stick` tidak
tersedia, dan notebook 06 hanya bisa melatih mode `body`.

Sel 11 adalah pemeriksaan yang paling sering menemukan masalah nyata:

- **panjang tongkat CV > 0.30** → deteksi satu ujung sering meleset
- **lompatan sudut > 120°** → ujung A/B bertukar; periksa `TRACK_CFG.swap_fix`
- **`detection_rate` < 70%** → imputasi Tahap 5 bekerja lebih banyak daripada
  deteksi; tambah data training di Tahap 3

**Titik serah:** `stick_all.csv` → dipakai notebook 05 bersama `pose_all.csv`.

---

## SESI 3 — fitur + LSTM

### `05b_body_only_sequences.ipynb` (jalur B — body saja, dipakai sekarang)

| Sel | Isi | Catatan |
|---|---|---|
| 2 | setup paket | sapu `/kaggle/input` sampai 8 level |
| 4 | pose + manifest | `pose_all.csv` dan `clips_manifest.csv`, keduanya dicari |
| 8 | `LABELS` + `SUBJECTS` | **dibaca dari manifest**, bukan ditulis tangan |
| 10 | muat + audit | satu baris per klip, `series` dari nama klip |
| 12 | periksa matriks | dimensi `body`=85 |
| 14 | split + sequence | **per LOKASI** (bukan per klip) |
| 16 | simpan | `seq_body_{train,val,test}.npz` + `.meta.json` |

**Sel 8 tidak perlu diisi tangan pada jalur B.** Label datang dari kolom `label`
manifest, lokasi dari `location`. Ini menghapus sumber kesalahan terbesar di
alur lama: 28 baris label yang harus disalin manual dan bisa tertukar tanpa
gejala.

**Split per LOKASI, bukan per klip.** Dengan 7 lokasi × 4 seri, split per klip
menaruh 4 klip satu ruangan di train dan klip kelima dari ruangan yang sama di
test; model lalu bisa menjawab benar dengan mengenali latar. Kontrol fitur
statis-saja mencapai 0.429 pada 4 kelas (peluang 0.250) persis karena itu
(`docs/HASIL-DATASET02-4KELAS.md`). Notebook memakai `split_locations()` bila
`SUBJECTS` lengkap, dan mencetak peringatan bila jatuh ke split per klip.

**Titik serah:** `seq_body_{train,val,test}.npz` + `.meta.json` → notebook 06.
`.meta.json` membawa `subjects`; tanpa itu LOVO di 06 dilewati (dengan alasan
tercetak), bukan ditebak.

### `05_build_lstm_sequences.ipynb` (Tahap 5 & 6a — jalur A)

| Sel | Isi | Catatan |
|---|---|---|
| 2 | setup paket | |
| 4 | `INPUT` | membaca `pose_all.csv` dan `stick_all.csv`, mencari di `/kaggle/input` bila perlu |
| 6 | `load_clip` + `audit_clip` | audit **sebelum** imputasi |
| 8 | `build_clip_features` | normalisasi, sudut, kecepatan, imputasi, smoothing |
| 10 | periksa matriks | dimensi vs kontrak, pinggul ≈ 0, bahu ≈ 1 |
| 12 | `LABELS` per klip | **isi sendiri** — lihat di bawah |
| 14 | sequence + split | split per klip |
| 16 | simpan `seq_{mode}.npz` | tiga mode |

**Sel 12 adalah satu-satunya sel yang harus Anda isi dengan tangan.** Bentuknya:

```python
LABELS = {"series_01": "salam", "series_02": "pukulan_depan",
          "series_03": "putaran", "series_04": "tangkisan"}
```

Nama kelasnya bebas; notebook mengurutkannya secara alfabetis menjadi indeks
kelas, jadi urutannya deterministik. Kalau `LABELS` dibiarkan kosong, notebook
05 tetap selesai dan menulis `seq_*.npz` — tapi **notebook 06 akan gagal**
ketika `build_sequences` menerima sampel tanpa label. Isi sel ini sebelum
menjalankan sel 14 ke bawah, atau lewati `06` kalau tujuannya hanya menyiapkan
matriks fitur untuk analisis lain.

Sel 10 menegakkan kontrak yang sudah diuji: dimensi `body`=85, `stick`=13,
`both`=98. Kalau angkanya berbeda, ada yang salah di fitur dan lebih baik tahu
di sini daripada sebagai loss yang tidak turun di notebook 06.

**Titik serah:** `out/seq_body.npz`, `seq_stick.npz`, `seq_both.npz` → notebook 06.

### `06_train_lstm.ipynb` (Tahap 6b)

| Sel | Isi | Catatan |
|---|---|---|
| 2 | setup paket | |
| 6–7 | muat `seq_*.npz` | satu per mode yang tersedia |
| 9 | latih 3 epoch | **pemeriksaan jalur**, bukan training |
| 11 | bandingkan tiga mode | training sebenarnya di sini |
| 13 | kurva loss | |
| 15 | LOOCV + **LOVO** + peluang tebak | dibaca, bukan angkanya |
| 17 | verdict per mode | dibaca, bukan angkanya |
| 17 | simpan laporan | |

Sel 9 sengaja hanya 3 epoch: memverifikasi loss finite sebelum membuang waktu di
sel 11. Kalau loss `nan`, jangan lanjut — periksa NaN pada fitur dan `lr`.

Sel 11 melatih tiga mode dan menulis hasilnya ke `results`. Baca sel 15, bukan
tabel sel 11: sel 15 memisahkan angka dari verdict, dan memperingatkan ketika
kelas tersedikit punya kurang dari 3 klip.

**Sel 15 mencetak LOOCV dan LOVO berdampingan, plus peluang tebak.** Keduanya
menjawab pertanyaan berbeda:

- **LOOCV** (tahan 1 klip): semua lokasi masih ada di train.
- **LOVO** (tahan 1 lokasi): ruangan itu tidak pernah dilihat model. Ini yang
  menjawab "apakah gerakannya dikenali", bukan "apakah ruangannya dikenali".

LOVO hanya jalan kalau lokasi diketahui — dari `subjects` di `.meta.json` 05b,
atau kolom `location` di manifest. Kalau tidak ada, LOVO **dilewati** dan
alasannya dicetak. Itu disengaja: versi sebelumnya mengarang lokasi dari nomor
seri (`(series-1)//4+1`), sehingga LOVO tetap mencetak 7 angka yang tidak
mengukur apa pun.

**Selalu bandingkan akurasi dengan `peluang_tebak`**, bukan dengan 0.5. Untuk
4 kelas peluangnya **0.250**; akurasi 0.60 berarti lift 2.4x, bukan "60%".
Ringkasan berisi `peluang_tebak`, `lift_vs_peluang`, `n_kelas`, `acc_min`, dan
`klip_salah`.

---

## Kalau sesi terputus

Setiap notebook bisa dilanjutkan tanpa mengulang dari awal, asalkan artefaknya
sudah diunggah sebagai dataset:

| Terputus setelah | Yang perlu diulang |
|---|---|
| `01` | mulai dari `02`, tambahkan dataset klip |
| `02` | mulai dari `03`, tambahkan dataset `pose_all.csv` |
| anotasi | mulai dari sel 13 notebook `03`, tambahkan dataset anotasi |
| `03` training | jalankan `04`, tambahkan dataset `best.pt` |
| `04` | jalankan `05`, tambahkan `pose_all.csv` + `stick_all.csv` |
| `05` | jalankan `06`, tambahkan `seq_*.npz` |

Di setiap notebook, sel `INPUT`/`BOBOT` sudah mencari `/kaggle/input/**/`
sendiri. Yang perlu Anda lakukan: tambahkan dataset lewat panel **Add Input**,
lalu jalankan ulang sel itu.

---

## Cara mempercepat pengulangan

**Jangan **Run All**. Notebook 03 akan menjalankan training 80 epoch setiap
kali, dan notebook 06 akan melatih tiga model. Jalankan sel per sel, dan ulangi
hanya dari sel yang gagal.

**Uji satu klip dulu** (sel 7 notebook 02). Empat klip dengan konfigurasi salah
= empat kali waktu terbuang.

**Turunkan `epochs` untuk uji**, naikkan hanya untuk run final. Di
`StickTrainConfig` dan `TrainConfig` keduanya ada dan keduanya terlihat di
output sel sebelum dipakai.

**Untuk menguji `05` dan `06` tanpa menunggu YOLO:** jalankan notebook 02 →
lompati 03 dan 04 → notebook 05 akan melaporkan `stick_all.csv` tidak ada dan
menetapkan `STICK_CSV=None` → notebook 06 hanya melatih mode `body`. Alur
`body`-only ini lengkap dari ujung ke ujung dalam beberapa menit.

Satu jebakan pada alur itu: dengan hanya 4 klip dan split 25/25, train bisa
menerima 2 klip yang kebetulan satu kelas. (Jalur B tidak terkena: 28 klip,
7 per kelas, split per lokasi.) `build_sequences` lalu menghasilkan
batch dengan satu kelas saja, dan notebook 06 berhenti di sel 11 dengan train
yang tidak bisa dipelajari. Kalau itu terjadi, ubah `SEQ_CFG.seed` di notebook
05 sampai `split_report` menunjukkan kedua kelas hadir di train — atau isi
`LABELS` sehingga pembagian kelasnya seimbang sejak awal.

---

## Ringkasan titik serah

| Dari | Artefak | Ke | Jalur bawaan |
|---|---|---|---|
| 01 | `series_01..04.mp4` | 02, 03, 04 | `/kaggle/working/output/clips/` |
| **01b** | `series_01..28.mp4` | 02, 08 | `/kaggle/working/output_batch/clips/` |
| **01b** | `clips_manifest.csv` (`label` + `location`) | 05b, 06, 08 | `output_batch/metadata/` |
| 02 | `pose_all.csv` | 05 | `/kaggle/working/out/pose_all.csv` |
| 03 | `best.pt` | 04 | `out/runs/stick_k2/weights/best.pt` |
| 03 | `annotations.csv` | 03 sel 13 | `out/annot/annotations.csv` |
| 04 | `stick_all.csv` | 05 | `/kaggle/working/out/stick_all.csv` |
| 05 | `seq_{body,stick,both}.npz` | 06 | `/kaggle/working/out/` |
| 06 | `lstm_report.json` | laporan | `/kaggle/working/out/` |

---

## Yang sudah terbukti vs yang belum

Terbukti di mesin lokal (CPU, tanpa mediapipe/torch GPU):

- sintaks semua sel valid, semua nama yang diimpor ada, semua kwarg cocok
  dengan tanda tangan nyata — 127 pemeriksaan di `verify_notebooks.py`
- Tahap 5 dan 6a berjalan pada 4 klip sintetis dengan lubang deteksi buatan
- LSTM benar-benar terlatih: loss 0.6652 → 0.0010 pada 8 klip sintetis, `acc_clip=1.0`
- **Jalur B 28 klip**: 05b dijalankan apa adanya pada fixture 7 lokasi × 4 seri →
  split 5/1/1 lokasi, 0 lokasi tumpang-tindih, 28 label dari manifest,
  `seq_body_{train,val,test}.npz` terbentuk (`kaggle/uji_05b_dataset02.py`)
- **LOVO**: 7 fold, tiap fold val = 1 lokasi utuh, train 4 kelas, 0 kebocoran;
  tanpa `subjects` LOVO DILEWATI, bukan ditebak (`kaggle/uji_06_lovo.py`)
- **Path 02**: 4 layout Kaggle (01, 01b working, 01b di /kaggle/input, klip
  datar) semuanya menemukan 28 klip (`kaggle/uji_02_paths.py`)

Belum terbukti:

- notebook belum pernah dieksekusi di Kaggle
- MediaPipe, Ultralytics, dan YOLO-pose tidak diuji di sini (CPU-only, tanpa
  dependency tersebut) — notebook 02–04 hanya terverifikasi kontraknya
- 1 video 4 seri tetap 4 sampel. Angka akurasi dari notebook 06 adalah bukti
  pipeline jalan ujung ke ujung, **bukan** performa model
- 28 klip SAYA uji sebagai fixture (4 klip nyata + derau), bukan rekaman
  sebenarnya; angka akurasi dari fixture tidak berarti apa pun. Yang terbukti
  hanya mekanismenya: split per lokasi, label dari manifest, LOVO 7 fold
- MediaPipe pada 28 klip nyata belum dijalankan (CPU-only di mesin ini)
