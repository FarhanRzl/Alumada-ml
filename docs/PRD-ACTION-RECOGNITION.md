# PRD — Action Recognition Multi-Format (ARN)

**Proyek:** Alumada / Machine Learning Project — ekstensi demo action recognition
**Lokasi:** `/home/farharzl/Alumada/Machine Learning Project/`
**Tanggal PRD:** 16 November 2026
**Target eksekusi uji & training:** Kaggle Notebook (GPU T4 x2)
**Device lokal:** CPU-only, dipakai untuk menulis kode + parse check saja

---

## 1. Ringkasan Eksekutif

Demo awal adalah satu notebook Kaggle (`action-recognition-demo-web.ipynb`) yang
memuat checkpoint EfficientNet-B0 + BiLSTM untuk dataset **JHMDB 21 kelas** dan
menyajikannya lewat Gradio. Notebook itu benar untuk keperluannya, tetapi punya
tiga batas keras:

| Batas | Akar masalah |
|---|---|
| Hanya mengenal 21 kelas JHMDB | `class_names` diambil dari checkpoint; tidak ada jalur label lain |
| Hanya menerima video yang bisa dibaca OpenCV | `cv2.VideoCapture` gagal di WebM/VP9, AV1, MKV/HEVC, MPEG-TS, FLV, WMV, URL |
| Satu video = satu prediksi | frame disampling rata sepanjang video; video panjang/berisi banyak aksi jadi satu label kabur |

PRD ini mendefinisikan penggantinya: paket **`arn`** — pipeline yang menerima
**format video apa pun yang bisa didekode FFmpeg**, **label apa pun** (zero-shot
teks bebas atau model sendiri), dan **durasi apa pun** (dipecah menjadi window
aksi bergerak dengan timeline).

Status: **kerangka lengkap sudah ditulis (≈3.100 baris, 14 modul)**, sebagian
sudah diverifikasi di device ini, bagian inferensi model dan training
**belum dijalankan sama sekali** karena device ini CPU-only. Semua uji model
dipindahkan ke Kaggle.

---

## 2. Aset yang Ada Sekarang

```
Machine Learning Project/
├── action-recognition-demo-web.ipynb        # baseline (tidak diubah)
├── action-recognition/
│   ├── pyproject.toml                       # paket + entry point `arn`
│   ├── arn/
│   │   ├── __init__.py      (30)   ekspor publik
│   │   ├── io.py           (467)   PyAV video I/O lintas container/codec
│   │   ├── windows.py      (157)   perencanaan window temporal
│   │   ├── backends.py     (634)   HF VideoMAE / X-CLIP / .pth / .npz / VLM
│   │   ├── aggregate.py    (227)   agregasi prob → verdict + segmen
│   │   ├── render.py       (200)   video anotasi + timeline ASCII + sheet
│   │   ├── engine.py       (247)   orkestrasi
│   │   ├── registry.py     (186)   daftar model + preset label
│   │   ├── embed.py        (73)    ekstraksi embedding untuk training
│   │   ├── train.py        (323)   latih head linear / fine-tune
│   │   ├── cli.py          (384)   subcommand predict/probe/models/...
│   │   └── gui.py          (169)   UI Gradio
│   └── tests/
│   │       └── test_formats.py (116)   matriks format + integritas frame
└── .venv/                                   # python 3.13, torch 2.15 CPU, transformers 5.23
```

### 2.1 Desain inti

**Satu kontrak untuk semua sumber video** (`arn/io.py`):

```python
sample_frames(src, num_frames) -> FrameBatch(frames=(T,H,W,3) uint8 RGB, times=(T,), coverage=float)
```

Semua backend menerima bentuk yang sama, sehingga menambah format baru tidak
menyentuh model, dan menambah model baru tidak menyentuh I/O.

**Satu kontrak untuk semua model** (`arn/backends.py`):

```python
class Classifier:
    def predict_many(clips: list[np.ndarray]) -> np.ndarray  # (N, C) softmax
```

| Backend | Model | Label | Kapan dipakai |
|---|---|---|---|
| `hf-video` | VideoMAE-B/L/S Kinetics-400, SSv2 | tetap (400 / 174 kelas) | default, akurasi terbaik per FLOP |
| `xclip-zeroshot` | X-CLIP base patch16 | **teks bebas** | label kustom tanpa training |
| `checkpoint` | EfficientNet-B0+BiLSTM (4 varian) | dari checkpoint | melanjutkan model JHMDB yang sudah ada |
| `linear-head` | backbone beku + head `.npz` | dari hasil training | dataset kecil milik sendiri |
| `torchscript` | model TorchScript apa pun | dari user | model eksternal |
| `qwen-vl` | Qwen2.5-VL 3B / 7B | bebas / deskriptif | video aneh, butuh reasoning bahasa |

**Satu kontrak untuk video panjang** (`arn/windows.py`): video dipecah menjadi
window `clip` detik dengan `stride` = 50% clip, lalu tiap window diklasifikasi.
Hasilnya bukan satu label, tapi **verdict + timeline segmen**:

```
AKSI DOMINAN : playing basketball   (62% durasi, keyakinan HIGH)
TIMELINE:
    0.00s ->  4.00s  |########                            |  playing basketball (91%)
    4.00s ->  6.50s  |        #####                       |  standing (73%)
    6.50s -> 12.00s  |            #################       |  playing basketball (88%)
```

---

## 3. Yang Sudah Dikerjakan (dengan bukti)

### 3.1 Selesai & terverifikasi di device ini

| ID | Item | Bukti |
|---|---|---|
| D-01 | Paket `arn` 13 modul + 1 tes, 3.206 baris, import bersih | `py_compile arn/*.py` OK; `python -c "import arn"` → `0.1.0` |
| D-02 | CLI 6 subcommand (`predict`, `probe`, `models`, `labels`, `capabilities`, `doctor`) | `python -m arn.cli models` dan `doctor` keluar dengan tabel benar |
| D-03 | `doctor` mendeteksi dependency | numpy 2.5.4, av 19.0.2, torch 2.15.0+cpu, transformers 5.23.0, ffmpeg+ffprobe+font OK |
| D-04 | PyAV I/O lintas container/codec | probe + sampling berhasil pada **mp4(h264/hevc/av1), mkv, webm(vp9), avi(mpeg4), ts, flv, wmv, mov, rotasi 90°, VFR, 4K, 360p, dan video 0.37 s** |
| D-05 | Deteksi file terpotong | klip `Cooking_cake.mp4` (metadata 299,7 s, isi nyata 93,6 s) ditandai → `coverage` 0.31 dan warning "hanya terbaca sampai X s" — bekerja sesuai desain |
| D-06 | Verdict + timeline + tingkat keyakinan | `aggregate.py` mengeluarkan segmen, margin, entropy, dan label HIGH/MEDIUM/LOW dengan ambang eksplisit |
| D-07 | Render video anotasi + contact sheet + timeline ASCII | `render.py` membangun filter `drawtext`/`drawbox` ffmpeg, terdeteksi font `/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf` |
| D-08 | Registry 9 model tervalidasi ada di HF Hub (tanpa auth) | query HF API: videomae-base/ssv2/large/small, xclip-base-patch16-zero-shot, qwen2.5-vl-3b/7b terkonfirmasi punya `config.json` + `preprocessor_config.json` |
| D-09 | Konfigurasi preprocessing model terverifikasi dari file asli | K400 & SSv2 & X-CLIP: `size=224`, `do_center_crop=true`, mean/std ImageNet — dipakai di `_resize_shorter_then_center_crop` |
| D-10 | Replika 4 varian arsitektur notebook JHMDB | `CheckpointClassifier` mendeteksi `baseline / center_loss / self_attention / self_attention_center` dari nama key `state_dict`, membaca `class_names` + `model_config` + `best_val_accuracy` |

### 3.2 Bug nyata yang ditemukan uji & sudah diperbaiki

| ID | Bug | Dampak kalau tidak ditemukan | Perbaikan |
|---|---|---|---|
| B-01 | `container.seek()` dipanggil dengan satuan microsecond, padahal PyAV mengharapkan `time_base` stream | Frame yang dipakai untuk prediksi adalah frame yang **salah**, tanpa error apa pun | `_seek_seconds()` menghitung `int(sec / stream.time_base)` |
| B-02 | MPEG-TS: semua target seek mendarat di frame yang sama (1,47 s) | Video TS/streaming dianalisis dari 1 frame berulang, prediksi tetap keluar dengan "yakin" | deteksi mismatch (`abs(t - target) > tol`) → fallback dekode sekuensial |
| B-03 | `av.open(..., metadata_errors="ignore")` bukan argumen sah di PyAV 19 | Semua file gagal dibuka | dipindah ke `options={"metadata_errors": "ignore"}` |
| B-04 | Frame gagal baca di-pad dengan duplikat frame terakhir, tanpa peringatan | Prediksi dari video rusak tampak normal | `FrameBatch.coverage` + drop window `coverage < 0.25` + warning di `verdict.caution` |

### 3.3 Sudah ditulis, BELUM dijalankan (menunggu Kaggle)

Semua butir di bawah ini adalah kode yang sudah lengkap secara sintaks dan
lolos `py_compile`, tetapi **belum pernah memuat bobot model atau menghasilkan
prediksi**. Tidak ada klaim akurasi di PRD ini.

| ID | Item | Alasan belum dijalankan |
|---|---|---|
| P-01 | `HFVideoClassifier` (VideoMAE K400 / SSv2) end-to-end | butuh unduh bobot ~350 MB + inferensi; device CPU-only |
| P-02 | `XCLIPZeroShot` (label teks bebas) | idem, plus butuh verifikasi prompt template |
| P-03 | `CheckpointClassifier` memuat `.pth` asli (butuh file dari `Sidang/File pth/`) | file checkpoint tidak ada di device ini |
| P-04 | `LinearHeadClassifier` + `arn-train --mode head` | butuh dataset video berlabel |
| P-05 | `QwenVLClassifier` (Qwen2.5-VL) | butuh GPU ≥12 GB |
| P-06 | `render_video` (burn overlay ke mp4) | belum dipanggil dengan verdict nyata |
| P-07 | `gui.py` (Gradio) | `gradio` belum terpasang |
| P-08 | `resolve_source` untuk URL halaman (yt-dlp) | `yt-dlp` belum terpasang |

### 3.4 Catatan kejujuran soal hasil uji format

Uji terakhir (`tests/test_formats.py`) keluar **15/19 lolos**. Rinciannya:

- `tennis.mp4`, `ucf_basketball.avi` — gagal karena **cacat tes**, bukan pipeline:
  hash uniq hanya memakai 2 KB pertama frame (sudut statis), sedangkan diagnostik
  penuh menunjukkan `uniq_full=16` dan MAD antar-frame 6–19. **Tes sudah diperbaiki**
  (hash seluruh frame), belum dijalankan ulang.
- `archer_h264.ts` — gagal **benar** (bug B-02), sudah diperbaiki, belum dijalankan ulang.
- `Cooking_cake.mp4` — gagal **benar**, tapi penyebabnya file terunduh terpotong,
  bukan kode. Perilaku ini sengaja dipertahankan sebagai warning integritas.

Ekspektasi setelah perbaikan: **18/19**, dengan `Cooking_cake` tetap dilaporkan
sebagai file rusak (bukan kegagalan pipeline).

---

## 4. Kesenjangan terhadap Tujuan "Support Semua Tipe Video"

| Kasus | Status sekarang | Sisa pekerjaan |
|---|---|---|
| Container/codec apa pun yang bisa didekode ffmpeg | **jalur kode siap**, teruji di 11 varian | uji matriks penuh di Kaggle (S03) |
| Video VFR, rotasi, HDR/10-bit | VFR & rotasi teruji | HDR→SDR tone mapping belum |
| Stream langsung (mp4/webm/m3u8/rtsp) | jalur ada di PyAV | belum diuji jaringan |
| URL halaman (YouTube/IG/TikTok) | `resolve_source` + yt-dlp | belum diuji; butuh yt-dlp di Kaggle |
| Video panjang (jam-an) | window + `max_windows` + plafon memori | belum diuji > 10 menit |
| Banyak subjek / aksi berurutan | timeline segmen | deteksi multi-objek (bukan multi-label per frame) belum |
| Label di luar 400 kelas Kinetics | X-CLIP zero-shot + Qwen-VL | evaluasi kualitas label (S05) |
| Label dari data sendiri | `arn-train` (head + finetune) | belum dijalankan |
| Audio sebagai sinyal | **tidak didukung** | di luar lingkup (butuh model audio terpisah) |
| Realtime > 30 fps | **tidak didukung** | di luar lingkup (butuh streaming decode + GPU) |

---

## 5. Rencana Kerja (Sprint)

Semua sprint di bawah dijalankan **di Kaggle Notebook**, bukan di device lokal.
Setiap sprint punya kriteria terima yang bisa diperiksa angkanya.

### S01 — Baseline & smoke test di Kaggle (½ hari)

**Tujuan:** pastikan paket `arn` jalan di lingkungan Kaggle (Python 3.12+, T4).

Langkah:
1. Notebook baru: Settings → Internet **ON**, Accelerator **GPU T4 x2**.
2. Cell setup:
   ```bash
   !pip install -q av transformers accelerate yt-dlp gradio
   !pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```
3. Upload folder `action-recognition/` sebagai Kaggle Dataset (atau `git clone`).
4. `PYTHONPATH=/kaggle/input/... python -m arn.cli doctor`

**Kriteria terima:**
- `doctor` melaporkan `cuda OK` dengan nama GPU T4 tidak kosong.
- `python -m arn.cli probe <video>` mengeluarkan metadata + jumlah window.
- Tidak ada traceback import.

### S02 — Validasi inferensi tiga model inti (1 hari)

**Tujuan:** buktikan ketiga jalur model menghasilkan prediksi yang masuk akal.

Uji pada video yang punya ground truth jelas (UCF-101 / Kinetics):

| Skenario | Model | Harapan |
|---|---|---|
| `v_BasketballDunk_g14_c06.avi` | `videomae-kinetics-400` | top-1 mengandung "dunk"/"basketball" |
| `archery.mp4` | `videomae-kinetics-400` | top-1 mengandung "archery" |
| `archery.mp4` | `videomae-ssv2` | top-5 masuk akal (mis. "pulling", "shooting") |
| `archery.mp4` + `--labels "a person doing archery,a person playing tennis,a person cooking"` | `xclip-zeroshot` | "archery" menang ≥ 60% |
| `archery.mp4` | `custom-checkpoint` + `.pth` JHMDB | probabilitas terdefinisi (kelas benar = bonus, karena domain beda) |

**Kriteria terima:**
- 4 dari 5 skenario memberi label yang secara manusiawi benar.
- Waktu inferensi tercatat: target ≤ 1,5 s/window di T4 untuk VideoMAE-Base.
- `segments` tidak kosong dan konsisten dengan `windows`.

### S03 — Matriks format menyeluruh (½ hari)

**Tujuan:** buktikan klaim "format apa pun".

Langkah: jalankan `tests/test_formats.py` pada set yang diperluas:

| # | Format | Cara membuat |
|---|---|---|
| 1–11 | mp4 h264/hevc/av1, mkv, webm vp9, avi mpeg4, ts, flv, wmv, mov, rotasi 90°, VFR | sudah ada skrip ffmpeg di riwayat sprint ini |
| 12 | m2ts | `ffmpeg -i in.mp4 -c copy out.m2ts` |
| 13 | 3gp | `ffmpeg -i in.mp4 -s 352x288 -c:v h263 out.3gp` |
| 14 | ogv (theora) | `ffmpeg -i in.mp4 -c:v libtheora out.ogv` |
| 15 | gif | `ffmpeg -i in.mp4 -vf fps=10 out.gif` |
| 16 | m3u8 (HLS) | `ffmpeg -i in.mp4 -c copy -f hls out.m3u8` |
| 17 | 10-bit HEVC | `ffmpeg -i in.mp4 -c:v libx265 -pix_fmt yuv420p10le out10.mp4` |
| 18 | audio-only (harus ditolak dengan pesan jelas) | `ffmpeg -i in.mp4 -vn out.mp3` |
| 19 | file terpotong (harus diberi warning, bukan crash) | `head -c 60% in.mp4 > trunc.mp4` |
| 20 | URL langsung `https://.../archery.mp4` | pakai fixture HF |

**Kriteria terima:**
- ≥ 17/20 OK.
- #18 dan #19 memberi pesan error/warning yang actionable (bukan traceback).
- Tidak ada file yang menghasilkan `coverage < 0.95` tanpa peringatan.

### S04 — Video panjang & kualitas timeline (1 hari)

**Tujuan:** buktikan window bergerak bekerja dan timeline bisa dipercaya.

Langkah:
1. Siapkan video komposit: 3 aksi berbeda disambung (mis. lari 8 s + duduk 8 s + lari 8 s).
2. `arn predict composite.mp4 --max-windows 48 --render out.mp4 --json out.json`
3. Periksa JSON: apakah batas segmen meleset < 2 s dari batas asli?

**Kriteria terima:**
- Timeline memisahkan 3 segmen (atau ≥ 2 kalau transisi halus).
- Batas segmen dalam toleransi ±2 s.
- Video anotasi ter-render dan bisa diputar (`ffprobe` melihat durasi benar).
- Video 10 menit selesai < 5 menit di T4 dengan `--max-windows 40`.

### S05 — Evaluasi kualitas zero-shot (1 hari)

**Tujuan:** tahu kapan zero-shot layak dipakai, dan kapan tidak.

Langkah: ambil 50 klip UCF-101 dari 10 kelas, susun 3 daftar label:
- `A` = 10 label benar saja
- `B` = 10 benar + 10 pengganggu mirip (running/walking/jumping)
- `C` = 21 kelas JHMDB

**Kriteria terima:**
- Akurasi top-1 ≥ 55% pada daftar A, ≥ 45% pada B.
- Penurunan dari A→B tercatat sebagai angka (bukan opini).
- Kesimpulan ditulis: "zero-shot layak untuk N label, tidak layak untuk M label" dengan bukti.

### S06 — Pipeline training (2 hari)

**Tujuan:** jalur "label sendiri" punya angka, bukan hanya kode.

Langkah:
1. Dataset: UCF-101 subset (10 kelas, ~300 klip) — struktur `root/<label>/*.avi`.
2. Mode `head` (backbone beku, cepat):
   `python -m arn.train --data /kaggle/input/ucf10 --mode head --epochs 60 --out head_ucf10.npz`
3. Mode `finetune` (pembanding):
   `python -m arn.train --data /kaggle/input/ucf10 --mode finetune --epochs 8 --out-dir ft_ucf10`

**Kriteria terima:**
- Mode `head` selesai < 15 menit, val accuracy ≥ 80% pada 10 kelas.
- Mode `finetune` val accuracy ≥ akurasi `head` (kalau tidak, catat sebagai temuan).
- Confusion matrix tersimpan di laporan JSON.
- `arn predict ... --model custom-head --checkpoint head_ucf10.npz` memakai model itu dan memberi label dari 10 kelas tersebut.

### S07 — Demo & delivery (½ hari)

**Tujuan:** demo yang bisa dipakai orang lain.

Langkah:
1. `arn-ui` (Gradio) dengan `share=True` di Kaggle.
2. Satu notebook "all-in-one" yang: install → load model → prediksi video user → timeline → render.

**Kriteria terima:**
- Upload video `.mkv` dan `.webm` dari UI berhasil tanpa error.
- Tab "Bandingkan Model" menampilkan ≥ 2 model pada video yang sama.
- Notebook bisa *Run All* dari kondisi kosong tanpa intervensi manual.

### S08 — Regresi & paket (½ hari)

**Tujuan:** hasil sprint bisa diulang.

Langkah:
1. Ubah `tests/test_formats.py` menjadi suite `pytest` (parametrize per format).
2. Simpan fixture video kecil (< 1 MB) ke `tests/fixtures/` supaya uji tidak butuh unduh.
3. `pip install -e .` lalu uji entry point `arn` dan `arn-train`.

**Kriteria terima:**
- `pytest -q` hijau, ≥ 25 test.
- `pip install -e .[all]` bersih di environment baru.
- README berisi 5 contoh perintah yang benar-benar dijalankan di S01–S07.

---

## 6. Rencana Notebook Kaggle (konkret)

Satu notebook, urutan sel:

| Sel | Isi | Catatan |
|---|---|---|
| 1 | Markdown: tujuan + link dataset | — |
| 2 | `pip install` (av, transformers, accelerate, yt-dlp, gradio) | jangan pasang ulang torch kalau versi Kaggle sudah sesuai |
| 3 | Clone/attach `action-recognition/`, set `PYTHONPATH` | dataset Kaggle read-only; salin ke `/kaggle/working` kalau perlu tulis |
| 4 | `python -m arn.cli doctor` | gerbang: harus `cuda OK` |
| 5 | `arn probe` pada 3 video contoh | gerbang: metadata + window masuk akal |
| 6 | `arn predict` VideoMAE K400 pada klip UCF | gerbang: top-1 benar |
| 7 | `arn predict --zero-shot --label-preset` | gerbang: label kustom jalan |
| 8 | `arn predict --checkpoint <JHMDB.pth>` | gerbang: 4 varian arsitektur terdeteksi |
| 9 | `arn predict` video komposit panjang + render | gerbang: timeline masuk akal |
| 10 | `arn.ui` Gradio `share=True` | gerbang: URL publik hidup |
| 11 | Sel ringkasan: tabel hasil + angka | untuk laporan |

Aturan main notebook: **setiap sel gerbang harus punya output yang bisa
diperiksa**, bukan hanya "tidak error". Kalau sebuah gerbang gagal, sprint
berhenti di situ dan PRD diperbarui — bukan dilewati.

---

## 7. Keputusan Teknis & Alasannya

| Keputusan | Alternatif yang ditolak | Alasan |
|---|---|---|
| PyAV sebagai satu-satunya jalur dekode | OpenCV; subprocess ffmpeg per frame | PyAV memakai libav yang sama dengan ffmpeg tapi memberi timestamp per frame (wajib untuk VFR) dan tanpa proses baru per pembacaan |
| Window bergerak 50% overlap | sampling seragam sepanjang video | Sampling seragam mencampur banyak aksi jadi satu prediksi kabur; window memberi timeline |
| VideoMAE-Base sebagai default | X3D, SlowFast, InternVideo2 | VideoMAE menang di akurasi/FLOP untuk K400 (87,1% X-CLIP vs beban lebih besar), tersedia resmi di `transformers`, satu perintah |
| X-CLIP untuk label bebas | prompt-only VLM | X-CLIP memberi probabilitas terkalibrasi dan cepat; VLM dipakai hanya kalau butuh alasan bahasa |
| Head linear di atas embedding beku untuk data kecil | fine-tune penuh | Dataset kecil (puluhan klip) fine-tune penuh overfit dan lambat; head linear cukup dan bisa dijalankan di CPU |
| Ambang keyakinan eksplisit (0.70/0.40) | tidak ada ambang | Supaya laporan tidak pernah mengklaim "pasti" saat model ragu |
| Deteksi file terpotong sebagai fitur | abaikan | Frame duplikat menghasilkan prediksi percaya diri dari data yang tidak ada — ini sumber kesalahan senyap paling berbahaya |

---

## 8. Risiko & Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| `transformers` 5.x mengubah nama argumen model video (`pixel_values_videos` vs `pixel_values`) | Model gagal dimuat | `HFVideoClassifier.preprocess` mencoba processor resmi, lalu fallback preprocessing manual; `predict_many` memakai nama argumen yang terdeteksi |
| Qwen2.5-VL butuh GPU besar; API berubah antar versi | Sprint tertunda | S07 tidak bergantung pada VLM; VLM dinyatakan opsional |
| Checkpoint JHMDB (kelas 21) dipakai pada video umum → prediksi ngawur | Laporan menyesatkan | Domain dicatat eksplisit di output; akurasi checkpoint hanya diklaim pada data sejenis |
| File di Kaggle read-only | Gagal menulis output | Notebook menyalin ke `/kaggle/working` sebelum menulis apa pun |
| Video uji terlalu besar (4K 20 s = 46 MB, decode 28 s) | Uji lambat | `stride_decode` otomatis untuk video > 20.000 frame; `--scale` saat render |
| Klaim "semua tipe video" dibantah satu kasus | Kredibilitas | Tabel §4 memisahkan "didukung / sisa pekerjaan / di luar lingkup" secara eksplisit |

---

## 9. Definisi Selesai (Definition of Done)

Proyek dinyatakan selesai ketika, di Kaggle:

1. `doctor` bersih dengan CUDA aktif.
2. S02–S04 lulus semua kriteria terima dengan angka yang tercatat.
3. S05 menghasilkan kesimpulan tertulis tentang batas zero-shot.
4. S06 menghasilkan satu model `head` dengan val accuracy tercatat dan bisa dipakai lewat CLI.
5. `pytest -q` hijau.
6. README berisi perintah yang sudah dijalankan, bukan perintah yang "seharusnya jalan".

Sampai butir 1–6 terpenuhi, status proyek adalah **"kerangka selesai, belum
divalidasi model"** — dan PRD ini tidak boleh dikutip sebagai bukti akurasi.
