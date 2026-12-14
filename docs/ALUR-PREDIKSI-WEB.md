# Alur Prediksi & Cara Model Menilai Gerakan (kondisi 29 Nov 2026)

Dokumen ini menjelaskan **apa yang benar-benar terjadi** saat satu video diunggah
ke web hari ini. Semua angka di sini berasal dari kode yang ada di repo dan
pengukuran yang tercatat di `docs/HASIL-SAMBUNGAN-MODEL-WEB.md`,
`docs/HASIL-LOVO-40KLIP.md`, dan `docs/HASIL-UJI-KEBOCORAN-LATAR.md` — bukan
perkiraan.

Batas yang harus dibaca lebih dulu: **model tidak menilai mutu teknik.** Ia
menjawab satu pertanyaan: "potongan 48 frame ini paling mirip seri yang mana?"
Tidak ada rubrik, tidak ada skor 1–5, tidak ada penilaian benar/salah gerakan.
`skor_asesor` di `docs/HASIL-STAGE8-9-STATUS.md` masih "MENUNGGU RUBRIK".

---

## 1. Ringkasan alur

```
  POST /api/v1/jobs (multipart, field "file")
        |
        v
  Go: internal/api/server.go  handleCreateJob
        |  - MaxBytesReader (batas unggahan)
        |  - media.SanitizeExt  -> .bin = tolak (400)
        |  - simpan ke <workdir>/uploads/<jobID>/source<ext>
        v
  Go: internal/infer/pytorch.go  Analyze()
        |  os/exec, SATU proses python per job (bukan server HTTP lokal)
        |  python analyze.py --video <f> --model <pt> --seq-len 48 --stride 8
        |  cwd = folder sidecar, stdout = satu objek JSON, log ke stderr
        v
  Python: web/sidecar/analyze.py
        |  (1) muat model .pt              -> cfg, dim 85, 4 kelas, label_names
        |  (2) normalisasi_orientasi()     -> ffprobe rotasi, ffmpeg transcode
        |  (3) ekstrak_pose()              -> MediaPipe, 13 landmark + visibility
        |  (4) bangun_fitur()              -> mpstick.features, matriks (T, 85)
        |  (5) windows()                   -> potongan 48 frame, langkah 8
        |  (6) LSTM + softmax              -> probabilitas per window
        |  (7) segmen_dari_vote()          -> label per frame -> segmen waktu
        v
  JSON (stdout)
        |
        v
  Go: terjemahkan ke JobResult
        |  - qualityOf(): >=0.70 ok, >=0.40 low, <0.40 unsure
        |  - warnings: pose <80% frame, semua segmen unsure
        v
  UI: timeline segmen + warna kualitas + dominant + catatan
```

Satu job = satu proses Python. Terukur **~48–53 detik** untuk klip 29 detik di
CPU mesin ini (819 frame pose + 105 window LSTM). Ini batas skala hari ini, bukan
detail internal: 10 unggahan bersamaan = 10 proses Python bersamaan.

---

## 2. Tahap 2 — orientasi dinormalkan SEBELUM satu frame didekode

Kode: `normalisasi_orientasi()` di `analyze.py`.

```
ffprobe -select_streams v:0 -show_entries stream_side_data=rotation
   |
   +-- rot % 360 == 0  -> pakai video apa adanya
   |
   +-- rot != 0        -> ffmpeg transcode sekali:
                          -vf scale=720:720:force_original_aspect_ratio=decrease
                          -c:v libx264 -crf 20 -pix_fmt yuv420p -an
                        -> berkas sementara (ffmpeg MENERAPKAN rotasi)
                        -> dihapus setelah pose diekstrak
```

Kenapa wajib: dua pembaca di rantai ini berbeda sikap. **ffmpeg menerapkan**
display-matrix; **PyAV (dipakai `iter_frames`) mengabaikannya**. Video ponsel
tegak (`rotation=-90`) masuk MediaPipe sebagai frame miring — pose **tetap
terdeteksi**, jadi tidak ada galat apa pun, tetapi koordinatnya tertranspos.
Terukur pada klip yang sama: korelasi `x_mentah ~ y_potong = +0.918`,
`x_mentah ~ x_potong = -0.292` (`docs/CATATAN-ORIENTASI-VIDEO.md`).

Jebakan yang sudah ditutup: `arn.io.probe` / `posecore.probe()` **selalu**
melaporkan rotasi 0 karena membaca kunci metadata yang tidak pernah diisi PyAV.
Karena itu rotasi dibaca lewat `ffprobe`, bukan lewat probe internal.

---

## 3. Tahap 3 — ekstraksi pose

Kode: `ekstrak_pose()` → `mpstick.pose.extract_clip_pose`.

```python
PoseConfig(camera="static", roi_enabled=False, max_side=720, model_complexity=1)
```

| parameter | nilai | alasan terukur |
|---|---|---|
| `roi_enabled` | `False` | ROI memotong tongkat; pada footage drill 53–58% frame lewat recheck |
| `max_side` | `720` | menjaga aspek; klip 9:16 semua berskala sama |
| `camera` | `static` | rekaman ponsel di tripod |
| `progress_every` | `0` | stdout adalah kanal JSON; satu baris progres = `json.loads` gagal di Go |

Keluaran: 13 landmark × (x, y, visibility) per frame, yaitu
`nose, left/right_shoulder, left/right_elbow, left/right_wrist, left/right_hip,
left/right_knee, left/right_ankle` (`schema.BODY_POINTS`).

Gerbang yang BERHENTI di sini (bukan lolos diam-diam):

- tidak ada baris sama sekali → `not_usable` "tidak ada frame yang terbaca"
- `pose_detected == 0` di seluruh klip → `not_usable` dengan tiga hal yang harus
  diperiksa (subjek terlihat penuh?, pencahayaan?, bukan video sintetis?)
- klip < 48 frame → `not_usable` "klip terlalu pendek, butuh minimal 48 frame
  (~1.6 detik)"

---

## 4. Tahap 4 — fitur: dari piksel ke matriks (T, 85)

Kode: `bangun_fitur()` → `mpstick.features.build_clip_features(smooth_window=5,
gap_fill=10, despike=True)` lalu `assemble_matrix(feats, "body")`.

Urutan operasinya penting:

```
1. body_scale_ex()        skala diukur SEBELUM imputasi
                          hip_mid = titik tengah pinggul  -> asal koordinat
                          torso   = jarak tengah-bahu ke tengah-pinggul -> skala
                          lantai: torso >= 0.8x median klip,
                                  lebar bahu >= 0.3x median klip
2. imputasi               per sel, hanya celah <= 10 frame
3. normalize_body()       (xy - hip_mid) / torso   -> invarian geser + skala
4. moving_average()       jendela 5 frame (~0.17 s @30 fps)
5. joint_angles()         10 sudut sendi, disimpan sebagai (sin, cos) = 20 kolom
                          NaN -> 0.0 (arti: "tidak ada informasi"), jumlahnya dilaporkan
6. velocity()             body_dxy = central difference, x fps (per detik).
                          NaN dibuang DULU (nan_to_num), bukan dialirkan
```

Kenapa (sin, cos) dan bukan derajat: sudut melingkar. 179° dan 1° hanya 2°
terpisah tapi terlihat seperti lompatan 178° di ruang skalar.

Isi 85 kolom untuk mode `body`:

| blok | lebar | isi |
|---|---|---|
| `body_xy` | 26 | 13 titik × 2, berpusat pinggul & berskala torso |
| `body_vis` | 13 | visibility mentah MediaPipe |
| `body_dxy` | 26 | kecepatan tiap titik (torso/detik) |
| `body_angles` | 20 | 10 sudut sebagai (sin, cos) |
| **total** | **85** | |

Yang **tidak** dipakai hari ini: seluruh blok tongkat (`stick_xy`,
`stick_polar`, `stick_dpolar`, `stick_vis`, `stick_available`). `stick_all.csv`
dan bobot YOLO tidak ada di repo, jadi model hanya bisa melihat **tubuh**.
Untuk drill yang dinilai dari gerak tongkat, ini keterbatasan struktural, bukan
detail teknis.

Catatan yang menentukan arti fitur:

- Normalisasi membuang posisi & ukuran tubuh di frame. Model **tidak** melihat
  "orang ini berdiri di kiri frame" — tetapi skala torso dan posisi pinggul tetap
  dipakai sebagai acuan, jadi variasi jarak kamera antar rekaman masih masuk
  lewat nilai turunan.
- `body_dxy` sengaja **tidak** didespike. Diukur pada 12 klip: despike badan
  hanya menurunkan maksimum 24.95 → 6.37 torso/detik sementara selisih sinyal
  antar kelas terpotong 60%.

---

## 5. Tahap 5 — pemotongan window

Kode: `windows()` di `analyze.py`.

```
T frame, seq_len 48, stride 8
span = [(0,48), (8,56), (16,64), ..., (T-48, T)]
+ satu window ekor (T-48, T) bila (T-48) % 8 != 0
T <= 48  ->  satu window ber-padding nol di belakang
```

Pada 30 fps: satu window = **1.6 detik**, langkah antar window = **0.267 detik**.
Jadi window saling menimpa 40/48. Itu disengaja — tujuannya memberi sampel lebih
banyak dari satu klip. Konsekuensinya ada di Tahap 7 (batas window bukan batas
segmen).

Jumlah window terukur pada 4 klip galeri: 105 / 88 / 106 / 136 untuk durasi
29.3 / 24.8 / 29.4 / 37.4 detik.

---

## 6. Tahap 6 — model

Artefak: `web/sidecar/model/lstm_body.pt`.

```
dim 85 · n_classes 4 · label_names [seri1, seri2, seri3, seri4] · 23.876 parameter
cfg: hidden 32, layers 2, dropout 0.5, bidirectional False, head "mean", epochs 60
```

Bentuk jaringan (lihat `mpstick/lstm.py`):

```
input (B, 48, 85)
  -> pack_padded_sequence (panjang sah per sampel)
  -> LSTM hidden 32, 2 lapis, causal (bukan bidirectional)
  -> pad_packed_sequence
  -> head "mean": rata-rata berbobot topeng atas langkah SAH
     (dibagi jumlah langkah sah, bukan 48 -- kalau tidak, model belajar panjang klip)
  -> LayerNorm -> Dropout 0.5 -> Linear 32 -> 4
  -> softmax -> probabilitas 4 kelas per window
```

Dua hal yang harus dibaca dari config ini:

1. `bidirectional False` — model tidak melihat masa depan. Prediksi window
   bergantung pada 1.6 detik sebelumnya, bukan sekitarnya.
2. Model dilatih **tanpa val-loss sebagai early stopping** (`best_epoch` 36–60,
   bukan 1). Ini perbaikan terukur terbesar di proyek: pada 06, mengubah val jadi
   `None` menaikkan acc_clip 0.375 → 0.750, lebih besar dari efek perubahan
   arsitektur apa pun yang diuji.

---

## 7. Tahap 7 — dari probabilitas window ke segmen waktu

Kode: `segmen_dari_vote()`.

**Kenapa bukan `start`/`end` per window:** window bertumpang tindih 40 frame.
Segmen dari batas window akan saling menimpa — terukur pada `series_01`: segmen 1
= 0.000–3.467 s, segmen 2 = 2.133–9.067 s, tumpang tindih 1.3 detik. Timeline
yang tumpang tindih tidak bisa dipakai untuk seek, dan `dominant.share` bisa > 1.

**Yang dipakai: voting per frame.**

```
votes[f, k]  += 1        untuk setiap window yang menutupi frame f, k = argmax prob window itu
score[f, :]  += p        vektor probabilitas penuh window itu
hit[f]       += 1        berapa window menutupi frame f

label_mentah[f] = argmax_k votes[f, k]                 (suara terbanyak)
mean_p[f]       = score[f] / hit[f]                    (probabilitas rata-rata per frame)
label_halus[f]  = mayoritas bergerak 15 frame (~0.5 s)
segmen          = rentang frame berurutan dengan label_halus sama
```

Hasil per segmen:

| field JSON | arti |
|---|---|
| `start`, `end` | batas waktu dalam detik; segmen terakhir dipotong ke durasi nyata |
| `label`, `label_index` | kelas pemenang |
| `confidence` | `max(mean_p)` dirata-rata atas seluruh frame segmen |
| `probabilities` | vektor 4 kelas, dirata-rata atas frame segmen |
| `window_agreement` | porsi frame yang label MENTAH-nya sudah sama dengan label halus |

`window_agreement` < 1.0 berarti segmen itu mengandung kedipan yang dihaluskan.
Nilai ini dilaporkan, bukan disembunyikan. Terukur pada `series_02` (773 frame,
drill nyata): `--smooth 0` dan `--smooth 15` memberi hasil **identik** — 16
segmen, `window_agreement` 1.0. Artinya 16 potongan itu keputusan model yang
konsisten antar-window, **bukan** kedipan dan **bukan** bug pemotongan.

Agregat klip:

```
dominant.label      = label dengan total durasi terbesar
dominant.share      = durasi label itu / total durasi segmen
dominant.confidence = rata-rata confidence segmen-segmen berlabel itu
frame_agreement     = porsi frame yang label mentah == label halus (seluruh klip)
frames_with_pose    = jumlah frame dengan pose_detected == 1
n_windows           = jumlah window yang benar-benar dievaluasi
rotated             = true bila video ditranskode untuk orientasi
```

---

## 8. Tahap 8 — Go memberi cap, bukan angka baru

Kode: `internal/infer/pytorch.go` + `qualityOf()` di `mock.go`.

```
confidence >= 0.70  -> ok
confidence >= 0.40  -> low
confidence <  0.40  -> unsure
```

Pembagian tanggung jawabnya disengaja: sidecar mengirim **angka mentah**,
Go memberi **cap**. Satu definisi ambang, bukan dua yang bisa berbeda antara UI
dan sidecar.

Peringatan yang dibangkitkan Go (menyebut angka nyata, bukan dugaan):

- `frames_with_pose / frames < 0.80` → "pose terdeteksi di X% frame (a/b);
  sisanya diimputasi dan prediksi di bagian itu kurang dapat dipercaya"
- semua segmen `unsure` → "anggap hasil ini tidak menentukan"

Pemetaan galat dari sidecar: `bad_input` → `ErrBadInput` (400),
`not_ready` → `ErrNotReady`, sisanya → `ErrNotUsable` (422). Pesannya
ditindaklanjuti, bukan traceback.

---

## 9. Cara model "menilai" gerakan — apa adanya

### Yang benar-benar dinilai

Model memberi **satu label per window 1.6 detik**, lalu label itu diaglomerasi
jadi segmen. Jadi yang ia nilai adalah kemiripan statistik gerak tubuh
ternormalisasi terhadap empat drill yang pernah ia lihat, bukan benar/salah
teknik.

Konkretnya, empat besaran yang membentuk keputusan:

1. **posisi sendi relatif terhadap pinggul, dibagi panjang torso** (`body_xy` 26)
   — bentuk postur, invarian jarak kamera dan ukuran orang.
2. **kecepatan tiap sendi** (`body_dxy` 26) — tempo dan arah gerak.
3. **10 sudut sendi sebagai sin/cos** (`body_angles` 20) — tekukan siku, lutut,
   kemiringan torso, hubungan pergelangan–bahu–pinggul.
4. **visibility mentah** (`body_vis` 13) — dipakai model sebagai isyarat
   kepercayaan deteksi, walaupun uji kebocoran latar menunjukkan blok ini justru
   **merugikan** (menghapusnya menaikkan LOVO 0.600 → 0.650).

### Yang TIDAK dinilai

- mutu teknik, ritme yang benar, tenaga, akurasi sasaran
- tongkat (mode `stick` belum jalan)
- konsistensi antar-ulangan di dalam klip
- kecocokan dengan seri yang dideklarasikan pengguna — **tidak ada field
  deklarasi seri di API hari ini**

### Angka jujurnya

| ukuran | angka | peluang | catatan |
|---|---|---|---|
| LOVO 10 fold, 40 klip / 10 lokasi | `acc_clip` **0.825** | 0.250 | lift 3.3x, tapi lihat confound di bawah |
| split tersimpan 24/8/8, uji 8 klip | `acc_clip` **0.500** | 0.250 | lift 2.0x, `INDIKATIF SAJA` — ini angka yang dipakai `/evaluation` |
| galeri 4 klip | 4/4 benar | — | bukan prestasi: `series_02` berganti kelas hanya karena resolusi |

Confound yang membatasi klaim:

1. **Sidik ruangan.** Fitur yang sama menebak LOKASI 0.650 (6.5x acak); resolusi
   kamera saja 0.300. Setelah penanda lokasi dibuang (pusatkan per lokasi):
   akurasi kelas 0.675 vs label acak 0.232, z = 5.6. Jadi ada sinyal gerakan,
   tapi LOVO 0.825 bukan bukti generalisasi ke ruangan baru.
2. **Urutan rekam.** Label mengikuti urutan rekam di semua lokasi (seri1 selalu
   pertama). Baseline "tebak seri = indeks klip dalam fold" = **1.000**.
3. **Resolusi mengubah jawaban.** Klip yang sama, 720x1280 → 540x960:
   `series_02` berpindah dari `seri1 (0.463)` ke `seri2 (0.420)`. Model berada
   dekat batas keputusan, jadi pergeseran kecil pada fitur membalik label.
4. **n kecil.** 8 klip uji = 1 klip beda menggeser akurasi 0.125.

### Arti praktis untuk alur "satu unggahan per seri"

Karena pengguna mengunggah sebagai seri2 dan sistem tidak menebak, yang diukur
berubah dari **klasifikasi 4 kelas** menjadi **verifikasi deklarasi**:

```
"berkas ini dideklarasikan seri2"
   -> dominant.label == seri2 ?  cocok / tidak
   -> share    = porsi durasi yang model anggap seri2
   -> confidence per segmen = seberapa yakin, dan di bagian mana tidak yakin
```

Metrik yang relevan jadi **recall per seri** + **matriks konfusi**, bukan
`acc_clip` 0.500 yang sekarang dipakai. Keduanya belum ada di backend.

---

## 10. Rantai kegagalan senyap — status penjagaan

| kegagalan | akibat bila lolos | status hari ini |
|---|---|---|
| display-matrix tidak diterapkan | koordinat tertranspos, pose tetap terdeteksi, timeline salah total | **dijaga** (`normalisasi_orientasi` + log Go) |
| MediaPipe mencetak progres ke stdout | `json.loads` gagal di Go | **dijaga** (`progress_every=0`) |
| pose tidak terdeteksi satu pun | model memprediksi dari fitur imputasi | **dijaga** (`n_det == 0` → `not_usable`) |
| pose sebagian besar gagal (<80%) | prediksi dari imputasi | **diberi peringatan**, tidak dihentikan |
| klip < 48 frame | tidak ada window | **dijaga** |
| model artefak hilang | server crash di job pertama | **dijaga** (`Ready=false` saat start) |
| kelas bergeser hanya karena resolusi | label salah dengan yakin | **tidak dijaga** — keterbatasan terukur |
| confound lokasi/urutan rekam | akurasi tinggi tanpa belajar gerakan | **tidak dijaga** — butuh data baru |

---

## 11. Berkas yang terlibat

| berkas | peran |
|---|---|
| `web/backend/internal/api/server.go` | endpoint unggahan, sanitasi ekstensi, batas ukuran |
| `web/backend/internal/infer/pytorch.go` | spawn sidecar, terjemah JSON → `JobResult`, peringatan |
| `web/backend/internal/infer/client.go` | tipe `AnalyzeRequest` / `Segment` / `Quality` |
| `web/backend/internal/infer/mock.go` | `qualityOf()` — satu definisi ambang 0.70/0.40 |
| `web/sidecar/analyze.py` | seluruh rantai Python: orientasi → pose → fitur → window → LSTM → segmen |
| `web/sidecar/model/lstm_body.pt` | bobot + `cfg` + `label_names` + `block_slices` + `metrics` |
| `action-recognition/mpstick/features.py` | normalisasi, imputasi, sudut, kecepatan, despike tongkat |
| `action-recognition/mpstick/lstm.py` | `MaskedLSTM`, `TrainConfig`, `build_model` |
| `action-recognition/mpstick/schema.py` | `BODY_POINTS`, `FEATURE_SETS`, `block_width` (dimensi diperiksa, bukan diasumsikan) |
| `scripts/eval_web_model.py` | menghasilkan `loocv_report.json` dari artefak, bukan ditulis tangan |

---

## 12. Cara menjalankan untuk memeriksa sendiri

```bash
cd web/backend
export PATH="$HOME/.local/go-toolchain/go/bin:$PATH"
source ../../.venv/bin/activate
go build -o /tmp/alumada-srv ./cmd/server
/tmp/alumada-srv -addr 127.0.0.1:8099 \
  -infer real -python "$(which python)" \
  -infer-script ../sidecar/analyze.py \
  -infer-model ../sidecar/model/lstm_body.pt \
  -frontend ../frontend/dist
```

Sidecar sendiri, tanpa server (paling cepat untuk melihat isi JSON):

```bash
python web/sidecar/analyze.py --video <klip.mp4> --model web/sidecar/model/lstm_body.pt
```

Tanpa `-infer real`, server memakai mock dan UI menampilkan stempel DEMO.