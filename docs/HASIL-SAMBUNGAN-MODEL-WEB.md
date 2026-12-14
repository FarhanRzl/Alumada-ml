# Sambungan Model → Web — Yang Dikerjakan dan Angka yang Terukur

Dokumen ini mencatat penyambungan model LSTM 4 kelas (`seri1..seri4`) ke server
web: apa yang baru, apa yang diukur setelah sambungan hidup, dan apa yang
masih menjadi keterbatasan. Semua angka berasal dari eksekusi nyata di mesin
ini (CPU, tanpa GPU), bukan perkiraan.

## Ringkasan

| sebelum | sesudah |
|---|---|
| `ModelInfo.Ready=false`, `Source="mock"` | `Ready=true`, `Source="pytorch"` |
| tidak ada kode inferensi di server | `internal/infer/pytorch.go` + `web/sidecar/analyze.py` |
| galeri 6 klip sintetis, label `dribble/rest` | galeri 4 klip drill asli, label `seri1..seri4` |
| `/evaluation` menulis "2 kelas, tebakan 0.50" | pembanding dibaca dari laporan: 4 kelas, peluang 0.250 |
| tidak ada artefak model | `web/sidecar/model/lstm_body.pt` (23.876 parameter) |

## Arsitektur: subproses, bukan HTTP lokal

PRD §W6 menulis "HTTP lokal". Yang dipakai adalah `os/exec`: server Go
menjalankan `python analyze.py --video ...` satu kali per job, membaca satu
objek JSON dari stdout, lalu menerjemahkannya ke `JobResult`.

Alasannya bukan selera. Server HTTP lokal menambah tiga hal yang harus dijaga
— port yang bisa bentrok, lifecycle (proses yatim setelah server Go mati), dan
state (model yang tetap mengisi memori antar job). Untuk satu permintaan per
unggahan, subproses memberi isolasi yang sama tanpa satu pun dari ketiganya.
Biayanya muat torch + MediaPipe per job; terukur di bawah.

Batas tanggung jawab:

- **Sidecar** mengirim angka mentah: `confidence` per segmen, `probabilities`,
  `window_agreement`, `frame_agreement`, `frames_with_pose`.
- **Go** memberi cap `ok/low/unsure` (`qualityOf`, ambang 0.70/0.40) dan
  menyusun `warnings`. Satu definisi ambang, bukan dua.

## Keputusan yang diambil dari pengukuran, bukan asumsi

### 1. Timeline dari voting per frame, bukan dari batas window

Versi pertama memakai `start`/`end` setiap window sebagai segmen. Itu salah:
window bergeser 8 frame dengan panjang 48, jadi segmennya saling menimpa.
Terukur pada `series_01`: segmen 1 = 0.000–3.467 s, segmen 2 = 2.133–9.067 s,
tumpang tindih 1.3 detik. Timeline yang tumpang tindih tidak bisa dipakai untuk
seek, dan `dominant.share` bisa melewati 1.

Sekarang setiap window memberi satu suara ke setiap frame yang ditutupinya;
suara terbanyak menang; frame berlabel sama yang berurutan digabung. Hasil
terukur pada 4 klip galeri: **tumpang tindih = tidak ada, celah = tidak ada**,
timeline menutupi 0..durasi.

### 2. Penghalusan label diukur, bukan diasumsikan

Label per frame dilewatkan mayoritas bergerak 15 frame (~0.5 s). Diukur pada
`series_02` (773 frame): `--smooth 0` dan `--smooth 15` memberi **hasil
identik** — 16 segmen, `frame_agreement` 1.0. Artinya 16 potongan itu keputusan
model yang konsisten antar-window, bukan kedipan. Penghalusan tetap ada karena
murah, dan `frame_agreement` dilaporkan supaya kalau ia bekerja, efeknya
terlihat sebagai angka.

### 3. Orientasi video dinormalkan SEBELUM decode

`docs/CATATAN-ORIENTASI-VIDEO.md` mencatat bahwa PyAV mengabaikan
display-matrix sementara ffmpeg menerapkannya. Video ponsel (kasus utama web)
membawa `rotation=-90`, sehingga pose tetap terdeteksi tetapi koordinatnya
tertranspos — gagal senyap, tanpa satu pun galat.

`normalisasi_orientasi()` membaca rotasi lewat **ffprobe** (bukan
`arn.io.probe`, yang `_rotation_of`-nya membaca kunci metadata yang tidak
pernah diisi PyAV sehingga SELALU melaporkan 0 — diukur: `arn.io.probe` → 0,
`ffprobe` → -90 pada berkas yang sama), lalu mentranskode sekali dengan ffmpeg
agar rotasi benar-benar diterapkan. Diuji pada klip sintetis ber-rotasi 90:
`rotated=true`, frame 720x406, pose 242/242, 4 segmen.

### 4. Galeri diganti ke data asli

Galeri lama berisi 6 klip sintetis ffmpeg dengan label `dribble/rest` — sisa
era 12 klip. Model sekarang 4 kelas `seri1..seri4`, jadi galeri diganti dengan
4 klip drill asli (`annotasi/dataset01/clips/`, 720x1280, 30 fps) yang
diturunkan ke 540x960 CRF 28 supaya tidak membengkakkan repo. Filter kategori
di UI sekarang dibangun dari label yang benar-benar ada di galeri, bukan daftar
tetap `["dribble","rest"]` yang tidak pernah cocok.

### 5. `/evaluation` dibaca ulang dari artefak, bukan ditulis tangan

`loocv_report.json` lama (`n_fold 12`, `acc_mean 0.6563`) adalah era 12 klip dan
2 kelas. Diganti oleh `scripts/eval_web_model.py`, yang mengevaluasi artefak
`lstm_body.pt` pada split uji tersimpan (`seq_body_test.npz`, 8 klip lokasi
5 & 6, 1157 window):

```
n_fold 8 · n_kelas 4 · peluang_tebak 0.250 · acc 0.500 · lift 2.00x
benar: series_17, series_19, series_33, series_34
salah: series_18, series_20, series_35, series_36
verdict: INDIKATIF SAJA
```

`decorateVerdict` di Go dulu menulis "Dengan dua kelas, menebak acak sudah
0.50" secara tetap, sehingga laporan 4 kelas dibandingkan dengan peluang yang
salah. Sekarang `n_kelas`, `peluang_tebak`, dan `lift_vs_peluang` dibaca dari
laporan; UI memakai angka yang sama untuk garis pembanding dan warna fold
terburuk.

## Angka eksekusi nyata (CPU, mesin ini)

Klip galeri yang sudah diturunkan ke 540x960 (yang disajikan web):

| klip | durasi | frame | pose | window | segmen | dominan | waktu |
|---|---|---|---|---|---|---|---|
| series_01 | 29.3 s | 879 | 815 | 105 | 12 | seri1 (0.481) | 52 s |
| series_02 | 24.8 s | 744 | 737 | 88 | 10 | seri2 (0.420) | 44 s |
| series_03 | 29.4 s | 882 | 839 | 106 | 11 | seri3 (0.618) | 48 s |
| series_04 | 37.4 s | 1122 | 1060 | 136 | 10 | seri4 (0.607) | 47 s |

Empat dari empat benar pada berkas galeri.

### TEMUAN: prediksi berubah karena resolusi

Klip yang SAMA pada resolusi asli 720x1280 (dijalankan langsung dari
`annotasi/dataset01/clips/`) memberi hasil berbeda:

| klip | asli 720x1280 | galeri 540x960 |
|---|---|---|
| series_01 | seri1 (0.471) | seri1 (0.481) |
| series_02 | **seri1** (0.463) | **seri2** (0.420) |
| series_03 | seri3 (0.527) | seri3 (0.618) |
| series_04 | seri4 (0.485) | seri4 (0.607) |

3/4 benar pada resolusi asli, 4/4 pada versi yang diturunkan. Satu klip
berpindah kelas hanya karena penskalaan. Ini konsisten dengan akurasi 0.500
pada split uji: model berada dekat batas keputusan, jadi pergeseran kecil pada
fitur (dan `PoseConfig.max_side=720` menskalakan kedua versi ke ukuran internal
yang tidak sama) cukup membalik label. **Jangan klaim 4/4 sebagai kemampuan
model** — itu berarti empat klip, dan satu di antaranya berubah jawaban karena
resolusi. Catat sebagai keterbatasan, bukan prestasi.

## Bukti lewat jalur HTTP (bukan hanya skrip)

```
POST /api/v1/jobs  file=series_03.mp4  -> 200, 47.2 s
  is_demo=false · model.source=pytorch · ready=true
  dominant seri3 share 0.618 conf 0.838 · 11 segmen · kualitas {ok: 8, low: 3}
  tumpang tindih: tidak ada

POST /api/v1/jobs  file=testsrc sintetis  -> 422
  "180 frame terbaca tetapi pose tidak terdeteksi satu pun..."

POST /api/v1/jobs  file=note.txt          -> 400
  "berkas ini bukan video yang dikenal..."
```

Kegagalan datang sebagai pesan yang bisa ditindaklanjuti, bukan traceback.

## Uji otomatis

`go test ./...` — 7 tes baru di `internal/infer/pytorch_test.go`, semuanya
memakai Python tiruan sehingga tidak butuh torch/GPU:

- terjemahan JSON → `JobResult` (segmen, probabilities, agreement)
- ambang kualitas diputuskan di Go (`0.92→ok`, `0.55→low`)
- peringatan saat pose < 80% frame, menyebut angka nyata
- peringatan saat semua segmen `unsure`
- pemetaan `kind` galat → `ErrBadInput`/`ErrNotReady`/`ErrNotUsable`
- stdout non-JSON ditolak dengan pesan yang menunjuk penyebabnya
  (regresi untuk bug nyata: MediaPipe mencetak progres ke stdout)
- `Ready=false` saat artefak hilang, dan `Analyze` menolak tanpa panic

`go vet ./...` bersih; `tsc --noEmit` bersih; `vite build` sukses.

## Keterbatasan yang harus ikut dilaporkan

1. **Akurasi belum kuat.** 0.500 pada 8 klip uji (lift 2.0x) tidak membuktikan
   model mengenali gerakan. Rujukan lebih baik adalah LOVO 10 fold 0.825, tetapi
   itu pun masih punya confound urutan rekam yang belum tertutup
   (`docs/HASIL-LOVO-40KLIP.md`).
2. **16 segmen untuk satu klip.** Model memberi label yang berganti-ganti dalam
   satu klip drill. Bagi asesor, timeline 16 potongan lebih dekat ke "model
   bingung" daripada "drill terdiri dari 16 gerakan". Ini keputusan model, bukan
   bug pemotongan — dibuktikan oleh uji `--smooth 0` vs `15`.
3. **Rubrik asesor belum ada.** `docs/HASIL-STAGE8-9-STATUS.md` masih
   "MENUNGGU RUBRIK". Tanpa rubrik, `skor_asesor` tidak punya dasar.
4. **Belum ada mode `stick`.** `stick_all.csv` dan bobot YOLO tidak ada di repo;
   hanya `body` yang berjalan.
5. **Satu job = satu proses Python.** Untuk demo ini memadai (48 s/klip), tetapi
   tidak akan menskala ke banyak unggahan bersamaan. Kalau perlu, langkah
   berikutnya adalah proses sidecar yang menetap dan memakai queue.

## Cara menjalankan

```
# API + UI, model nyata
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

Tanpa `-infer real`, server memakai mock seperti sebelumnya dan UI menampilkan
stempel DEMO. Kalau sidecar gagal disiapkan (torch/mediapipe tidak ada), server
tetap hidup dengan `Ready=false` dan alasannya terbaca dari `/api/v1/model` —
bukan mati saat start.