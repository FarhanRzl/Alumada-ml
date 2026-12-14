# PRD — Website Demo Stick-Drill Action Recognition

**Proyek:** Alumada / Machine Learning Project — lapisan web untuk model pose+LSTM
**Lokasi:** `/home/farharzl/Alumada/Machine Learning Project/web/`
**Tanggal:** 20 November 2026
**Stack:** Go 1.24 (API) + React 19 + TypeScript + TanStack Query/Router (UI)
**Tujuan tahap ini:** website yang bisa **dipresentasikan**, dengan model **belum tersambung**

---

## 1. Latar Belakang

Model (`lstm_<mode>.pt` + `.json`) baru bisa dilihat hasilnya lewat notebook Kaggle:
angka LOOCV, tabel, dan satu PNG. Untuk presentasi itu tidak cukup — penguji tidak bisa
mencoba sendiri, tidak bisa melihat timeline gerakan, dan tidak bisa melihat dari mana
angka 0,66 berasal.

Website ini mengisi celah itu: satu permukaan web yang menerima video, menjalankan
pipeline (potong klip → pose → sequence → LSTM), lalu menampilkan **apa yang model
katakan per potongan waktu** — bukan hanya satu label di akhir.

### 1.1 Keadaan model hari ini (dikutip jujur, bukan target)

Dari LOOCV 12 klip yang sudah dijalankan di sesi Kaggle:

```
n_fold 12 | acc_mean 0.6563 | acc_std 0.2911 | acc_min 0.0745 | acc_max 1.0
klip salah: series_03, series_05, series_06, series_09
verdict: TIDAK BERMAKNA, mean 0.66 dekat tebakan acak (2 kelas)
```

Artinya: **website tidak boleh menampilkan akurasi model sebagai klaim.** Yang ditampilkan
adalah prediksi satu demo, dengan pengukuran kualitas yang dilabeli secara eksplisit
(OK / RENDAH / RAGU), plus halaman evaluasi yang menampilkan angka sejujurnya termasuk
`acc_min` dan klip yang tertukar.

### 1.2 Prinsip kerja tahap ini

1. **Model palsu di server, kontrak yang sama dengan model asli.** Seluruh UI dibangun
   terhadap respons JSON final, bukan terhadap bentuk data sementara. Saat model siap,
   yang berubah hanya satu paket Go (`internal/infer`), bukan UI.
2. **Semua data demo ditandai di layar.** Setiap prediksi yang berasal dari data contoh
   membawa label `dummy` yang terlihat oleh penguji, dan stempel `mock_v1` di header.
   Tidak ada angka palsu yang menyamar sebagai hasil model.
3. **Model tidak jalan di device ini.** Mesin ini CPU-only, dan instruksi proyek: semua
   inferensi/training di Kaggle. Karena itu server di sini memakai klip contoh yang
   sudah dianalisis sebelumnya (atau prediksi sintetis berpola) — tidak pernah mengklaim
   menjalankan bobot.
4. **UI tidak boleh lebih pintar dari model.** Kalau keyakinan rendah, UI mengatakannya.
   Kalau klip terlalu pendek untuk satu window, UI mengatakannya. Kalau model belum
   tersambung, UI mengatakannya.

---

## 2. Sasaran

| # | Sasaran | Terukur |
|---|---|---|
| G1 | Upload video **atau** pilih klip galeri, dapat hasil prediksi lengkap | `POST /api/v1/jobs` menerima mp4/webm/mov ≤ 100 MB, hasil `< 15 s` untuk video ≤ 60 s (mock) |
| G2 | Timeline segmen per waktu, sejajar dengan pemutar video | Seek ke `t` mengikuti segmen yang menutupi `t`; klik segmen → video seek |
| G3 | Keyakinan dinyatakan, bukan disembunyikan | Tiap segmen punya `confidence` + `quality` (ok/low/unsure) + alasan tertulis |
| G4 | Galeri contoh bisa dibuka tanpa upload | 6 klip contoh dengan hasil tersimpan; membuka satu klip menampilkan hasil lengkap |
| G5 | Halaman evaluasi menampilkan angka LOOCV sejujurnya | Termasuk `acc_min`, `klip_salah`, dan verdict "tidak bermakna" apa adanya |
| G6 | Tukar mock → model nyata tanpa mengubah UI | Hanya `internal/infer.Client` yang berubah; kontrak OpenAPI tetap |
| G7 | Bisa dipresentasikan tanpa internet | Frontend build statis + server lokal, tanpa CDN |

**Di luar lingkup tahap ini:** autentikasi, multi-user, riwayat job persisten di DB,
penyimpanan video ke cloud, live streaming, training dari web, anotasi dari web.

---

## 3. Permukaan (surface) dan komposisi

Website ini **bukan** landing page. Ada tiga permukaan, sengaja berbeda komposisinya:

**§3.1 Analisis (surface: Operate + Monitor).** Kolom kiri: pemutar video + timeline
segmen (waktu adalah sumbu utama). Kolom kanan: panel hasil — aksi dominan, keyakinan,
distribusi probabilitas per kelas, dan tabel segmen. Pengguna mengunggah, menggeser
waktu, dan membaca state. Tidak ada hero, tidak ada grid kartu fitur.

**§3.2 Galeri (surface: Explore).** Grid klip contoh dengan thumbnail, durasi, label
benar, dan prediksi tersimpan. Filter berjalan/berhenti. Tujuan: penguji memilih klip
yang sudah dikenal dan membandingkan prediksi dengan kenyataan.

**§3.3 Evaluasi (surface: Compare + Learn).** Satu tabel fold LOOCV + satu bar sebaran
akurasi + daftar klip yang salah. Dibaca, bukan diklik. Satu kesimpulan tertulis di
atas tabel: apakah angka ini layak dikutip.

**Tema:** gelap netral (bukan gradien), satu aksen tunggal, angka memakai font tabular.
Alasan: pemutar video dan plot probabilitas butuh latar gelap supaya video dan garis
terbaca; dan karena ini alat, bukan kampanye.

---

## 4. Arsitektur

```
web/
├── backend/                     Go 1.24, chi v5
│   ├── cmd/server/main.go       flag: -addr, -infer, -media
│   ├── internal/api/            handler HTTP + middleware
│   ├── internal/infer/          Kontrak model ← SATU-SATUNYA titik tukar
│   │   ├── client.go            interface + tipe request/response
│   │   ├── mock.go               implementasi mock_v1 (aktif sekarang)
│   │   └── pytorch.go            placeholder; diisi saat model siap
│   ├── internal/media/          validasi upload, durasi via ffprobe, thumbnail
│   └── internal/samples/        metadata galeri (JSON) + hasil tersimpan
├── frontend/                    React 19 + TS + Vite
│   └── src/
│       ├── api/                 tipe hasil generate + client TanStack Query
│       ├── routes/              analyze, gallery, evaluate
│       └── components/          player, timeline, panel hasil, tabel fold
└── contracts/openapi.yaml       kontrak API (sumber kebenaran tipe)
```

**Alur satu job:**

```
browser  ──upload multipart──►  POST /api/v1/jobs
                                   │  media.Validate (codec, durasi, ukuran)
                                   │  infer.Client.Analyze(ctx, req)
                                   ▼
                                mock: susun segmen + probabilitas
                                asli: jalankan pipeline mpstick
                                   │
browser  ◄──JobResult JSON────────┘
   │
   ├─ preview video  GET /api/v1/jobs/{id}/video
   └─ segmen dibaca timeline; seek video mengikuti segmen
```

### 4.1 Kontrak model (inti keputusan teknis)

```go
type Analyzer interface {
    Analyze(ctx context.Context, req AnalyzeRequest) (JobResult, error)
    Info() ModelInfo
}

type AnalyzeRequest struct {
    VideoPath    string
    Mode         string   // "body" | "stick" | "both"
    SeqLen       int      // 48
    Stride       int      // 8
    Labels       []string // kosong = label dari artefak model
}

type ModelInfo struct {
    Name      string   `json:"name"`       // "mock_v1"
    Ready     bool     `json:"ready"`      // false selama mock
    Source    string   `json:"source"`     // "mock" | "pytorch"
    TrainedOn string   `json:"trained_on"` // "12 klip, 2 kelas"
    LOOCVAcc  float64  `json:"loocv_acc"`
    Verdict   string   `json:"verdict"`
}
```

`JobResult` memuat: `job_id`, `duration`, `fps`, `mode`, `dominant` (label + share +
confidence), `segments[]` (`start`, `end`, `label`, `confidence`, `quality`, `probabilities`),
`classes[]`, `warnings[]`, `model` (ModelInfo), `is_demo` (bool).

`is_demo` muncul karena mock menghasilkan prediksi sintetis. Frontend merender stempel
`DEMO` di header hasil kalau `is_demo == true` — tidak bisa dimatikan dari UI, hanya
hilang saat `infer.Source != "mock"`.

### 4.2 Mock dibangun dari data gigi nyata, bukan angka acak

Mock mengambil durasi video, lalu menyusun segmen dengan pola yang masuk akal untuk
stik latihan: bergantian `dribble` (aktif) dan `rest` (jeda), dengan probabilitas yang
dibuat menurun di area transisi. Tujuannya supaya UI diuji terhadap kasus buruk:
segmen ragu, segmen yakin, transisi kabur. Kalau butuh variasi, seed = hash(nama file).

Kalau klip galeri punya hasil tersimpan (hasil tersimpan di `internal/samples/data/`),
mock mengembalikan hasil itu, bukan sintetis — sehingga galeri konsisten antar sesi.

---

## 5. API

| Method | Path | Keterangan |
|---|---|---|
| GET | `/api/v1/model` | `ModelInfo` — dipakai header untuk menampilkan mode demo |
| GET | `/api/v1/samples` | daftar klip galeri + prediksi tersimpan |
| GET | `/api/v1/samples/{id}/video` | streaming video contoh |
| POST | `/api/v1/jobs` | upload multipart `file`, `mode`, `seq_len`, `stride` → `JobResult` |
| GET | `/api/v1/jobs/{id}` | ambil ulang hasil |
| GET | `/api/v1/jobs/{id}/video` | video yang diunggah (untuk diputar ulang) |
| GET | `/api/v1/evaluation` | angka LOOCV + daftar fold (dari `loocv_report.json`) |
| GET | `/healthz` | liveness |

Kode error: `400` payload salah (bukan video, terlalu besar), `422` video terbaca tapi
tidak layak (durasi < 4 detik, tidak ada frame terbaca), `503` model tidak siap.

Semua respons JSON memakai kunci `snake_case`; tidak ada `null` untuk angka — kalau
tidak ada, kuncinya tidak dikirim.

---

## 6. Uji dan kriteria terima

| # | Uji | Cara membuktikan | Lulus bila |
|---|---|---|---|
| T1 | Server menyala, skema kontrak dipatuhi | `curl` semua endpoint, bandingkan dengan `contracts/openapi.yaml` | semua field wajib ada, tipe cocok |
| T2 | Upload video asli → hasil | unggah mp4 10 detik dari ffmpeg sintetis | 200, `segments` tidak kosong, `duration` cocok ±0.1 s |
| T3 | File bukan video ditolak dengan pesan jelas | unggah `.txt` | 400 + pesan bahasa manusia, bukan traceback |
| T4 | Video terlalu pendek ditolak | unggah 1 detik | 422 + pesan menyebut window minimum |
| T5 | Timeline sejajar video | seek ke 5 s / 12 s / 25 s | segmen penanda sama dengan `start ≤ t < end` |
| T6 | Mode demo terlihat | buka `/analyze` | stempel DEMO + `mock_v1` tampil; tidak ada data palsu tanpa label |
| T7 | Galeri konsisten | buka 3 klip galeri dua kali | prediksi identik antar sesi |
| T8 | Halaman evaluasi jujur | buka `/evaluate` | `acc_min`, `klip_salah`, verdict tampil; tidak ada klaim akurasi tanpa syarat |
| T9 | Build tanpa internet | `npm run build` lalu sajikan `dist/` dari server Go | tidak ada request ke domain luar di Network tab |
| T10 | Tukar mock → nyata tanpa ubah UI | ganti `infer.Client` dengan stub yang mengembalikan bentuk sama | UI tetap jalan, tanpa perubahan komponen |

Uji Go (`go test ./...`) wajib hijau. Uji frontend minimal: 1 uji tipe/build + 3 uji
fungsi murni (pemetaan waktu→segmen, format durasi, ringkas probabilitas).

---

## 7. Rencana kerja

| Tahap | Isi | Ukuran selesai |
|---|---|---|
| W1 | Kontrak: `openapi.yaml` + tipe Go + tipe TS generate | `curl /api/v1/model` menjawab sesuai skema |
| W2 | Backend mock: upload, validasi/media, mock analyzer, samples, evaluation | `go test ./...` hijau; T2–T4, T8 lulus via curl |
| W3 | Frontend analisis: upload + pemutar + timeline + panel hasil | T5, T6 lulus di browser |
| W4 | Galeri + evaluasi | T7, T8 lulus di browser |
| W5 | Poles + aset: 6 klip contoh, thumbnail, tangkapan layar untuk slide | T9 lulus; build statis disajikan server Go |
| W6 | `infer/pytorch.go`: panggil sidecar Python (`mpstick`) — **SELESAI**, lewat subproses `os/exec` bukan HTTP lokal (alasan di `docs/HASIL-SAMBUNGAN-MODEL-WEB.md`) | `go test ./...` hijau; `is_demo` jadi false; `POST /api/v1/jobs` pada klip drill 29 s → 200 dalam 47 s |

Tahap W1–W6 selesai. W6 dijalankan dengan model 4 kelas `seri1..seri4`
(23.876 parameter), split tersimpan 24/8/8: `acc_clip` uji 0.500, lift 2.00x —
`INDIKATIF SAJA`. Angka LOVO 10 fold 0.825 ada di
`docs/HASIL-LOVO-40KLIP.md` tetapi masih membawa confound urutan rekam.
Karena itu §9 butir 5–6 masih berlaku: setiap hasil yang berasal dari model
nyata sekarang berlabel `source: pytorch` dengan verdict yang menyebut angka
split tersimpan, dan tidak ada satu pun layar yang boleh mengklaim lebih.

---

## 8. Risiko

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Penguji menganggap angka mock sebagai hasil model | Kredibilitas — kesalahan paling mahal di sidang | Stempel DEMO di header hasil, `is_demo` di kontrak, mock selalu menyebut dirinya mock di `model.name` |
| Model nanti menghasilkan bentuk data berbeda | UI dibongkar ulang | Kontrak dibekukan di `openapi.yaml`; adapter di `infer` yang menyesuaikan, bukan UI |
| Video besar memblokir server | Demo macet di depan penguji | Batas 100 MB + durasi 180 s; `413` jelas; decode di mock hanya ffprobe (cepat) |
| Device ini CPU-only | Tidak bisa demo model asli | Diakui di PRD; mode demo adalah bentuk presentasi yang disengaja |
| Video contoh hilang / hak pakai | Galeri kosong saat presentasi | Klip contoh dibuat sendiri (ffmpeg sintetis + rekaman sendiri), disimpan di repo |
| Angka LOOCV 0.66 dipakai jurnal | Klaim berlebih | Halaman evaluasi menampilkan verdict "tidak bermakna" sebagai kalimat teratas |

---

## 9. Definisi Selesai tahap presentasi

1. `go test ./...` hijau, frontend `npm run build` bersih tanpa peringatan tipe.
2. Alur upload → hasil → seek timeline bisa dilakukan tanpa instruksi lisan.
3. Galeri 6 klip terbuka dan konsisten.
4. Halaman evaluasi menampilkan angka LOOCV apa adanya, termasuk yang buruk.
5. Stempel DEMO terlihat di setiap hasil yang berasal dari mock.
6. Tidak ada klaim akurasi di UI mana pun tanpa syarat "12 klip, 2 kelas".

Selama `infer.Source == "mock"`, status website adalah **"demo antarmuka, model
belum tersambung"** — dan itu harus tertulis di layar, bukan hanya di PRD ini.
