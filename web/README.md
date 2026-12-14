# Web demo — analisis gerakan stik

Antarmuka web untuk mempresentasikan pipeline action recognition: unggah video,
lihat **apa** yang ditebak dan **kapan** tebakan itu berlaku.

Status sekarang: **demo antarmuka, model belum tersambung.** Semua hasil
analisis berasal dari `mock_v1`, ditandai `is_demo: true` dan bertanda DEMO di
layar. Angka evaluasi di halaman `/evaluate` adalah hasil LOOCV sungguhan dari
notebook 06, bukan angka karangan.

## Menjalankan

```bash
# 1. bangun frontend
cd web/frontend
npm install
npm run build

# 2. jalankan server (Go 1.24)
cd ../backend
export PATH="$HOME/.local/go-sdk/go/bin:$PATH"
go run ./cmd/server \
  -addr 127.0.0.1:8080 \
  -frontend ../frontend/dist \
  -ffmpeg "$(command -v ffmpeg)" -ffprobe "$(command -v ffprobe)"
```

Buka <http://127.0.0.1:8080>. Tidak ada permintaan ke domain luar — presentasi
jalan tanpa internet.

Saat mengembangkan UI: jalankan `npm run dev` di `web/frontend` (port 5173,
proxy `/api` ke 8080), dan jalankan server **tanpa** `-frontend`.

## Struktur

```
web/
├── backend/
│   ├── cmd/server/          entry point + flag
│   └── internal/
│       ├── api/             handler HTTP
│       ├── infer/           KONTRAK MODEL ← satu-satunya titik tukar
│       │   ├── client.go    tipe + interface Analyzer
│       │   ├── mock.go      mock_v1 (aktif)
│       │   └── mock_test.go uji kontrak hasil
│       ├── media/           ffprobe, batas unggah, thumbnail
│       └── samples/         galeri + angka LOOCV
│           └── data/        klip contoh, index.json, loocv_report.json
├── frontend/                React 19 + TanStack Query/Router + Vite
└── contracts/openapi.yaml   kontrak API (sumber kebenaran bentuk data)
```

## Halaman

| Rute | Permukaan | Isi |
|---|---|---|
| `/` | Operate + Monitor | unggah → hasil → timeline segmen, seek dua arah |
| `/#/gallery` | Explore | 6 klip contoh, label benar vs prediksi |
| `/#/evaluate` | Compare + Learn | LOOCV 12 fold: sebaran, fold terburuk, klip tertukar, verdict |

## Mengganti mock dengan model sungguhan

Satu paket: `internal/infer`. Yang perlu dibuat adalah implementasi `Analyzer`:

```go
type Analyzer interface {
    Analyze(ctx context.Context, req AnalyzeRequest) (JobResult, error)
    Info() ModelInfo
}
```

Langkah yang direncanakan:

1. Tulis `infer/pytorch.go` yang memanggil sidecar Python (`mpstick`) lewat
   HTTP lokal atau subprocess, mengembalikan `JobResult` yang sama.
2. Di `cmd/server`, pilih implementasi lewat flag (`-infer mock|pytorch`).
3. Set `ModelInfo.Ready = true` dan `Source = "pytorch"`; stempel DEMO hilang
   dengan sendirinya karena frontend membaca `is_demo` dari hasil.

Tidak ada komponen React yang perlu disentuh — UI hanya membaca kontrak.

## Membuat ulang klip contoh

```bash
cd backend/internal/samples/data
./make_samples.sh          # butuh ffmpeg + ffprobe di PATH
```

Klip dibuat sendiri dengan ffmpeg (bukan diunduh), supaya repo tidak membawa
video berhak cipta dan galeri selalu tersedia saat presentasi.

## Uji

```bash
cd backend && go test ./...    # kontrak mock: determinisme, segmen, penolakan
```

Uji browser ujung-ke-ujung ada di `~/.hermes/cache/scratch/web_e2e/`
(16 pemeriksaan: unggah, seek timeline, konsistensi galeri, kejujuran halaman
evaluasi, tidak ada permintaan domain luar).

## Batasan yang disengaja

- **Batas unggah 100 MB / 180 detik.** Lebih dari itu, timeline tidak lagi
  terbaca dalam satu layar dan mock pun tidak lagi instan.
- **Riwayat job di memori.** Server dijalankan ulang = hasil hilang. Untuk
  presentasi ini cukup; tidak ada basis data.
- **Tanpa autentikasi.** Server mengikat `127.0.0.1`; jangan diekspos ke
  jaringan tanpa menambahkan pembatasan.
