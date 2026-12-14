// Command server menjalankan API + (opsional) menyajikan build frontend.
//
// Jalankan:  go run ./cmd/server -addr :8080 -frontend ../frontend/dist
//
// Tanpa -frontend, server hanya melayani /api/v1 — berguna saat mengembangkan
// UI dengan vite dev server.
package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/FarhanRzl/alumada-web/internal/api"
	"github.com/FarhanRzl/alumada-web/internal/infer"
	"github.com/FarhanRzl/alumada-web/internal/media"
	"github.com/FarhanRzl/alumada-web/internal/samples"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "alamat dengar")
	samplesDir := flag.String("samples", "internal/samples/data", "direktori data klip contoh")
	workDir := flag.String("work", "../.webwork", "direktori kerja untuk unggahan")
	frontend := flag.String("frontend", "", "direktori build frontend (kosongkan saat dev vite)")
	inferMode := flag.String("infer", "mock", "analyzer: mock | real (sidecar Python)")
	inferScript := flag.String("infer-script", "../sidecar/analyze.py", "path analyze.py")
	inferModel := flag.String("infer-model", "../sidecar/model/lstm_body.pt", "path artefak .pt")
	inferTimeout := flag.Int("infer-timeout", 600, "batas waktu satu job (detik)")
	pyBin := flag.String("python", "python3", "interpreter Python yang punya torch+mediapipe+av")
	ffmpeg := flag.String("ffmpeg", "ffmpeg", "path biner ffmpeg")
	ffprobe := flag.String("ffprobe", "ffprobe", "path biner ffprobe")
	flag.Parse()

	media.FFmpegPath = *ffmpeg
	media.FFProbePath = *ffprobe

	// Suntikkan probe ke paket infer: infer tidak boleh mengimpor media
	// (arah dependensi api -> infer, api -> media).
	infer.ProbeVideo = func(path string) (float64, float64, int, int, error) {
		info, err := media.Probe(context.Background(), path)
		if err != nil {
			return 0, 0, 0, 0, err
		}
		return info.Duration, info.FPS, info.Width, info.Height, nil
	}

	store := samples.New(*samplesDir)

	// Dua analyzer, satu kontrak. `-infer real` memakai sidecar Python;
	// selainnya mock. Default tetap mock supaya `go run` tanpa Python+torch
	// tidak mati, dan supaya T6 (stempel DEMO) tetap bisa diuji.
	var analyzer infer.Analyzer
	mock := infer.NewMock()
	if strings.EqualFold(*inferMode, "real") || strings.EqualFold(*inferMode, "pytorch") {
		py, err := infer.NewPyTorch(*inferScript, *inferModel, *pyBin, time.Duration(*inferTimeout)*time.Second)
		if err != nil {
			// Bukan fatal: server tetap hidup dengan Ready=false + alasan
			// yang bisa dibaca dari /api/v1/model. Mematikan server di sini
			// berarti UI tidak bisa menunjukkan KENAPA model tidak siap.
			log.Printf("analyzer nyata TIDAK aktif: %v", err)
			mock.Meta.Verdict = "sidecar gagal disiapkan: " + err.Error()
			analyzer = mock
		} else {
			// Ambang deklarasi dibaca dari berkas, bukan ditanam di kode:
			// angkanya hasil kalibrasi yang bisa berubah saat model berganti.
			cfg, masalah := infer.MuatModelConfig(
				filepath.Join(filepath.Dir(*inferModel), "model_config.json"))
			for _, m := range masalah {
				log.Printf("PERINGATAN: %s", m)
			}
			py.Config = cfg
			log.Printf("analyzer nyata aktif: sidecar=%s model=%s ambang_share=%.2f",
				*inferScript, *inferModel, cfg.ShareMinimumDeklarasi)
			analyzer = py
		}
	} else {
		analyzer = mock
	}

	// Hasil galeri: kalau tiap klip punya berkas hasil tersimpan
	// (media/<nama>.result.json), pakai itu. Dengan begitu galeri menampilkan
	// hasil yang sama di setiap sesi — syarat T7 di PRD.
	if m, ok := analyzer.(*infer.MockAnalyzer); ok {
		m.SavedByFileName = loadSavedResults(store)
	}

	if err := ensureSamples(store); err != nil {
		log.Printf("peringatan galeri: %v", err)
	}

	srv, err := api.New(analyzer, store, *workDir, *frontend)
	if err != nil {
		log.Fatalf("siapkan server: %v", err)
	}

	httpSrv := &http.Server{
		Addr:              *addr,
		Handler:           srv.Routes(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		log.Printf("API siap di http://%s/api/v1  (model: %s, ready=%v)",
			*addr, analyzer.Info().Name, analyzer.Info().Ready)
		if *frontend != "" {
			log.Printf("UI disajikan dari %s", *frontend)
		}
		if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("listen: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = httpSrv.Shutdown(ctx)
	log.Print("berhenti")
}

func loadSavedResults(store *samples.Store) map[string]infer.JobResult {
	out := map[string]infer.JobResult{}
	entries, err := os.ReadDir(store.MediaDir())
	if err != nil {
		return out
	}
	for _, e := range entries {
		name := e.Name()
		if filepath.Ext(name) != ".json" || len(name) < len(".result.json") {
			continue
		}
		if name[len(name)-len(".result.json"):] != ".result.json" {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(store.MediaDir(), name))
		if err != nil {
			continue
		}
		var res infer.JobResult
		if err := jsonUnmarshal(raw, &res); err != nil {
			log.Printf("hasil tersimpan %s tidak terbaca: %v", name, err)
			continue
		}
		videoName := name[:len(name)-len(".result.json")]
		out[videoName] = res
	}
	return out
}
