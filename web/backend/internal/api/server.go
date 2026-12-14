// Package api merangkai handler HTTP. Semua keputusan model ada di paket
// infer; semua keputusan metadata video ada di paket media. Paket ini hanya
// memeriksa masukan, memanggil, dan memformat kesalahan untuk manusia.
package api

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"github.com/FarhanRzl/alumada-web/internal/infer"
	"github.com/FarhanRzl/alumada-web/internal/media"
	"github.com/FarhanRzl/alumada-web/internal/samples"
)

// Server memegang dependensi yang dipakai handler.
type Server struct {
	Analyzer infer.Analyzer
	Samples  *samples.Store
	WorkDir  string
	Frontend string // direktori dist frontend; kosong = tidak menyajikan UI
	// Timeout membatasi satu permintaan HTTP. Untuk analyzer nyata ini harus
	// lebih panjang dari `-infer-timeout` sidecar, kalau tidak chi memutus
	// koneksi sementara Python masih bekerja — pengguna melihat galat dan
	// pekerjaan yang sudah 5 menit berjalan dibuang.
	Timeout time.Duration

	mu   sync.RWMutex
	jobs map[string]jobRecord
}

type jobRecord struct {
	Result    infer.JobResult
	VideoPath string
	Created   time.Time
}

// New membuat Server dan menyiapkan direktori kerja untuk unggahan.
func New(an infer.Analyzer, st *samples.Store, workDir, frontend string) (*Server, error) {
	for _, d := range []string{workDir, filepath.Join(workDir, "uploads")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return nil, err
		}
	}
	return &Server{
		Analyzer: an,
		Samples:  st,
		WorkDir:  workDir,
		Frontend: frontend,
		Timeout:  120 * time.Second,
		jobs:     make(map[string]jobRecord),
	}, nil
}

// Routes memasang semua rute.
func (s *Server) Routes() http.Handler {
	r := chi.NewRouter()
	r.Use(middleware.RequestID)
	r.Use(middleware.Recoverer)
	tmo := s.Timeout
	if tmo <= 0 {
		tmo = 120 * time.Second
	}
	r.Use(middleware.Timeout(tmo))

	r.Get("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	})

	r.Route("/api/v1", func(r chi.Router) {
		r.Get("/model", s.handleModel)
		r.Get("/samples", s.handleSamples)
		r.Get("/samples/{id}/video", s.handleSampleVideo)
		r.Get("/samples/{id}/thumb", s.handleSampleThumb)
		r.Post("/jobs", s.handleCreateJob)
		r.Get("/jobs/{id}", s.handleGetJob)
		r.Get("/jobs/{id}/video", s.handleJobVideo)
		r.Get("/evaluation", s.handleEvaluation)
	})

	if s.Frontend != "" {
		s.mountFrontend(r)
	}
	return r
}

func (s *Server) handleModel(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.Analyzer.Info())
}

func (s *Server) handleSamples(w http.ResponseWriter, _ *http.Request) {
	items, err := s.Samples.List()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (s *Server) handleSampleVideo(w http.ResponseWriter, r *http.Request) {
	it, ok, err := s.Samples.ByID(chi.URLParam(r, "id"))
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if !ok {
		writeErr(w, http.StatusNotFound, "klip contoh tidak ada")
		return
	}
	serveVideo(w, r, s.Samples.VideoPath(it), "video/mp4")
}

func (s *Server) handleSampleThumb(w http.ResponseWriter, r *http.Request) {
	it, ok, _ := s.Samples.ByID(chi.URLParam(r, "id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "klip contoh tidak ada")
		return
	}
	// Thumbnail dibuat sekali saat startup (lihat cmd/server), bukan per request
	// — ffmpeg per permintaan akan membuat galeri lambat dan memboroskan CPU.
	p := filepath.Join(s.Samples.ThumbDir(), it.ID+".jpg")
	if _, err := os.Stat(p); err != nil {
		writeErr(w, http.StatusNotFound, "thumbnail belum dibuat untuk klip ini")
		return
	}
	w.Header().Set("Cache-Control", "public, max-age=86400")
	http.ServeFile(w, r, p)
}

func (s *Server) handleEvaluation(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.Samples.Evaluation())
}

// Seri sah untuk dataset ini. Ditulis sebagai daftar, bukan rentang 1..4:
// angka 4 adalah sifat DATASET, dan dataset berikutnya bisa punya jumlah seri
// lain. Menurunkannya dari model.Classes akan mengikat field ini ke artefak
// yang belum tentu menilai seri.
var seriSah = map[string]bool{"seri1": true, "seri2": true, "seri3": true, "seri4": true}

func (s *Server) handleCreateJob(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, media.MaxUploadBytes)
	if err := r.ParseMultipartForm(16 << 20); err != nil {
		writeErr(w, http.StatusBadRequest,
			fmt.Sprintf("unggahan tidak terbaca atau melebihi %d MB", media.MaxUploadBytes>>20))
		return
	}
	file, hdr, err := r.FormFile("file")
	if err != nil {
		writeErr(w, http.StatusBadRequest, "tidak ada berkas video pada permintaan (field 'file')")
		return
	}
	defer file.Close()

	// --- validasi dua field baru, SEBELUM berkas disimpan ------------------
	//
	// Urutannya penting: menolak setelah menyimpan 100 MB berarti folder
	// unggahan berisi berkas yatim untuk setiap permintaan yang salah, dan
	// 400 yang datang setelah 30 detik bikin UI terlihat menggantung.
	declared := strings.TrimSpace(r.FormValue("declared_series"))
	if declared == "" {
		writeErr(w, http.StatusBadRequest,
			"field 'declared_series' wajib: sebutkan seri yang Anda rekam "+
				"(salah satu: seri1, seri2, seri3, seri4)")
		return
	}
	if !seriSah[declared] {
		writeErr(w, http.StatusBadRequest,
			fmt.Sprintf("declared_series %q tidak dikenal; nilai sah: seri1, seri2, seri3, seri4",
				declared))
		return
	}
	assessment := strings.TrimSpace(r.FormValue("assessment_mode"))
	if assessment == "" {
		assessment = "classification"
	}
	if assessment == "technical_quality" {
		// Gerbang G5: rubrik masih DRAF. Jangan tawarkan mode yang engine-nya
		// belum ada -- pengguna akan menerima skor kosong tanpa penjelasan.
		writeErr(w, http.StatusUnprocessableEntity,
			"assessment_mode=technical_quality belum tersedia: rubrik masih "+
				"berstatus DRAF (status_pengesahan), jadi skor teknik belum bisa "+
				"dihitung. Pakai assessment_mode=classification.")
		return
	}
	if assessment != "classification" {
		writeErr(w, http.StatusBadRequest,
			fmt.Sprintf("assessment_mode %q tidak dikenal; nilai sah: classification", assessment))
		return
	}

	// --- segmentation (F4/F5) ---------------------------------------------
	// Mode off = perilaku lama. propose/manual diteruskan ke sidecar; batas
	// hanya untuk manual, dan path-nya dibatasi ke file yang sudah ada --
	// bukan path sembarang (jangan biar upload dir jadi arbitrary read).
	segMode := strings.TrimSpace(r.FormValue("segmentation"))
	switch segMode {
	case "", "off", "propose", "manual":
	default:
		writeErr(w, http.StatusBadRequest,
			fmt.Sprintf("segmentation %q tidak dikenal; nilai sah: off, propose, manual", segMode))
		return
	}
	batasPath := strings.TrimSpace(r.FormValue("batas"))
	if segMode == "manual" && batasPath == "" {
		writeErr(w, http.StatusBadRequest,
			"segmentation=manual membutuhkan field 'batas' (path berkas batas reviewer, CSV atau JSON)")
		return
	}
	if batasPath != "" {
		info, err := os.Stat(batasPath)
		if err != nil || info.IsDir() {
			writeErr(w, http.StatusBadRequest,
				fmt.Sprintf("berkas batas %q tidak bisa dibaca", batasPath))
			return
		}
		// Batas hanya boleh berada di dalam work dir (mis. hasil editor UI)
		// atau di direktori proyek yang dilayani server. Path di luar itu
		// ditolak: field ini bukan pintu baca file sembarang.
		wd, _ := os.Getwd()
		if !strings.HasPrefix(batasPath, filepath.Clean(s.WorkDir)+string(os.PathSeparator)) &&
			!strings.HasPrefix(batasPath, filepath.Clean(wd)+string(os.PathSeparator)) {
			writeErr(w, http.StatusBadRequest,
				"berkas batas harus berada di dalam work dir atau direktori server")
			return
		}
	}

	ext := media.SanitizeExt(hdr.Filename)
	if ext == ".bin" {
		writeErr(w, http.StatusBadRequest,
			"berkas ini bukan video yang dikenal (mp4/webm/mov/mkv/avi/ts/...). Konversi dulu ke mp4.")
		return
	}

	jobID := newID()
	dir := filepath.Join(s.WorkDir, "uploads", jobID)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		writeErr(w, http.StatusInternalServerError, "gagal membuat folder unggahan")
		return
	}
	dst := filepath.Join(dir, "source"+ext)
	out, err := os.Create(dst)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "gagal menyimpan berkas")
		return
	}
	if _, err := io.Copy(out, file); err != nil {
		out.Close()
		os.Remove(dst)
		writeErr(w, http.StatusBadRequest, "unggahan terputus di tengah jalan")
		return
	}
	out.Close()

	req := infer.AnalyzeRequest{
		JobID:          jobID,
		VideoPath:      dst,
		Mode:           r.FormValue("mode"),
		SeqLen:         atoiOr(r.FormValue("seq_len"), 0),
		Stride:         atoiOr(r.FormValue("stride"), 0),
		DeclaredSeries: declared,
		AssessmentMode: assessment,
		// "off"/"" diteruskan apa adanya; infer memakai "off" sebagai default.
		SegmentationMode: segMode,
		BatasPath:        batasPath,
	}
	res, err := s.Analyzer.Analyze(r.Context(), req)
	if err != nil {
		os.RemoveAll(dir)
		writeInferErr(w, err)
		return
	}
	res.FileName = hdr.Filename

	s.mu.Lock()
	s.jobs[jobID] = jobRecord{Result: res, VideoPath: dst, Created: time.Now()}
	s.mu.Unlock()

	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleGetJob(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	s.mu.RLock()
	rec, ok := s.jobs[id]
	s.mu.RUnlock()
	if !ok {
		writeErr(w, http.StatusNotFound, "hasil tidak ada di memori server (server mungkin dijalankan ulang)")
		return
	}
	writeJSON(w, http.StatusOK, rec.Result)
}

func (s *Server) handleJobVideo(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	s.mu.RLock()
	rec, ok := s.jobs[id]
	s.mu.RUnlock()
	if !ok {
		writeErr(w, http.StatusNotFound, "video tidak ada di memori server")
		return
	}
	serveVideo(w, r, rec.VideoPath, "video/mp4")
}

// mountFrontend menyajikan build React apa adanya. Rute yang tidak dikenal
// jatuh ke index.html supaya router sisi klien bisa menanganinya.
func (s *Server) mountFrontend(r chi.Router) {
	fs := http.FileServer(http.Dir(s.Frontend))
	r.Get("/*", func(w http.ResponseWriter, req *http.Request) {
		p := filepath.Join(s.Frontend, filepath.Clean(req.URL.Path))
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			fs.ServeHTTP(w, req)
			return
		}
		http.ServeFile(w, req, filepath.Join(s.Frontend, "index.html"))
	})
}

// serveVideo mendukung Range supaya pemutar bisa seek. Tanpa ini, seek di
// <video> akan mengunduh ulang seluruh berkas.
func serveVideo(w http.ResponseWriter, r *http.Request, path, contentType string) {
	f, err := os.Open(path)
	if err != nil {
		writeErr(w, http.StatusNotFound, "berkas video tidak ditemukan")
		return
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "berkas video tidak terbaca")
		return
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Accept-Ranges", "bytes")
	http.ServeContent(w, r, st.Name(), st.ModTime(), f)
}

func writeInferErr(w http.ResponseWriter, err error) {
	var ie *infer.Error
	if errors.As(err, &ie) {
		code := http.StatusInternalServerError
		switch ie.Kind {
		case infer.ErrBadInput:
			code = http.StatusBadRequest
		case infer.ErrNotUsable:
			code = http.StatusUnprocessableEntity
		case infer.ErrNotReady:
			code = http.StatusServiceUnavailable
		}
		writeErr(w, code, ie.Message)
		return
	}
	log.Printf("galat tak terduga: %v", err)
	writeErr(w, http.StatusInternalServerError, "terjadi galat di server")
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		log.Printf("encode respons: %v", err)
	}
}

func writeErr(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{"error": msg, "status": code})
}

func newID() string {
	b := make([]byte, 6)
	if _, err := rand.Read(b); err != nil {
		return strconv.FormatInt(time.Now().UnixNano(), 36)
	}
	return hex.EncodeToString(b)
}

func atoiOr(s string, def int) int {
	s = strings.TrimSpace(s)
	if s == "" {
		return def
	}
	v, err := strconv.Atoi(s)
	if err != nil {
		return def
	}
	return v
}
