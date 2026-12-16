// Package api merangkai handler HTTP. Semua keputusan model ada di paket
// infer; semua keputusan metadata video ada di paket media. Paket ini hanya
// memeriksa masukan, memanggil, dan memformat kesalahan untuk manusia.
package api

import (
	"crypto/rand"
	"crypto/sha256"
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
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"github.com/FarhanRzl/alumada-web/internal/infer"
	"github.com/FarhanRzl/alumada-web/internal/jobstore"
	"github.com/FarhanRzl/alumada-web/internal/media"
	"github.com/FarhanRzl/alumada-web/internal/samples"
)

// Server memegang dependensi yang dipakai handler.
type Server struct {
	Analyzer infer.Analyzer
	Samples  *samples.Store
	WorkDir  string
	Frontend string // direktori dist frontend; kosong = tidak menyajikan UI
	// Store menyimpan setiap job ke disk. Ini BUKAN cache: satu-satunya
	// sumber kebenaran untuk GET /jobs/{id}. Nil berarti server jalan tanpa
	// persistensi (uji lama), dan handler akan menjawab 404 seperti dulu.
	Store *jobstore.Store
	// Provenance adalah metadata perangkat (hash artefak, versi rubrik) yang
	// dicap ke setiap manifest.
	Provenance Provenance
	// Timeout membatasi satu permintaan HTTP. Untuk analyzer nyata ini harus
	// lebih panjang dari `-infer-timeout` sidecar, kalau tidak chi memutus
	// koneksi sementara Python masih bekerja — pengguna melihat galat dan
	// pekerjaan yang sudah 5 menit berjalan dibuang.
	Timeout time.Duration
}

// New membuat Server dan menyiapkan direktori kerja untuk unggahan.
func New(an infer.Analyzer, st *samples.Store, workDir, frontend string) (*Server, error) {
	for _, d := range []string{workDir, filepath.Join(workDir, "uploads")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return nil, err
		}
	}
	// Direktori job dibuat di sini, bukan saat job pertama: kalau tidak bisa
	// dibuat, server harus berhenti sekarang dengan pesan jelas -- bukan
	// menerima unggahan lalu kehilangan hasilnya diam-diam.
	jobStore, err := jobstore.New(filepath.Join(workDir, "jobs"))
	if err != nil {
		return nil, err
	}
	return &Server{
		Analyzer: an,
		Samples:  st,
		WorkDir:  workDir,
		Frontend: frontend,
		Store:    jobStore,
		Timeout:  120 * time.Second,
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
		r.Get("/jobs", s.handleListJobs)
		r.Get("/jobs/{id}", s.handleGetJob)
		r.Get("/jobs/{id}/video", s.handleJobVideo)
		r.Get("/jobs/{id}/movements", s.handleJobMovements)
		r.Get("/jobs/{id}/boundaries", s.handleGetBoundaries)
		r.Patch("/jobs/{id}/boundaries", s.handlePatchBoundaries)
		r.Get("/jobs/{id}/boundaries.csv", s.handleGetBoundariesCSV)
		r.Get("/jobs/{id}/ai-draft", s.handleGetAIDraft)
		r.Get("/jobs/{id}/integrity", s.handleJobIntegrity)
		r.Get("/jobs/{id}/audit", s.handleJobAudit)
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
	// Gerbang G5 versi lama menolak technical_quality di sini dengan alasan
	// "rubrik masih DRAF". Alasan itu sekarang salah alamat: status rubrik
	// adalah sifat RUBRIK, bukan sifat permintaan, dan menolaknya di handler
	// berarti pengguna tidak pernah tahu rubrik mana yang menghalangi.
	//
	// Yang ditegakkan di sini hanya bentuk permintaan. Penolakan rubrik draf
	// terjadi di engine dan kembali sebagai blok `assessment.error` berisi
	// nama seri + statusnya, sehingga bisa ditindaklanjuti. Keputusan
	// "tidak ada skor" tetap ditegakkan dua kali: engine tidak menerbitkan
	// skor, dan LSP menolak menyimpannya bila gerbang rubrik tidak lolos.
	if assessment != "classification" && assessment != "technical_quality" {
		writeErr(w, http.StatusBadRequest,
			fmt.Sprintf("assessment_mode %q tidak dikenal; nilai sah: classification, technical_quality", assessment))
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
	// Video ditulis LANGSUNG ke direktori job, bukan ke `uploads/<id>/` lalu
	// dipindah: satu langkah lebih sedikit, dan tidak ada jendela di mana
	// video 100 MB ada dua kali di disk. `uploads/` tetap dibuat untuk
	// kompatibilitas berkas lama.
	dir, err := s.Store.Prepare(jobID)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "gagal membuat folder job")
		return
	}
	sourceName := "source" + ext
	dst := filepath.Join(dir, sourceName)
	out, err := os.Create(dst)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "gagal menyimpan berkas")
		return
	}
	// Hash dihitung SELAGI menyalin: satu kali baca untuk dua tujuan, dan
	// angka yang dicatat berasal dari byte yang benar-benar ditulis ke disk.
	sum := sha256.New()
	fileBytes, err := io.Copy(io.MultiWriter(out, sum), file)
	if err != nil {
		out.Close()
		os.RemoveAll(dir)
		writeErr(w, http.StatusBadRequest, "unggahan terputus di tengah jalan")
		return
	}
	if err := out.Close(); err != nil {
		os.RemoveAll(dir)
		writeErr(w, http.StatusInternalServerError, "gagal menutup berkas unggahan")
		return
	}
	sourceSHA := hex.EncodeToString(sum.Sum(nil))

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
		// Jejak kegagalan disimpan; video sengaja TIDAK dihapus supaya asesor
		// bisa memeriksa berkas yang membuat model gagal (mis. pose tidak
		// terdeteksi). Menghapusnya akan menghilangkan satu-satunya bukti.
		s.simpanGagal(jobID, hdr.Filename, sourceName, req, err.Error(), s.Provenance)
		writeInferErr(w, err)
		return
	}
	res.FileName = hdr.Filename

	// Nilai balik simpanJob berisi blok metadata (hash, versi, cap waktu).
	// Tanpa penugasan ulang, manifest di disk benar tetapi RESPONS tidak
	// memuatnya -- dan klien tidak punya hash untuk memverifikasi apa pun.
	if disimpan, err := s.simpanJob(jobID, sourceName, hdr.Filename, res, req,
		s.Provenance, sourceSHA, fileBytes); err != nil {
		// Job sudah selesai dihitung tetapi tidak bisa disimpan: itu kegagalan
		// yang harus terlihat, bukan hasil yang hilang diam-diam. Respons
		// tetap dikirim dengan peringatan supaya pengguna tahu hasilnya tidak
		// akan bisa diambil lagi setelah restart.
		log.Printf("job %s: GAGAL menyimpan hasil: %v", jobID, err)
		res.Warnings = append(res.Warnings,
			"hasil tidak tersimpan permanen: "+err.Error()+"; ambil sekarang, tidak akan tersedia setelah server restart")
	} else {
		res = disimpan
	}

	// Draft AI disimpan SEKALI per job, tepat setelah hasil tersimpan.
	// Berkas ini menjadi pembanding tetap bagi koreksi manual (T05): kalau
	// reviewer menggeser seluruh batas, movements model tetap bisa dibaca dari
	// `GET /jobs/{id}/ai-draft` dan tidak bergantung pada ingatan siapa pun.
	if res.Segmentation != nil {
		if err := s.simpanDraftAI(jobID, res.Segmentation, res.FPS, s.clipJob(jobID)); err != nil {
			log.Printf("job %s: draft AI tidak tersimpan: %v", jobID, err)
			res.Warnings = append(res.Warnings,
				"draft batas AI tidak tersimpan: koreksi manual tidak akan punya pembanding")
		}
	}

	writeJSON(w, http.StatusOK, res)
}

// handleGetJob membaca hasil dari DISK. Tidak ada jalur cepat ke memori:
// satu-satunya sumber kebenaran adalah direktori job, sehingga respons
// sesudah restart identik byte-per-byte dengan sebelum restart (kecuali blok
// metadata yang lebih lengkap -- itu memang tujuan T04).
func (s *Server) handleGetJob(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	if s.Store == nil {
		writeErr(w, http.StatusNotFound, "server dijalankan tanpa penyimpanan job")
		return
	}
	res, err := s.ambilJob(id)
	if err != nil {
		if errors.Is(err, jobstore.ErrBadID) {
			writeErr(w, http.StatusBadRequest, "job_id tidak sah (hanya hex)")
			return
		}
		if errors.Is(err, jobstore.ErrNotFound) {
			writeErr(w, http.StatusNotFound, "job tidak ada di penyimpanan: "+
				"periksa job_id, atau lihat GET /api/v1/jobs untuk daftar yang tersimpan")
			return
		}
		writeErr(w, http.StatusInternalServerError, "hasil job tersimpan tapi tidak terbaca: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleJobVideo(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	if s.Store == nil {
		writeErr(w, http.StatusNotFound, "server dijalankan tanpa penyimpanan job")
		return
	}
	m, err := s.Store.LoadManifest(id)
	if err != nil {
		if errors.Is(err, jobstore.ErrBadID) {
			writeErr(w, http.StatusBadRequest, "job_id tidak sah (hanya hex)")
			return
		}
		writeErr(w, http.StatusNotFound, "video job tidak ada di penyimpanan")
		return
	}
	p := s.Store.SourcePath(m)
	if _, serr := os.Stat(p); serr != nil {
		writeErr(w, http.StatusNotFound, "manifest ada tetapi berkas video hilang dari disk")
		return
	}
	serveVideo(w, r, p, "video/mp4")
}

// handleJobMovements menyajikan movements.json apa adanya. Terpisah dari
// /jobs/{id} karena asesor memeriksa batas gerakan, bukan seluruh hasil model.
func (s *Server) handleJobMovements(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	if s.Store == nil {
		writeErr(w, http.StatusNotFound, "server dijalankan tanpa penyimpanan job")
		return
	}
	raw, err := s.Store.LoadMovements(id)
	if err != nil {
		if errors.Is(err, jobstore.ErrBadID) {
			writeErr(w, http.StatusBadRequest, "job_id tidak sah (hanya hex)")
			return
		}
		writeErr(w, http.StatusNotFound,
			"movements.json tidak ada untuk job ini (segmentasi mungkin off)")
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	w.Write(raw)
}

// handleJobIntegrity menghitung ULANG sha256 video saat ini dan membandingkan
// dengan yang tercatat. Ini bukti yang diminta AC T04: satu byte berubah ->
// match=false. Hasil perhitungan juga dicatat di audit.jsonl supaya
// pemeriksaan itu sendiri punya jejak.
func (s *Server) handleJobIntegrity(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	if s.Store == nil {
		writeErr(w, http.StatusNotFound, "server dijalankan tanpa penyimpanan job")
		return
	}
	integ, err := s.Store.Verify(id)
	if err != nil {
		if errors.Is(err, jobstore.ErrBadID) {
			writeErr(w, http.StatusBadRequest, "job_id tidak sah (hanya hex)")
			return
		}
		writeErr(w, http.StatusNotFound, "job tidak ada di penyimpanan")
		return
	}
	detail := map[string]any{
		"match":         integ.Match,
		"actual_sha256": integ.ActualSHA256,
		"bytes_actual":  integ.BytesActual,
	}
	if integ.Error != "" {
		detail["error"] = integ.Error
	}
	s.audit(id, "integrity_checked", detail)
	// Pemeriksaan yang menemukan ketidakcocokan tetap 200: permintaannya
	// berhasil, jawabannya "hash tidak cocok". 4xx akan membuat UI
	// menampilkannya sebagai kegagalan sistem.
	writeJSON(w, http.StatusOK, integ)
}

// handleJobAudit mengembalikan seluruh jejak audit job.
func (s *Server) handleJobAudit(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	if s.Store == nil {
		writeErr(w, http.StatusNotFound, "server dijalankan tanpa penyimpanan job")
		return
	}
	if _, err := s.Store.LoadManifest(id); err != nil {
		if errors.Is(err, jobstore.ErrBadID) {
			writeErr(w, http.StatusBadRequest, "job_id tidak sah (hanya hex)")
			return
		}
		writeErr(w, http.StatusNotFound, "job tidak ada di penyimpanan")
		return
	}
	events, err := s.Store.AuditTrail(id)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "audit tidak terbaca: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"job_id": id, "events": events})
}

// handleListJobs mendaftar job yang tersimpan. Ini yang membuat klien bisa
// menemukan job lamanya setelah restart tanpa mengingat job_id dari memori.
func (s *Server) handleListJobs(w http.ResponseWriter, r *http.Request) {
	if s.Store == nil {
		writeJSON(w, http.StatusOK, map[string]any{"items": []any{}, "count": 0})
		return
	}
	items, err := s.Store.List()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "daftar job tidak terbaca: "+err.Error())
		return
	}
	if items == nil {
		items = []jobstore.Manifest{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"items": items, "count": len(items)})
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
