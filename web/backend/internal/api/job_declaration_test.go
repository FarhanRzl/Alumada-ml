package api

import (
	"bytes"
	"context"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/FarhanRzl/alumada-web/internal/infer"
)

// analyzerRekam mencatat permintaan yang sampai ke analyzer, supaya uji bisa
// membuktikan field baru benar-benar diteruskan -- bukan hanya diterima handler
// lalu dibuang.
type analyzerRekam struct {
	req   *infer.AnalyzeRequest
	hasil infer.JobResult
}

func (a *analyzerRekam) Analyze(_ context.Context, req infer.AnalyzeRequest) (infer.JobResult, error) {
	a.req = &req
	r := a.hasil
	r.JobID = req.JobID
	if req.DeclaredSeries != "" {
		r.Declaration = infer.BandingkanDeklarasi(r, req.DeclaredSeries, 0.40)
	}
	return r, nil
}

func (a *analyzerRekam) Info() infer.ModelInfo {
	return infer.ModelInfo{Name: "uji", Source: "mock", Ready: true}
}

func jobBaru(t *testing.T, fields map[string]string) (*httptest.ResponseRecorder, *analyzerRekam) {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	// Berkas kecil: handler memeriksa ekstensi, bukan isi video.
	fw, err := mw.CreateFormFile("file", "klip.mp4")
	if err != nil {
		t.Fatal(err)
	}
	fw.Write([]byte("\x00\x00\x00\x18ftypmp42"))
	for k, v := range fields {
		mw.WriteField(k, v)
	}
	mw.Close()

	rec := &analyzerRekam{hasil: infer.JobResult{
		Dominant: infer.Dominant{Label: "seri1", Share: 0.7},
		Segments: []infer.Segment{
			{Start: 0, End: 7, Label: "seri1"},
			{Start: 7, End: 10, Label: "seri2"},
		},
		Classes: []string{"seri1", "seri2", "seri3", "seri4"},
	}}
	srv, err := New(rec, nil, t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/v1/jobs", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	w := httptest.NewRecorder()
	srv.Routes().ServeHTTP(w, req)
	return w, rec
}

func pesanError(t *testing.T, w *httptest.ResponseRecorder) string {
	t.Helper()
	var body struct {
		Error string `json:"error"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatalf("respons bukan JSON: %s", w.Body.String())
	}
	return body.Error
}

func TestJobTanpaDeklarasiDitolak400(t *testing.T) {
	w, rec := jobBaru(t, map[string]string{})
	if w.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, mau 400 (body: %s)", w.Code, w.Body.String())
	}
	msg := pesanError(t, w)
	if !strings.Contains(msg, "declared_series") {
		t.Fatalf("pesan tidak menyebut field yang hilang: %q", msg)
	}
	// Yang penting: analyzer TIDAK dipanggil. Kalau dipanggil, model sudah
	// bekerja untuk permintaan yang pasti ditolak.
	if rec.req != nil {
		t.Fatal("analyzer dipanggil padahal deklarasi kosong")
	}
}

func TestJobDeklarasiTidakDikenalDitolak400(t *testing.T) {
	w, rec := jobBaru(t, map[string]string{"declared_series": "seri9"})
	if w.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, mau 400", w.Code)
	}
	msg := pesanError(t, w)
	if !strings.Contains(msg, "seri1") {
		t.Fatalf("pesan tidak menyebut nilai yang sah: %q", msg)
	}
	if rec.req != nil {
		t.Fatal("analyzer dipanggil untuk deklarasi tidak sah")
	}
}

// Penilaian teknik DITERUSKAN ke analyzer, bukan ditolak di handler.
//
// Test lama menuntut 422 "rubrik masih DRAF". Alasan itu salah alamat: status
// rubrik adalah sifat rubrik, bukan sifat permintaan. Yang harus diuji adalah
// bahwa permintaan diteruskan (supaya engine bisa menjawab dengan alasan yang
// bisa ditindaklanjuti) dan bahwa penolakan rubrik tetap terjadi -- diuji di
// TestPenilaianRubrikDrafDitolak di sisi engine.
func TestJobTechnicalQualityDiteruskan(t *testing.T) {
	w, rec := jobBaru(t, map[string]string{
		"declared_series": "seri1",
		"assessment_mode": "technical_quality",
	})
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, mau 200 (body: %s)", w.Code, w.Body.String())
	}
	if rec.req == nil {
		t.Fatal("analyzer tidak dipanggil untuk assessment_mode=technical_quality")
	}
	if rec.req.AssessmentMode != "technical_quality" {
		t.Fatalf("AssessmentMode = %q, mau technical_quality", rec.req.AssessmentMode)
	}
}

func TestJobAssessmentModeTidakDikenalDitolak400(t *testing.T) {
	w, _ := jobBaru(t, map[string]string{
		"declared_series": "seri1",
		"assessment_mode": "skor_sakti",
	})
	if w.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, mau 400", w.Code)
	}
}

func TestJobMeneruskanDeklarasi(t *testing.T) {
	w, rec := jobBaru(t, map[string]string{"declared_series": "seri2"})
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, mau 200 (body: %s)", w.Code, w.Body.String())
	}
	if rec.req == nil {
		t.Fatal("analyzer tidak dipanggil")
	}
	if rec.req.DeclaredSeries != "seri2" {
		t.Fatalf("DeclaredSeries = %q, mau seri2", rec.req.DeclaredSeries)
	}
	if rec.req.AssessmentMode != "classification" {
		t.Fatalf("AssessmentMode bawaan = %q, mau classification",
			rec.req.AssessmentMode)
	}

	var res struct {
		Declaration *infer.DeclarationMatch `json:"declaration"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res.Declaration == nil {
		t.Fatal("respons tanpa blok declaration padahal deklarasi dikirim")
	}
	// Dominan seri1, dideklarasikan seri2 -> mismatch, tapi pesan wagib
	// menyebut angka share-nya supaya pengguna tahu seberapa jauh.
	if res.Declaration.Status != "mismatch" {
		t.Fatalf("status = %q, mau mismatch", res.Declaration.Status)
	}
	if res.Declaration.Threshold != 0.40 {
		t.Fatalf("threshold = %v, mau 0.40 dari model_config", res.Declaration.Threshold)
	}
}

// Berkas tidak boleh tersimpan kalau validasi gagal: folder unggahan berisi
// berkas yatim untuk setiap permintaan salah, dan itu tidak pernah dibersihkan.
func TestJobDitolakTanpaMenyimpanBerkas(t *testing.T) {
	dir := t.TempDir()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, _ := mw.CreateFormFile("file", "klip.mp4")
	fw.Write([]byte("\x00\x00\x00\x18ftypmp42"))
	mw.WriteField("declared_series", "bukan_seri")
	mw.Close()

	rec := &analyzerRekam{}
	srv, err := New(rec, nil, dir, "")
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/v1/jobs", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	w := httptest.NewRecorder()
	srv.Routes().ServeHTTP(w, req)

	if w.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, mau 400", w.Code)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if e.Name() == "uploads" {
			sub, _ := os.ReadDir(dir + "/uploads")
			if len(sub) > 0 {
				t.Fatalf("folder uploads berisi %d entri setelah penolakan", len(sub))
			}
		}
	}
}
