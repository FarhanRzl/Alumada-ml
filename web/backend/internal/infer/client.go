// Package infer adalah satu-satunya batas antara server web dan model.
//
// Semua lapisan di atasnya (api, media, frontend) hanya melihat tipe di paket
// ini. Mengganti mock dengan model PyTorch berarti mengganti implementasi
// Analyzer, bukan menyentuh handler atau komponen React.
package infer

import "context"

// AnalyzeRequest adalah satu permintaan analisis untuk satu file video.
type AnalyzeRequest struct {
	JobID     string   `json:"job_id"`
	VideoPath string   `json:"video_path"`
	Mode      string   `json:"mode"`    // "body" | "stick" | "both"
	SeqLen    int      `json:"seq_len"` // panjang sequence LSTM (default 48)
	Stride    int      `json:"stride"`  // langkah window (default 8)
	Labels    []string `json:"labels"`  // kosong = label dari artefak model

	// DeclaredSeries adalah seri yang DIDERKLARASIKAN pengguna ("seri1".."seri4").
	//
	// Tanpa field ini sistem hanya bisa bilang "paling mirip seri apa", bukan
	// "seri yang Anda deklarasikan ini cocok atau tidak". Nilainya ikut ke
	// sidecar hanya sebagai `--declared-series`; perbandingan tetap di Go
	// (lihat DeclarationMatch) supaya ambangnya satu definisi.
	DeclaredSeries string `json:"declared_series"`
	// AssessmentMode memilih keluaran: "classification" (default) atau
	// "technical_quality". Yang kedua ditolak selama rubrik belum disahkan.
	AssessmentMode string `json:"assessment_mode"`
	// SegmentationMode: "off" (default, kompatibel), "propose" (detektor
	// sinyal gerak, boundary_status proposed), atau "manual" (butuh
	// BatasPath, batas reviewer). Hanya "manual" dengan asesor manusia yang
	// menghasilkan boundary_status "verified".
	SegmentationMode string `json:"segmentation_mode"`
	// BatasPath adalah berkas batas reviewer (CSV/JSON) untuk mode manual.
	BatasPath string `json:"batas_path"`
}

// Quality adalah penilaian atas keyakinan satu segmen, dengan ambang eksplisit.
//
// Ambang sengaja kasar dan disebut di UI: model dengan LOOCV 0,66 tidak punya
// hak mengklaim presisi lebih halus dari tiga tingkat ini.
type Quality string

const (
	QualityOK     Quality = "ok"     // keyakinan >= 0.70
	QualityLow    Quality = "low"    // 0.40 <= keyakinan < 0.70
	QualityUnsure Quality = "unsure" // keyakinan < 0.40
)

// Segment adalah satu potongan waktu yang mendapat satu label.
type Segment struct {
	Start         float64            `json:"start"`
	End           float64            `json:"end"`
	Label         string             `json:"label"`
	LabelIndex    int                `json:"label_index"`
	Confidence    float64            `json:"confidence"`
	Quality       Quality            `json:"quality"`
	Probabilities map[string]float64 `json:"probabilities"`
	Agreement     float64            `json:"window_agreement"`
}

// Dominant adalah ringkasan seluruh video.
type Dominant struct {
	Label      string  `json:"label"`
	LabelIndex int     `json:"label_index"`
	Share      float64 `json:"share"`      // porsi durasi yang diberi label ini
	Confidence float64 `json:"confidence"` // rata-rata berbobot durasi
}

// ModelInfo menerangkan model yang sedang melayani. Frontend memakainya untuk
// menampilkan stempel DEMO selama Ready == false.
type ModelInfo struct {
	Name      string  `json:"name"`       // "mock_v1"
	Ready     bool    `json:"ready"`      // false = hasil tidak berasal dari model
	Source    string  `json:"source"`     // "mock" | "pytorch"
	TrainedOn string  `json:"trained_on"` // "12 klip, 2 kelas"
	LOOCVAcc  float64 `json:"loocv_acc"`
	Verdict   string  `json:"verdict"`
}

// DeclarationMatch membandingkan deklarasi pengguna dengan keluaran model.
//
// Blok terpisah, bukan disisipkan ke Dominant: `Dominant` menjawab "apa yang
// model lihat", blok ini menjawab "apakah yang Anda deklarasikan cocok".
// Menyatukannya membuat UI tidak bisa membedakan dua pertanyaan itu.
type DeclarationMatch struct {
	Declared       string  `json:"declared"`
	Predicted      string  `json:"predicted"`       // seri dengan durasi terbesar
	ShareDeclared  float64 `json:"share_declared"`  // porsi durasi gerakan berlabel deklarasi
	SharePredicted float64 `json:"share_predicted"` // porsi durasi gerakan berlabel `predicted`
	Match          bool    `json:"match"`           // predicted == declared
	// Status: "match" | "mismatch" | "ambiguous".
	//
	// "ambiguous" dipakai saat share(declared) >= ambang TETAPI seri dominan
	// berbeda. Kasus ini nyata: share dominan terukur 0.267-0.715 pada 16
	// klip model seri, jadi ada klip yang separuhnya satu seri dan separuhnya
	// seri lain. Menyebutnya match/mismatch saja akan menyembunyikan itu.
	Status    string  `json:"status"`
	Threshold float64 `json:"threshold"` // dibaca dari model_config.json
}

// JobResult adalah keluaran lengkap satu analisis.
type JobResult struct {
	JobID    string  `json:"job_id"`
	FileName string  `json:"file_name"`
	Duration float64 `json:"duration"`
	FPS      float64 `json:"fps"`
	Width    int     `json:"width"`
	Height   int     `json:"height"`
	Mode     string  `json:"mode"`
	// Geometri window yang BENAR-BENAR dipakai sidecar. Diteruskan ke UI supaya
	// hasil bisa diaudit: model 16 kelas dilatih dengan 128/16, dan window
	// 48/8 menghasilkan label salah tanpa error (lihat analyze.py).
	SeqLen      int               `json:"seq_len"`
	Stride      int               `json:"stride"`
	Dominant    Dominant          `json:"dominant"`
	Declaration *DeclarationMatch `json:"declaration,omitempty"`
	Segments    []Segment         `json:"segments"`
	// Segmentation hadir hanya bila analisis meminta movements. Nil berarti
	// pemanggil tidak meminta segmentasi, bukan "tidak ada gerakan".
	Segmentation *SegmentationBlock `json:"segmentation,omitempty"`
	// SegmentationStatus adalah status job tambahan (bukan HTTP error):
	// "segmentation_unverified" | "segmentation_failed" | "".
	SegmentationStatus string    `json:"segmentation_status,omitempty"`
	Classes            []string  `json:"classes"`
	Warnings           []string  `json:"warnings,omitempty"`
	Model              ModelInfo `json:"model"`
	IsDemo             bool      `json:"is_demo"`
	ElapsedMS          int64     `json:"elapsed_ms"`
}

// Analyzer adalah kontrak model. Implementasi saat ini: MockAnalyzer.
// Implementasi berikutnya: PyTorchAnalyzer (memanggil sidecar Python mpstick).
type Analyzer interface {
	Analyze(ctx context.Context, req AnalyzeRequest) (JobResult, error)
	Info() ModelInfo
}

// ErrorKind membedakan sebab kegagalan supaya handler bisa memilih kode HTTP
// tanpa membaca string pesan.
type ErrorKind string

const (
	ErrBadInput  ErrorKind = "bad_input"  // -> 400
	ErrNotUsable ErrorKind = "not_usable" // -> 422
	ErrNotReady  ErrorKind = "not_ready"  // -> 503
	ErrInternal  ErrorKind = "internal"   // -> 500
)

// Error membawa jenis kegagalan sekaligus pesan yang aman ditampilkan ke pengguna.
type Error struct {
	Kind    ErrorKind
	Message string
}

func (e *Error) Error() string { return e.Message }

// NewError membuat *Error dengan pesan untuk manusia, bukan traceback.
func NewError(kind ErrorKind, msg string) *Error {
	return &Error{Kind: kind, Message: msg}
}
