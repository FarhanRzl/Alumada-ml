package infer

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// stubPython menulis skrip Python tiruan yang meniru kontrak analyze.py tanpa
// butuh torch/mediapipe. Tujuannya menguji TERJEMAHAN (JSON sidecar -> JobResult),
// bukan modelnya. Kalau tes ini butuh GPU atau torch, ia tidak akan pernah
// dijalankan orang lain.
func stubPython(t *testing.T, body string) (python, script string) {
	t.Helper()
	dir := t.TempDir()
	python = filepath.Join(dir, "fake-python")
	// -c dipakai NewPyTorch untuk probe impor; apa pun yang lain menjalankan skrip.
	sh := "#!/bin/sh\n" +
		"case \"$1\" in\n" +
		"  -c) echo '2.0.0'; exit 0;;\n" +
		"esac\n" +
		"exec python3 \"$@\"\n"
	if err := os.WriteFile(python, []byte(sh), 0o755); err != nil {
		t.Fatal(err)
	}
	script = filepath.Join(dir, "analyze.py")
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(dir, "m.pt")
	if err := os.WriteFile(model, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	return python, script
}

func newStubAnalyzer(t *testing.T, body string) (*PyTorchAnalyzer, string) {
	t.Helper()
	python, script := stubPython(t, body)
	model := filepath.Join(filepath.Dir(script), "m.pt")
	a, err := NewPyTorch(script, model, python, 30*time.Second)
	if err != nil {
		t.Fatalf("NewPyTorch: %v", err)
	}
	if !a.Info().Ready {
		t.Fatal("harusnya Ready=true setelah probe lolos")
	}
	video := filepath.Join(filepath.Dir(script), "v.mp4")
	if err := os.WriteFile(video, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	return a, video
}

const okJSON = `{
 "duration": 12.5, "fps": 30.0, "width": 720, "height": 1280, "mode": "body",
 "seq_len": 128, "stride": 16, "n_classes": 4,
 "classes": ["seri1","seri2","seri3","seri4"],
 "dominant": {"label":"seri2","label_index":1,"share":0.64,"confidence":0.81},
 "segments": [
   {"start":0.0,"end":5.0,"label":"seri2","label_index":1,"confidence":0.92,
    "probabilities":{"seri1":0.03,"seri2":0.92,"seri3":0.04,"seri4":0.01},
    "window_agreement":0.98},
   {"start":5.0,"end":12.5,"label":"seri2","label_index":1,"confidence":0.55,
    "probabilities":{"seri1":0.2,"seri2":0.55,"seri3":0.2,"seri4":0.05},
    "window_agreement":0.71}
 ],
 "frames": 375, "frames_with_pose": 375, "n_windows": 42,
 "frame_agreement": 0.93, "elapsed_ms": 4321
}`

func TestPyTorchAnalyzeTranslatesJSON(t *testing.T) {
	a, video := newStubAnalyzer(t, "print(r'''"+okJSON+"''')\n")

	got, err := a.Analyze(context.Background(), AnalyzeRequest{JobID: "j1", VideoPath: video})
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if got.JobID != "j1" || got.Duration != 12.5 || got.FPS != 30 {
		t.Fatalf("field dasar salah: %+v", got)
	}
	if len(got.Classes) != 4 || got.Classes[0] != "seri1" {
		t.Fatalf("classes: %v", got.Classes)
	}
	if got.Dominant.Label != "seri2" || got.Dominant.Share != 0.64 {
		t.Fatalf("dominant: %+v", got.Dominant)
	}
	// Geometri window harus diteruskan, bukan dibuang: UI memakainya untuk
	// menjelaskan panjang potongan, dan geometri yang salah dulu menghasilkan
	// label salah tanpa error.
	if got.SeqLen != 128 || got.Stride != 16 {
		t.Fatalf("seq_len/stride = %d/%d, mau 128/16", got.SeqLen, got.Stride)
	}
	if len(got.Segments) != 2 {
		t.Fatalf("segmen: %d", len(got.Segments))
	}
	// Ambang kualitas diputuskan di Go, bukan di sidecar.
	if got.Segments[0].Quality != QualityOK {
		t.Errorf("conf 0.92 harus ok, dapat %q", got.Segments[0].Quality)
	}
	if got.Segments[1].Quality != QualityLow {
		t.Errorf("conf 0.55 harus low, dapat %q", got.Segments[1].Quality)
	}
	if got.Segments[1].Agreement != 0.71 {
		t.Errorf("agreement tidak terbaca: %v", got.Segments[1].Agreement)
	}
	if got.IsDemo {
		t.Error("source pytorch tidak boleh dicap demo")
	}
	if got.Model.Ready != true || got.Model.Source != "pytorch" {
		t.Errorf("model info: %+v", got.Model)
	}
	if len(got.Warnings) != 0 {
		t.Errorf("pose 100%%: tidak boleh ada peringatan, dapat %v", got.Warnings)
	}
}

func TestPyTorchWarnsOnLowPoseCoverage(t *testing.T) {
	body := strings.Replace(okJSON, `"frames_with_pose": 375`, `"frames_with_pose": 200`, 1)
	a, video := newStubAnalyzer(t, "print(r'''"+body+"''')\n")
	got, err := a.Analyze(context.Background(), AnalyzeRequest{JobID: "j", VideoPath: video})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Warnings) == 0 {
		t.Fatal("pose 53% harus memunculkan peringatan")
	}
	if !strings.Contains(got.Warnings[0], "200/375") {
		t.Errorf("peringatan harus menyebut angka nyata: %q", got.Warnings[0])
	}
}

// Sidecar lama tidak mengirim seq_len/stride. Go TIDAK boleh mengisi angka
// bawaan: hasil akan menampilkan geometri yang tidak dipakai model, dan window
// yang salah itulah yang dulu menghasilkan prediksi salah tanpa error.
func TestPyTorchWarnsOnMissingWindowGeometry(t *testing.T) {
	body := strings.Replace(okJSON, `"seq_len": 128, "stride": 16, `, ``, 1)
	a, video := newStubAnalyzer(t, "print(r'''"+body+"''')\n")
	got, err := a.Analyze(context.Background(), AnalyzeRequest{JobID: "j", VideoPath: video})
	if err != nil {
		t.Fatal(err)
	}
	if got.SeqLen != 0 || got.Stride != 0 {
		t.Fatalf("geometri tidak dilaporkan sidecar harus tetap 0, dapat %d/%d", got.SeqLen, got.Stride)
	}
	if len(got.Warnings) == 0 || !strings.Contains(got.Warnings[0], "seq_len") {
		t.Fatalf("harus ada peringatan geometri, dapat %v", got.Warnings)
	}
}

func TestPyTorchAllUnsureWarning(t *testing.T) {
	body := strings.ReplaceAll(okJSON, `"confidence":0.92`, `"confidence":0.21`)
	body = strings.ReplaceAll(body, `"confidence":0.55`, `"confidence":0.12`)
	a, video := newStubAnalyzer(t, "print(r'''"+body+"''')\n")
	got, err := a.Analyze(context.Background(), AnalyzeRequest{JobID: "j", VideoPath: video})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, w := range got.Warnings {
		if strings.Contains(w, "keyakinan rendah") {
			found = true
		}
	}
	if !found {
		t.Errorf("semua unsure harus memberi peringatan, dapat %v", got.Warnings)
	}
}

func TestPyTorchMapsErrorKinds(t *testing.T) {
	cases := []struct {
		kind string
		want ErrorKind
	}{
		{`{"error":{"kind":"bad_input","message":"berkas hilang"}}`, ErrBadInput},
		{`{"error":{"kind":"not_ready","message":"model tidak ada"}}`, ErrNotReady},
		{`{"error":{"kind":"not_usable","message":"pose tidak terdeteksi"}}`, ErrNotUsable},
	}
	for _, c := range cases {
		a, video := newStubAnalyzer(t, "print(r'''"+c.kind+"''')\n")
		_, err := a.Analyze(context.Background(), AnalyzeRequest{JobID: "j", VideoPath: video})
		var ie *Error
		if !asError(err, &ie) || ie.Kind != c.want {
			t.Fatalf("%s: dapat %v", c.kind, err)
		}
		if ie.Message == "" {
			t.Errorf("%s: pesan kosong", c.kind)
		}
	}
}

func TestPyTorchRejectsNonJSONStdout(t *testing.T) {
	// Regresi untuk bug nyata: mediapipe mencetak progres ke stdout, JSON rusak.
	a, video := newStubAnalyzer(t, "print('  [upload] 300 frame')\nprint('{}')\n")
	_, err := a.Analyze(context.Background(), AnalyzeRequest{JobID: "j", VideoPath: video})
	if err == nil {
		t.Fatal("keluaran non-JSON harus gagal")
	}
	if !strings.Contains(err.Error(), "bukan JSON") {
		t.Errorf("pesan harus menunjuk penyebabnya: %v", err)
	}
}

func TestPyTorchNoSegments(t *testing.T) {
	body := strings.Replace(okJSON, `"segments": [
   {"start":0.0,"end":5.0,"label":"seri2","label_index":1,"confidence":0.92,
    "probabilities":{"seri1":0.03,"seri2":0.92,"seri3":0.04,"seri4":0.01},
    "window_agreement":0.98},
   {"start":5.0,"end":12.5,"label":"seri2","label_index":1,"confidence":0.55,
    "probabilities":{"seri1":0.2,"seri2":0.55,"seri3":0.2,"seri4":0.05},
    "window_agreement":0.71}
 ]`, `"segments": []`, 1)
	a, video := newStubAnalyzer(t, "print(r'''"+body+"''')\n")
	_, err := a.Analyze(context.Background(), AnalyzeRequest{JobID: "j", VideoPath: video})
	var ie *Error
	if !asError(err, &ie) || ie.Kind != ErrNotUsable {
		t.Fatalf("segmen kosong harus not_usable, dapat %v", err)
	}
}

func TestNewPyTorchNotReadyWhenArtifactMissing(t *testing.T) {
	python, script := stubPython(t, "print('{}')\n")
	a, err := NewPyTorch(script, filepath.Join(filepath.Dir(script), "tidak-ada.pt"),
		python, 10*time.Second)
	if err == nil {
		t.Fatal("artefak hilang harus mengembalikan galat")
	}
	if a.Info().Ready {
		t.Fatal("Ready harus false supaya UI menampilkan DEMO")
	}
	// Analyze pada analyzer yang tidak siap: 503, bukan panic.
	if _, aerr := a.Analyze(context.Background(), AnalyzeRequest{VideoPath: "x"}); aerr == nil {
		t.Fatal("Analyze harus menolak saat not ready")
	}
}

// asError memakai errors.As tanpa mengimpornya di setiap tes.
func asError(err error, target **Error) bool {
	for err != nil {
		if e, ok := err.(*Error); ok {
			*target = e
			return true
		}
		u, ok := err.(interface{ Unwrap() error })
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}