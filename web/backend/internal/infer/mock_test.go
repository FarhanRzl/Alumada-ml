package infer

import (
	"context"
	"testing"
)

// ujiSynth memastikan mock menghasilkan struktur yang bisa dijalankan UI:
// segmen menutup seluruh durasi tanpa celah, probabilitas berjumlah 1, dan
// hasil deterministik terhadap nama file (syarat konsistensi galeri).
func TestSynthesizeStructure(t *testing.T) {
	for _, dur := range []float64{4.2, 10, 24, 61.5} {
		classes, probs := synthesize("series_01.mp4", dur, "body")
		if len(classes) != 2 {
			t.Fatalf("kelas = %d, mau 2", len(classes))
		}
		if len(probs) != int(dur+0.999) {
			t.Fatalf("durasi %v: baris prob = %d", dur, len(probs))
		}
		var prevLabel = -1
		for i, row := range probs {
			sum := 0.0
			for _, v := range row {
				sum += v
			}
			if diff(sum, 1.0) > 1e-6 {
				t.Fatalf("detik %d: jumlah prob = %v, mau 1", i, sum)
			}
			am := argmaxOf(row)
			if am != prevLabel {
				// pergantian label harus dibiarkan: itulah yang menghasilkan segmen
				prevLabel = am
			}
		}
	}
}

func TestDeterministic(t *testing.T) {
	a1, p1 := synthesize("series_03.mp4", 30, "body")
	a2, p2 := synthesize("series_03.mp4", 30, "body")
	for i := range p1 {
		for j := range p1[i] {
			if a1[0] != a2[0] || p1[i][j] != p2[i][j] {
				t.Fatalf("hasil tidak deterministik pada detik %d", i)
			}
		}
	}
}

func TestToSegmentsCoversDuration(t *testing.T) {
	dur := 24.0
	classes, probs := synthesize("series_01.mp4", dur, "body")
	segs := toSegments(classes, probs, dur, 48, 8)
	if len(segs) == 0 {
		t.Fatal("tidak ada segmen")
	}
	if segs[0].Start != 0 {
		t.Fatalf("segmen pertama mulai di %v, mau 0", segs[0].Start)
	}
	last := segs[len(segs)-1]
	if diff(last.End, dur) > 1e-6 {
		t.Fatalf("segmen terakhir berakhir di %v, mau %v", last.End, dur)
	}
	for i := 1; i < len(segs); i++ {
		if diff(segs[i-1].End, segs[i].Start) > 1e-6 {
			t.Fatalf("celah antara segmen %d dan %d: %v -> %v",
				i-1, i, segs[i-1].End, segs[i].Start)
		}
	}
	for i, s := range segs {
		if s.Confidence < 0 || s.Confidence > 1 {
			t.Fatalf("segmen %d: confidence %v di luar [0,1]", i, s.Confidence)
		}
		sum := 0.0
		for _, v := range s.Probabilities {
			sum += v
		}
		if diff(sum, 1.0) > 1e-6 {
			t.Fatalf("segmen %d: probabilitas berjumlah %v", i, sum)
		}
		if s.Quality == "" {
			t.Fatalf("segmen %d tanpa quality", i)
		}
	}
}

func TestAnalyzeRejectsShortVideo(t *testing.T) {
	old := ProbeVideo
	defer func() { ProbeVideo = old }()
	ProbeVideo = func(string) (float64, float64, int, int, error) {
		return 1.5, 30, 640, 360, nil
	}
	m := NewMock()
	_, err := m.Analyze(context.Background(), AnalyzeRequest{VideoPath: "/tmp/x.mp4", JobID: "j1"})
	if err == nil {
		t.Fatal("video 1.5 s harus ditolak")
	}
	e, ok := err.(*Error)
	if !ok || e.Kind != ErrNotUsable {
		t.Fatalf("jenis galat = %+v, mau not_usable", err)
	}
}

func TestAnalyzeHappyPath(t *testing.T) {
	old := ProbeVideo
	defer func() { ProbeVideo = old }()
	ProbeVideo = func(string) (float64, float64, int, int, error) {
		return 24, 30, 640, 360, nil
	}
	m := NewMock()
	res, err := m.Analyze(context.Background(), AnalyzeRequest{
		VideoPath: "/tmp/apa.mp4", JobID: "j2", Mode: "body",
	})
	if err != nil {
		t.Fatalf("analyze: %v", err)
	}
	if !res.IsDemo {
		t.Fatal("hasil mock wajib IsDemo")
	}
	if res.Model.Name != "mock_v1" || res.Model.Ready {
		t.Fatalf("model info salah: %+v", res.Model)
	}
	if len(res.Segments) < 2 {
		t.Fatalf("segmen = %d, mau >= 2 supaya timeline ada isi", len(res.Segments))
	}
	if res.Duration != 24 {
		t.Fatalf("durasi = %v", res.Duration)
	}
	if res.Dominant.Label == "" {
		t.Fatal("dominant tanpa label")
	}
	if len(res.Warnings) == 0 {
		t.Fatal("mock wajib membawa peringatan demo")
	}
}

func TestSavedResultWins(t *testing.T) {
	old := ProbeVideo
	defer func() { ProbeVideo = old }()
	ProbeVideo = func(string) (float64, float64, int, int, error) {
		t.Fatal("probe tidak boleh dipanggil kalau hasil tersimpan ada")
		return 0, 0, 0, 0, nil
	}
	m := NewMock()
	m.SavedByFileName = map[string]JobResult{
		"series_01.mp4": {Duration: 24, Dominant: Dominant{Label: "dribble", Share: 0.8}},
	}
	res, err := m.Analyze(context.Background(), AnalyzeRequest{VideoPath: "/x/series_01.mp4", JobID: "j3"})
	if err != nil {
		t.Fatalf("analyze: %v", err)
	}
	if res.Dominant.Label != "dribble" {
		t.Fatalf("dominant = %+v", res.Dominant)
	}
	if !res.IsDemo {
		t.Fatal("hasil tersimpan tetap ditandai demo")
	}
}

func diff(a, b float64) float64 {
	if a > b {
		return a - b
	}
	return b - a
}

func argmaxOf(row []float64) int {
	best := 0
	for i := 1; i < len(row); i++ {
		if row[i] > row[best] {
			best = i
		}
	}
	return best
}
