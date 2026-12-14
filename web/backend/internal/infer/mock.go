package infer

import (
	"context"
	"fmt"
	"hash/fnv"
	"math"
	"sort"
	"strings"
	"time"
)

// MockAnalyzer menghasilkan prediksi sintetis dengan pola gerakan stik yang
// masuk akal. Tujuannya bukan menipu: setiap hasil membawa IsDemo = true dan
// ModelInfo yang mengatakan dirinya mock. Yang diuji di sini adalah bentuk
// kontrak dan perilaku antarmuka terhadap hasil yang ragu, yakin, dan kabur.
//
// Untuk klip galeri yang punya hasil tersimpan, MockAnalyzer mengembalikan
// hasil itu apa adanya supaya galeri konsisten antar sesi (lihat samples).
type MockAnalyzer struct {
	Meta ModelInfo
	// SavedByFileName memuat hasil tersimpan untuk klip galeri, dikunci
	// dengan nama file dasar (mis. "series_01.mp4").
	SavedByFileName map[string]JobResult
}

func NewMock() *MockAnalyzer {
	return &MockAnalyzer{
		Meta: ModelInfo{
			Name:      "mock_v1",
			Ready:     false,
			Source:    "mock",
			TrainedOn: "12 klip, 2 kelas",
			LOOCVAcc:  0.6563,
			Verdict:   "TIDAK BERMAKNA: mean 0.66 dekat tebakan acak",
		},
	}
}

func (m *MockAnalyzer) Info() ModelInfo { return m.Meta }

// ProbeVideo disuntikkan dari main agar paket infer tidak mengimpor media.
var ProbeVideo func(path string) (dur, fps float64, w, h int, err error)

func (m *MockAnalyzer) Analyze(ctx context.Context, req AnalyzeRequest) (JobResult, error) {
	start := time.Now()

	if req.VideoPath == "" {
		return JobResult{}, NewError(ErrBadInput, "path video kosong")
	}
	base := fileName(req.VideoPath)
	// Hasil tersimpan diperiksa SEBELUM probe: klip galeri tidak perlu dibaca
	// ulang, dan probe yang gagal tidak boleh menggagalkan klip yang hasilnya
	// sudah ada.
	if saved, ok := m.SavedByFileName[base]; ok {
		out := saved
		out.JobID = req.JobID
		out.FileName = base
		out.Model = m.Meta
		out.IsDemo = true
		out.ElapsedMS = time.Since(start).Milliseconds()
		if len(out.Warnings) == 0 {
			out.Warnings = []string{
				"hasil ini DUMMY: model belum tersambung. Angka di layar adalah pola contoh, bukan prediksi model."}
		}
		return out, nil
	}
	if ProbeVideo == nil {
		return JobResult{}, NewError(ErrInternal, "probe video belum disiapkan di server")
	}
	dur, fps, w, h, err := ProbeVideo(req.VideoPath)
	if err != nil {
		return JobResult{}, NewError(ErrNotUsable, err.Error())
	}

	if dur <= 0 {
		return JobResult{}, NewError(ErrNotUsable, "durasi video tidak terbaca — file mungkin rusak")
	}
	if dur < MinWindowSeconds {
		return JobResult{}, NewError(ErrNotUsable,
			fmt.Sprintf("video hanya %.1f s; lebih pendek dari satu window (%.0f s) sehingga tidak ada yang bisa diklasifikasi", dur, MinWindowSeconds))
	}

	mode := NormalizeMode(req.Mode)
	seqLen := req.SeqLen
	if seqLen <= 0 {
		seqLen = 48
	}
	stride := req.Stride
	if stride <= 0 {
		stride = 8
	}

	classes, probs := synthesize(base, dur, mode)
	segs := toSegments(classes, probs, dur, seqLen, stride)
	dom := dominant(segs, dur)

	var warn []string
	if dur < 10 {
		warn = append(warn, "video pendek (< 10 s): hanya sedikit window, hasil tidak stabil")
	}
	warn = append(warn,
		"hasil ini DUMMY: model belum tersambung. Angka di layar adalah pola contoh, bukan prediksi model.")

	return JobResult{
		JobID:     req.JobID,
		FileName:  base,
		Duration:  dur,
		FPS:       fps,
		Width:     w,
		Height:    h,
		Mode:      mode,
		Dominant:  dom,
		Segments:  segs,
		Classes:   classes,
		Warnings:  warn,
		Model:     m.Meta,
		IsDemo:    true,
		ElapsedMS: time.Since(start).Milliseconds(),
	}, nil
}

// MinWindowSeconds adalah durasi minimum yang mengandung minimal satu window
// LSTM penuh pada 30 fps dengan seq_len 48.
const MinWindowSeconds = 4.0

func NormalizeMode(m string) string {
	switch strings.ToLower(strings.TrimSpace(m)) {
	case "stick":
		return "stick"
	case "both":
		return "both"
	default:
		return "body"
	}
}

func fileName(path string) string {
	if i := strings.LastIndexByte(path, '/'); i >= 0 {
		return path[i+1:]
	}
	return path
}

// synthesize membuat matriks probabilitas per detik dengan pola latihan stik:
// fase aktif dan fase jeda, dengan transisi yang sengaja kabur.
//
// Kenapa per detik, bukan per window: antarmuka butuh segmen dengan batas waktu
// yang bisa disejajarkan ke pemutar video. Window LSTM tetap diperhitungkan
// untuk `window_agreement` karena angka itu yang nanti dipakai model asli.
func synthesize(seed string, dur float64, mode string) ([]string, [][]float64) {
	classes := []string{"dribble", "rest"}
	switch mode {
	case "stick":
		classes = []string{"stick_dribble", "stick_hold"}
	case "both":
		classes = []string{"dribble", "rest"}
	}

	h := fnv.New64a()
	_, _ = h.Write([]byte(seed))
	rnd := newLCG(h.Sum64())

	// Fase: 3-6 detik, bergantian, dimulai dari fase aktif (index 0).
	var phaseOf []int
	t := 0.0
	active := true
	for t < dur {
		length := 3 + rnd.intn(4) // 3..6 detik
		for i := 0; i < length && int(t)+i < int(math.Ceil(dur)); i++ {
			phaseOf = append(phaseOf, boolInt(active))
		}
		t += float64(length)
		active = !active
	}

	n := int(math.Ceil(dur))
	out := make([][]float64, n)
	for sec := 0; sec < n; sec++ {
		idx := sec
		if idx >= len(phaseOf) {
			idx = len(phaseOf) - 1
		}
		if idx < 0 {
			idx = 0
		}
		main := phaseOf[idx]
		conf := 0.62 + rnd.float()*0.33 // 0.62..0.95
		// Detik pertama dan terakhir tiap fase adalah transisi: model asli
		// juga ragu di sana, jadi mock dibuat ragu di sana.
		if isEdge(sec, phaseOf) {
			conf = 0.33 + rnd.float()*0.22 // 0.33..0.55
		}
		row := make([]float64, len(classes))
		row[main] = conf
		if len(classes) > 1 {
			rest := 1 - conf
			for i := range row {
				if i != main {
					row[i] = rest / float64(len(classes)-1)
				}
			}
		}
		out[sec] = row
	}
	return classes, out
}

func isEdge(sec int, phaseOf []int) bool {
	if sec <= 0 || sec >= len(phaseOf) {
		return true
	}
	return phaseOf[sec] != phaseOf[sec-1] || (sec+1 < len(phaseOf) && phaseOf[sec+1] != phaseOf[sec])
}

// toSegments mengubah matriks per detik menjadi segmen yang digabung selama
// label argmax-nya sama, lalu menghitung keyakinan rata-rata per segmen.
func toSegments(classes []string, probs [][]float64, dur float64, seqLen, stride int) []Segment {
	if len(probs) == 0 {
		return nil
	}
	argmax := func(row []float64) int {
		best := 0
		for i := 1; i < len(row); i++ {
			if row[i] > row[best] {
				best = i
			}
		}
		return best
	}

	var segs []Segment
	cur := Segment{
		Start:         0,
		LabelIndex:    argmax(probs[0]),
		Probabilities: map[string]float64{},
	}
	var confSum float64
	var confN int

	closeSeg := func(end float64) {
		if confN == 0 {
			return
		}
		cur.End = end
		if cur.End > dur {
			cur.End = dur
		}
		cur.Label = classes[cur.LabelIndex]
		cur.Confidence = round4(confSum / float64(confN))
		cur.Quality = qualityOf(cur.Confidence)
		segs = append(segs, cur)
	}

	for sec, row := range probs {
		idx := argmax(row)
		if idx != cur.LabelIndex {
			closeSeg(float64(sec))
			cur = Segment{
				Start:         float64(sec),
				LabelIndex:    idx,
				Probabilities: map[string]float64{},
			}
			confSum, confN = 0, 0
		}
		confSum += row[idx]
		confN++
		for i, c := range classes {
			if i < len(row) {
				cur.Probabilities[c] = round4(row[i])
			}
		}
	}
	closeSeg(dur)

	for i := range segs {
		mid := (segs[i].Start + segs[i].End) / 2
		segs[i].Agreement = round4(windowAgreement(probs, mid, seqLen, stride))
	}
	return segs
}

// windowAgreement memperkirakan porsi window LSTM di sekitar `at` yang sepakat
// dengan label mayoritas. Dipakai UI untuk menunjukkan segmen yang window-nya
// saling bertentangan walau rata-ratanya yakin.
func windowAgreement(probs [][]float64, at float64, seqLen, stride int) float64 {
	spanSec := float64(seqLen) / 30.0 // asumsi 30 fps untuk mock
	stepSec := float64(stride) / 30.0
	if stepSec <= 0 || spanSec <= 0 {
		return 1
	}
	var votes []int
	for s := at - spanSec/2; s <= at+spanSec/2; s += stepSec {
		sec := int(math.Round(s))
		if sec < 0 || sec >= len(probs) {
			continue
		}
		best := 0
		for i := 1; i < len(probs[sec]); i++ {
			if probs[sec][i] > probs[sec][best] {
				best = i
			}
		}
		votes = append(votes, best)
	}
	if len(votes) == 0 {
		return 1
	}
	counts := map[int]int{}
	for _, v := range votes {
		counts[v]++
	}
	top := 0
	for _, c := range counts {
		if c > top {
			top = c
		}
	}
	return float64(top) / float64(len(votes))
}

func dominant(segs []Segment, dur float64) Dominant {
	if len(segs) == 0 || dur <= 0 {
		return Dominant{}
	}
	share := map[int]float64{}
	confW := map[int]float64{}
	names := map[int]string{}
	for _, s := range segs {
		d := s.End - s.Start
		share[s.LabelIndex] += d
		confW[s.LabelIndex] += d * s.Confidence
		names[s.LabelIndex] = s.Label
	}
	keys := make([]int, 0, len(share))
	for k := range share {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	best := keys[0]
	for _, k := range keys {
		if share[k] > share[best] {
			best = k
		}
	}
	return Dominant{
		Label:      names[best],
		LabelIndex: best,
		Share:      round4(share[best] / dur),
		Confidence: round4(confW[best] / share[best]),
	}
}

func qualityOf(c float64) Quality {
	switch {
	case c >= 0.70:
		return QualityOK
	case c >= 0.40:
		return QualityLow
	default:
		return QualityUnsure
	}
}

func round4(v float64) float64 { return math.Round(v*10000) / 10000 }

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// lcg adalah PRNG kecil yang deterministik terhadap seed, supaya file yang sama
// selalu menghasilkan prediksi yang sama (galeri harus konsisten antar sesi).
type lcg struct{ state uint64 }

func newLCG(seed uint64) *lcg {
	if seed == 0 {
		seed = 0x2545F4914F6CDD1D
	}
	return &lcg{state: seed}
}

func (l *lcg) next() uint64 {
	l.state ^= l.state << 13
	l.state ^= l.state >> 7
	l.state ^= l.state << 17
	return l.state
}

func (l *lcg) float() float64 {
	return float64(l.next()%1_000_000) / 1_000_000.0
}

func (l *lcg) intn(n int) int {
	if n <= 0 {
		return 0
	}
	return int(l.next() % uint64(n))
}
