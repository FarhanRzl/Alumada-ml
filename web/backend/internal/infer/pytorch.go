// Implementasi Analyzer yang memanggil sidecar Python (`web/sidecar/analyze.py`).
//
// KENAPA SUBPROSES, BUKAN HTTP LOKAL (PRD §W6 menulis "HTTP lokal"):
// server HTTP lokal menambah port yang bisa bentrok, proses yatim setelah
// server Go mati, dan model yang tetap mengisi memori di antara job. Untuk satu
// permintaan per unggahan, `os/exec` memberi isolasi yang sama tanpa ketiganya.
// Biayanya muat torch + MediaPipe ~2-4 s per job; diukur pada klip 29 detik:
// ~53 s total (pose 819 frame + 105 window LSTM) di CPU mesin ini.
//
// KONTRAK YANG DIPEGANG:
//   - Paket ini tidak boleh mengimpor `media` maupun `api` (arah dependensi).
//   - Semua angka mentah dari sidecar; pemberian cap kualitas tetap di sini
//     (`qualityOf`), supaya UI dan sidecar tidak punya dua definisi ambang.
//   - Sidecar menulis SATU objek JSON ke stdout. Log MediaPipe pergi ke stderr
//     dan tidak pernah dicampur.
package infer

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// PyTorchAnalyzer menjalankan model nyata lewat sidecar Python.
type PyTorchAnalyzer struct {
	// Script adalah path absolut ke analyze.py.
	Script string
	// Model adalah path artefak .pt yang dibaca sidecar.
	Model string
	// Python adalah interpreter yang punya torch + mediapipe + av.
	Python string
	// Timeout membatasi satu job. Pose pada klip 180 detik bisa makan >5 menit
	// di CPU, jadi batas ini sengaja longgar; batas unggahan 100 MB/180 s yang
	// menjadi penjaga sebenarnya.
	Timeout time.Duration
	// Meta dibaca dari artefak model saat start, dipakai Info().
	Meta ModelInfo
	// Config berisi ambang yang bisa diubah tanpa rebuild (mis. share deklarasi).
	Config ModelConfig
}

// sidecarOut adalah bentuk JSON yang ditulis analyze.py. Field yang tidak
// dipakai UI tetap diterima supaya penambahan di sidecar tidak memecah Go.
type sidecarOut struct {
	Duration float64 `json:"duration"`
	FPS      float64 `json:"fps"`
	Width    int     `json:"width"`
	Height   int     `json:"height"`
	Mode     string  `json:"mode"`
	// Dikirim sidecar sejak geometri window dibaca dari artefak; tanpa field
	// ini Go membuangnya dan UI tidak bisa menunjukkan window yang dipakai.
	SeqLen   int      `json:"seq_len"`
	Stride   int      `json:"stride"`
	NClasses int      `json:"n_classes"`
	Classes  []string `json:"classes"`
	// ModelVersion dan BestEpoch berasal dari ISI artefak. Go meneruskannya
	// apa adanya ke manifest; tanpa ini, dua hasil dengan bobot model berbeda
	// tidak bisa dibedakan dari respons saja.
	ModelVersion string `json:"model_version"`
	BestEpoch    any    `json:"best_epoch"`
	Dominant     struct {
		Label      string  `json:"label"`
		LabelIndex int     `json:"label_index"`
		Share      float64 `json:"share"`
		Confidence float64 `json:"confidence"`
	} `json:"dominant"`
	Segments []struct {
		Start         float64            `json:"start"`
		End           float64            `json:"end"`
		Label         string             `json:"label"`
		LabelIndex    int                `json:"label_index"`
		Confidence    float64            `json:"confidence"`
		Probabilities map[string]float64 `json:"probabilities"`
		Agreement     float64            `json:"window_agreement"`
	} `json:"segments"`
	Frames         int `json:"frames"`
	FramesWithPose int `json:"frames_with_pose"`
	NWindows       int `json:"n_windows"`
	// Segmentation hanya ada kalau sidecar dipanggil dengan --segmentation
	// != off; kunci "segmentation" tidak ditulis sama sekali saat off.
	Segmentation *struct {
		Unit           string         `json:"unit"`
		Method         string         `json:"method"`
		BoundarySource string         `json:"boundary_source"`
		Params         map[string]any `json:"params"`
		Movements      []struct {
			MovementID     int      `json:"movement_id"`
			Start          float64  `json:"start"`
			End            float64  `json:"end"`
			Label          string   `json:"label"`
			Observability  *float64 `json:"observability"`
			EdgeMarginF    int      `json:"edge_margin_f"`
			Confidence     *float64 `json:"confidence"`
			BoundaryStatus string   `json:"boundary_status"`
		} `json:"movements"`
	} `json:"segmentation"`
	// Assessment adalah blok engine penilaian mentah. Hanya ada bila sidecar
	// dipanggil dengan --assessment. Disimpan lengkap supaya LSP menerima
	// bentuk yang persis dikirim engine, bukan hasil bentukan ulang Go.
	Assessment     json.RawMessage `json:"assessment"`
	FrameAgreement float64         `json:"frame_agreement"`
	Rotated        bool    `json:"rotated"`
	ElapsedMS      int64   `json:"elapsed_ms"`
	Error          *struct {
		Kind    string `json:"kind"`
		Message string `json:"message"`
	} `json:"error"`
}

// NewPyTorch menyiapkan analyzer dan memeriksa artefak di depan, bukan saat
// job pertama datang. Kalau model atau sidecar tidak ada, server tetap hidup
// tetapi `Ready=false` — UI lalu menampilkan stempel DEMO, sesuai PRD.
func NewPyTorch(script, model, python string, timeout time.Duration) (*PyTorchAnalyzer, error) {
	if timeout <= 0 {
		timeout = 10 * time.Minute
	}
	a := &PyTorchAnalyzer{Script: script, Model: model, Python: python, Timeout: timeout}
	// Angka di bawah adalah hasil yang TERUKUR (docs/HASIL-MODEL-PER-GERAKAN.md),
	// bukan perkiraan. Kalau artefak diganti, teks ini harus ikut diganti --
	// UI menampilkannya sebagai dasar kepercayaan pengguna.
	a.Meta = ModelInfo{
		Name:      "lstm_body",
		Source:    "pytorch",
		TrainedOn: "368 gerakan / 16 kelas (s1_g1..s4_g4) / 68 berkas / 17 sesi / 14 ruangan",
		Verdict: "LOBO-14 ruangan acc_clip 0.765 +- 0.155 (median 0.812, min 0.555), " +
			"peluang 0.062, lift 12.2x; uji kebocoran latar 1.0x LULUS. " +
			"Label gerakan dipetakan ke seri untuk memeriksa deklarasi.",
	}

	if script == "" {
		return a, errors.New("path sidecar kosong")
	}
	if _, err := os.Stat(script); err != nil {
		return a, fmt.Errorf("sidecar tidak ditemukan: %w", err)
	}
	if _, err := os.Stat(model); err != nil {
		return a, fmt.Errorf("artefak model tidak ditemukan: %w", err)
	}
	// Probe sekali: kalau torch/mediapipe tidak ada di interpreter ini,
	// lebih baik ketahuan sekarang daripada di unggahan pertama.
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, a.Python, "-c",
		"import torch, mediapipe, av, numpy; print(torch.__version__)")
	if out, err := cmd.CombinedOutput(); err != nil {
		return a, fmt.Errorf("interpreter %q tidak siap: %v: %s",
			a.Python, err, bytes.TrimSpace(out))
	}
	a.Meta.Ready = true
	return a, nil
}

// Info melaporkan status. Ready=false berarti UI menampilkan stempel DEMO.
func (a *PyTorchAnalyzer) Info() ModelInfo { return a.Meta }

// angkaDariJSON mengubah nilai JSON (json.Number, float64, int) menjadi int
// bulat. Nilai non-numerik ditolak, bukan dipaksa menjadi 0 yang tak bisa
// dibedakan dari "artefak memang epoch 0".
func angkaDariJSON(v any) (int, bool) {
	switch n := v.(type) {
	case nil:
		return 0, false
	case float64:
		if n != float64(int(n)) {
			return 0, false
		}
		return int(n), true
	case int:
		return n, true
	case json.Number:
		i, err := n.Int64()
		if err != nil {
			return 0, false
		}
		return int(i), true
	}
	return 0, false
}

// ambilJSONTerakhir mencari baris terakhir di stdout yang mem-parse sebagai
// objek JSON dan memuat kunci hasil analyze.py. Mengembalikan baris itu,
// jumlah baris asing lainnya, dan apakah ditemukan.
//
// KENAPA TIDAK GAGAL SAJA: stdout adalah kanal yang dipakai bersama rantai
// Python di bawah analyze.py. Pesan "mengunduh model pose ..." pernah muncul
// di sana dan menggagalkan job pertama setiap mesin baru, padahal hasilnya ada
// dan benar. Baris asing tetap dicatat ke log supaya sumbernya bisa diperbaiki.
func ambilJSONTerakhir(out string) (baris string, lain int, ok bool) {
	lines := strings.Split(out, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		l := strings.TrimSpace(lines[i])
		if l == "" || !strings.HasPrefix(l, "{") {
			continue
		}
		var probe struct {
			Dominant *json.RawMessage  `json:"dominant"`
			Segments []json.RawMessage `json:"segments"`
			Error    *json.RawMessage  `json:"error"`
		}
		if err := json.Unmarshal([]byte(l), &probe); err != nil {
			continue
		}
		if probe.Dominant == nil && probe.Segments == nil && probe.Error == nil {
			continue
		}
		// Hitung seluruh baris asing (bukan hanya yang dilewati menuju baris
		// hasil): baris asing SETELAH JSON juga masalah yang harus terlihat.
		for _, x := range lines {
			x = strings.TrimSpace(x)
			if x != "" && !strings.HasPrefix(x, "{") {
				lain++
			}
		}
		return l, lain, true
	}
	return "", 0, false
}

// lineAsing mengambil baris non-JSON pertama, untuk log.
func lineAsing(out string) string {
	for _, l := range strings.Split(out, "\n") {
		l = strings.TrimSpace(l)
		if l != "" && !strings.HasPrefix(l, "{") {
			return l
		}
	}
	return ""
}

// Analyze menjalankan satu job.
func (a *PyTorchAnalyzer) Analyze(ctx context.Context, req AnalyzeRequest) (JobResult, error) {
	start := time.Now()
	if !a.Meta.Ready {
		return JobResult{}, NewError(ErrNotReady,
			"model belum siap: sidecar atau artefak tidak ditemukan saat server mulai")
	}
	if req.VideoPath == "" {
		return JobResult{}, NewError(ErrBadInput, "tidak ada berkas video pada permintaan")
	}

	// seq_len/stride TIDAK diberi nilai bawaan di sini. Nilai bawaannya dulu
	// 48/8 (warisan model seri 4 kelas) dan diteruskan eksplisit ke sidecar,
	// sehingga model gerakan 16 kelas yang butuh 128/16 selalu menerima
	// geometri window yang salah. Terukur pada klip berlabel `s1_g1`: 48/8
	// menghasilkan dominan `s2_g1`, 128/16 menghasilkan `s1_g1`. Nilai 0
	// diteruskan apa adanya supaya sidecar memakai angka yang tersimpan di
	// artefak model.
	seqLen, stride := req.SeqLen, req.Stride

	cctx, cancel := context.WithTimeout(ctx, a.Timeout)
	defer cancel()

	args := []string{
		a.Script,
		"--video", req.VideoPath,
		"--model", a.Model,
	}
	// Hanya dikirim kalau pemanggil MEMANG meminta nilai tertentu. Mengirim 0
	// akan menimpa nilai artefak dengan 0 (argparse mem-parse-nya sebagai int).
	if seqLen > 0 {
		args = append(args, "--seq-len", strconv.Itoa(seqLen))
	}
	if stride > 0 {
		args = append(args, "--stride", strconv.Itoa(stride))
	}
	if req.SeqLen > 0 || req.Stride > 0 {
		log.Printf("job %s: geometri window DIPAKSA pemanggil (seq_len=%d stride=%d); "+
			"nilai artefak model diabaikan", req.JobID, seqLen, stride)
	}
	// Segmentation (F4). Mode kosong = off: perilaku lama tetap utuh, dan
	// pemanggil lama tidak menerima blok movements yang tidak diminta.
	segMode := req.SegmentationMode
	if segMode == "" {
		segMode = "off"
	}
	if segMode != "off" {
		args = append(args, "--segmentation", segMode)
		if req.BatasPath != "" {
			args = append(args, "--batas", req.BatasPath)
		}
	}
	// Penilaian (T01). Diminta eksplisit lewat assessment_mode; tanpa flag ini
	// analyze.py tidak menjalankan engine sama sekali dan tidak menulis blok
	// `assessment`. Seri yang dideklarasikan WAJIB ikut: engine butuh rubrik
	// seri itu, dan menebak seri dari label berarti mengukur dengan ambang yang
	// salah. Gerbang di sini hanya memeriksa bentuk permintaan -- penolakan
	// rubrik yang sebenarnya terjadi di engine dan dilaporkan sebagai blok
	// `error`, bukan kegagalan proses.
	if req.AssessmentMode == "technical_quality" {
		args = append(args, "--assessment", "--declared-series", req.DeclaredSeries)
	}
	cmd := exec.CommandContext(cctx, a.Python, args...)
	cmd.Dir = filepath.Dir(a.Script)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err := cmd.Run()
	if cctx.Err() == context.DeadlineExceeded {
		return JobResult{}, NewError(ErrNotUsable,
			"analisis melewati batas waktu. Klip lebih pendek (<= 60 detik) jauh lebih cepat diproses.")
	}
	if err != nil && stdout.Len() == 0 {
		// Tidak ada JSON sama sekali: ini kegagalan proses, bukan kegagalan data.
		msg := bytes.TrimSpace(stderr.Bytes())
		if len(msg) > 600 {
			msg = msg[len(msg)-600:]
		}
		return JobResult{}, fmt.Errorf("sidecar gagal dijalankan: %v: %s", err, msg)
	}

	rawOut := bytes.TrimSpace(stdout.Bytes())
	var out sidecarOut
	if jerr := json.Unmarshal(rawOut, &out); jerr != nil {
		// Sidecar menulis SATU objek JSON ke stdout, tetapi rantai Python di
		// bawahnya (mediapipe, mpstick) kadang mencetak sesuatu ke stdout --
		// pesan unduhan model, peringatan, progress. Membuang seluruh job
		// karena satu baris asing adalah kegagalan yang tidak sepadan;
		// ambil baris JSON terakhir yang MEMUAT kunci hasil, dan catat baris
		// asing itu sebagai peringatan supaya sumbernya tetap terlihat.
		if line, lain, ok := ambilJSONTerakhir(string(rawOut)); ok {
			if jerr2 := json.Unmarshal([]byte(line), &out); jerr2 == nil {
				log.Printf("job %s: stdout sidecar memuat %d baris asing selain JSON "+
					"(dibuang, tetapi sumbernya harus diperbaiki): %.120q",
					req.JobID, lain, lineAsing(string(rawOut)))
			} else {
				jerr = jerr2
			}
		}
	}
	if out.Dominant.Label == "" && out.Error == nil && len(out.Segments) == 0 {
		// Tidak ada satu pun kunci hasil: ini benar-benar bukan keluaran
		// analyze.py. Pesannya harus menunjuk isi stdout, bukan traceback json.
		preview := string(rawOut)
		if len(preview) > 300 {
			preview = preview[:150] + " ... " + preview[len(preview)-150:]
		}
		return JobResult{}, fmt.Errorf(
			"keluaran sidecar bukan JSON: bukan objek hasil (stdout %d byte, preview: %q)",
			stdout.Len(), preview)
	}
	if out.Error != nil {
		switch out.Error.Kind {
		case "bad_input":
			return JobResult{}, NewError(ErrBadInput, out.Error.Message)
		case "not_ready":
			return JobResult{}, NewError(ErrNotReady, out.Error.Message)
		default:
			return JobResult{}, NewError(ErrNotUsable, out.Error.Message)
		}
	}
	if len(out.Segments) == 0 {
		return JobResult{}, NewError(ErrNotUsable,
			"model tidak menghasilkan satu segmen pun untuk video ini")
	}
	if out.Rotated {
		// Bukan galat, tetapi harus terlihat: kalau penormaan rotasi gagal
		// diam-diam, koordinat pose tertranspos dan seluruh timeline salah
		// tanpa satu pun tanda (docs/CATATAN-ORIENTASI-VIDEO.md).
		log.Printf("job %s: video membawa display-matrix, dinormalkan lewat ffmpeg", req.JobID)
	}

	res := JobResult{
		JobID:    req.JobID,
		Duration: out.Duration,
		FPS:      out.FPS,
		Width:    out.Width,
		Height:   out.Height,
		Mode:     out.Mode,
		SeqLen:   out.SeqLen,
		Stride:   out.Stride,
		Classes:  out.Classes,
		Model:    a.Meta,
		IsDemo:   !a.Meta.Ready,
	}
	// best_epoch bisa berupa null/int/float di JSON (artefak lama). Diterima
	// lewat `any` lalu diubah hanya kalau memang angka -- nilai yang tidak
	// dikenal dibiarkan 0, bukan dipaksa menjadi angka.
	if v, ok := angkaDariJSON(out.BestEpoch); ok {
		res.BestEpoch = v
	}
	if out.ModelVersion != "" {
		res.Model.Version = out.ModelVersion
	}
	// Geometri 0 berarti sidecar tidak melaporkannya (artefak lama). Jangan
	// diam-diam mengisi angka bawaan: UI akan menampilkan geometri yang tidak
	// dipakai, dan window yang salah itulah yang dulu menghasilkan label salah.
	if out.SeqLen == 0 || out.Stride == 0 {
		res.Warnings = append(res.Warnings,
			"sidecar tidak melaporkan seq_len/stride; geometri window tidak bisa diverifikasi dari hasil ini")
	}
	res.Dominant = Dominant{
		Label:      out.Dominant.Label,
		LabelIndex: out.Dominant.LabelIndex,
		Share:      out.Dominant.Share,
		Confidence: out.Dominant.Confidence,
	}
	for _, s := range out.Segments {
		seg := Segment{
			Start:         s.Start,
			End:           s.End,
			Label:         s.Label,
			LabelIndex:    s.LabelIndex,
			Confidence:    s.Confidence,
			Probabilities: s.Probabilities,
			Agreement:     s.Agreement,
			Quality:       qualityOf(s.Confidence),
		}
		res.Segments = append(res.Segments, seg)
	}

	// Peringatan yang menyebut kenyataan, bukan dugaan. Ini yang membuat UI
	// tidak bisa lebih pintar daripada model.
	if out.Frames > 0 {
		frac := float64(out.FramesWithPose) / float64(out.Frames)
		if frac < 0.80 {
			res.Warnings = append(res.Warnings, fmt.Sprintf(
				"pose terdeteksi di %.0f%% frame (%d/%d); sisanya diimputasi dan prediksi di bagian itu kurang dapat dipercaya",
				frac*100, out.FramesWithPose, out.Frames))
		}
	}
	unsure := 0
	for _, s := range res.Segments {
		if s.Quality == QualityUnsure {
			unsure++
		}
	}
	if unsure == len(res.Segments) {
		res.Warnings = append(res.Warnings,
			"semua segmen berkeyakinan rendah: anggap hasil ini tidak menentukan")
	}

	// Deklarasi dibandingkan DI SINI, bukan di sidecar: sidecar tidak tahu
	// apa yang pengguna deklarasikan, dan menaruh ambang di dua tempat membuat
	// UI dan backend bisa menyimpang tanpa ketahuan.
	if req.DeclaredSeries != "" {
		res.Declaration = BandingkanDeklarasi(res, req.DeclaredSeries,
			a.Config.ShareMinimumDeklarasi)
		// "mismatch" dan "ambiguous" adalah peringatan yang harus dibaca
		// pengguna, bukan angka yang bisa diabaikan. Keduanya berarti seri
		// yang dideklarasikan tidak didukung mayoritas durasi.
		if res.Declaration.Status != "match" {
			res.Warnings = append(res.Warnings, fmt.Sprintf(
				"seri yang Anda deklarasikan (%s) tidak dominan: model melihat %s "+
					"dengan share %.0f%%; deklarasi hanya %.0f%% durasi",
				res.Declaration.Declared, res.Declaration.Predicted,
				res.Dominant.Share*100, res.Declaration.ShareDeclared*100))
		}
	}
	// Segmentation block (F4/F5). Sidecar hanya menulisnya kalau
	// --segmentation != off. Tanpa field di sidecarOut, JSON tanpa kunci
	// "segmentation" menghasilkan nil pointer — itu yang diinginkan untuk
	// kompatibilitas mundur (pemanggil lama tidak mengirim --segmentation).
	if out.Segmentation != nil {
		segBlock := &SegmentationBlock{
			Unit:           out.Segmentation.Unit,
			Method:         out.Segmentation.Method,
			BoundarySource: out.Segmentation.BoundarySource,
			Params:         out.Segmentation.Params,
		}
		for _, m := range out.Segmentation.Movements {
			var obs *float64
			if m.Observability != nil {
				v := *m.Observability
				obs = &v
			}
			var conf *float64
			if m.Confidence != nil {
				v := *m.Confidence
				conf = &v
			}
			segBlock.Movements = append(segBlock.Movements, Movement{
				MovementID:     m.MovementID,
				Start:          m.Start,
				End:            m.End,
				Label:          m.Label,
				Observability:  obs,
				EdgeMarginF:    m.EdgeMarginF,
				Confidence:     conf,
				BoundaryStatus: m.BoundaryStatus,
			})
		}
		// F5 invariant: tolak payload yang tidak bermakna sebagai 422.
		if msg := ValidasiSegmentation(segBlock, out.Duration, out.FPS); msg != "" {
			return JobResult{}, NewError(ErrNotUsable,
				"blok segmentation tidak valid: "+msg)
		}
		res.Segmentation = segBlock

		// Status job (bukan HTTP error): unverified atau failed.
		st := StatusSegmentation(segBlock, out.FPS)
		if st != "" {
			res.Warnings = append(res.Warnings,
				fmt.Sprintf("segmentation: %s (%d movements, boundary_source=%s)",
					st, len(segBlock.Movements), segBlock.BoundarySource))
			if st == "segmentation_unverified" {
				res.SegmentationStatus = "segmentation_unverified"
			} else {
				res.SegmentationStatus = "segmentation_failed"
			}
		}
		// Aturan keras F4: skor teknik hanya dari batas verified.
		if !BolehBerskor(segBlock, req.AssessmentMode) {
			res.Warnings = append(res.Warnings,
				"skor teknik tidak dihitung: minimal satu batas gerakan masih "+
					"\"proposed\" (tebakan detektor, F1 0,327). Verifikasi batas "+
					"lewat editor reviewer agar boundary_status menjadi \"verified\".")
		}
	}

	res.ElapsedMS = time.Since(start).Milliseconds()
	// Diteruskan apa adanya: LSP memetakan dan memvalidasi ulang blok ini.
	// Objek berisi {"error": ...} juga diteruskan -- itu temuan (mis. rubrik
	// draf), bukan kegagalan proses, dan job tetap sah.
	res.Assessment = out.Assessment
	return res, nil
}
