// Package samples memuat klip contoh dan angka evaluasi yang ikut dikirim ke web.
//
// Semua yang ada di sini adalah data yang bisa diperiksa ulang: klip video ada
// di disk, angka LOOCV berasal dari loocv_report.json yang dihasilkan notebook
// 06. Tidak ada angka yang ditulis tangan di kode Go.
package samples

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Item adalah satu klip contoh di galeri.
type Item struct {
	ID        string  `json:"id"`
	Title     string  `json:"title"`
	FileName  string  `json:"file_name"`
	Duration  float64 `json:"duration"`
	TrueLabel string  `json:"true_label"`
	Note      string  `json:"note,omitempty"`
	VideoURL  string  `json:"video_url"`
	ThumbURL  string  `json:"thumb_url"`
}

// Evaluation adalah isi loocv_report.json apa adanya, ditambah metadata.
type Evaluation struct {
	Available bool                      `json:"available"`
	Source    string                    `json:"source"`
	Note      string                    `json:"note,omitempty"`
	Reports   map[string]map[string]any `json:"reports"`
}

// Store memegang direktori data contoh.
type Store struct {
	Dir string // .../internal/samples/data
}

// New membuat Store dan memastikan direktorinya ada.
func New(dir string) *Store { return &Store{Dir: dir} }

// MediaDir adalah tempat file video contoh disimpan.
func (s *Store) MediaDir() string { return filepath.Join(s.Dir, "media") }

// ThumbDir adalah tempat thumbnail disimpan. Boleh kosong; frontend memakai
// placeholder kalau thumbnail belum ada.
func (s *Store) ThumbDir() string { return filepath.Join(s.Dir, "thumb") }

// List membaca index.json. Kalau index belum ada, galeri kosong — bukan error,
// karena presentasi tetap bisa dilakukan lewat unggah manual.
func (s *Store) List() ([]Item, error) {
	raw, err := os.ReadFile(filepath.Join(s.Dir, "index.json"))
	if err != nil {
		if os.IsNotExist(err) {
			return []Item{}, nil
		}
		return nil, err
	}
	var items []Item
	if err := json.Unmarshal(raw, &items); err != nil {
		return nil, fmt.Errorf("index.json galeri tidak valid: %w", err)
	}
	for i := range items {
		items[i].VideoURL = "/api/v1/samples/" + items[i].ID + "/video"
		items[i].ThumbURL = "/api/v1/samples/" + items[i].ID + "/thumb"
	}
	sort.SliceStable(items, func(a, b int) bool { return items[a].ID < items[b].ID })
	return items, nil
}

// ByID mencari satu item galeri.
func (s *Store) ByID(id string) (Item, bool, error) {
	items, err := s.List()
	if err != nil {
		return Item{}, false, err
	}
	for _, it := range items {
		if it.ID == id {
			return it, true, nil
		}
	}
	return Item{}, false, nil
}

// VideoPath mengembalikan path file video milik item.
func (s *Store) VideoPath(it Item) string {
	return filepath.Join(s.MediaDir(), it.FileName)
}

// Evaluation membaca angka LOOCV. Kalau file belum ada, Available = false dan
// web menampilkan keadaannya apa adanya, bukan angka nol yang menyesatkan.
func (s *Store) Evaluation() Evaluation {
	path := filepath.Join(s.Dir, "loocv_report.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return Evaluation{
			Available: false,
			Source:    "loocv_report.json",
			Note:      "belum ada: jalankan notebook 06 di Kaggle lalu salin out/loocv_report.json ke sini",
			Reports:   map[string]map[string]any{},
		}
	}
	var reports map[string]map[string]any
	if err := json.Unmarshal(raw, &reports); err != nil {
		return Evaluation{
			Available: false,
			Source:    "loocv_report.json",
			Note:      "file ada tetapi tidak terbaca sebagai JSON",
			Reports:   map[string]map[string]any{},
		}
	}
	for _, rep := range reports {
		decorateVerdict(rep)
	}
	return Evaluation{
		Available: true,
		Source:    "loocv_report.json",
		Note:      "angka dari notebook 06 (Kaggle), bukan hasil hitung ulang di server",
		Reports:   reports,
	}
}

// decorateVerdict menambahkan satu kalimat yang bisa langsung dibaca penguji.
// Dipisah dari angka supaya UI tidak perlu menyusun kalimat sendiri.
//
// Kalimat pembandingnya DIBACA dari laporan, bukan ditulis tangan: jumlah
// kelas menentukan peluang tebak (4 kelas = 0.250, 2 kelas = 0.500). Sebelumnya
// fungsi ini menulis "Dengan dua kelas, menebak acak sudah 0.50" secara tetap,
// sehingga laporan 4 kelas akan dibandingkan dengan peluang yang salah.
func decorateVerdict(rep map[string]any) {
	acc, _ := rep["acc_mean"].(float64)
	minAcc, _ := rep["acc_min"].(float64)
	n, _ := rep["n_fold"].(float64)
	eff, _ := rep["n_fold_dipakai"].(float64)
	nKelas, _ := rep["n_kelas"].(float64)
	peluang, _ := rep["peluang_tebak"].(float64)
	lift, _ := rep["lift_vs_peluang"].(float64)
	if nKelas == 0 {
		nKelas = 2
	}
	if peluang == 0 {
		peluang = 1 / nKelas
	}

	var b strings.Builder
	fmt.Fprintf(&b, "%d fold dijalankan", int(n))
	if eff != 0 && eff != n {
		fmt.Fprintf(&b, ", %d dipakai", int(eff))
	}
	fmt.Fprintf(&b, " — rata-rata %.2f", acc)
	if minAcc > 0 {
		fmt.Fprintf(&b, ", fold terburuk %.2f", minAcc)
	}
	fmt.Fprintf(&b, ". Dengan %.0f kelas, menebak acak sudah %.2f", nKelas, peluang)
	if lift > 0 {
		fmt.Fprintf(&b, " (lift %.2fx)", lift)
	}
	b.WriteString("; angka ini belum membuktikan model mengenali gerakan kalau lift di bawah ~1.5x.")
	rep["verdict_long"] = b.String()
	if lift > 0 && lift < 1.5 {
		rep["verdict"] = "TIDAK LEBIH BAIK DARI PELUANG"
	}
}
