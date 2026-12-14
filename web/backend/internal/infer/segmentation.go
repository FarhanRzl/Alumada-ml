// Blok `movements` (F4 sidecar -> F5 Go): validasi, bukan menebak batas.
//
// KENAPA VALIDASI DI SINI, BUKAN DI FRONTEND:
// payload movement yang salah tetap bisa dirender (React hanya menggambar
// angka). Tujuh invariant di bawah menolak payload yang membuat skor teknik
// tidak bermakna -- segmen terbalik, tumpang tindih, segmen hilang -- dan itu
// harus terjadi di batas HTTP (422), bukan setelah UI menampilkan panel.
package infer

import (
	"fmt"
	"sort"
)

// Movement adalah satu gerakan yang diusulkan/diverifikasi untuk dinilai.
type Movement struct {
	MovementID int     `json:"movement_id"`
	Start      float64 `json:"start"`
	End        float64 `json:"end"`
	Label      string  `json:"label"`
	// Observability porsi frame segmen yang seluruh landmark-nya ber-vis
	// >= 0.5. Nil di JSON berarti TIDAK BOLEH DINILAI (batas terlalu dekat
	// tetangga), dan UI wajib menampilkan N/A -- bukan 0.
	Observability  *float64 `json:"observability"`
	EdgeMarginF    int      `json:"edge_margin_f"`
	Confidence     *float64 `json:"confidence"`
	BoundaryStatus string   `json:"boundary_status"` // proposed | verified
}

// SegmentationBlock adalah keluaran blok `segmentation` dari sidecar.
type SegmentationBlock struct {
	Unit           string         `json:"unit"`
	Method         string         `json:"method"`
	BoundarySource string         `json:"boundary_source"`
	Params         map[string]any `json:"params"`
	Movements      []Movement     `json:"movements"`
}

// Rentang toleransi durasi total segmen terhadap durasi klip.
//
// 2 frame pada 30 fps. Sidecar menghitung batas pada grid frame dan memotong
// segmen terakhir ke durasi nyata, sehingga selisih kecil memang diharapkan;
// selisih lebih besar berarti ada bagian video yang hilang dari hitungan.
const toleransiDurasiFrame = 2.0

// ValidasiSegmentation memeriksa tujuh invariant KEBUTUHAN-SEGMENTASI §5.6.
//
// Kembalikan pesan pertama yang gagal (bahasa manusia), atau "" kalau lolos.
// Menerima `durasiKlip` dan `fps` supaya pemeriksaan memakai skala klip itu,
// bukan konstanta.
func ValidasiSegmentation(seg *SegmentationBlock, durasiKlip, fps float64) string {
	if seg == nil {
		return ""
	}
	if seg.Unit != "gerakan" {
		return fmt.Sprintf("segmentation.unit = %q, mau \"gerakan\"", seg.Unit)
	}
	if len(seg.Movements) == 0 {
		// Bukan error validasi: sidecar boleh menemukan 0 gerakan (klip tanpa
		// gerakan). Itu ditangani status `segmentation_failed`, bukan 422.
		return ""
	}
	if fps <= 0 {
		fps = 30.0
	}
	tol := toleransiDurasiFrame / fps

	// (1) start < end, (2) tidak ada tumpang tindih, (3) total = durasi ± tol.
	var total float64
	for i, m := range seg.Movements {
		if !(m.Start < m.End) {
			return fmt.Sprintf("movement %d: start %.3f >= end %.3f", m.MovementID, m.Start, m.End)
		}
		if m.Start < 0 {
			return fmt.Sprintf("movement %d: start %.3f < 0", m.MovementID, m.Start)
		}
		if i > 0 {
			prev := seg.Movements[i-1]
			if m.Start < prev.End {
				return fmt.Sprintf("movement %d mulai %.3f SEBELUM movement %d berakhir %.3f (tumpang tindih)",
					m.MovementID, m.Start, prev.MovementID, prev.End)
			}
		}
		total += m.End - m.Start
	}
	if durasiKlip > 0 && abs(total-durasiKlip) > tol+0.05 {
		return fmt.Sprintf("total durasi movements %.3f s != durasi klip %.3f s (selisih %.3f > toleransi %.3f)",
			total, durasiKlip, abs(total-durasiKlip), tol)
	}
	if durasiKlip > 0 && seg.Movements[len(seg.Movements)-1].End > durasiKlip+tol {
		return fmt.Sprintf("movement terakhir berakhir %.3f s > durasi klip %.3f s",
			seg.Movements[len(seg.Movements)-1].End, durasiKlip)
	}

	// (4) movement_id unik dan berurutan (1..N) -- kontrak asesor memakai id.
	ids := make([]int, len(seg.Movements))
	for i, m := range seg.Movements {
		ids[i] = m.MovementID
	}
	sort.Ints(ids)
	for i, id := range ids {
		if id != i+1 {
			return fmt.Sprintf("movement_id tidak berurutan 1..N: posisi %d berisi id %d", i+1, id)
		}
	}

	// (5) boundary_status hanya dua nilai.
	for _, m := range seg.Movements {
		if m.BoundaryStatus != "proposed" && m.BoundaryStatus != "verified" {
			return fmt.Sprintf("movement %d: boundary_status %q, sah: proposed|verified",
				m.MovementID, m.BoundaryStatus)
		}
	}

	// (6) edge_margin_f < 3 -> observability HARUS nil (bukan 0).
	//     Ini menegakkan sisi sebaliknya juga: margin >= 3 tapi observability
	//     nil berarti sidecar menyembunyikan angka yang seharusnya ada.
	for _, m := range seg.Movements {
		if m.EdgeMarginF < 3 && m.Observability != nil {
			return fmt.Sprintf("movement %d: edge_margin_f %d < 3 tetapi observability %v (harus kosong/N/A)",
				m.MovementID, m.EdgeMarginF, *m.Observability)
		}
	}

	// (7) observability di [0,1] bila ada.
	for _, m := range seg.Movements {
		if m.Observability != nil && (*m.Observability < 0 || *m.Observability > 1) {
			return fmt.Sprintf("movement %d: observability %.3f di luar [0,1]", m.MovementID, *m.Observability)
		}
	}
	return ""
}

// BolehBerskor menegakkan aturan keras F4: skor teknik hanya terbit bila
// SELURUH batas gerakan sudah diverifikasi manusia.
//
// Satu gerakan `proposed` cukup untuk membatalkan skor seluruh job: nilai
// parsial dari video yang separuh batasnya tebakan tidak bisa dibandingkan
// dengan nilai video lain yang separuh batasnya tebakan juga.
func BolehBerskor(seg *SegmentationBlock, assessmentMode string) bool {
	if assessmentMode != "technical_quality" {
		return true // mode classification tidak memakai movements
	}
	if seg == nil || len(seg.Movements) == 0 {
		return false
	}
	for _, m := range seg.Movements {
		if m.BoundaryStatus != "verified" {
			return false
		}
	}
	return true
}

// StatusSegmentation mengembalikan status job tambahan (bukan HTTP error):
// "" (normal), "segmentation_unverified", atau "segmentation_failed".
//
// Aturan dari §5.6: `failed` bila 0 segmen atau >50% segmen < 8 frame.
// Ambang 8 frame datang dari QA dataset (batas 0,9 s ~ 27 f; 8 f adalah
// batas bawah yang masih memuat satu fase gerakan).
func StatusSegmentation(seg *SegmentationBlock, fps float64) string {
	if seg == nil {
		return ""
	}
	if len(seg.Movements) == 0 {
		return "segmentation_failed"
	}
	if fps <= 0 {
		fps = 30.0
	}
	pendek := 0
	for _, m := range seg.Movements {
		if (m.End-m.Start)*fps < 8 {
			pendek++
		}
	}
	if pendek*2 > len(seg.Movements) {
		return "segmentation_failed"
	}
	if seg.BoundarySource != "verified" {
		return "segmentation_unverified"
	}
	return ""
}

// GerakanPendek mengembalikan id movement yang lebih pendek dari `minDetik`,
// untuk catatan di UI ("N gerakan terlalu pendek untuk dinilai").
func GerakanPendek(seg *SegmentationBlock, minDetik float64) []int {
	if seg == nil {
		return nil
	}
	var out []int
	for _, m := range seg.Movements {
		if m.End-m.Start < minDetik {
			out = append(out, m.MovementID)
		}
	}
	return out
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
