package infer

import (
	"testing"
)

func ptr(f float64) *float64 { return &f }

func TestValidasiSegmentation_Nil(t *testing.T) {
	if msg := ValidasiSegmentation(nil, 10.0, 30); msg != "" {
		t.Fatalf("nil seharusnya lolos, dapat %q", msg)
	}
}

func TestValidasiSegmentation_Kosong(t *testing.T) {
	seg := &SegmentationBlock{Unit: "gerakan", Movements: nil}
	if msg := ValidasiSegmentation(seg, 10.0, 30); msg != "" {
		t.Fatalf("movements kosong seharusnya lolos (bukan 422), dapat %q", msg)
	}
}

func TestValidasiSegmentation_Lolos(t *testing.T) {
	seg := &SegmentationBlock{
		Unit:           "gerakan",
		Method:         "propose",
		BoundarySource: "proposed",
		Movements: []Movement{
			{MovementID: 1, Start: 0, End: 2.5, Label: "s1_g1", Observability: ptr(0.9), EdgeMarginF: 75, BoundaryStatus: "proposed"},
			{MovementID: 2, Start: 2.5, End: 5.0, Label: "s1_g2", Observability: ptr(0.8), EdgeMarginF: 75, BoundaryStatus: "proposed"},
			{MovementID: 3, Start: 5.0, End: 10.0, Label: "persiapan", Observability: ptr(0.5), EdgeMarginF: 150, BoundaryStatus: "proposed"},
		},
	}
	// total = 10.0, durasi = 10.0, fps = 30, tol = 2/30 = 0.067
	if msg := ValidasiSegmentation(seg, 10.0, 30); msg != "" {
		t.Fatalf("segmen valid seharusnya lolos, dapat %q", msg)
	}
}

func TestValidasiSegmentation_InvariantDiteliti(t *testing.T) {
	// (1) start >= end
	seg := &SegmentationBlock{Unit: "gerakan", Movements: []Movement{
		{MovementID: 1, Start: 3.0, End: 3.0},
	}}
	if msg := ValidasiSegmentation(seg, 10, 30); msg == "" {
		t.Fatal("(1) start >= end harus ditolak")
	}

	// (2) tumpang tindih
	seg = &SegmentationBlock{Unit: "gerakan", Movements: []Movement{
		{MovementID: 1, Start: 0, End: 3},
		{MovementID: 2, Start: 2.5, End: 5}, // mulai sebelum 1 berakhir
	}}
	if msg := ValidasiSegmentation(seg, 10, 30); msg == "" {
		t.Fatal("(2) tumpang tindih harus ditolak")
	}

	// (3) total != durasi ± tol
	seg = &SegmentationBlock{Unit: "gerakan", Movements: []Movement{
		{MovementID: 1, Start: 0, End: 2},
		{MovementID: 2, Start: 2, End: 4},
	}}
	// total 4 vs durasi 10 = selisih 6 >> tol 0.067
	if msg := ValidasiSegmentation(seg, 10, 30); msg == "" {
		t.Fatal("(3) total != durasi harus ditolak")
	}

	// (4) movement_id tidak berurutan
	seg = &SegmentationBlock{Unit: "gerakan", Movements: []Movement{
		{MovementID: 1, Start: 0, End: 5},
		{MovementID: 3, Start: 5, End: 10},
	}}
	if msg := ValidasiSegmentation(seg, 10, 30); msg == "" {
		t.Fatal("(4) movement_id tidak berurutan harus ditolak")
	}

	// (5) boundary_status tidak sah
	seg = &SegmentationBlock{Unit: "gerakan", Movements: []Movement{
		{MovementID: 1, Start: 0, End: 5, BoundaryStatus: "maybe"},
		{MovementID: 2, Start: 5, End: 10, BoundaryStatus: "proposed"},
	}}
	if msg := ValidasiSegmentation(seg, 10, 30); msg == "" {
		t.Fatal("(5) boundary_status tidak sah harus ditolak")
	}

	// (6) edge_margin < 3 tapi observability tidak nil
	seg = &SegmentationBlock{Unit: "gerakan", Movements: []Movement{
		{MovementID: 1, Start: 0, End: 5, Observability: ptr(0.5), EdgeMarginF: 2, BoundaryStatus: "proposed"},
		{MovementID: 2, Start: 5, End: 10, Observability: ptr(0.5), EdgeMarginF: 150, BoundaryStatus: "proposed"},
	}}
	if msg := ValidasiSegmentation(seg, 10, 30); msg == "" {
		t.Fatal("(6) edge_margin < 3 dengan observability non-nil harus ditolak")
	}

	// (7) observability di luar [0,1]
	seg = &SegmentationBlock{Unit: "gerakan", Movements: []Movement{
		{MovementID: 1, Start: 0, End: 5, Observability: ptr(1.5), EdgeMarginF: 150, BoundaryStatus: "proposed"},
		{MovementID: 2, Start: 5, End: 10, Observability: ptr(0.5), EdgeMarginF: 150, BoundaryStatus: "proposed"},
	}}
	if msg := ValidasiSegmentation(seg, 10, 30); msg == "" {
		t.Fatal("(7) observability > 1 harus ditolak")
	}
}

func TestBolehBerskor(t *testing.T) {
	// proposed + technical_quality = tidak boleh
	seg := &SegmentationBlock{BoundarySource: "proposed", Movements: []Movement{
		{BoundaryStatus: "proposed"},
	}}
	if BolehBerskor(seg, "technical_quality") {
		t.Fatal("proposed + technical_quality harus false")
	}

	// classification tidak peduli boundary
	if !BolehBerskor(seg, "classification") {
		t.Fatal("classification harus true")
	}

	// verified + technical_quality = boleh
	seg2 := &SegmentationBlock{BoundarySource: "verified", Movements: []Movement{
		{BoundaryStatus: "verified"},
	}}
	if !BolehBerskor(seg2, "technical_quality") {
		t.Fatal("verified + technical_quality harus true")
	}

	// satu proposed di antara verified = tidak boleh
	seg3 := &SegmentationBlock{BoundarySource: "verified", Movements: []Movement{
		{BoundaryStatus: "verified"},
		{BoundaryStatus: "proposed"},
	}}
	if BolehBerskor(seg3, "technical_quality") {
		t.Fatal("satu proposed cukup untuk membatalkan skor")
	}
}

func TestStatusSegmentation(t *testing.T) {
	// 0 movements = failed
	seg := &SegmentationBlock{Movements: nil}
	if s := StatusSegmentation(seg, 30); s != "segmentation_failed" {
		t.Fatalf("0 movements = failed, dapat %q", s)
	}

	// proposed = unverified
	seg = &SegmentationBlock{BoundarySource: "proposed", Movements: []Movement{
		{Start: 0, End: 3, BoundaryStatus: "proposed"},
		{Start: 3, End: 6, BoundaryStatus: "proposed"},
	}}
	if s := StatusSegmentation(seg, 30); s != "segmentation_unverified" {
		t.Fatalf("proposed = unverified, dapat %q", s)
	}

	// >50% pendek (< 8f = 0.267s) = failed
	seg = &SegmentationBlock{BoundarySource: "verified", Movements: []Movement{
		{Start: 0, End: 0.1, BoundaryStatus: "verified"},  // 3f, pendek
		{Start: 0.1, End: 0.2, BoundaryStatus: "verified"}, // 3f, pendek
		{Start: 0.2, End: 5.0, BoundaryStatus: "verified"}, // panjang
	}}
	if s := StatusSegmentation(seg, 30); s != "segmentation_failed" {
		t.Fatalf(">50%% pendek = failed, dapat %q", s)
	}

	// verified, semua panjang = "" (normal)
	seg = &SegmentationBlock{BoundarySource: "verified", Movements: []Movement{
		{Start: 0, End: 5, BoundaryStatus: "verified"},
		{Start: 5, End: 10, BoundaryStatus: "verified"},
	}}
	if s := StatusSegmentation(seg, 30); s != "" {
		t.Fatalf("verified normal = kosong, dapat %q", s)
	}
}
