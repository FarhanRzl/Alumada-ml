package infer

import "testing"

// Model 16 kelas memberi label `sN_gM`; deklarasi pengguna `seriN`. Uji ini
// menangkap kegagalan yang TIDAK bersuara: membandingkan label apa adanya
// membuat share selalu 0 dan semua unggahan berstatus mismatch.
func TestSeriDariLabel(t *testing.T) {
	kasus := []struct{ label, want string }{
		{"s1_g1", "seri1"},
		{"s4_g3", "seri4"},
		{"S2_G4", "seri2"}, // kapital bukan label lain
		{" s3_g2 ", "seri3"},
		{"seri2", "seri2"}, // model lama 4 kelas tetap jalan
		{"persiapan", ""},  // non-gerakan: bukan bukti seri apa pun
		{"transisi", ""},
		{"penutupan", ""},
		{"", ""},
		{"s5_g1", ""}, // seri di luar 1..4 tidak dikarang
	}
	for _, k := range kasus {
		if got := SeriDariLabel(k.label); got != k.want {
			t.Errorf("SeriDariLabel(%q) = %q, mau %q", k.label, got, k.want)
		}
	}
}

// Satu berkas seri2 memuat gerakan s2_g1..s2_g4 plus persiapan/transisi.
// Semua gerakan harus dijumlahkan ke seri2, dan non-gerakan TIDAK boleh masuk
// penyebut -- kalau masuk, share seri turun hanya karena video punya pembukaan.
func TestSharePerSeriMengabaikanNonGerakan(t *testing.T) {
	seg := []Segment{
		{Start: 0, End: 25, Label: "persiapan"},
		{Start: 25, End: 28, Label: "s2_g1"},
		{Start: 28, End: 30.8, Label: "s2_g2"},
		{Start: 30.8, End: 33.5, Label: "s2_g3"},
		{Start: 33.5, End: 38, Label: "s2_g4"},
		{Start: 38, End: 45.8, Label: "transisi"},
	}
	per, total := SharePerSeri(seg)
	// 25→28 = 3.0, 28→30.8 = 2.8, 30.8→33.5 = 2.7, 33.5→38 = 4.5 -> 13.0 s
	if got := per["seri2"]; got < 12.99 || got > 13.01 {
		t.Fatalf("durasi seri2 = %.2f, mau 13.0 s (4 gerakan)", got)
	}
	if total < 12.99 || total > 13.01 {
		t.Fatalf("total = %.2f, mau 13.0 s (persiapan/transisi tidak dihitung)", total)
	}
	if ShareDeklarasi(seg, "seri2") != 1 {
		t.Fatalf("share seri2 = %v, mau 1.0", ShareDeklarasi(seg, "seri2"))
	}
	// Deklarasi seri lain: 0, bukan pembagian oleh durasi penuh berkas.
	if got := ShareDeklarasi(seg, "seri3"); got != 0 {
		t.Fatalf("share seri3 = %v, mau 0", got)
	}
}

// Kasus yang paling mudah salah: gerakan dominan berasal dari seri A, tetapi
// mayoritas DURASI gerakan ada di seri B. Dominan gerakan (res.Dominant) tidak
// boleh dipakai untuk menilai deklarasi.
func TestSeriDominanBukanGerakanDominan(t *testing.T) {
	res := JobResult{
		Dominant: Dominant{Label: "s1_g1", Share: 0.5},
		Segments: []Segment{
			{Start: 0, End: 4, Label: "s1_g1"}, // 4 s
			{Start: 4, End: 14, Label: "s2_g2"}, // 10 s
		},
	}
	seri, share := SeriDominan(res.Segments)
	if seri != "seri2" {
		t.Fatalf("seri dominan = %q, mau seri2 (durasi 10 s > 4 s)", seri)
	}
	if share < 0.71 || share > 0.72 {
		t.Fatalf("share seri dominan = %.3f, mau 10/14 = 0.714", share)
	}
	m := BandingkanDeklarasi(res, "seri2", 0.40)
	if m == nil || !m.Match || m.Status != "match" {
		t.Fatalf("deklarasi seri2 harus match, dapat %+v", m)
	}
	if m.Predicted != "seri2" {
		t.Fatalf("predicted = %q, mau seri2 (agregat seri, bukan label gerakan)", m.Predicted)
	}
}

func TestBandingkanDeklarasiModelGerakan(t *testing.T) {
	// 6 s gerakan seri1, 8 s gerakan seri4 -> dominant gerakan s4, tapi
	// deklarasi seri1 hanya 43%: di bawah ambang 0.40? tidak, di atas -> ambiguous.
	res := JobResult{
		Dominant: Dominant{Label: "s4_g2"},
		Segments: []Segment{
			{Start: 0, End: 6, Label: "s1_g3"},
			{Start: 6, End: 14, Label: "s4_g2"},
		},
	}
	m := BandingkanDeklarasi(res, "seri1", 0.40)
	if m == nil {
		t.Fatal("deklarasi seri1 tidak menghasilkan blok")
	}
	if m.Predicted != "seri4" || m.SharePredicted < 0.57 || m.SharePredicted > 0.58 {
		t.Fatalf("predicted=%q share=%.3f, mau seri4 8/14=0.571", m.Predicted, m.SharePredicted)
	}
	if m.ShareDeclared < 0.42 || m.ShareDeclared > 0.43 {
		t.Fatalf("share_declared = %.3f, mau 6/14 = 0.429", m.ShareDeclared)
	}
	if m.Status != "ambiguous" {
		t.Fatalf("status = %q, mau ambiguous (share deklarasi 0.43 >= 0.40)", m.Status)
	}
}

// Semua segmen non-gerakan (video yang tidak memuat gerakan sama sekali):
// jangan bagi nol, jangan karang predicted.
func TestSharePerSeriTanpaGerakan(t *testing.T) {
	seg := []Segment{{Start: 0, End: 9, Label: "persiapan"}}
	if got := ShareDeklarasi(seg, "seri1"); got != 0 {
		t.Fatalf("share = %v, mau 0", got)
	}
	seri, share := SeriDominan(seg)
	if seri != "" || share != 0 {
		t.Fatalf("seri dominan = %q/%.2f, mau kosong/0", seri, share)
	}
	if m := BandingkanDeklarasi(JobResult{Segments: seg}, "seri1", 0.4); m == nil || m.Match {
		t.Fatalf("tanpa gerakan tidak boleh match: %+v", m)
	}
}