package infer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// Rekaman hasil nyata: segmen dengan panjang berbeda-beda, supaya bobot DURASI
// benar-benar diuji, bukan jumlah segmen.
func contohHasil(dominan string) JobResult {
	res := JobResult{Dominant: Dominant{Label: dominan, Share: 0.6}}
	res.Segments = []Segment{
		{Start: 0.0, End: 1.0, Label: "seri1"},   // 1.0 s
		{Start: 1.0, End: 4.0, Label: "seri2"},   // 3.0 s
		{Start: 4.0, End: 4.5, Label: "seri1"},   // 0.5 s
	}
	return res
}

func TestShareDeklarasiBerbobotDurasi(t *testing.T) {
	res := contohHasil("seri2")
	// seri1 total 1.5 s, seri2 total 3.0 s, seluruh 4.5 s
	got := ShareDeklarasi(res.Segments, "seri1")
	want := 1.5 / 4.5
	if diff := got - want; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("share seri1 = %.6f, mau %.6f (bobot durasi, bukan jumlah segmen)", got, want)
	}
	// Menghitung SEGMEN akan memberi 2/3 = 0.666. Pastikan bukan itu.
	if got > 0.65 {
		t.Fatalf("share %.3f terlalu tinggi: tampaknya menghitung jumlah segmen "+
			"(2 dari 3) bukan durasi (1.5 dari 4.5 s)", got)
	}
}

func TestShareDeklarasiTotalNol(t *testing.T) {
	// Jangan bagi nol dan jangan karang angka.
	res := JobResult{Segments: []Segment{{Start: 5, End: 5, Label: "seri1"}}}
	if got := ShareDeklarasi(res.Segments, "seri1"); got != 0 {
		t.Fatalf("share dengan total durasi 0 = %v, mau 0", got)
	}
}

func TestBandingkanDeklarasiStatus(t *testing.T) {
	kasus := []struct {
		nama      string
		dominan   string
		declared  string
		threshold float64
		want      string
	}{
		{"dominan sama", "seri2", "seri2", 0.40, "match"},
		// Dominan sama walau share rendah: pengguna tidak boleh diberi status
		// "ambiguous" hanya karena share di bawah ambang.
		{"dominan sama share kecil", "seri2", "seri2", 0.99, "match"},
		{"deklarasi didukung mayoritas tapi dominan beda", "seri2", "seri1", 0.20, "ambiguous"},
		{"deklarasi minoritas", "seri2", "seri1", 0.40, "mismatch"},
	}
	for _, k := range kasus {
		t.Run(k.nama, func(t *testing.T) {
			m := BandingkanDeklarasi(contohHasil(k.dominan), k.declared, k.threshold)
			if m == nil {
				t.Fatal("hasil nil untuk deklarasi tidak kosong")
			}
			if m.Status != k.want {
				t.Fatalf("status = %q, mau %q (share %.3f, ambang %.2f)",
					m.Status, k.want, m.ShareDeclared, k.threshold)
			}
			if (m.Status == "match") != m.Match {
				t.Fatalf("Match=%v tidak konsisten dengan status %q", m.Match, m.Status)
			}
		})
	}
}

func TestBandingkanDeklarasiTanpaDeklarasi(t *testing.T) {
	if m := BandingkanDeklarasi(contohHasil("seri1"), "", 0.4); m != nil {
		t.Fatalf("deklarasi kosong seharusnya menghasilkan nil, dapat %+v", m)
	}
}

func TestMuatModelConfig(t *testing.T) {
	dir := t.TempDir()

	// 1. Berkas sah: nilainya dipakai apa adanya.
	p := filepath.Join(dir, "sah.json")
	os.WriteFile(p, []byte(`{"share_minimum_deklarasi":0.4,"sumber":"kalibrasi"}`), 0o644)
	cfg, masalah := MuatModelConfig(p)
	if len(masalah) != 0 {
		t.Fatalf("berkas sah menghasilkan peringatan: %v", masalah)
	}
	if cfg.ShareMinimumDeklarasi != 0.4 {
		t.Fatalf("ambang = %v, mau 0.4", cfg.ShareMinimumDeklarasi)
	}

	// 2. Berkas hilang: harus kembali ke bawaan, BUKAN gagal keras.
	cfg, masalah = MuatModelConfig(filepath.Join(dir, "tidak-ada.json"))
	if cfg.ShareMinimumDeklarasi != AmbangBawaanShareDeklarasi {
		t.Fatalf("ambang bawaan = %v, mau %v", cfg.ShareMinimumDeklarasi, AmbangBawaanShareDeklarasi)
	}
	if len(masalah) == 0 {
		t.Fatal("berkas hilang seharusnya memberi peringatan")
	}

	// 3. Ambang di luar (0,1) ditolak: 0 membuat semua klip "ambiguous",
	//    >= 1 membuat semua "mismatch". Keduanya bukan ambang, itu bug.
	for _, buruk := range []string{`{"share_minimum_deklarasi":0}`, `{"share_minimum_deklarasi":1.5}`} {
		p := filepath.Join(dir, "buruk.json")
		os.WriteFile(p, []byte(buruk), 0o644)
		cfg, masalah = MuatModelConfig(p)
		if cfg.ShareMinimumDeklarasi != AmbangBawaanShareDeklarasi {
			t.Fatalf("%s: ambang = %v, mau bawaan %v", buruk, cfg.ShareMinimumDeklarasi, AmbangBawaanShareDeklarasi)
		}
		if len(masalah) == 0 {
			t.Fatalf("%s: seharusnya memberi peringatan", buruk)
		}
	}

	// 4. JSON rusak: kembali ke bawaan juga.
	p = filepath.Join(dir, "rusak.json")
	os.WriteFile(p, []byte("{bukan json"), 0o644)
	cfg, masalah = MuatModelConfig(p)
	if cfg.ShareMinimumDeklarasi != AmbangBawaanShareDeklarasi || len(masalah) == 0 {
		t.Fatalf("JSON rusak: cfg=%v masalah=%v", cfg, masalah)
	}
}

// Berkas yang benar-benar ada di repo harus terbaca. Uji ini menangkap ambang
// yang tertulis salah (mis. 0 atau "0.4" sebagai string) sebelum server start.
func TestModelConfigRepo(t *testing.T) {
	p := "../../../sidecar/model/model_config.json"
	if _, err := os.Stat(p); err != nil {
		t.Skipf("model_config.json tidak ada di %s: %v", p, err)
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var disk ModelConfig
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatalf("model_config.json bukan JSON sah: %v", err)
	}
	if disk.ShareMinimumDeklarasi <= 0 || disk.ShareMinimumDeklarasi >= 1 {
		t.Fatalf("share_minimum_deklarasi %v di luar (0,1)",
			disk.ShareMinimumDeklarasi)
	}
	if disk.Sumber == "" {
		t.Fatal("model_config.json harus menyebut sumber angka; ambang tanpa " +
			"asal-usul tidak bisa ditinjau")
	}
}