// Perbandingan deklarasi seri pengguna dengan keluaran model.
//
// KENAPA DI GO, BUKAN DI SIDECAR:
// sidecar hanya mengirim angka mentah (segmen + probabilitas), Go yang memberi
// cap. Kalau sidecar juga membandingkan, akan ada dua definisi ambang yang bisa
// menyimpang tanpa ketahuan -- aturan lama `qualityOf` berlaku sama di sini.
package infer

import (
	"encoding/json"
	"fmt"
	"os"
)

// AmbangBawaanShareDeklarasi dipakai kalau model_config.json tidak ada.
//
// 0.40 bukan usulan rancangan (0.50). Angka ini diukur:
// implementation/01-declarasi-seri/kalibrasi_ambang.py atas 16 klip
// (val 8 + test 8) menemukan populasi TUMPANG TINDIH -- share tertinggi klip
// SALAH 0.393, terendah klip BENAR 0.375. Ambang 0.50 menolak 5 dari 11 klip
// yang prediksinya BENAR; 0.40 menolak 1 dari 11 dan meloloskan 0 dari 5 yang
// salah. Memilih 0.50 akan membuat pengguna dengan jawaban benar diarahkan
// mengunggah ulang.
const AmbangBawaanShareDeklarasi = 0.40

// ModelConfig adalah bagian `model_config.json` yang dibaca server.
//
// Berkas ini sengaja terpisah dari artefak .pt: ambang harus bisa diubah tanpa
// rebuild, dan nilainya harus bisa dibaca reviewer tanpa membuka biner.
type ModelConfig struct {
	ShareMinimumDeklarasi float64 `json:"share_minimum_deklarasi"`
	Sumber                string  `json:"sumber"`
	Tanggal               string  `json:"tanggal"`
}

// MuatModelConfig membaca ambang dari path; kembali ke bawaan kalau berkas
// tidak ada atau angkanya di luar (0,1).
//
// Fungsi TIDAK gagal keras: server yang tidak bisa start karena satu berkas
// konfigurasi hilang lebih berbahaya daripada ambang yang memakai nilai
// terukur terakhir. Nilai di luar rentang tetap ditolak -- ambang 0 berarti
// semua klip "ambiguous", ambang >= 1 berarti semua "mismatch".
func MuatModelConfig(path string) (ModelConfig, []string) {
	cfg := ModelConfig{ShareMinimumDeklarasi: AmbangBawaanShareDeklarasi}
	if path == "" {
		return cfg, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return cfg, []string{fmt.Sprintf(
			"model_config.json tidak terbaca (%v); ambang share deklarasi memakai %.2f",
			err, AmbangBawaanShareDeklarasi)}
	}
	var disk ModelConfig
	if err := json.Unmarshal(raw, &disk); err != nil {
		return cfg, []string{fmt.Sprintf(
			"model_config.json bukan JSON sah (%v); ambang memakai %.2f",
			err, AmbangBawaanShareDeklarasi)}
	}
	if disk.ShareMinimumDeklarasi <= 0 || disk.ShareMinimumDeklarasi >= 1 {
		return cfg, []string{fmt.Sprintf(
			"share_minimum_deklarasi %.3f di luar rentang (0,1); ambang memakai %.2f",
			disk.ShareMinimumDeklarasi, AmbangBawaanShareDeklarasi)}
	}
	return disk, nil
}

// ShareDeklarasi menghitung porsi DURASI GERAKAN yang jatuh di seri `declared`.
//
// Durasi, bukan jumlah segmen: sidecar memotong timeline menjadi segmen dengan
// panjang berbeda-beda, jadi menghitung segmen akan membobot satu potongan
// pendek sama dengan potongan panjang. Fungsi ini sama dengan yang dipakai
// sidecar untuk `dominant.share`, supaya kedua angka bisa dibandingkan.
//
// Label DITERJEMAHKAN ke seri dulu (lihat SeriDariLabel). Pada model gerakan
// 16 kelas label segmen berbentuk `s2_g3`, sehingga membandingkan label apa
// adanya tidak akan pernah cocok dengan "seri2" dan setiap unggahan berstatus
// mismatch tanpa satu pun error.
//
// Penyebut = total durasi segmen GERAKAN saja. Menghitung persiapan/transisi/
// penutupan sebagai durasi yang dinilai membuat share seri turun hanya karena
// video punya pembukaan lebih panjang -- itu bukan bukti seri lain.
//
// Kembalikan 0 kalau total durasi 0 -- jangan bagi nol dan jangan kembalikan
// nilai karangan.
func ShareDeklarasi(segments []Segment, declared string) float64 {
	per, total := SharePerSeri(segments)
	if total <= 0 {
		return 0
	}
	return per[declared] / total
}

// SeriDominan mengembalikan seri dengan durasi terbesar beserta share-nya.
//
// Pada model gerakan, `res.Dominant.Label` adalah GERAKAN dominan (mis.
// `s2_g3`), bukan seri. Membandingkannya dengan deklarasi akan menuduh
// pengguna salah seri padahal gerakan dominannya memang dari seri yang ia
// deklarasikan. Yang harus dibandingkan adalah agregat seri.
func SeriDominan(segments []Segment) (string, float64) {
	per, total := SharePerSeri(segments)
	if total <= 0 {
		return "", 0
	}
	best, share := "", 0.0
	for s, d := range per {
		if d > share || (d == share && s < best) {
			best, share = s, d
		}
	}
	return best, share / total
}

// BandingkanDeklarasi membuat blok DeclarationMatch dari hasil analisis.
//
// Aturan status:
//   - predicted == declared                  -> "match"     (apa pun share-nya)
//   - share >= ambang tetapi prediksi beda   -> "ambiguous" (deklarasi masuk
//     akal, model memilih yang lain; jangan diterbitkan skor)
//   - selain itu                             -> "mismatch"
//
// `match` didahulukan dari ambang: kalau seri dominan sama dengan deklarasi,
// pengguna tidak perlu diberi status "ambiguous" hanya karena share-nya di
// bawah ambang. Ambang di sini menjawab pertanyaan lain -- "apakah deklarasi
// ini didukung mayoritas durasi walau model memilih seri lain".
//
// `Predicted` DIISI DARI AGREGAT SERI, bukan res.Dominant.Label. Pada model
// gerakan 16 kelas dominan berarti gerakan (`s2_g3`); membandingkannya dengan
// "seri2" membuat semua unggahan mismatch. Agregat seri juga yang membuat
// angka predicted sebanding dengan share_declared di blok yang sama.
func BandingkanDeklarasi(res JobResult, declared string, threshold float64) *DeclarationMatch {
	if declared == "" {
		return nil
	}
	predicted, sharePred := SeriDominan(res.Segments)
	share := ShareDeklarasi(res.Segments, declared)
	m := &DeclarationMatch{
		Declared:       declared,
		Predicted:      predicted,
		ShareDeclared:  share,
		SharePredicted: sharePred,
		Match:          predicted != "" && predicted == declared,
		Threshold:      threshold,
	}
	switch {
	case m.Match:
		m.Status = "match"
	case share >= threshold:
		m.Status = "ambiguous"
	default:
		m.Status = "mismatch"
	}
	return m
}