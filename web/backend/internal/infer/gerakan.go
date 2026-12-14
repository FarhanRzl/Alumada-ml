// Agregasi label gerakan (16 kelas) menjadi seri (4 kelas), untuk deklarasi.
//
// KENAPA FILE INI ADA:
// model per gerakan memberi label `s1_g1`..`s4_g4` (16 kelas). Pengguna
// mendeklarasikan `seri1`..`seri4`. Membandingkan `Segment.Label == declared`
// apa adanya SELALU salah pada model itu -- tidak ada satu pun segmen berlabel
// "seri2" -- sehingga setiap unggahan akan berstatus mismatch dengan share 0,
// tanpa error. Fungsi di sini menerjemahkan label lebih dulu.
//
// PENTING: seri berkas BUKAN seri segmen. Satu berkas "Drill tongkat seri 2"
// memuat 4 gerakan (g1..g4) yang semuanya berawalan `s2_`; satu berkas juga
// memuat segmen non-gerakan (persiapan/transisi/penutupan) yang bukan bagian
// dari 16 kelas dan tidak boleh dihitung sebagai bukti seri apa pun.
package infer

import "strings"

// SeriDariLabel mengembalikan "seri1".."seri4" dari label gerakan `sN_gM`,
// atau "" kalau label itu bukan label gerakan.
//
// Diterima: `s1_g1`, `S1_G1` (kapital tidak dianggap label lain), dan juga
// `seri1` itu sendiri supaya model lama 4 kelas tetap jalan tanpa cabang.
func SeriDariLabel(label string) string {
	l := strings.ToLower(strings.TrimSpace(label))
	if l == "" {
		return ""
	}
	// model lama: label sudah berupa "seriN"
	if strings.HasPrefix(l, "seri") {
		rest := strings.TrimPrefix(l, "seri")
		if len(rest) == 1 && rest[0] >= '1' && rest[0] <= '4' {
			return "seri" + rest
		}
		return ""
	}
	// model gerakan: sN_gM
	if len(l) >= 4 && l[0] == 's' && l[1] >= '1' && l[1] <= '4' &&
		l[2] == '_' && l[3] == 'g' {
		return "seri" + string(l[1])
	}
	return ""
}

// SharePerSeri menjumlahkan DURASI segmen per seri.
//
// Ini yang sebanding dengan `declaration.share_declared`: satu seri bisa
// muncul di beberapa segmen, dan yang diukur adalah porsi waktu, bukan jumlah
// potongan. Segmen non-gerakan (persiapan/transisi/penutupan) TIDAK dihitung --
// kalau ikut, totalnya melebihi durasi gerakan dan share seri jadi lebih kecil
// dari yang sebenarnya.
//
// Segmen dengan label tak dikenal diabaikan, bukan diberi seri karangan.
func SharePerSeri(segments []Segment) (map[string]float64, float64) {
	out := map[string]float64{}
	var total float64
	for _, s := range segments {
		seri := SeriDariLabel(s.Label)
		d := s.End - s.Start
		if seri == "" || d <= 0 {
			continue
		}
		out[seri] += d
		total += d
	}
	return out, total
}