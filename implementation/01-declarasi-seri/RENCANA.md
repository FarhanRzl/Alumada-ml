# 01 — Deklarasi seri & matriks konfusi

Pekerjaan #1. **Tidak butuh rubrik, tidak butuh instruktur. 1-2 hari.**

## Masalah yang ditutup

Hari ini unggahan tidak memberitahu sistem seri apa yang dimaksud. Akibatnya:

- sistem hanya bisa bilang "paling mirip seri apa", bukan "seri yang Anda
  deklarasikan ini benar atau tidak";
- metrik evaluasi yang dipakai adalah `acc_clip` 4 kelas (0.500 pada split uji),
  yang tidak menjawab pertanyaan produk;
- alur "satu unggahan per seri" yang akan dipakai web **tidak tercermin di API
  sama sekali**.

Rancangan §10.1 menetapkan field `declared_series`. Kondisi nyata:
`internal/infer/client.go` hanya punya `SeqLen`, `Stride`, `Labels`;
`handleCreateJob` hanya membaca field `file`.

## Perubahan yang diperlukan

### 1. Kontrak API

```
POST /api/v1/jobs
  multipart:
    file              : video
    declared_series   : "seri1" | "seri2" | "seri3" | "seri4"   (WAJIB)
    assessment_mode   : "classification" | "technical_quality"  (opsional, default classification)
```

`assessment_mode = technical_quality` harus ditolak selama rubrik belum
`disahkan_instruktur` (gerbang G5). Sampai itu, satu-satunya mode yang sah adalah
`classification` — jangan biarkan UI menawarkan mode yang engine-nya belum ada.

### 2. Struktur Go

`AnalyzeRequest` di `internal/infer/client.go` ditambah:

```go
DeclaredSeries   string `json:"declared_series"`
AssessmentMode   string `json:"assessment_mode"`
```

`SidecarOut` di `internal/infer/pytorch.go` **tidak perlu berubah**: deklarasi
bukan input sidecar. Sidecar tetap mengirim probabilitas mentah; Go yang
membandingkan dengan deklarasi. Ini menjaga aturan lama "satu definisi ambang".

`JobResult` ditambah blok terpisah, bukan menyisipkan ke `Dominant`:

```go
type DeclarationMatch struct {
    Declared        string   `json:"declared"`
    Predicted       string   `json:"predicted"`
    ShareDeclared   float64  `json:"share_declared"`   // porsi durasi segmen berlabel deklarasi
    Match           bool     `json:"match"`            // dominant.label == declared
    Status          string   `json:"status"`           // "match" | "mismatch" | "ambiguous"
    Threshold       float64  `json:"threshold"`        // dibaca dari model_config.json
}
```

`status = "ambiguous"` dipakai saat `ShareDeclared >= threshold` tetapi
`dominant.label != declared`. Kasus ini nyata dan sudah terukur: share dominan
sekarang 0.42-0.62, jadi ada klip yang setengahnya satu label dan setengahnya
lain. Menyebutnya "match" atau "mismatch" saja akan menyembunyikan itu.

### 3. Ambang `share_minimum_deklarasi`

Rancangan memakai 0.5 sebagai usul. Angka ini **belum diukur**, jadi jangan
ditanam di Go. Simpan di `web/sidecar/model/model_config.json` supaya bisa diubah
tanpa rebuild:

```json
{
  "share_minimum_deklarasi": 0.5,
  "sumber": "usulan; kalibrasi terhadap 40 klip dengan matriks konfusi di bawah",
  "tanggal": null
}
```

Kalibrasi konkretnya: hitung share(declared) untuk 40 klip, lihat apakah
pemisahan match/mismatch di 0.5 benar-benar memisahkan kasus benar dan salah.
Kalau tidak, ambangnya yang salah, bukan modelnya.

### 4. Matriks konfusi menggantikan `acc_clip`

Skrip baru: `implementation/01-declarasi-seri/matriks_konfusi.py`.

Keluaran yang wajib ada:

| besaran | kenapa wajib |
|---|---|
| matriks 4x4 (baris = dideklarasikan, kolom = diprediksi) | recall per seri; `acc_clip` menyembunyikan satu seri yang selalu salah |
| `recall_seri = diagonal / jumlah baris` | satu angka per seri |
| `peluang_tebak = 0.25` | tanpa ini akurasi tidak bisa dibaca |
| `lift = mean_recall / 0.25` | pembanding minimum |
| `akurasi_selalu_tebak_terbanyak` | lebih ketat dari 1/n untuk sebaran timpang |
| `n_per_sel` | sel dengan n=1 tidak boleh dibaca sebagai kemampuan |
| `share_declared` per klip | dasar kalibrasi ambang §3 |

Metrik yang **tidak boleh** dipakai lagi sebagai metrik utama: `acc_clip` 4 kelas.
Ia tetap dilaporkan sebagai pembanding historis, dengan label jelas.

## Hasil terukur hari ini (split uji, 8 klip)

```bash
source ../.venv/bin/activate
python 01-declarasi-seri/matriks_konfusi.py \
       --json 01-declarasi-seri/hasil_konfusi_test.json
```

```
baris = BENAR (deklarasi), kolom = PREDIKSI
               seri1  seri2  seri3  seri4  total
  seri1        2      0      0      0      2
  seri2        0      1      1      0      2
  seri3        0      1      1      0      2
  seri4        0      0      2      0      2

recall: seri1 1.000 | seri2 0.500 | seri3 0.500 | seri4 0.000
recall rata-rata 0.500 · peluang 0.250 · lift 2.00x
```

**`acc_clip` 0.500 menyembunyikan fakta bahwa seri4 tidak pernah dikenali sama
sekali** — kedua klip seri4 diprediksi seri3. Itu tidak terlihat dari akurasi
agregat, dan justru itu yang perlu diperbaiki sebelum rubrik seri4 dipakai.

Bacaan lain: seri2 dan seri3 saling tertukar 1-1. Pola ini konsisten dengan
temuan audit bahwa fitur memuat sidik ruangan/urutan — model memisahkan "klip
pertama/terakhir" lebih baik daripada gerakannya.

n = 8 klip. Satu klip menggeser recall 0.500. **Jangan kutip sebagai kemampuan
model**; kutip sebagai pengukuran pada n kecil, dengan matriks sebagai bukti
bahwa kegagalan terkonsentrasi di seri4.

### Val vs test: 0.875 vs 0.500

```bash
python 01-declarasi-seri/matriks_konfusi.py --split val
```

```
baris = BENAR, kolom = PREDIKSI
               seri1  seri2  seri3  seri4  total
  seri1        1      1      0      0      2
  seri2        0      2      0      0      2
  seri3        0      0      2      0      2
  seri4        0      0      0      2      2
recall rata-rata 0.875 (7/8) · lift 3.50x
```

Kedua split sama-sama lokasi tahanan (val = lokasi {1,7}, uji = lokasi {5,6}),
jadi 0.875 vs 0.500 adalah dua pengukuran setara yang berbeda hasilnya.

| split | benar | recall | lift |
|---|---|---|---|
| val | 7/8 | 0.875 | 3.50x |
| test | 4/8 | 0.500 | 2.00x |

Pada n=8 vs 8, selisih 7/8 dan 4/8 **tidak signifikan secara statistik**
(Fisher exact dua sisi p = 0.282, dihitung langsung dengan `math.comb` karena
`scipy` tidak ada di venv). Jadi jangan membaca val lebih tinggi sebagai
bukti apa pun. Yang penting: dua split sama-sama sah memberi angka yang berbeda
2x, sehingga satu angka tunggal tidak pernah bisa dikutip tanpa menyebut
splitnya.

Pola yang perlu diperhatikan untuk laporan produk: pada test, semua klip jatuh
ke seri1/seri2/seri3 dan tidak satu pun ke seri4. Pada val, seri4 dikenali
sempurna. Distribusi kolom yang bergeser antar-split itu tanda model memakai
sesuatu yang berbeda antar lokasi — persis confound yang sudah terukur di
`docs/HASIL-UJI-KEBOCORAN-LATAR.md`.

## Uji penerimaan

| uji | syarat |
|---|---|
| request tanpa `declared_series` | 400, pesan menyebut field yang hilang |
| `declared_series` di luar 4 seri | 400, menyebut nilai sah |
| `assessment_mode = technical_quality` dengan rubrik draf | 422, pesan menyebut `status_pengesahan` |
| matriks konfusi dijalankan pada `seq_body_test.npz` | 4x4 lengkap, tiap sel punya n |
| satu seri dipaksa selalu salah (uji buatan) | recall seri itu = 0 terbaca, bukan tersembunyi di rata-rata |

Uji terakhir itu penting: matriks konfusi yang tidak bisa menunjukkan recall 0
sama saja dengan akurasi agregat.

## Berkas yang disentuh

| berkas | perubahan |
|---|---|
| `web/backend/internal/infer/client.go` | `DeclaredSeries`, `AssessmentMode` di request |
| `web/backend/internal/infer/pytorch.go` | isi `DeclarationMatch` setelah sidecar selesai |
| `web/backend/internal/api/server.go` | baca + validasi dua field baru |
| `web/contracts/openapi.yaml` | dokumentasi field |
| `web/sidecar/model/model_config.json` | ambang share (baru) |
| `web/frontend` | pilihan seri wajib sebelum unggah |
| `implementation/01-deklarasi-seri/matriks_konfusi.py` | baru |

## Yang TIDAK dikerjakan di tahap ini

- skor teknik apa pun (butuh rubrik sah)
- segmentasi gerakan (butuh keputusan opsi A/B di audit §2.1)
- perubahan model LSTM

## Risiko

1. **Ambang 0.5 bisa salah.** Kalau share(declared) untuk klip yang benar sering
   di bawah 0.5, sistem akan menolak kasus yang sebenarnya benar. Kalibrasi dulu,
   jangan tanam angka.
2. **Deklarasi membuka jalan pintas baru.** Pengguna bisa mengunggah seri apa pun
   sebagai seri1 dan sistem akan "menilai terhadap rubrik seri1". Karena itu
   `series_mismatch` wajib menghentikan penerbitan skor, bukan hanya memberi
   peringatan.
3. **Confound urutan rekam belum tertutup.** Deklarasi menghapus satu jalur
   (ordinal dalam satu unggahan), tetapi model masih bisa memakai fitur statis.
   Uji lokasi-tebakan di `docs/HASIL-UJI-KEBOCORAN-LATAR.md` harus dijalankan
   ulang setelah data baru masuk.