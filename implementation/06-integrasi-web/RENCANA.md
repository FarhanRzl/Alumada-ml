# 06 — Integrasi web

Pekerjaan #6. **Setelah tahap 05 jalan.** 1 minggu.

## Yang sudah ada, dan jangan dibangun ulang

| komponen | keadaan | tindakan |
|---|---|---|
| Go API + job manager | jalan, `POST /api/v1/jobs` multipart | tambah field, jangan ganti |
| Sidecar subproses per job | jalan, ~48-53 s per klip 29 s | pertahankan (`os/exec`, bukan HTTP lokal) |
| Pembagian tanggung jawab | sidecar kirim angka mentah, Go beri cap | pertahankan |
| `qualityOf` 0.70/0.40 | satu definisi ambang | pertahankan, jangan duplikasi di sidecar |
| Frontend | unggah + timeline + status | tambah form seri + panel laporan |
| `contracts/openapi.yaml` | ada | perbarui |

## Perubahan kontrak

### Request

```yaml
POST /api/v1/jobs
  multipart/form-data:
    file:             binary   (wajib)
    declared_series:  enum [seri1,seri2,seri3,seri4]   (wajib)
    assessment_mode:  enum [classification, technical_quality]  (default classification)
```

`technical_quality` ditolak 422 selama rubrik seri itu belum
`disahkan_instruktur`. UI tidak boleh menawarkan mode yang akan ditolak — tampilkan
sebagai disabled dengan alasan ("rubrik seri 2 belum disahkan").

### Response

Dua blok terpisah, jangan digabung:

```json
{
  "job_id": "...",
  "declared_series": "seri2",
  "status": "completed",
  "declaration": {
    "declared": "seri2", "predicted": "seri2",
    "share_declared": 0.71, "match": true, "status": "match", "threshold": 0.5
  },
  "classification": {
    "dominant": {...}, "segments": [...], "classes": [...]
  },
  "assessment": {
    "technical_score": 84.5, "coverage": 0.8, "assessment_confidence": 0.8,
    "rubric_version": 1, "rubric_status": "disahkan_instruktur",
    "movements": [...], "findings": [...]
  }
}
```

`assessment` = `null` bila mode `classification`. `classification` tetap ada di
mode `technical_quality` — laporan harus bisa menjelaskan **dasar** penilaian,
dan basis itu adalah segmen yang dihasilkan model.

### Status job

| status | arti | HTTP |
|---|---|---|
| `completed` | skor terbit | 200 |
| `low_quality` | skor terbit tapi observabilitas rendah | 200 |
| `incomplete` | coverage di bawah ambang, skor `null` | 200 (bukan error) |
| `series_mismatch` | seri tidak cocok, skor tidak terbit | 200 |
| `failed` | pemrosesan gagal | 422 + pesan |

`series_mismatch` dan `incomplete` **bukan** HTTP error. Klien meminta analisis;
analisisnya berhasil dan kesimpulannya "tidak bisa dinilai". Membalas 4xx akan
membuat UI memperlakukannya sebagai kegagalan sistem, yang salah.

## Struktur Go

```go
type JobResult struct {
    JobID           string               `json:"job_id"`
    DeclaredSeries  string               `json:"declared_series"`
    Status          string               `json:"status"`
    Declaration     *DeclarationMatch    `json:"declaration,omitempty"`
    Classification  *ClassificationBlock `json:"classification,omitempty"`
    Assessment      *AssessmentResult    `json:"assessment,omitempty"`
    Warnings        []string             `json:"warnings,omitempty"`
    ElapsedMS       int64                `json:"elapsed_ms"`
}
```

`Dominant`/`Segments` yang sekarang pindah ke dalam `ClassificationBlock`. Ini
perubahan yang memecah kompatibilitas, jadi lakukan sekali di awal, bukan
bertahap.

Sidecar mendapat dua argumen baru: `--declared-series`, `--assessment-mode`.
Parameter `--labels` yang sekarang ada tidak dipakai lagi untuk penilaian; ia
tetap diterima agar pemanggil lama tidak pecah.

## Penyimpanan

Per job simpan (dari rancangan §10.4, dengan tambahan yang wajib untuk reproduksi):

```
<workdir>/jobs/<jobID>/
├── source.mp4                    video asli
├── pose_context.json             fps, rotasi diterapkan, resolusi, frames_with_pose
├── classification.json           segmen + probabilitas
├── assessment.json               skor + temuan
├── manifest.json                 {
│                                    "rubric_version": 1,
│                                    "rubric_sha256": "...",
│                                    "model_version": "...",
│                                    "model_sha256": "...",
│                                    "seq_len": 48, "stride": 8,
│                                    "declared_series": "seri2",
│                                    "assessment_mode": "technical_quality"
│                                  }
└── warnings.txt
```

`rubric_sha256` wajib. Tanpa itu, hasil lama tidak bisa direproduksi setelah
rubrik diubah — dan rubrik ini akan diubah berkali-kali selama pengesahan.

Catatan dari proyek ini: `config_sha256 = hash dict json.dumps(sort_keys)`, **bukan**
hash berkas. Memakai hash berkas membuat hasil berubah hanya karena urutan kunci
atau spasi. Simpan hash dict, dan sertakan `rubric_version` sebagai angka manusia.

## Frontend

Urutan layar yang dituju:

1. **Pilih seri** (4 kartu). Wajib sebelum unggah; tombol unggah disabled sampai
   dipilih.
2. **Unggah** + validasi awal di klien (ekstensi, ukuran) dan validasi server
   sebagai penentu.
3. **Status job** dengan progres kasar. Jangan tampilkan progres palsu: sidecar
   tidak mengirim progres per frame ke stdout (stdout adalah kanal JSON). Tampilkan
   "menganalisis" + waktu berjalan, bukan persentase.
4. **Laporan:**
   - `status` job sebagai banner, bukan disembunyikan.
   - skor keseluruhan **atau** `N/A` besar bila `technical_score = null` —
     jangan 0.
   - `coverage` di samping skor, selalu. Skor tanpa coverage menyesatkan.
   - empat skor gerakan, dengan `N/A` per gerakan yang `incomplete`.
   - temuan: `error_code`, indikator, timestamp yang bisa diklik untuk seek,
     nilai terukur vs referensi, satuan, dan `risiko_observasi` bila ada.
   - rekomendasi: templat tetap dari rubrik.
   - panel "dasar penilaian": segmen model + probabilitas, supaya asesor bisa
     melihat dari mana batas gerakan berasal.
5. **Debug (opsional, tersembunyi):** JSON mentah, `rubric_sha256`, `model_sha256`.

Aturan tampilan yang tidak boleh dilanggar:

| situasi | tampilkan |
|---|---|
| `coverage < ambang` | `N/A` + "cakupan pengukuran 60%, minimum 75%" |
| indikator unobservable | `N/A` + alasan konkret, bukan "error" |
| `series_mismatch` | "dideklarasikan seri2, model mengenali seri4 (71% durasi)" + tombol unggah ulang |
| mode `technical_quality` dinonaktifkan | disabled + "rubrik seri X belum disahkan instruktur" |
| `frame_agreement < 1.0` | tampilkan sebagai keraguan di timeline, jangan sembunyikan |

Baris terakhir sudah ada datanya (`window_agreement` per segmen) tetapi belum
dipakai UI. Ia menjelaskan kenapa timeline bisa 10-16 potongan: itu keputusan
model yang konsisten antar-window, bukan kedipan — sudah diuji `--smooth 0` vs
`--smooth 15` menghasilkan identik pada `series_02`.

## Uji penerimaan

| uji | syarat |
|---|---|
| request tanpa `declared_series` | 400, pesan menyebut field |
| mode `technical_quality` + rubrik draf | 422, pesan menyebut `status_pengesahan` |
| `assessment` null di mode `classification` | klien tidak crash |
| `technical_score = null` | UI menampilkan `N/A`, bukan 0 (uji di DOM, bukan di JSON) |
| `series_mismatch` | UI menampilkan banner + tombol ulang, bukan "gagal" |
| `go test ./...` + `go vet ./...` | bersih |
| `tsc --noEmit` + `vite build` | bersih |
| uji jalur HTTP nyata | satu unggahan asli menghasilkan JSON yang sama dengan pemanggilan sidecar langsung |

Uji terakhir itu penting: tanpa membandingkan jalur HTTP dengan sidecar langsung,
perbedaan kecil di antara keduanya (mis. argumen yang tidak diteruskan) tidak
terlihat karena keduanya "berhasil".

## Beban dan skala

Satu job = satu proses Python, ~48-53 s per klip 29 s (CPU mesin ini). Dengan
`technical_quality` biayanya naik karena ada evaluasi indikator — perkirakan
+5-10 s, bukan penggandaan. Batas skala hari ini: 3-4 job bersamaan sebelum CPU
menjadi penentu, dan tidak ada antrean.

Kalau perlu skala: sidecar menetap + queue, bukan menjalankan lebih banyak proses.
Rancangan §14.4 sudah menanyakan ini; jawabannya butuh pengukuran, bukan perkiraan.

## Yang tidak dikerjakan di sini

- menyimpan riwayat penilaian per praktisi (butuh identitas, di luar cakupan)
- autentikasi/otorisasi (tidak disebut rancangan)
- video referensi sebagai pembanding di UI (butuh referensi yang disahkan)