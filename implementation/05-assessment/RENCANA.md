# 05 — Assessment engine

Pekerjaan #5. **SELESAI sebagai kode (T01).** Berkas ada di
`web/sidecar/assessment/` dengan README sendiri. 53 uji lulus, semuanya kasus
yang harus menolak atau harus terbit. Engine tidak menerbitkan skor selama
rubrik masih `draf` atau `target` untuk arah `dua_arah` belum diisi.

Verifikasi:

```bash
cd web/sidecar && python3 assessment/tests/test_assessment.py     # 53 lulus
python3 -m assessment.cli --rubric ../../implementation/03-rubric/rubrics/seri1.json \
        --target-hilang                                            # 8 target kosong
```

Temuan terhadap rubrik: `seri1..4` belum punya `target` untuk 8 indikator
ber-arah `dua_arah`. Selama itu kosong, seri tidak bisa dinilai sama sekali —
engine gagal keras dan tidak menebak. Lihat `web/sidecar/assessment/README.md`.

Sisa yang BELUM dikerjakan: menyambung engine ke HTTP (task T10), memakai
`coverage`/`findings` di UI (T11), mengesahkan templat rekomendasi.

## Bentuk yang harus dibuat

```
web/sidecar/assessment/
├── assessment_engine.py     orkestrasi: muat rubrik, panggil evaluator, hitung skor
├── criterion_evaluator.py   satu indikator -> {nilai, status, alasan}
├── scoring.py               agregasi berbobot + coverage
└── recommendation.py        temuan -> rekomendasi rule-based
```

Semua di dalam sidecar (Python), bukan Go. Alasannya: seluruh besaran yang dinilai
ada di matriks fitur yang hanya hidup di proses Python; memindahkannya ke Go
berarti menyerialisasi 85 kolom per frame lewat JSON. Go tetap memberi cap status
job dan menyimpan hasil.

## Kontrak per indikator

`criterion_evaluator` menerima satu indikator dari rubrik + slice fitur segmen,
dan mengembalikan **selalu struktur yang sama**:

```python
{
  "id": "postur_torso_tegak",
  "nilai": 12.4,                       # None bila unobservable
  "satuan": "derajat",
  "toleransi": 15.0,
  "status": "compliant",               # compliant|needs_improvement|unobservable
  "coverage_kontribusi": 0.3,          # bobot indikator ini (0 bila unobservable)
  "alasan_unobservable": None,         # wajib terisi bila status unobservable
  "risiko_observasi": "<dari rubrik>"  # diteruskan ke temuan
}
```

Aturan keras:

1. `status = unobservable` **wajib** punya `alasan_unobservable` yang menyebut
   penyebab konkret (landmark X hilang di N% frame / modul stick belum ada).
   Alasan generik "data tidak cukup" tidak diterima.
2. `nilai = None` bila dan hanya bila status unobservable. `nilai = 0` adalah
   nilai sah dan harus dibedakan.
3. `risiko_observasi` dari rubrik **diteruskan** ke laporan. Kalau evaluator
   menilai `rotasi_torso` dari lebar bahu, laporan harus memuat kalimat bahwa
   proksi itu tidak bisa memisahkan putaran dari jarak.

Poin 3 adalah yang paling mudah dilupakan dan paling merusak: indikator yang
"terukur" tetapi proksinya lemah menghasilkan angka yang terlihat sah.

## Scoring: satu-satunya implementasi aturan ini

```python
def skor_gerakan(indikator):
    teramati = [x for x in indikator if x["status"] != "unobservable"]
    coverage = sum(x["coverage_kontribusi"] for x in teramati)
    if coverage < ambang["coverage_minimum"]:
        return {"score": None, "coverage": coverage, "status": "incomplete"}
    # normalisasi ulang bobot yang tersisa
    total_w = sum(x["coverage_kontribusi"] for x in teramati)
    s = sum(x["skor_0_1"] * x["coverage_kontribusi"] / total_w for x in teramati)
    return {"score": round(100 * s, 2), "coverage": coverage, "status": "scored"}
```

`skor_0_1` per indikator dihitung dari `nilai`, `toleransi`, `arah`:

| arah | skor |
|---|---|
| `makin_kecil_makin_baik` | `clamp(1 - deviasi/toleransi, 0, 1)` |
| `makin_besar_makin_baik` | `clamp(1 - deviasi/toleransi, 0, 1)`, deviasi = |target - nilai| |
| `dua_arah` | `clamp(1 - |nilai - target|/toleransi, 0, 1)` |

`target` untuk `dua_arah` harus ada di rubrik. Rubrik draf sekarang menyebut
`toleransi` tetapi **belum semua menyebut `target`** — itu harus dilengkapi
sebelum engine bisa jalan. Untuk `makin_kecil_makin_baik` targetnya 0 secara
implisit.

## Bentuk hasil yang dikirim ke Go

```json
{
  "declared_series": "seri1",
  "status": "completed",
  "technical_score": 84.5,
  "assessment_confidence": 0.8,
  "coverage": 0.8,
  "rubric_version": 1,
  "rubric_status": "disahkan_instruktur",
  "movements": [
    {"movement_id": 1, "start": 0.0, "end": 2.4, "score": 90.0,
     "coverage": 0.8, "status": "compliant",
     "indicators": [{"id": "postur_torso_tegak", "nilai": 12.4, "status": "compliant"}],
     "findings": []}
  ],
  "summary": {"total_movements": 4, "assessed_movements": 4, "improvement_count": 1}
}
```

Nilai `null` (JSON) untuk `technical_score` adalah **kontrak**, bukan error.
`*float64` di Go sudah membedakan null dari 0. Jangan pernah mengirim 0 sebagai
pengganti null.

## `assessment_confidence`: definisi yang tidak boleh dicampur

Rancangan §7.5 melarang mencampur skor teknik dengan confidence. Karena itu:

```
assessment_confidence = coverage * min_k(observability_k)
```

bukan rata-rata confidence deteksi MediaPipe, dan bukan confidence model LSTM.
Alasannya: indikator terlemah yang menentukan apakah skor boleh dipercaya.
Rata-rata akan menutupi satu indikator yang observabilitasnya 0.2.

`observability_k` per indikator = porsi frame segmen di mana seluruh landmark
yang dibutuhkan punya `visibility >= MIN_VISIBILITY (0.5)`.

## Recommendation: rule-based, bukan generasi bebas

Rancangan §8 sudah menulis ini. Implementasinya: setiap `error_code` di rubrik
punya satu templat rekomendasi tetap. Tidak ada pemanggilan model bahasa.

Alasannya bukan selera: rekomendasi teknik tanpa dasar SOP adalah nasihat yang
bisa menyesatkan praktisi, dan tidak ada cara mengauditnya. Templat tetap bisa
diperiksa instruktur satu per satu sebelum dirilis.

Format temuan (dari §8, dengan tambahan `coverage`):

```json
{
  "error_code": "FOOT_POSITION_DEVIATION",
  "criterion": "kedalaman_kuda_kuda",
  "movement_id": 3,
  "timestamp_start": 5.2, "timestamp_end": 5.8,
  "measured_value": 0.42, "reference_value": 0.35, "deviation": 0.07,
  "unit": "torso",
  "confidence": 0.91,
  "observability": 0.88,
  "recommendation": "<templat tetap dari rubrik>"
}
```

`confidence` di sini adalah keyakinan pengukuran (visibilitas landmark), bukan
keyakinan model LSTM. Model LSTM tidak memberi masukan ke skor sama sekali.

## Gerbang G5 dan G6

```python
# G5: rubrik harus sah
if rubrik["status_pengesahan"] != "disahkan_instruktur":
    raise SystemExit(
        f"rubrik {rubrik['series']} v{rubrik['versi']} masih "
        f"'{rubrik['status_pengesahan']}'. technical_score tidak boleh diterbitkan "
        "dari rubrik yang belum disahkan instruktur."
    )

# G6: coverage
if coverage < rubrik["ambang"]["coverage_minimum"]:
    ...  # score = None, status = "incomplete"
```

Keduanya harus diuji dengan kasus yang **harus** ditolak. Rubrik draf -> engine
berhenti. Coverage 0.5 dengan ambang 0.75 -> score None, bukan 50.

## Uji penerimaan

| uji | syarat |
|---|---|
| rubrik draf | `SystemExit`, pesan menyebut `status_pengesahan` |
| indikator stick belum ada | `unobservable` + alasan menyebut modul belum ada |
| coverage < ambang | `technical_score = null`, `status = incomplete` **BUKAN 0** |
| coverage >= ambang | skor terbit, `coverage` ikut di laporan |
| satu indikator dihapus dari rubrik | bobot tersisa dinormalisasi, skor tetap 0..100 |
| seri tidak cocok (dari tahap 01) | engine tidak dipanggil sama sekali |
| `Σ skor indikator` cocok manual | hitung tangan pada satu kasus sintetis, bandingkan |
| temuan selalu ber-timestamp | 100% temuan punya start+end di dalam segmen |

Uji baris ke-4 dan ke-7 adalah yang paling sering dilewatkan: skor yang
normalisasinya salah tetap terlihat masuk akal (selalu 0..100), dan hanya
perhitungan tangan pada satu kasus yang menangkapnya.

## Yang tidak dikerjakan di sini

- mengubah ambang rubrik (itu milik instruktur)
- memberi skor pada data yang seri nya tidak cocok
- memakai output LSTM sebagai indikator (model hanya untuk tahap 01)