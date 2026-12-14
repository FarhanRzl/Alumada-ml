# assessment — penilaian indikator rubrik

Paket ini mengubah pengukuran menjadi **penilaian**: ia menjawab "indikator mana
yang menyimpang, seberapa jauh, dan apakah cukup bukti untuk menerbitkan skor",
bukan "gerakan ini mirip kelas apa". Klasifikasi (model LSTM) hanya dipakai
sebelum paket ini, untuk memverifikasi seri yang dideklarasikan.

Tanpa dependensi eksternal. Hanya stdlib — supaya bisa dijalankan di mana saja,
termasuk di CI tanpa torch.

## Berkas

| berkas | isi |
|---|---|
| `contract.py` | bentuk data & aturan: `IndicatorDef`, `Rubric`, `Measurement`, `IndicatorAssessment`, `Finding`, `AssessmentReport`, pemeriksaan alasan unobservable |
| `loader.py` | muat + validasi rubrik JSON; `pastikan_disahkan` (gerbang G5) |
| `criterion_evaluator.py` | satu indikator -> satu `IndicatorAssessment`; gagal keras bila target hilang |
| `scoring.py` | coverage, normalisasi ulang bobot, skor gerakan, skor seri, `assessment_confidence` |
| `recommendation.py` | kode galat + templat tetap; templat draf tidak menampilkan teks |
| `assessment_engine.py` | orkestrasi: segmen + pengukuran -> laporan; gerbang G5/G6/G7 |
| `cli.py` | `--target-hilang`, `--pratinjau`, jalur CSV -> JSON |
| `tests/test_assessment.py` | 53 pemeriksaan, semuanya kasus yang harus menolak atau harus terbit |

## Kontrak satu indikator

Selalu bentuk yang sama, termasuk saat tidak terukur:

```json
{
  "id": "postur_torso_tegak", "nama": "Kemiringan torso", "satuan": "derajat",
  "sumber": "body", "nilai": 4.0, "toleransi": 10.0, "target": null,
  "arah": "makin_kecil_makin_baik", "status": "compliant", "skor_0_1": 0.6,
  "coverage_kontribusi": 0.5, "bobot_rubrik": 0.5, "observability": 0.95,
  "deviation": 4.0, "alasan_unobservable": null, "risiko_observasi": null,
  "n_frames_total": 72, "n_frames_observed": 68
}
```

Saat tidak terukur: `nilai = null`, `skor_0_1 = null`,
`coverage_kontribusi = 0.0`, `status = "unobservable"`, dan
`alasan_unobservable` **wajib** menyebut landmark hilang, persen frame, atau
modul yang belum ada. Alasan seperti "data tidak cukup" ditolak
(`MeasurementRejected`).

## Aturan yang ditegakkan, dan buktinya

| aturan | penegak | uji |
|---|---|---|
| `dua_arah`/`makin_besar_makin_baik` tanpa `target` -> gagal keras | `criterion_evaluator._tolak_bila_target_hilang` | `uji_target_dua_arah` |
| rubrik `!= disahkan_instruktur` -> `technical_score = null` | `loader.pastikan_disahkan` + `assessment_engine.assess` | `uji_rubrik_draf` |
| status `disahkan` tanpa nama/tanggal tetap ditolak | `pastikan_disahkan` | `uji_pengesahan_tidak_lengkap` |
| coverage < ambang -> `score = None`, `status = incomplete` | `scoring.skor_gerakan` | `uji_coverage` |
| bobot dinormalisasi ulang atas indikator teramati | `scoring.skor_ternormalisasi` | `uji_normalisasi` (dihitung tangan) |
| tidak ada nilai default untuk indikator tak lengkap | `criterion_evaluator` (tidak ada `or 0`) | `uji_pengukuran_bertentangan` |
| `boundary_source = proposed` -> tidak diberi skor | `assessment_engine._nilai_gerakan` | `uji_proposed` |
| `share_declared < ambang` -> `series_mismatch` | `assessment_engine.assess` | `uji_series_mismatch` |
| temuan selalu ber-timestamp di dalam segmen | `_temuan_untuk` | `uji_status_dan_temuan` |

**Uji mutasi.** Setiap aturan di atas dibuktikan bisa gagal: mutasi sengaja
(the test suite should fail when the rule is removed) menghasilkan 1-3 uji
gagal per mutasi. Contoh terukur: menghapus pemeriksaan target -> 4 uji gagal;
melonggarkan gerbang G5 -> 1 uji gagal; memakai pembagi 1.0 alih-alih bobot
teramati -> 2 uji gagal.

## Two angka coverage, dan mengapa berbeda

- `coverage` = **minimum** coverage antar gerakan. Satu gerakan yang separuh
  indikatornya tidak teramati membuat skor seri tidak bisa dipercaya walau
  gerakan lain lengkap.
- `coverage_gerakan_berskor` = porsi bobot gerakan yang menghasilkan skor.
  Agregat, dilaporkan terpisah.

Rata-rata tidak dipakai sebagai `coverage` karena ia menyembunyikan gerakan
terlemah — kesalahan yang sama dengan memakai median pada uji stabilitas
segmentasi (`IoU_min` 0.241 tersembunyi di balik median 1.000).

## Pemakaian

```bash
cd web/sidecar

# 1. apa yang menghalangi seri ini dinilai?
python3 -m assessment.cli --rubric ../../implementation/03-rubric/rubrics/seri1.json \
        --target-hilang

# 2. penilaian lengkap (CSV segmen + CSV pengukuran)
python3 -m assessment.cli \
        --rubric rubrik.json --segments segmen.csv --measurements ukur.csv \
        --share-declared 0.71

# 3. pratinjau: evaluasi jalan, technical_score tidak diterbitkan
python3 -m assessment.cli --rubric rubrik.json --segments segmen.csv \
        --measurements ukur.csv --pratinjau

# uji
python3 assessment/tests/test_assessment.py
```

Exit code CLI: `0` berhasil (termasuk `incomplete`/`series_mismatch` — analisis
berhasil, kesimpulannya "tidak bisa dinilai"), `2` rubrik ditolak, `3`
pengukuran ditolak.

## Keadaan rubrik hari ini

`--target-hilang` pada `seri1.json`: **8 indikator** dengan arah `dua_arah`
belum punya `target`. Selama itu belum diisi instruktur, seri 1 **tidak bisa
dinilai sama sekali** — engine gagal keras, bukan menebak. Ini temuan terhadap
rubrik, bukan terhadap engine: `target` adalah angka penilaian, dan tidak ada
cara menurunkannya dari data.

Bersama status `draf`, ada dua hal yang harus diselesaikan instruktur sebelum
skor pertama bisa terbit.
