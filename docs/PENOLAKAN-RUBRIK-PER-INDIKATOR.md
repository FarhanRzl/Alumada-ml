# Penolakan Rubrik Per-Indikator Tidak Lagi Membatalkan Seluruh Evaluasi

**Status:** selesai
**Terkait:** kontrak penilaian T01, pemisahan status di LSP (T20)

---

## 1. Perilaku sebelumnya

`evaluasi_gerakan` melempar `RubricRejected` begitu menemukan satu indikator
yang definisinya cacat — misalnya `arah: dua_arah` tanpa `target`:

```python
# sebelum
for ind in movement.indicators:
    hasil.append(evaluasi_indikator(ind, m))   # RubricRejected naik ke atas
```

Rubrik repo saat ini punya 7–10 indikator tanpa `target` per seri, sehingga
**setiap** pemanggilan `assess()` gagal total. Nilai indikator lain yang sudah
terukur ikut hilang meski pengukurannya benar.

Efeknya terlihat di LSP: job ditandai `FAILED`, 19 gerakan hasil segmentasi dan
seluruh observasi yang sah ikut terbuang.

## 2. Perilaku sekarang

```python
def evaluasi_gerakan(movement, measurements) -> tuple[list, list[str], float]:
    ...
    try:
        hasil.append(evaluasi_indikator(ind, m))
    except RubricRejected as e:
        penolakan.append(str(e))
        bobot_tak_dinilai += ind.bobot
    return hasil, penolakan, bobot_tak_dinilai
```

- Indikator cacat definisi **tidak menghasilkan** `IndicatorAssessment`.
- Alasannya masuk `report.penolakan`, di depan temuan lain.
- Indikator lain pada gerakan yang sama **tetap dievaluasi**.
- Skor teknik tetap `null` (tidak ada skor tanpa rubrik sah).

`MeasurementRejected` **tetap** menghentikan evaluasi: itu menandakan lapisan
pengukuran mengirim data tidak konsisten, dan melanjutkannya akan menghasilkan
angka dari data rusak.

## 3. Coverage tidak boleh naik

Indikator yang ditolak keluar dari daftar, sehingga penyebut coverage mengecil
dan coverage **naik**. Rubrik yang lebih cacat akan terlihat lebih lengkap —
kebohongan yang menguntungkan.

Karena itu bobot indikator yang ditolak tetap masuk penyebut:

```python
def hitung_coverage(indicators, *, bobot_tak_dinilai=0.0):
    total = sum(i.bobot_rubrik for i in indicators) + bobot_tak_dinilai
```

`hitung_coverage` dan `skor_gerakan` menerima parameter yang sama, dan
`_nilai_gerakan` meneruskannya, supaya coverage pada laporan dan pada gerakan
tidak bisa berbeda.

## 4. Uji

`assessment/tests/test_assessment.py` — **58 lulus, 0 gagal**.

Uji yang berubah (perilaku sengaja diubah):

| Uji | Sebelum | Sesudah |
|---|---|---|
| `uji_target_dua_arah` | `HarusGagal(RubricRejected)` | penolakan dilaporkan; indikator lain tetap dievaluasi |
| rubrik asli seri1 tanpa target | gagal keras, seluruh hasil hilang | penolakan per indikator; skor tetap tidak terbit |
| rubrik asli semua terukur 1.0 | tetap `HarusGagal` | `technical_score` tetap `null`, penolakan dilaporkan |

Yang **tidak** dilunakkan: tidak ada target default diisi otomatis, dan tidak
ada skor yang terbit.

## 5. Contoh keluaran nyata

Dari job LSP `UofsijYD9E2PmzeobMeTno` (seri2, rubrik draf):

```
status: incomplete
ai_technical_score: null
coverage: 0.25
penolakan:
  - rubrik seri2 v1 berstatus 'draf', bukan 'disahkan_instruktur'
  - indikator 'rotasi_torso': arah 'dua_arah' wajib punya 'target' di rubrik,
    tetapi field itu tidak ada. Engine tidak mengisi target default.
```

Dua sebab terpisah terbaca sekaligus — sebelumnya hanya yang pertama kebetulan
ditemukan yang terlihat.
