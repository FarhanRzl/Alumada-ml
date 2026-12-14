# Hasil Integrasi Model Per-Gerakan ke Web

Tanggal: 3 Desember 2026
Model: `lstm_body.pt` 16 kelas (`s1_g1`..`s4_g4`), 368 gerakan / 68 berkas / 14 ruangan
Pendamping: `lstm_body_seri4.pt` (model seri 4 kelas lama, disimpan sebagai cadangan)

Dokumen ini mencatat apa yang **diukur**, bukan apa yang dirancang. Setiap angka
di sini berasal dari perintah yang tercantum dan dapat diulang.

---

## 1. Ringkasan

| Aspek | Hasil | Bukti |
|---|---|---|
| Paritas fitur sidecar vs pipeline latih | **128/128 = 100%** | `uji_paritas.py --semua` |
| Geometri window terpakai | **128 / 16** (dari artefak) | semua uji |
| Determinisme sidecar | **stabil** (3/3, salinan byte-identik sama) | `uji_determinisme.py` |
| Seri benar pada video utuh (68 berkas) | **62/68 = 91%** | `uji_video_utuh.py --semua` (2×) |
| Seri benar pada klip terpotong | **24/24 = 100%** | `kalibrasi_gerakan.py` |
| End-to-end HTTP → Go → sidecar | **struktural LULUS, EXIT 0**; 2/4 `match` pada 4 video D01 | `uji_e2e.sh` |
| Dampak fps sumber | **label gerakan berubah 3/5** (terkontrol); seri 5/5 | `uji_fps.py` |
| Transkode pada 30 fps | **netral 8/8** | `uji_transkode_30.py` |

---

## 2. Paritas fitur: klaim yang sebelumnya tidak terbukti

Sebelum ini, paritas sidecar vs pipeline latih **belum pernah diukur**. Yang ada
hanya pembacaan kode. Sekarang diukur pada **128 klip** (seluruh `eval_val` +
`eval_test`) dengan membandingkan label dominan sidecar terhadap `pred_name`
yang tersimpan di `lstm_body.json`.

```
paritas label: 128/128 = 100%
geometri window: [(128, 16)]
sidecar vs label emas: 85/128 = 66%
```

**Kenapa 100% penting, dan kenapa 66% bukan kegagalan.** Paritas menguji apakah
sidecar mereproduksi apa yang dihitung pipeline latih dari fitur tersimpan.
Hasil 100% berarti jalur video→pose→fitur→window→LSTM setara dengan jalur CSV
pose→fitur→window→LSTM. Angka 66% adalah akurasi model terhadap label anotator
pada klip val+test — dan itu **konsisten** dengan `acc_clip` latih (val 0.6125,
test 0.75; 128 klip = 80 val + 48 test → (49+36)/128 = 0.664).

Paritas juga terbukti pada klip yang **prediksinya salah**: 5 dari 10 klip di
uji awal salah, dan sidecar salah dengan cara yang identik. Kalau paritas hanya
diuji pada klip benar, lulus bisa terjadi karena kebetulan.

Perintah:
```
cd web && ../.venv/bin/python sidecar/uji_paritas.py --semua
```

---

## 3. Geometri window: bug yang tidak bersuara

Model 16 kelas dilatih dengan `seq_len=128`, `stride=16`. Nilai bawaan CLI dulu
48/8 (warisan model seri). Terukur pada `series_01.mp4` (label emas `s1_g1`):

| Geometri | Dominan | Benar? |
|---|---|---|
| 48 / 8 | `s2_g1` | tidak |
| 128 / 16 | `s1_g1` | ya |

Tidak ada error, tidak ada peringatan — hanya label yang salah. Perbaikan:

- `analyze.py`: `--seq-len`/`--stride` default **0** = baca dari artefak;
  `fail("not_ready")` bila artefak tidak menyimpan geometri.
- Output JSON mencantumkan `seq_len`, `stride`, `n_classes`, `best_epoch`.
- Go meneruskan geometri itu ke UI (`JobResult.SeqLen`/`Stride`) dan memberi
  peringatan bila 0 — bukan mengisi angka bawaan.
- Geometri hanya dikirim ke sidecar kalau pemanggil MEMANG meminta nilai
  tertentu; mengirim 0 akan menimpa nilai artefak.

Semua 128 uji paritas melaporkan `(128, 16)`; tidak ada satu pun yang memakai
geometri lain.

---

## 4. Seri pada video utuh

`kalibrasi_gerakan.py` mengukur **klip yang sudah dipotong tepat pada batas
gerakan** dan mendapat 24/24. Pengguna web mengunggah **video utuh** yang
berisi persiapan, transisi, penutupan. Kedua jalur tidak identik, jadi diukur
terpisah oleh `uji_video_utuh.py` atas seluruh 68 berkas — dua kali: sebelum dan
sesudah sidecar menormalkan fps.

| | sebelum normalisasi | sesudah normalisasi |
|---|---|---|
| seri dominan benar | **62/68 = 91%** | **62/68 = 91%** |
| seri1 / seri2 / seri3 / seri4 | 16/17, 15/17, 16/17, 15/17 | sama |
| gagal | 0 | 0 |

Kedua run memberi **prediksi identik pada 68/68 berkas**. Ini bukan berarti
normalisasi tidak berguna — ia berguna tepat di tempat yang diukur §5:

- **label gerakan dominan berubah pada 8/68 berkas** (mis. `s1_g1`→`s3_g1`
  pada `WA_2026-11-28_1820_seri1`), dan
- **jumlah segmen berubah pada 12/68 berkas**.

Ketiga berkas yang berubah labelnya sesuai dengan hasil uji terkontrol §5
(`1820_seri1`, `1820_seri2`, `1820_seri3`) — jadi perubahan itu berasal dari
normalisasi fps, bukan dari derau. Agregasi per seri menyerap perubahan itu
sehingga deklarasi tidak terpengaruh; tampilan per gerakan terpengaruh.

**Temuan yang harus dicatat:** dua berkas D01 (`seri2`, `seri3`) terprediksi
`seri4` dengan share seri deklarasi 0.336 / 0.339. Ini bukan artefak sidecar:

- D01 adalah ruangan dengan LOBO terendah (**0.594**), dan kesalahannya tersebar
  merata 3-4 dari 8 gerakan per berkas — bukan menumpuk pada satu gerakan.
- Sidecar mereproduksi prediksi latih 128/128, jadi angka ini adalah perilaku
  model, bukan divergensi pipeline.
- `uji_sidecar_gerakan.py` pada keempat berkas D01: **2/4** seri benar
  (`seri1` share 0.447, `seri4` share 0.591) dan **2/4** salah.

Artinya: **akurasi tingkat-berkas (91%) jauh lebih tinggi daripada akurasi
tingkat-gerakan (0.765 rata-rata)**, karena satu berkas memuat 8 gerakan dan
sebagian besar harus benar agar seri dominan tepat. Tetapi pada ruangan
tersulit, kesalahan gerakan cukup banyak untuk membalik seri dominan.

---

## 5. Dampak fps sumber: TERBUKTI MENGUBAH LABEL

Pipeline latih menormalkan **semua** klip ke 30 fps CFR di Tahap 4
(`TARGET_FPS = 30`). `seq_len` adalah satuan FRAME, jadi pada sumber 59.9 fps
window 128 frame = 2.13 s, bukan 4.27 s. Sidecar dulu membaca berkas apa adanya.

Rancangan uji memakai tiga jalur agar sebabnya terisolasi:

| Jalur | Perlakuan |
|---|---|
| A | berkas sumber apa adanya |
| B | reencode argumen `cut()` Tahap 4, fps **dipertahankan** |
| C | reencode argumen `cut()` Tahap 4, fps **30** |

B vs C mengisolasi fps; A vs C mencampur fps dengan efek reencode.

Versi pertama uji ini memakai `-vf scale=720:720` yang **tidak ada** di `cut()`;
downscale tambahan itu mengubah piksel sehingga selisihnya tidak bisa
diatribusikan ke fps. Versi itu **dibuang**, bukan dilaporkan.

### Hasil (`uji_fps.py --ulang 2`, 5 berkas, 2 ulangan semua)

Catatan metodologis: skrip ini mula-mula **salah membaca fps** — `ffprobe`
menulis field dalam urutan internalnya, jadi meminta `avg_frame_rate,r_frame_rate`
tetap memberi `r_frame_rate` lebih dulu, dan kode mengambil `o[0]`. Akibatnya
satu berkas VFR dilaporkan **120 fps padahal avg 30.0**. Bug itu diperbaiki
(sekarang tiap field dibaca terpisah); fps di bawah adalah `avg_frame_rate`
yang juga dipakai sidecar.

| Berkas | fps | A asli | B reenc fps sumber | C 30 fps | frame A/B/C |
|---|---|---|---|---|---|
| `WA_2026-11-28_1820_seri1` | 59.96 | `s1_g1` | `s1_g1` | `s3_g1` | 2611/2610/1306 |
| `WA_2026-11-28_1820_seri2` | 59.96 | `s4_g4` | `s4_g4` | `s2_g4` | 1455/1454/728 |
| `WA_2026-11-28_1820_seri3` | 59.96 | `s1_g1` | `s1_g1` | `s4_g4` | 1758/1757/880 |
| `WA_2026-11-28_1820_seri4` | 59.97 | `s4_g4` | `s4_g4` | `s4_g4` | 1199/1199/600 |
| `WA_2026-11-26_1022_seri2` | 30.00 (VFR) | `s2_g1` | `s1_g1` | `s1_g1` | 1670/6680/1670 |

- Determinisme: **5/5** berkas memberi hasil sama pada 2 ulangan.
- B vs C (fps saja): **2/5 sama**, jadi **label gerakan berubah pada 3/5**.
- **Seri tetap sama 5/5.** Semua gerakan dalam satu berkas berasal dari satu
  seri, jadi agregasi per seri tahan terhadap perubahan fps; label per gerakan
  tidak.
- Berkas 5 (VFR, 30 fps rata-rata) menghasilkan 6680 frame di jalur B, bukan
  1670 seperti A dan C. Bukan efek fps melainkan pemakaian `r_frame_rate` saat
  reencode; baris itu tidak dipakai sebagai bukti. Yang membuktikan adalah
  empat berkas 59.96 fps.

### Transkode netral pada 30 fps (`uji_transkode_30.py`, 8 berkas)

| Berkas | A | B (reencode 30 fps) | sama |
|---|---|---|---|
| `D04_seri1` | `s1_g1` | `s1_g1` | ya |
| `D07_seri1` | `s1_g1` | `s1_g1` | ya |
| `D02_seri2` | `s2_g1` | `s2_g1` | ya |
| `D04_seri2` | `s4_g4` | `s4_g4` | ya |
| `D02_seri3` | `s3_g3` | `s3_g3` | ya |
| `D04_seri3` | `s4_g4` | `s4_g4` | ya |
| `D02_seri4` | `s4_g1` | `s4_g1` | ya |
| `D03_seri4` | `s4_g3` | `s4_g3` | ya |

**8/8 netral.** Artinya model tidak sensitif terhadap artefak kompresi pada
berkas yang sudah sesuai distribusi latih; yang sensitif adalah **fps**.

### Konsekuensi: sidecar menormalkan hanya bila perlu

`normalisasi_orientasi()` sekarang memeriksa rotasi **dan** fps:

- rotasi ≠ 0 **atau** |fps − 30| > 0.5 → transkode sekali dengan argumen
  `cut()` Tahap 4 (`fps=30`, `pad=ceil(iw/2)*2`, crf 18) — tanpa
  `scale=720:720`, karena `cut()` juga tidak memakainya.
- sudah 30 fps CFR tanpa rotasi → **diproses langsung**, tanpa transkode.

Verifikasi pada `WA_2026-11-28_1820_seri1` (59.9 fps, sumber `s1_g1`):

```
sebelum: fps 59.9, 2611 frame, s1_g1
sesudah: fps 30.0, 1306 frame, s3_g1, normalized=true
```

`1306` dan `s3_g1` **persis sama** dengan jalur C uji terkontrol. Normalisasi
sidecar bukan implementasi baru yang perlu dipercaya — ia mereproduksi hasil
yang sudah diukur.

Output JSON menambah `normalized` dan `fps` adalah fps **yang dipakai model**
(30.0 setelah normalisasi), bukan fps sumber.

---

## 6. Perubahan kode

### Sidecar (`web/sidecar/`)
- `analyze.py` — geometri dari artefak; output menyertakan geometri; docstring
  menyebut angka 48/8 sebagaiwarisan yang berbahaya.
- `model/lstm_body.pt` — artefak 16 kelas (menggantikan 4 kelas).
- `model/lstm_body_seri4.pt` — model 4 kelas lama, disimpan.
- `model/lstm_body_gerakan.json` — metrik latih model 16 kelas.
- `model/model_config.json` — ambang 0.40 dengan batasannya dicatat ulang untuk
  model 16 kelas.

### Go (`web/backend/`)
- `internal/infer/gerakan.go` — **baru**. `SeriDariLabel` (`s2_g3` → `seri2`),
  `SharePerSeri` (durasi per seri, non-gerakan tidak dihitung).
- `internal/infer/declaration.go` — `ShareDeklarasi` & `SeriDominan` memakai
  agregat seri; `Predicted` bukan `dominant.label`.
- `internal/infer/client.go` — `SharePredicted`, `SeqLen`, `Stride`.
- `internal/infer/pytorch.go` — tidak lagi memaksa 48/8; meneruskan geometri;
  `ModelInfo` memuat angka terukur (LOBO-14 0.765 ± 0.155).
- `internal/api/server.go` — validasi `declared_series`/`assessment_mode`
  sebelum berkas disimpan.
- Tes: `gerakan_test.go` (baru), `declaration_test.go`, `job_declaration_test.go`,
  `pytorch_test.go` — `go build`, `go vet`, `go test` **OK**.

### Frontend (`web/frontend/`)
- `api/client.ts` — `share_predicted`, `seq_len`, `stride`.
- `components/ResultPanel.tsx` — blok deklarasi (status, dua share) dan baris
  geometri window.
- `styles.css` — `.decl` memakai token warna yang sudah ada.
- `components/Uploader.tsx`, `routes/AnalyzePage.tsx` — pemilih seri wajib.
- `tsc -p tsconfig.json --noEmit` **exit 0**.

---

## 7. Perintah reproduksi

```bash
cd '/home/farharzl/Alumada/Machine Learning Project/web'

# paritas fitur pada seluruh klip val+test (128 klip, ~25 menit)
../.venv/bin/python sidecar/uji_paritas.py --semua \
  --json ~/.hermes/cache/scratch/paritas_semua.json

# seri pada video utuh (68 berkas, ~1 jam)
../.venv/bin/python sidecar/uji_video_utuh.py --semua

# ambang share deklarasi untuk model 16 kelas
../.venv/bin/python sidecar/kalibrasi_gerakan.py

# dampak fps sumber (3 jalur A/B/C, 2 ulangan)
../.venv/bin/python sidecar/uji_fps.py --ulang 2

# determinisme sidecar
../.venv/bin/python sidecar/uji_determinisme.py --ulang 3

# end-to-end HTTP -> Go -> sidecar (4 video, satu per seri)
cd backend && ./uji_e2e.sh
```

---

## 8. Yang belum dikerjakan

- **F4/F5 movements** di sidecar/Go belum diimplementasikan.
- **Rubrik G5 masih DRAF** → `assessment_mode=technical_quality` ditolak 422;
  `technical_score` null.
- **Detektor batas gerakan** F1@14f 0.327 vs gerbang 0.90 — movements untuk
  unggahan baru belum bisa diisi otomatis. Rekomendasi tetap: editor batas
  manusia, skor hanya bila `boundary_source=verified`.

Sudah diputuskan dan diterapkan (bukan lagi utang):

- **Normalisasi fps di sidecar** — berkas dengan |fps−30| > 0.5, fps tak
  terbaca, atau rotasi ≠ 0 ditranskode sekali; berkas 30 fps CFR tanpa rotasi
  diproses langsung karena transkode terbukti netral 8/8. Terverifikasi
  mereproduksi hasil uji terkontrol (1306 frame, `s3_g1` pada `1820_seri1`).
- **OpenAPI** sudah memuat `share_predicted`, `seq_len`, `stride`, `n_classes`.
- **Ambang 0.40** dikalibrasi ulang pada 68 video utuh, bukan 24 klip.