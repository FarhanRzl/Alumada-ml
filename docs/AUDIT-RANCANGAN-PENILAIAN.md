# Audit Rancangan Teknis vs Kondisi Sistem Sebenarnya

Tanggal: 29 Nov 2026. Sumber rancangan: `~/Downloads/Rancangan_Teknis_Penilaian_Drill_Tongkat_Polri.pdf`.
Sumber fakta: kode di repo + pengukuran ulang pada `kaggle-upload/2-pose/pose_all.csv`
(41.392 baris, 40 klip, 4 kelas) dan `kaggle-upload/3-manifest/metadata/clips_manifest.csv`.

Batas: dokumen ini menilai **kelayakan teknis**, bukan isi SOP. Semua yang
menyangkut kriteria gerakan tetap milik instruktur.

---

## 0. Dua kesalahan OCR di PDF — periksa ulang ke sumber

Tabel §3 dan §7.3 kena geser baris saat ekstraksi PDF. Sebelum dijadikan acuan:

1. **§3 pemetaan seri tidak sejajar.** Baris 3 terbaca "Seri 3 | tangan | Rangkaian
   tangkisan dengan pegangan dua" dan baris 4 "Seri 4 | loncatan, dan putaran |
   ...". Frasa "pegangan dua" dan "loncatan, dan putaran" jelas milik baris yang
   berbeda. Baca ulang tabel aslinya.
2. **§7.3 rumus skor terpotong.** Yang terbaca: `S_series = sum(lambda_m * S_series :
   skor akhir S_m : skor masing-masing ...)`. Rumus sebenarnya hampir pasti
   `S_series = Σ λ_m · S_m`.

Kedua hal ini bukan temuan teknis, tetapi kalau lolos ke dokumen turunan
(`SOP-MOTION-MAPPING.md`, `RUBRIC-TECHNICAL.md`) ia jadi salah kutip permanen.

---

## 1. Yang konsisten dengan sistem sekarang — tidak perlu diubah

| Rancangan | Kondisi nyata | Verdict |
|---|---|---|
| Pertahankan preprocessing ffprobe/FFmpeg + normalisasi orientasi | sudah ada di `analyze.py::normalisasi_orientasi`, wajib karena PyAV mengabaikan display-matrix | benar, jangan disentuh |
| MediaPipe 13 landmark sebagai baseline | sudah; `schema.BODY_POINTS` = 13 titik (nose, bahu, siku, pergelangan, pinggul, lutut, pergelangan kaki) | benar |
| Matriks (T, 85) dipertahankan sebagai baseline | `mode_width("body")` = 85 | benar |
| Window 48/8 **bukan** batas gerakan | sudah dibuktikan: window bertumpang tindih 40/48, segmen dari batas window saling menimpa 1.3 s (diukur di `series_01`) | benar, dan sudah diperbaiki lewat voting per frame |
| LSTM lama jadi baseline, **bukan** penentu skor teknik | artefak `lstm_body.pt` 23.876 parameter, akurasi uji 8 klip 0.500 (lift 2.0x) | benar |
| Confidence ≠ skor teknik | sekarang confidence hanya dipakai untuk cap `ok/low/unsure`; tidak pernah masuk skor | benar |
| Simpan FPS asli, resampling menjaga timestamp | sudah; `pres.fps_used` dicatat, segmen terakhir dipotong ke durasi nyata | benar |
| Kamera depan = observasi 2D, jangan klaim 3D | belum ada kode yang mengklaim 3D; batasan ini perlu ditulis di UI | benar |
| Satu job = satu proses Python; ~48–53 s untuk klip 29 s | sudah terukur | benar, dan §14.4 menandainya sebagai baseline historis |

Arsitektur Go + Python sidecar + frontend yang ada juga sesuai. Tidak ada alasan
membangun ulang.

---

## 2. Tiga hal yang bertabrakan dengan data

### 2.1 "Empat gerakan per seri" tidak ada di data yang sudah direkam

Rancangan §1, §3, dan §6 seluruhnya bertumpu pada asumsi **satu klip = satu
rangkaian berisi empat gerakan**. Data 40 klip tidak berbentuk begitu.

Pengukuran ulang pada 40 klip (`pose_all.csv`, deteksi puncak kecepatan sendi
ternormalisasi torso, jarak minimum 0.35 s):

| label | n | durasi median | durasi min–max | puncak gerak median | puncak min–max |
|---|---|---|---|---|---|
| seri1 | 10 | 41.5 s | 22.0–66.8 | **29.5** | 12–49 |
| seri2 | 10 | 27.9 s | 20.6–47.6 | **22.0** | 13–36 |
| seri3 | 10 | 29.9 s | 21.1–48.8 | **22.5** | 14–42 |
| seri4 | 10 | 27.0 s | 16.0–59.5 | **22.5** | 7–40 |

- **40/40 klip punya ≥ 4 puncak; median 23 puncak per klip.** Ini rekaman
  latihan berulang (drill berulang 20–30 kali), bukan rangkaian empat gerakan
  berbeda.
- Durasi berkisar 16.0–66.8 s (4.2x). Kalau empat gerakan berdurasi kira-kira
  sama, pembagian temporal sederhana (25% per gerakan) memberi segmen 4–17 s —
  rentang yang tidak masuk akal untuk satu gerakan.

**Konsekuensi:** memaksakan "4 skor gerakan" pada data seperti ini berarti tiga
batas dipilih dari ~23 kandidat puncak, tanpa satu pun label batas untuk diuji.
Tidak ada cara mengukur apakah batasnya benar. Skor per gerakan akan terlihat
seperti hasil, padahal isinya aritmetika atas segmen yang batasnya ditebak.

**Dua jalan yang sah, pilih sadar:**

| opsi | yang dibutuhkan | biaya | risiko |
|---|---|---|---|
| A. Rekam ulang sesuai rancangan (1 klip = 4 gerakan, jeda jelas) | 40+ klip baru, 12–20 s/klip, batas ditandai saat rekam | rekam ulang, tapi paling murah secara teknis | data lama jadi tidak kompatibel (tidak bisa digabung) |
| B. Pertahankan data drone berulang, ubah definisi unit | "siklus" bukan "gerakan": 4.000+ siklus sudah ada | nol biaya rekam | rubrik per siklus, bukan per gerakan; skor keseluruhan = agregat siklus |

Rekomendasi: **B dulu sebagai baseline yang bisa diuji sekarang, A sebagai target
akhir.** Alasan: B memberi angka dalam hitungan hari, A butuh rekaman baru
sebelum satu baris pun bisa divalidasi. Dan B menguji bagian yang paling berisiko
(reference matching + DTW) tanpa menunggu data.

### 2.2 "Empat gerakan" membuat asumsi sub-segmen yang tidak pernah diukur

Rancangan §6.1 langkah 4 "mencocokkan urutan fitur dengan template gerakan
referensi" dan §6.2 DTW mengasumsikan empat template referensi per seri. Belum
ada satu pun template. Yang ada: 10 klip per seri, dan itu **10 pelaksanaan yang
berbeda-beda**, bukan 10 klip yang bisa dirata-ratakan menjadi satu acuan.

DTW terhadap satu template memilih siapa pun yang merekam template itu sebagai
"benar". Ini bukan risiko teoretis: rentang puncak per seri 7–49 pada klip
berdurasi mirip menunjukkan tempo antar-praktisi berbeda jauh. Template tunggal
akan menghukum praktisi yang lebih lambat/cepat, bukan yang salah teknik.

Minimum untuk DTW: **≥3 praktisi per seri** sebagai template, dan jarak dilaporkan
terhadap yang terdekat (bukan rata-rata template, yang tidak punya arti di ruang
DTW).

### 2.3 Confound yang sudah terukur tetap berlaku pada rancangan ini

Rancangan menaruh seluruh bobot pada rubrik, tetapi angka yang akan dilaporkan
masih bisa berasal dari tempat rekaman:

| uji | angka | artinya |
|---|---|---|
| fitur (T,85) menebak **lokasi**, 10 kelas, leave-one-clip-out | 0.650 (peluang 0.100) | sidik ruangan kuat, 6.5x acak |
| resolusi kamera saja | 0.300 | 4 resolusi berbeda cukup memisahkan lokasi |
| baseline "tebak seri = urutan rekam dalam fold" | **1.000** | urutan rekam menjelaskan semuanya bila dipakai |
| setelah penanda lokasi dibuang (pusatkan per lokasi) | 0.675 vs null 0.232, z=5.6 | ada sinyal gerakan nyata, tapi lebih kecil |
| `series_02` pada 720x1280 vs 540x960 | `seri1 (0.463)` → `seri2 (0.420)` | model dekat batas keputusan |

Implikasi untuk rancangan penilaian: skor teknik yang memakai fitur global
(skala tubuh, posisi di frame, panjang tongkat dalam piksel) akan **ikut berubah
kalau kamera diubah**, walaupun tekniknya identik. §5.5 sudah menulis "fitur harus
dinormalisasi dengan metode yang konsisten" — itu perlu dipertegas menjadi aturan
yang bisa diperiksa:

- setiap besaran panjang/posisi dinyatakan dalam **satuan torso klip itu**,
  bukan piksel dan bukan meter absolut;
- setiap ambang toleransi disimpan bersama resolusi & jarak kamera tempat ia
  dikalibrasi, dan ditolak kalau kamera di luar rentang itu;
- uji wajib: satu klip yang sama, diskalakan ke 3 resolusi, **skor harus sama
  dalam batas toleransi**. Kalau tidak, ambangnya bergantung kamera, bukan
  gerakan.

---

## 3. Temuan teknis per bagian

### §4 & §10 — `declared_series` belum ada di mana pun

Rancangan menulis `POST /api/v1/jobs` dengan `{"declared_series": "seri1",
"assessment_mode": "technical_quality"}`. Kondisi nyata: `internal/infer/client.go`
hanya punya `SeqLen`, `Stride`, `Labels`; `handleCreateJob` hanya membaca field
`file`. Tidak ada field deklarasi.

Menambahkannya bukan pekerjaan kosmetik — ia mengubah arti keluaran. Tanpa
deklarasi, sistem hanya bisa bilang "paling mirip seri apa". Dengan deklarasi,
sistem bisa bilang "ini dideklarasikan seri2, dan gerakan-gerakannya dinilai
terhadap rubrik seri2". Yang kedua itu yang dirancang.

Konsekuensi yang perlu diputuskan sebelum coding: kalau `declared_series = seri2`
tetapi model bilang `seri4` dengan share 0.7, **skor teknik tetap dihitung atau
ditolak?** Rancangan §7.5 menjawab "tolak atau tandai tidak tersedia", tetapi
ambangnya belum ada. Usul konkret: tolak skor bila `share(declared) < 0.5`,
laporkan `status: "series_mismatch"` dengan angka share-nya, bukan skor nol.

### §5.3 — anotasi tongkat harus tiga titik, bukan dua

Rancangan §5.3 ("Untuk tongkat berbentuk T, dua titik ujung saja mungkin tidak
cukup") **benar dan ini blocker**. `schema.STICK_POINTS = ("stick_a", "stick_b")`
hanya dua titik, dan CSV `STICK_CSV_COLUMNS` sudah terikat pada 2 titik × (x, y,
conf). Untuk tongkat T dibutuhkan minimal tiga: ujung badan, pertemuan T, ujung
pegangan.

Itu berarti mengubah skema CSV + `block_width("stick")` (sekarang 13 kolom:
`stick_xy` 4, `stick_polar` 3, `stick_dpolar` 3, `stick_vis` 2, `stick_available` 1).
Bobot YOLO yang ada tidak ada di repo, jadi tidak ada yang perlu dimigrasi —
justru waktu yang tepat untuk memutuskan jumlah titik sebelum anotasi dimulai.
Setelah 40 klip dianotasi dengan 2 titik, mengubah ke 3 titik = anotasi ulang.

### §5.3 — urutan eksperimen E1–E5 sebaiknya tidak sejajar

Rancangan menaruh lima metode sejajar. Dari sisi biaya, itu keliru:

| metode | butuh anotasi | bisa jalan hari ini |
|---|---|---|
| E1 YOLO bbox | bbox saja | ya, kalau bobot tersedia — **tidak** |
| E4 OpenCV klasik | tidak ada | ya, hari ini, nol anotasi |
| E2 segmentasi | mask per frame | tidak |
| E3 keypoint | 3 titik per frame | tidak |
| E5 hybrid | E1/E3 + tracker | tidak |

**E4 bisa dijalankan sekarang tanpa satu pun anotasi.** Proyek sudah punya
`scripts/latar_cluster.py` dan `annotasi/stick_hough.py` / `stick_dark.py` — jadi
baseline non-DL sudah pernah disentuh. Jalankan E4 lebih dulu untuk mengukur
seberapa jauh ambang klasik gagal (kontras, oklusi, motion blur). Hasilnya
menentukan apakah anotasi E3 layak dibayar. Menjalankan E1–E5 bersamaan berarti
membayar anotasi sebelum tahu apakah tongkat memang bisa diukur.

Perhatikan juga: **metrik §9.2 menilai detektor, bukan penilaian teknik.** mAP
tinggi bisa datang dari deteksi yang selalu benar di 3 titik tetapi tidak cukup
presisi untuk mengukur sudut 5°. Rancangan §9.2 sudah menulis "dipilih berdasarkan
kontribusinya terhadap fitur penilaian teknik, bukan mAP saja" — perlu angka
konkret: `Orientation MAE` maksimum yang masih bisa membedakan teknik benar vs
salah. Itu ditentukan rubrik, jadi E4/E3 tidak bisa disimpulkan sebelum rubrik ada.

### §7.3–7.4 — bobot dan skor: satu masalah aritmetika yang harus diselesaikan

Rancangan menulis `Σ w_i = 1` per gerakan dan `Σ λ_m = 1` antar gerakan, plus
"indikator unobservable tidak boleh otomatis diberi nol". Kedua aturan itu
**saling bertabrakan** dan rancangan belum menetapkan mana yang menang.

Contoh: 5 indikator, w = 0.2 masing-masing. Satu indikator unobservable.
Pilihan yang mungkin:

| kebijakan | hasil | masalah |
|---|---|---|
| unobservable = 0, bobot tetap | skor 0.8 dari maksimum | menghukum praktisi karena kamera, bukan teknik |
| unobservable dibuang, bobot dinormalisasi ulang | skor dari 4 indikator, bobot 0.25 | skor jadi tidak sebanding antar-klip kalau jumlah teramati beda |
| skor dilaporkan dengan `n_observable` dan `coverage` | skor + konteks | pembaca bisa membandingkan yang sebanding |

Yang ketiga adalah satu-satunya yang tidak menyesatkan. Konsekuensi: **skor tidak
boleh satu angka tanpa `coverage`.** Kalau `coverage < ambang` (usul 0.75),
`technical_score = null` dan status `incomplete` — persis seperti §12 yang menulis
"N/A, bukan angka nol". Rancangan sudah benar soal prinsipnya; yang belum ada
adalah aturan normalisasi ulangnya.

`assessment_confidence` di §10.2 juga perlu didefinisikan ulang. Nilai 0.91 dalam
contoh tampak seperti gabungan, padahal §7.5 melarang mencampur. Usul:
`assessment_confidence = coverage × min(observability_indikator)`, **bukan** ratarata
confidence deteksi — karena indikator terlemah yang menentukan apakah skor itu
boleh dipercaya.

### §6.2 — DTW menghasilkan jarak, dan jarak bukan skor

Rancangan sudah menulis ini dengan benar ("DTW menghasilkan jarak/biaya alignment,
bukan skor kualitas teknik secara langsung"). Yang belum ada: **kalibrasi
jarak→skor**. Itu fungsi monoton yang harus diestimasi dari pasangan
(jarak DTW, skor asesor). Tanpa ≥30 pasangan, fungsi itu tebakan.

Konsekuensi praktis: Stage 9 (`scripts/stage9_human_validation.py`) sekarang
menerima `skor_asesor` 1–5 per **klip**. Untuk penilaian per gerakan, kontrak itu
harus naik ke per gerakan: `clip,movement_id,skor_asesor`. Kalau tidak, semua
kalibrasi DTW akan berjalan pada resolusi klip dan skor per gerakan tidak punya
pembanding. Ini perubahan kontrak kecil tapi mahal kalau terlambat — asesor harus
menilai ulang.

### §14.3 — target "≥90% segmentasi" tidak bisa diukur dengan data sekarang

Metriknya `Temporal IoU` dan `boundary error` (§14.2). Keduanya butuh **label
batas gerakan**, dan belum ada satu pun. Jadi target itu akan tetap "belum diukur"
tanpa penambahan anotasi, bukan tercapai atau gagal.

Yang bisa diukur hari ini tanpa label batas: **stabilitas** — jalankan
segmentasi dua kali dengan parameter berbeda (mis. `alpha/beta/gamma` digeser
20%) dan ukur IoU antar hasil. Tidak membuktikan benar, tetapi membuktikan tidak
liar. Itu gerbang yang jujur untuk tahap awal.

Target lain di §14.3 yang perlu dinilai ulang:

| target | masalah |
|---|---|
| MAE skor ≤5 poin dari 100 | skor asesor dalam kontrak sekarang 1–5, bukan 0–100. Perlu peta 1–5 → 0–100 atau ubah target |
| ICC ≥0.75 | butuh ≥2 penilai per klip; rancangan tidak menyebut asesor kedua |
| pose detection rate ≥90% | realistis: baseline terukur 0.995 pada 40 klip (min 0.925) |
| 100% temuan ber-timestamp | realistis, struktural — semua segmen sudah punya start/end |

### §5.1 — "minimal 48 frame" bukan pemeriksaan yang cukup

Sekarang kode menolak klip < 48 frame. Dengan asumsi baru (satu klip = empat
gerakan), batas bawah yang relevan bukan 48 frame tetapi **durasi minimum satu
gerakan** dari SOP. Untuk gerakan tercepat 0.5 s pada 30 fps = 15 frame, empat
gerakan + jeda ≈ 3 s ≈ 90 frame. Kalau SOP menetapkan lain, angka 48 di kode harus
mengikuti SOP, bukan sebaliknya.

---

## 4. Yang masih hilang dari rancangan, dan akan menggigit

| celah | akibat bila tidak ditutup | tempat |
|---|---|---|
| Definisi "satu gerakan" (berapa detik, berapa ulangan) | segmentasi tidak punya target, evaluasi tidak punya acuan | §6, §14 |
| Kontrak asesor per gerakan (`movement_id`) | kalibrasi DTW dan MAE per gerakan tidak bisa dihitung | §14.2, Stage 9 |
| Rubrik per seri dalam format mesin (JSON, bukan tabel PDF) | `assessment_engine` tidak bisa dimuat; semua tolol | §7.1 |
| Ambang tolak (`coverage`, `share`, mismatch seri) | sistem memberi skor pada data yang tidak layak | §7.5, §12 |
| Aturan normalisasi ulang bobot saat indikator unobservable | skor tidak sebanding antar-klip | §7.3 |
| Jumlah titik tongkat yang disepakati sebelum anotasi | anotasi ulang 40+ klip | §5.3 |
| Asesor kedua | ICC tidak bisa dihitung, reliabilitas tidak terbukti | §14.2 |
| Versi rubrik & model disimpan per job | hasil lama tidak bisa direproduksi setelah rubrik diubah | §10.4 sudah menyebut — perlu field, bukan niat |

---

## 5. Urutan kerja ulang, dengan gerbang termurah lebih dulu

Rancangan §17 menaruh SOP/SPOKE lebih dulu, eksperimen tongkat terakhir. Secara
prioritas isi, itu benar. Secara risiko teknis, ada tiga pekerjaan yang bisa
dijalankan paralel **tanpa menunggu rubrik** dan masing-masing menutup satu
ketidakpastian besar:

| # | pekerjaan | butuh rubrik? | menutup ketidakpastian | biaya |
|---|---|---|---|---|
| 1 | `declared_series` + matriks konfusi per seri di backend | tidak | apakah sistem benar-benar memverifikasi, bukan menebak | 1–2 hari |
| 2 | E4 OpenCV + baseline Hough/dark (sudah ada benihnya) | tidak | apakah tongkat bisa diukur tanpa DL sama sekali | 2–3 hari |
| 3 | Uji stabilitas segmentasi (parameter digeser 20%) | tidak | apakah segmentasi liar atau bisa dipegang | 1 hari |
| 4 | `SOP-MOTION-MAPPING.md` divalidasi instruktur | ya | definisi gerakan, durasi, urutan | tergantung instruktur |
| 5 | `RUBRIC-TECHNICAL.md` + JSON per seri | ya | indikator, bobot, toleransi | tergantung instruktur |
| 6 | Rekam ulang format 4-gerakan (opsi A) | ya, setelah #4 | data yang benar-benar cocok dengan rubrik | 40+ klip |
| 7 | E3 keypoint (3 titik) | ya, setelah #5 | presisi sudut tongkat | anotasi 40 klip |
| 8 | `assessment_engine` + scoring + recommendation | ya | produk akhir | setelah #5 |

#1–#3 memberi tiga jawaban keras dalam ≤1 minggu dan **tidak bergantung pada
instruktur**. Itu yang sebaiknya dikerjakan lebih dulu, sementara rubrik berjalan
paralel.

Dan satu peringatan yang perlu ditulis di depan, karena rancangan §2 sudah
menyinggungnya tetapi ringan: **model LSTM lama tidak boleh dipakai untuk
memilih segmen gerakan.** Dengan share dominan seperti sekarang (0.42–0.62),
prediksi berganti label di tengah rangkaian karena tempo, bukan karena pergantian
gerakan. Menjadikannya segmenter berarti batas gerakan ditentukan oleh model yang
akurasinya 0.500 pada split uji.

---

## 6. Kesimpulan

Rancangan ini **layak dikerjakan**, dan arsitekturnya benar. Yang harus
dikoreksi bukan arah, tetapi tiga asumsi yang tidak cocok dengan keadaan:

1. **Data tidak berisi empat gerakan.** 40/40 klip punya median 23 puncak gerak;
   ini drone berulang. Pilih: rekam ulang (opsi A) atau ubah unit ke siklus
   (opsi B). Jangan memaksakan empat segmen pada data ini dan menyebutnya
   "empat skor gerakan".
2. **Tongkat harus tiga titik, dan keputusan itu harus diambil sebelum
   anotasi.** `schema.STICK_POINTS` sekarang dua titik.
3. **Bobot + unobservable belum punya aturan yang tidak menyesatkan.** Skor tanpa
   `coverage` akan menghukum praktisi karena kamera, bukan karena teknik.

Yang tidak boleh dikorbankan: `declared_series`, pemisahan skor vs confidence,
dan penolakan memberi nilai saat bukti tidak cukup. Ketiganya sudah benar di
rancangan dan justru itu yang membedakan sistem penilaian dari sistem klasifikasi.