# Rencana Implementasi Penilaian Drill Tongkat

Folder ini berisi **rencana kerja** untuk mengubah web dari pengklasifikasi seri
menjadi sistem penilaian kualitas teknik Drill Tongkat Polri. Semua keputusan di
sini adalah hasil audit rancangan terhadap keadaan kode dan data yang sebenarnya
(`docs/AUDIT-RANCANGAN-PENILAIAN.md` dan `docs/ALUR-PREDIKSI-WEB.md`).

Isi folder ini bukan kode produksi. Yang di sini adalah urutan kerja, gerbang
bukti, dokumen yang harus disahkan instruktur, dan tempat semua artefak
eksperimen disimpan supaya bisa dijalankan ulang.

## Keadaan yang harus dibaca lebih dulu

| fakta | angka | sumber |
|---|---|---|
| Model sekarang klasifikasi 4 seri, **bukan** penilaian teknik | acc_clip 0.500 pada split uji 8 klip (lift 2.0x) | `docs/HASIL-SAMBUNGAN-MODEL-WEB.md` |
| LOVO 10 fold lebih tinggi tapi berkonfound | 0.825, peluang 0.250, baseline urutan-rekam 1.000 | `docs/HASIL-LOVO-40KLIP.md` |
| Fitur (T,85) memuat sidik ruangan | lokasi ditebak 0.650 (6.5x acak) | `docs/HASIL-UJI-KEBOCORAN-LATAR.md` |
| Data 40 klip **bukan** rangkaian 4 gerakan | median 23 puncak gerak per klip, 40/40 klip >= 4 puncak | `docs/AUDIT-RANCANGAN-PENILAIAN.md` §2.1 |
| Tongkat belum ada di pipeline | `stick_all.csv` dan bobot YOLO tidak ada di repo | `schema.py`, `docs/AUDIT` §3 |
| Rubrik resmi belum ada | `assessment_engine` tidak bisa dimuat | `docs/HASIL-STAGE8-9-STATUS.md` |

## Isi folder

```
implementation/
├── README.md                        <- berkas ini
│
├── 00-tools/                        <- alat yang sudah JALAN hari ini
│   ├── validate_rubric.py           validator bentuk rubrik (tanpa dependensi)
│   ├── uji_validator.py             uji negatif: 10 mutasi, semua harus ditolak
│   └── audit_data_gerakan.py        ukur jumlah siklus gerak per klip
│
├── 01-declarasi-seri/               <- pekerjaan #1 (tanpa rubrik, 1-2 hari)
│   └── RENCANA.md                   declared_series + matriks konfusi
│
├── 02-eksperimen-tongkat/           <- pekerjaan #2 (tanpa rubrik, 2-3 hari)
│   ├── RENCANA.md
│   ├── E4-opencv/                   baseline non-DL, nol anotasi
│   ├── E3-keypoint/                 3 titik, butuh anotasi
│   ├── hasil/                       keluaran eksperimen
│   └── DATASET-ANOTASI.md           standar anotasi tongkat
│
├── 03-rubric/                       <- pekerjaan #3 (menunggu instruktur)
│   ├── RENCANA.md
│   ├── common.defs.json             kosakata satuan, status, aturan skor
│   └── rubrics/seri1..4.json        rubrik per seri (status: DRAF)
│
├── 04-segmentasi/                   <- pekerjaan #4
│   ├── RENCANA.md
│   └── uji_stabilitas.py            geser alpha/beta/gamma 20%, ukur IoU
│
├── 05-assessment/                   <- pekerjaan #5 (setelah rubrik sah)
│   └── RENCANA.md                   criterion evaluator + scoring + finding
│
├── 06-integrasi-web/                <- pekerjaan #6
│   └── RENCANA.md                   API Go, kontrak JSON, frontend
│
├── 07-validasi/                     <- pekerjaan #7 (terakhir, tapi kontraknya
│   ├── RENCANA.md                    harus disiapkan SEKARANG)
│   └── kontrak-asesor.csv           template per (klip x gerakan)
│
└── 08-data-baru/                    <- pekerjaan #8 (opsi A audit §2.1)
    ├── RENCANA.md
    └── PROTOKOL-REKAM.md            acak urutan, variasi kamera, subjek
```

## Urutan pengerjaan, dan mengapa begitu

`docs/AUDIT-RANCANGAN-PENILAIAN.md` §5 menetapkan urutan berdasarkan **risiko**,
bukan berdasarkan alur dokumen asli. Alasannya: tiga pekerjaan pertama tidak
membutuhkan instruktur, dan masing-masing menutup satu ketidakpastian besar.

| # | pekerjaan | butuh rubrik | butuh instruktur | yang ditutup | estimasi |
|---|---|---|---|---|---|
| 1 | `declared_series` + matriks konfusi | tidak | tidak | apakah sistem memverifikasi atau menebak | 1-2 hari |
| 2 | Eksperimen tongkat (E4 dulu, baru E3) | tidak | tidak | apakah tongkat bisa diukur tanpa DL | 2-3 hari |
| 3 | Stabilitas segmentasi | tidak | tidak | apakah segmentasi liar atau bisa dipegang | 1 hari |
| 4 | Rubrik untuk instruktur | — | **ya** | indikator, bobot, toleransi | tergantung instruktur |
| 5 | `assessment_engine` | **ya** | ya (sah) | produk akhir | 1-2 minggu |
| 6 | Integrasi web | ya | tidak | UI laporan | 1 minggu |
| 7 | Validasi asesor | ya | ya (2 asesor) | reliabilitas, ICC | setelah data |
| 8 | Rekam ulang format 4-gerakan | ya | ya (SOP) | data yang cocok dengan rubrik | 40+ klip |

**#1-#3 bisa jalan paralel sekarang** dan memberi tiga jawaban keras dalam
minggu pertama. #4 dikerjakan instruktur kapan saja; #5 menunggu #4.

## Gerbang yang tidak boleh dilanggar

Setiap tahap punya gerbang yang menghentikan pekerjaan. Gerbang ini ada karena
di proyek ini sudah pernah ada garis lulus yang tidak bisa gagal
(`docs/HASIL-STAGE3-TEMPORAL.md` §bug isolation), jadi setiap pengecekan wajib
punya bukti negatifnya.

| gerbang | syarat | cara membuktikan gerbang bisa gagal |
|---|---|---|
| G0 rubrik | `python 00-tools/uji_validator.py` SEMUA LULUS | 10 mutasi nyata ditolak |
| G1 deklarasi seri | `declared_series` wajib; tidak ada request tanpa itu | kirim request tanpa field -> 400 |
| G2 matriks konfusi | akurasi dilaporkan per seri + peluang + lift | satu seri prediksi selalu salah -> recall 0 terbaca |
| G3 tongkat | metode dipilih setelah E4 & E3 diukur, bukan dari mAP saja | laporkan juga Orientation MAE dan coverage |
| G4 segmentasi | **IoU segmen minimum per klip terhadap batas MANUAL** >= 0.7, F1@14f >= 0.90, pangsa klip jumlah segmen sama >= 0.80 | `04-segmentasi/t06_gerbang.py` exit 1: 0.119 / 0.327 / 0.000 — ketiga gerbang gagal |
| G5 rubrik sah | `status_pengesahan == "disahkan_instruktur"` | rubrik draf -> `technical_score = null` |
| G6 coverage | `coverage >= ambang.coverage_minimum` | indikator stick belum ada -> skor seri 1..4 null, bukan 80 |
| G7 penolakan | seri tidak cocok -> `series_mismatch`, skor tidak terbit | `share(declared) < 0.5` -> tidak ada technical_score |

## Aturan yang berlaku di seluruh folder ini

1. **Nol berarti terukur, bukan tidak ada.** Indikator tidak teramati tidak
   pernah dinilai 0. Lihat `03-rubric/common.defs.json`.
2. **Semua panjang dalam satuan torso.** Tidak ada piksel dan tidak ada meter di
   rubrik. Alasannya terukur: klip yang sama berpindah kelas antara 720x1280 dan
   540x960 (`docs/HASIL-SAMBUNGAN-MODEL-WEB.md` §TEMUAN).
3. **Angka di rubrik adalah usulan, bukan standar.** `provenance` wajib
   dilaporkan bersama skor apa pun.
4. **Setiap metrik baru wajib punya pembanding.** Akurasi selalu dengan
   peluang_tebak dan lift; skor selalu dengan coverage; segmentasi selalu dengan
   jumlah segmen yang diharapkan.
5. **Jangan campur CSV mode IMAGE dan VIDEO.** Beda median 2-5 px, p95 sampai 108
   px pada video yang sama.

## Status hari ini

| komponen | status |
|---|---|
| Alat validasi rubrik | **JALAN** — 4 rubrik draf lulus, 10/10 mutasi ditolak |
| Rubrik seri1..4 (draf) | **ADA** — 16 indikator/seri, semua toleransi ditandai usulan |
| `audit_data_gerakan.py` | **JALAN** — dipakai menghasilkan angka §2.1 audit |
| `matriks_konfusi.py` | **JALAN** — test: recall 0.500 (seri4 0.000); val: 0.875 |
| `declared_series` di backend | **BELUM ADA** — lihat `01-declarasi-seri/RENCANA.md` |
| Modul tongkat | **BELUM ADA** — lihat `02-eksperimen-tongkat/RENCANA.md` |
| `uji_stabilitas.py` | **JALAN** — stabilitas antar-varian; BUKAN kebenaran |
| `t06_gerbang.py` | **JALAN, GAGAL** — F1@14f 0.327, IoU min 0.119, jumlah sama 0.000 (lihat `04-segmentasi/T03-T06-HASIL.md`) |
| `t03_pemulusan.py` | **JALAN** — 46 konfigurasi, tak satu pun melebihi baseline 0.327; plafon puncak 0.200 |
| `assessment_engine` | **ADA** — `web/sidecar/assessment/`, 53 uji lulus; menolak menerbitkan skor selama rubrik draf (G5) atau target `dua_arah` kosong |

## Cara memeriksa folder ini

```bash
cd "implementation"
source ../.venv/bin/activate

python 00-tools/validate_rubric.py     # bentuk 4 rubrik
python 00-tools/uji_validator.py       # validator benar-benar bisa gagal
python 00-tools/audit_data_gerakan.py  # jumlah siklus gerak per klip
```