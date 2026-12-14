# 03 — Rubrik penilaian teknik

Pekerjaan #4. **Menunggu instruktur.** Bentuk mesinnya sudah ada dan sudah
divalidasi; isinya belum sah.

## Keadaan sekarang

```
03-rubric/
├── common.defs.json          kosakata: satuan, sumber, arah, status, aturan skor
└── rubrics/
    ├── seri1.json            4 gerakan x 4 indikator   (status: draf)
    ├── seri2.json            4 gerakan x 4 indikator   (status: draf)
    ├── seri3.json            4 gerakan x 4 indikator   (status: draf)
    └── seri4.json            4 gerakan x 4 indikator   (status: draf)
```

`common.defs.json` sengaja diletakkan di luar `rubrics/` supaya
`validate_rubric.py` (yang memindai `rubrics/*.json`) tidak memperlakukannya
sebagai rubrik.

## Yang sudah JALAN hari ini

```bash
source ../.venv/bin/activate
python 00-tools/validate_rubric.py      # 4/4 OK, 16 indikator per seri
python 00-tools/uji_validator.py        # 10/10 mutasi ditolak
```

Validator menegakkan:

- field wajib lengkap (id, nama, satuan, sumber, bobot, toleransi, arah,
  status_bila_lewat);
- `Σ bobot indikator = 1.0` per gerakan dan `Σ bobot gerakan = 1.0` per seri;
- toleransi masuk rentang yang masuk akal untuk satuannya (mis. 900 derajat
  untuk lutut ditolak — itu salah ketik, bukan toleransi longgar);
- `movement_id` unik, tepat 4 gerakan per seri;
- status dan satuan dari kosakata tertutup;
- `ambang.coverage_minimum` dan `share_minimum_deklarasi` di (0, 1].

Uji negatif (`uji_validator.py`) membuktikan validator **bisa** gagal. Tanpa itu,
validator yang buta terlihat sama dengan validator yang bekerja — pelajaran dari
Stage 3 v1 di proyek ini, di mana kriteria keras tidak pernah bisa menyala dan
kesimpulannya jadi artefak rumus.

## Keputusan yang hanya bisa diambil instruktur

| # | keputusan | mengapa tidak bisa ditebak mesin |
|---|---|---|
| 1 | Nama dan urutan resmi empat gerakan tiap seri | harus dari SOP, bukan dari data |
| 2 | Indikator mana yang benar-benar dinilai | silabus menentukan, bukan apa yang mudah diukur |
| 3 | Bobot indikator dan bobot gerakan | keputusan penilaian, bukan statistik |
| 4 | Toleransi tiap indikator | diturunkan dari standar, bukan dari sebaran data |
| 5 | Kategori tingkat kesalahan | bahasa asesmen, bukan ambang numerik |
| 6 | Kebijakan indikator tidak terlihat dari kamera depan | keputusan profesional |

### Angka di rubrik sekarang adalah USULAN

Setiap toleransi di `rubrics/seriN.json` ditandai lewat `keterangan` di tingkat
dokumen dan lewat `provenance_toleransi` di `common.defs.json`. Status
`status_pengesahan = "draf"`.

`assessment_engine` **wajib** menolak menerbitkan `technical_score` selama status
itu belum `"disahkan_instruktur"`. Ini bukan formalitas: skor 84.5 dari rubrik
draf akan terbaca sebagai penilaian resmi oleh siapa pun yang membuka laporannya.

## Cara instruktur mengisi

1. Buka `rubrics/seriN.json` di editor teks (atau kirim balik tabel Excel/Word;
   konversi ke JSON dikerjakan di sini).
2. Ubah `nama`, `toleransi`, `bobot` sesuai keputusan. Jangan ubah `id` — id
   dipakai `assessment_engine` dan temuan (`error_code`), bukan untuk dibaca
   manusia.
3. Bila satu indikator dihapus: **hapus juga bobotnya dan sebarkan ulang** supaya
   `Σ = 1.0`. Validator menolak jumlah yang tidak 1.0, jadi ini tidak bisa lolos
   diam-diam.
4. Bila indikator ditambahkan dengan `sumber: "stick"` padahal modul tongkat belum
   ada, itu sah — indikator akan `unobservable` dan coverage akan turun. Itu
   perilaku yang benar, bukan bug.
5. Set `status_pengesahan` menjadi `"disahkan_instruktur"`, isi `disahkan_oleh`
   dan `tanggal_pengesahan`.
6. Jalankan `python 00-tools/validate_rubric.py`.

### Yang perlu disiapkan instruktur bersamaan dengan rubrik

- **Video referensi tampak depan, divalidasi ahli**, satu per seri. Tanpanya,
  DTW tidak punya template dan `reference matching` tidak bisa jalan.
- **Contoh penyimpangan** untuk tiap indikator: satu klip "benar" dan satu klip
  "salah" yang keduanya disepakati. Ini yang membuat toleransi punya arti
  operasional, bukan angka di tabel.

## Aturan skor yang harus dipatuhi engine

Diambil dari `common.defs.json`, dan ini yang membuat skor tidak menyesatkan:

```
Σ w_i = 1.0  per gerakan
Σ λ_m = 1.0  per seri

indikator unobservable -> DIKELUARKAN, bobot tersisa dinormalisasi ulang
coverage               = jumlah bobot indikator yang teramati
technical_score        = null bila coverage < ambang.coverage_minimum
status                 = "incomplete" bila skor null
unobservable TIDAK PERNAH dinilai 0
```

Contoh yang harus menghasilkan skor `null`, bukan 80:

> Empat indikator per gerakan, satu di antaranya bersumber `stick`. Modul tongkat
> belum ada. Indikator itu unobservable, bobotnya 0.2. Coverage = 0.8. Bila
> `ambang.coverage_minimum = 0.75`, skor gerakan **boleh** terbit dengan
> `coverage: 0.8` tercantum. Bila ada dua indikator `stick` (coverage 0.6), skor
> `null`.

Itu sebabnya `seri4.json` memakai `coverage_minimum: 0.65`, lebih rendah dari seri
lain: indikator `stick` belum ada dan putaran membuat pose lebih sering hilang.
Konsekuensinya dilaporkan apa adanya — seri 4 lebih sering `null`.

## Batas observasi yang harus tertulis di rubrik

Setiap indikator yang tidak bisa diukur dari kamera depan wajib punya
`risiko_observasi`. Sudah diisi untuk:

| indikator | batas |
|---|---|
| `rotasi_torso` (proksi lebar bahu) | menyusut karena berputar DAN karena menjauh; tidak bisa dipisah tanpa kedalaman |
| `perubahan_orientasi` (seri 4) | sama, dan putaran > 90 derajat bisa membuat bahu terlihat melebar lagi |
| `tinggi_loncatan` | naik bila kamera ikut bergerak; tidak bisa membedakan loncatan dari kamera |
| `jarak_kedua_tangan` | MediaPipe bisa menukar identitas kiri/kanan saat tangan bertumpuk |
| semua indikator `stick` | modul belum ada |

Daftar ini bukan kelemahan rubrik; ia yang membuat laporan jujur. Rancangan §1.1
sudah menetapkan prinsip "aman terhadap ketidakpastian", dan itu hanya bisa
dijalankan kalau batasnya ditulis per indikator, bukan sebagai satu paragraf di
latar.

## Tantangan: "empat gerakan per seri" belum ada di data

Lihat `docs/AUDIT-RANCANGAN-PENILAIAN.md` §2.1. Ringkas:

```
40 klip, median 24 puncak gerak per klip, 40/40 klip >= 4 puncak
```

Artinya 40 klip yang ada adalah **rekaman berulang**, bukan rangkaian empat
gerakan. Rubrik ini mendefinisikan 4 gerakan karena itu yang dikchendaki produk,
tetapi:

- skor per gerakan **tidak bisa dihitung** pada data lama tanpa batas segmen yang
  ditebak;
- opsi B di audit (unit = siklus) akan memakai rubrik yang sama tetapi dengan
  `n_movements` berbeda dan bobot per-siklus;
- opsi A (rekam ulang) membuat rubrik ini langsung berlaku.

**Jangan menyelesaikan masalah ini dengan menebak 3 batas dari 24 puncak.** Skor
per gerakan yang batasnya ditebak terlihat seperti hasil, padahal isinya
aritmetika.

## Uji penerimaan tahap ini

| uji | syarat |
|---|---|
| bentuk rubrik | `validate_rubric.py` SEMUA LULUS |
| validator bisa gagal | `uji_validator.py` 10/10 |
| pengesahan | `status_pengesahan == "disahkan_instruktur"` untuk tiap seri |
| video referensi | ada, satu per seri, tercatat siapa yang memvalidasi |
| contoh penyimpangan | minimal satu pasangan benar/salah per indikator body |
| engine menolak draf | rubrik draf -> `SystemExit` / `technical_score = null` |