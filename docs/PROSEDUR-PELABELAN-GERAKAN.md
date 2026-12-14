# Prosedur Pelabelan Gerakan — Dataset03 (Drill Tongkat Polri)

Dokumen ini menjawab satu pertanyaan: **apa yang harus dikerjakan untuk
mengubah label `seri1..seri4` menjadi label gerakan yang sesungguhnya.**

Dasar gerakan diambil dari:
`4 SILABUS & MODUL PENGGUNAAN TONGKAT BORGOL POLRI (GADA PRATAMA).pdf`,
KEP/54/I/2023, bagian *e. Langkah dan gerakan Drill tongkat Polri*
(baris 181–218 hasil ekstraksi PDF).

Mesin-skema: `annotasi/dataset03/skema_gerakan.json` (16 gerakan, 4 seri × 4).

---

## 1. Isi gerakan tiap seri (dari PDF)

Setiap seri berisi **4 gerakan** dengan aba-aba hitungan, dan dilakukan
**berulang** dalam siklus 1-2-3-4.

| seri | gerakan 1 | gerakan 2 | gerakan 3 | gerakan 4 | kategori |
|---|---|---|---|---|---|
| **seri1** | tangkisan luar bawah (kaki kanan) | tangkisan arah dalam (rusuk kiri) | tangkisan arah luar (rusuk kanan) | tangkisan arah atas (kepala) | tangkis |
| **seri2** | pukulan lurus depan (ulu hati) | pukulan leher kiri | pukulan leher kanan | pukulan siku (atas→bawah) | pukul |
| **seri3** | tangkisan bawah (dua tangan) | tangkisan rusuk kiri (dua tangan) | tangkisan rusuk kanan (dua tangan) | tangkisan atas (dua tangan) | tangkis |
| **seri4** | pukulan leher kanan (dua tangan) | pukulan leher kiri (dua tangan) | sodokan lurus (ulu hati, loncat) | pukulan atas-bawah (putar badan) | pukul |

**Penting — koreksi terhadap `SKEMA-LABEL.md`:**

`SKEMA-LABEL.md` menyebut `seri1 = varian penangkis` dan `seri3 = varian
penangkis`. Kategori itu **benar** (keduanya tangkisan), tetapi menyiratkan
keduanya gerakan yang sama. PDF menunjukkan **tidak**: seri1 memakai **satu
tangan**, seri3 memakai **dua tangan**. Mekaniknya berbeda.

Diuji dari data (validasi silang per sesi, 170 dim):

```
seri1 vs seri3 (klaim SAMA)  0.676   <- seharusnya PALING rendah
seri2 vs seri4 (klaim SAMA)  0.647
seri1 vs seri2 (klaim BEDA)  0.647
seri3 vs seri4 (klaim BEDA)  0.676
selisih 0.000, < 1 galat baku (0.086)
```

Keempat pasangan berjarak **sama** dari peluang. Fitur pose tidak menemukan
struktur varian. Jadi **jangan** gabungkan seri1+seri3 jadi `penangkis` —
itu menghapus perbedaan satu-tangan vs dua-tangan yang nyata.

---

## 2. Pemotongan otomatis: sudah diuji, TIDAK layak

Sebelum menyuruh Anda menandai 41,4 menit video secara manual, dua percobaan
dijalankan untuk melihat apakah siklus 1-2-3-4 bisa dideteksi dari pose.

**Percobaan 1 — deteksi puncak kecepatan tangan** (`scripts/deteksi_siklus_gerakan.py`):
siklus utuh (sisa habis dibagi 4) hanya **17/68** klip. Tidak cukup.

**Percobaan 2 — autokorelasi perioda** (`scripts/periode_siklus_gerakan.py`):
hanya **11/68** klip punya perioda yang menonjol; CV antar klip **0.46**.

Dua percobaan pertama sempat menghasilkan angka menyesatkan (`P=30` dan
`P=10`) yang ternyata **artefak**: 30 adalah lebar jendela penghalusan saya
sendiri dan 10 adalah batas bawah pencarian lag. Keduanya sudah diperbaiki;
angka di atas adalah hasil setelah artefak dibuang.

**Kesimpulan: batas gerakan harus ditandai manusia.** Alat bantunya sudah ada
(`stage8_segment_helper.py`), tetapi keputusan batas tetap milik Anda.

---

## 3. Langkah kerja

### Langkah 0 — putuskan granularitas label (ini keputusan, bukan kerja)

Dua pilihan, dengan konsekuensi berbeda:

| pilihan | jumlah segmen/klip | total segmen | kelas | yang didapat |
|---|---|---|---|---|
| **A. per siklus** | ~6 | ~408 | 16 | menilai **setiap gerakan** individual |
| **B. per seri** | 1 | 68 | 4 | hanya "seri apa ini" — sama seperti sekarang |

Untuk tujuan **menilai gerakan drill**, pilihan **A** yang benar. Tapi A
membutuhkan ~408 segmen bertanda, dan itu kerja besar.

Rekomendasi: **mulai dari sebagian**. Ambil 8 sesi (bukan 17) → ~192 segmen.
Itu cukup untuk menguji apakah penilaian per-gerakan mungkin, sebelum
menginvestasikan seluruh 41 menit.

### Langkah 1 — buat contact sheet

```bash
cd "/home/farharzl/Alumada/Machine Learning Project"
.venv/bin/python scripts/stage8_segment_helper.py \
    --dir annotasi/dataset03/video --out segment_out
```

Hasil: satu `.jpg` per berkas berisi 16 frame bertimestamp, plus
`segments_skeleton.json`. Buka JPG-nya, tentukan detik mulai/selesai tiap
gerakan.

Batas yang wajar adalah **jeda** — momen gerak turun mendekati nol. Tapi
`SKEMA-LABEL.md` baris 159 sudah memperingatkan: **jeda ≠ batas kelas**. Banyak
jeda adalah jeda antar-pengulangan gerakan yang **sama**. Batas kelas harus
dari pengamatan visual, bukan dari deteksi jeda.

### Langkah 2 — isi label

Untuk tiap segmen, isi kode gerakan dari `skema_gerakan.json`:

```
s1_g1 = tangkisan luar bawah        s3_g1 = tangkisan bawah dua tangan
s1_g2 = tangkisan arah dalam        s3_g2 = tangkisan rusuk kiri dua tangan
s1_g3 = tangkisan arah luar         s3_g3 = tangkisan rusuk kanan dua tangan
s1_g4 = tangkisan arah atas         s3_g4 = tangkisan atas dua tangan

s2_g1 = pukulan lurus depan         s4_g1 = pukulan leher kanan dua tangan
s2_g2 = pukulan leher kiri          s4_g2 = pukulan leher kiri dua tangan
s2_g3 = pukulan leher kanan         s4_g3 = sodokan lurus
s2_g4 = pukulan siku                s4_g4 = pukulan atas-bawah memutar
```

Aturan penamaan dari `SKEMA-LABEL.md` tetap berlaku: **huruf kecil, tanpa
spasi, tanpa tanda hubung**. Kode di atas sudah memenuhi itu.

### Langkah 3 — validasi sebelum 01b

```bash
.venv/bin/python scripts/stage8_segment_helper.py \
    --validate segment_out/segments_skeleton.json \
    --classes s1_g1 s1_g2 s1_g3 s1_g4 s2_g1 s2_g2 s2_g3 s2_g4 \
              s3_g1 s3_g2 s3_g3 s3_g4 s4_g1 s4_g2 s4_g3 s4_g4
```

Menolak kalau label kosong, segmen tumpang tindih, atau `end` melebihi durasi.
Exit 1 = jangan lanjut.

### Langkah 4 — audit skema SEBELUM training

```bash
.venv/bin/python scripts/stage8_label_audit.py \
    --manifest output_batch/metadata/clips_manifest.csv \
    --classes s1_g1 s1_g2 ... s4_g4 --min-per-class 5
```

**16 kelas adalah keputusan berat.** Peluang tebak 1/16 = 0.063. Akurasi 0.60
pada 16 kelas = **9.6× peluang** dan itu baru bermakna. Tapi kalau ada kelas
yang hanya punya <5 segmen, kelas itu tidak bisa dinilai sama sekali dan harus
digabung atau dibuang.

Kalau 16 kelas terlalu banyak untuk jumlah data, **gabungkan per kategori
gerakan** jadi lebih sedikit kelas yang lebih kuat:

| skema | kelas | peluang | catatan |
|---|---|---|---|
| 16 gerakan | 16 | 0.063 | paling ambisius, butuh banyak segmen |
| 8 arah×kategori | 8 | 0.125 | mis. `tangkis_bawah`, `pukul_leher` |
| 4 kategori | 4 | 0.250 | `tangkis_satu`, `tangkis_dua`, `pukul_satu`, `pukul_dua` |
| 2 kategori | 2 | 0.500 | `tangkis` vs `pukul`, butuh lift ≥2.5× |

Rekomendasi realistis untuk 192 segmen: **4 kelas** (`tangkis_satu`,
`tangkis_dua`, `pukul_satu`, `pukul_dua`). Itu memisahkan **mekanik** yang
nyata (satu vs dua tangan) tanpa menuntut 16 kelas dari 192 segmen.

### Langkah 5 — latih ulang dan baca angka dengan benar

Setelah label baru, jalankan notebook seperti biasa. Yang harus dibaca:

- `n_kelas` dan `peluang_tebak` (1/n) — bukan akurasi mentah
- `lift_vs_peluang` — harus ≥ 2.5×
- selisih `acc_train` vs `acc_test` — sekarang **+0.388**, target **<0.15**

---

## 4. Target yang menentukan pelabelan ini berhasil

| metrik | sekarang | target | arti kalau tidak tercapai |
|---|---|---|---|
| klip per kelas | 17 | ≥30 | kelas terlalu tipis untuk dinilai |
| kategori gerakan | tidak ada | ≥4 | label masih soal rekaman, bukan gerakan |
| selisih train−test | +0.388 | <0.15 | model menghafal, bukan belajar |
| CI95 acc_clip | ±0.34 | ±0.10 | angka tidak bisa dipercaya |
| lokasi per kelas | 17 | ≥3 | generalisasi lintas ruangan teruji |

---

## 5. Yang tidak boleh dilakukan

- **Jangan potong video manual sebelum 01b.** Potongan manual tidak dinormalkan
  fps ke 30 dan tidak menerapkan display-matrix; hasilnya tetap harus lewat 01b
  — dua kali kerja untuk hasil yang sama. Cukup tandai batas waktu di config.
- **Jangan pakai deteksi puncak otomatis sebagai label.** Sudah diuji: 17/68 dan
  11/68. Angkanya tidak cukup untuk dipercaya.
- **Jangan campur dua gerakan dalam satu segmen.** Label per segmen, bukan per
  berkas.
- **Jangan menggabungkan seri1+seri3** hanya karena dokumen lama bilang begitu;
  PDF menunjukkan mekaniknya beda (satu tangan vs dua tangan).
- **Jangan menamai kelas dengan nama orang atau lokasi.** Model akan memisahkan
  identitas, bukan gerakan.

---

## 6. Berkas terkait

| berkas | isi |
|---|---|
| `annotasi/dataset03/skema_gerakan.json` | 16 gerakan + kutipan PDF + kuda-kuda + pegangan |
| `scripts/uji_klaim_skema_seri.py` | uji klaim varian (hasil: selisih 0.000) |
| `scripts/deteksi_siklus_gerakan.py` | percobaan 1, deteksi puncak (17/68) |
| `scripts/periode_siklus_gerakan.py` | percobaan 2, autokorelasi (11/68) |
| `scripts/stage8_segment_helper.py` | contact sheet + validasi config |
| `scripts/stage8_label_audit.py` | audit kelayakan sebelum training |
| `docs/SKEMA-LABEL.md` | aturan penamaan dan perangkap kebocoran lokasi |