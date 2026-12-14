# Dataset03 — Hasil Kuras Ulang 80 Berkas

Berkas masuk: `~/Downloads/Video/Drill tongkat dataset.zip` (80 mp4, 4 folder
`seri1..seri4`, 20 berkas per folder). Dipakai untuk **kuras ulang**, bukan
sebagai dataset baru: 20 dari 80 berkas ternyata rekaman yang **sudah** ada di
pipeline lama, dan 12 di antaranya bit-identik.

Angka di sini semuanya hasil pengukuran hari ini, bukan perkiraan.

## 1. Apa yang benar-benar baru

| kelompok | berkas | status |
|---|---|---|
| `Drill tongkat seri N (6/9/10)` | 12 | **bit-identik** dataset02b (dibuang) |
| WhatsApp 26 Nov 10:21 + 10:22 | 8 | **bit-identik** folder `15/` dan `18/` (dibuang) |
| WhatsApp 26 Nov 19:10, 27 Nov 09:11 / 09:31 / 13:10, 28 Nov 07:43 / 08:39 / 18:20 / 18:21 | 32 | rekaman lama, sebelumnya **tidak** pernah masuk pipeline |
| `Drill tongkat seri N (1..5, 7, 8)` | 28 | rekaman lama, sudah masuk dataset02 |

Hasil: **68 berkas dipakai**, **12 dilewati**. Selain md5, dicocokkan juga sidik
isi (dhash 8 sampel, 16x16): 12 berkas bit-identik itu juga 0.0 bit berbeda;
seluruh 68 lainnya ≥ 52 bit dari berkas mana pun di dataset (median 107 bit), jadi
tidak ada duplikat halus yang lolos.

**Kenapa ini penting:** memasukkan berkas yang sama dua kali dengan `location`
berbeda membuat satu rekaman masuk train dan test sekaligus. Itu kebocoran yang
tidak terlihat di `acc_window` maupun `acc_clip`.

## 2. Sesi, bukan folder, yang dipakai sebagai lokasi

80 berkas itu **20 sesi rekam × 4 seri lengkap**. Sesi bisa dikenali dari:

- nama folder (`Drill tongkat 3` = satu sesi, 4 seri), atau
- stempel waktu WhatsApp (`... at 10.21.26`, `10.21.27`, `10.21.27 (1)`,
  `10.21.27 (2)` = satu sesi, 4 seri, jarak < 2 detik).

Setelah 12 berkas duplikat dibuang: **17 sesi × 4 seri = 68 klip, seimbang
17/17/17/17**. Peluang tebak 0.250.

Lokasi berisi 4 kelas lengkap. Ini syarat LOVO: kalau satu sesi hanya punya 1
kelas, akurasi jadi bisa ditebak dari lokasi.

## 3. Latar: 17 sesi bukan 17 ruangan

Diukur dengan `scripts/latar_sesi.py` (median frame per berkas -> 8x8 gray + HSV
-> kosinus, dirata-rata per sesi). Ambang 0.80, hanya sesi yang dipakai:

```
R1  D01                       R8  WA_2026-11-26_1910
R2  D03                       R9  WA_2026-11-27_0911
R3  D05                       R10 WA_2026-11-27_1310
R4  D02 D04 D07               R11 WA_2026-11-28_0743
    WA_2026-11-27_0931        R12 WA_2026-11-28_0839
R5  D08                       R13 WA_2026-11-28_1820
R6  WA_2026-11-26_1021        R14 WA_2026-11-28_1821
R7  WA_2026-11-26_1022
```

Empat sesi satu ruangan (D02 0.949 dengan WA 27 Nov 09:31, D02~D04 0.915,
D04~WA 0.907, D07 0.876-0.898). Karena itu LOVO **per sesi** menghitung
kebocoran latar sebagai generalisasi. Fold yang benar = **14 kelompok ruangan**,
dan itu yang harus dipakai saat melaporkan angka. Kalau angka LOVO-17 dilaporkan
tanpa catatan ini, angkanya lebih tinggi dari yang bisa dipertanggungjawabkan.

Catatan: D06, D09, D10 tidak ikut dihitung karena berkasnya sudah dibuang sebagai
duplikat; pada matriks penuh 20 sesi, D06 dan D09 juga jatuh ke ruangan R4.

## 4. Yang belum berubah dari dataset lama

Diukur ulang, sama seperti dataset02b:

| kriteria opsi A (`implementation/08-data-baru`) | target | dataset03 |
|---|---|---|
| satu berkas = satu gerakan (bukan drill berulang) | ya | **tidak** — median **13** puncak/berkas, 51/68 berkas ≥ 10 puncak (proxy beda-frame 64x64@10fps; metode berbeda dari `audit_data_gerakan.py` yang membaca kecepatan sendi, jadi 13 tidak dibandingkan langsung dengan median 23 di 40 klip lama) |
| urutan gerakan diacak per sesi | ya | **tidak** — 4 seri per sesi, urutan tetap |
| ≥ 2 praktisi | 3 | **tidak diketahui** — tidak ada kolom praktisi |
| gerakan salah disengaja | ≥ 1 per gerakan | **tidak ada** |
| jarak/sudut/tinggi kamera dicatat | ya | **tidak** — hanya resolusi mentah |
| durasi per berkas | 12–20 s | **16.0–66.9 s**, median 36.9, total 41.4 menit |

Artinya dataset03 adalah **data klasifikasi seri yang lebih banyak dan lebih
bersih**, bukan data untuk rubrik per gerakan. Penilaian mutu teknik tetap
menunggu rekaman format 4-gerakan berlabel.

Yang membaik dibanding 40 klip lama: kelas seimbang 17/17/17/17 (dulu 10/10/10/10
pada 40 klip), resolusi lebih beragam (8 nilai, 464x832..720x1280), dan 3 berkas
masih membawa display-matrix (`D03 seri1..3`) — sudah ditangani karena semua
berkas dilewatkan 01b (ffmpeg menerapkan rotasi).

## 5. Artefak yang dibuat

| berkas | isi |
|---|---|
| `annotasi/dataset03/videos_config.json` | 68 entri, satu segmen penuh per berkas, `location` = sesi |
| `annotasi/dataset03/manifest_ds03.csv` | 80 baris (termasuk 12 dilewati), md5, duplikat, puncak gerak |
| `annotasi/dataset03/video/<sesi>/*.mp4` | 68 berkas, 545 MB (salinan, bukan symlink) |
| `annotasi/dataset03/puncak_gerak.json` | ukuran ulangan gerak per berkas |
| `action-recognition/kaggle/01b_batch_videos.ipynb` | blok `VIDEOS_03`, `DATASET = "dataset03"`, `LEWATI_KALIBRASI = True` |
| `~/.hermes/cache/scratch/kaggle_upload/ds03.zip` | **571 MB**, 17 folder sesi, siap unggah |

Skrip yang dipakai (semua bisa dijalankan ulang):

```bash
python scripts/build_ds03_config.py --new-dir "<folder hasil kuras ulang>"
python scripts/latar_sesi.py --root "<folder>" --json latar.json
python scripts/siapkan_upload_ds03.py --zip
python scripts/uji_ds03_praTerbang.py            # 7 pemeriksaan, PASS/FAIL
python scripts/stage8_label_audit.py --manifest annotasi/dataset03/manifest_ds03.csv \
    --classes seri1 seri2 seri3 seri4
python action-recognition/kaggle/patch_01b_dataset03.py
python action-recognition/kaggle/uji_01b_lokal.py dataset03   # potong penuh, lokal
```

`build_ds03_config.py` menolak berkas identik lama secara default (`--allow-dup`
untuk memaksa). `uji_ds03_praTerbang.py` menguji 7 hal dan **berhenti** bila ada
yang gagal — termasuk `end <= durasi stream video` (kasus nyata: `D08 seri 1`
punya stream video 21.9949 s tetapi container 22.2154 s; memakai durasi container
membuat 01b membatalkan seluruh pemotongan).

## 6. Hasil uji lokal (bukan di Kaggle)

`uji_01b_lokal.py dataset03` menjalankan sel 01b apa adanya:

```
segmen direncanakan : 68        klip dipotong : 68      QA : 68/68
drift maksimum      : 0.016 s (batas 0.15)
klip ber-rotasi     : 0 (harus 0)
lokasi unik         : 17        klip per kelas : 17/17/17/17
manifest            : 68 baris, kolom `location` ada
HASIL: LULUS
```

## 7. Langkah berikutnya, berurutan

1. **Unggah** `ds03.zip` ke Kaggle (New Dataset, **Private**, biarkan Kaggle
   mengekstrak). Folder sesi di dalam zip wajib dipertahankan — `path_glob`
   memakai `**/<sesi>/<nama berkas>`.
2. **01b di Kaggle** (`DATASET = "dataset03"` sudah terpasang) -> `batch_clips.zip`
   68 klip. Wajib: 68 klip, `klip ber-rotasi 0`.
3. **02 ekstraksi pose** pada 68 klip (T4), lalu **05b** dengan `LABELS` dari
   sel C2 notebook 01b.
4. **06 LSTM**, dilaporkan **tiga angka**, bukan satu:
   - LOOCV 68 fold (`acc_clip`, peluang 0.250),
   - LOVO 17 sesi,
   - **LOBO 14 kelompok ruangan** — ini yang boleh dikutip sebagai generalisasi.
5. **Uji lokasi-tebakan** pada fitur baru (`scripts/uji_kebocoran_latar.py`).
   Angka lokasi harus turun dari **0.650** sebelum akurasi boleh dikutip.
6. Setelah itu baru `implementation/01-declarasi-seri` dan
   `implementation/02-eksperimen-tongkat`, yang tidak menunggu rubrik.

Yang **tidak** boleh dilakukan dengan data ini: mengklaim "model menilai mutu
teknik" atau "empat skor gerakan". 68 klip ini adalah drill berulang, bukan
rangkaian empat gerakan — batas gerakannya tidak berlabel, jadi skor per gerakan
hanya aritmetika atas batas yang ditebak (`docs/AUDIT-RANCANGAN-PENILAIAN.md` §2.1).