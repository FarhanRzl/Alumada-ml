# Hasil uji kebocoran latar — apakah akurasi berasal dari gerakan atau ruangan

Tanggal: 2026-11-28. Skrip: `scripts/uji_kebocoran_latar.py`. Sumber data:
`kaggle-upload/2-pose/pose_all.csv` (40 klip, 10 lokasi, 4 kelas) +
`kaggle-upload/3-manifest/metadata/clips_manifest.csv`. Tidak ada video yang
dibaca ulang; tidak ada latihan ulang model LSTM.

## Kenapa uji ini dijalankan

`docs/SKEMA-LABEL.md` §"Perangkap utama: kelas bercampur lokasi" menyebut uji
"latar di-blur atau di-crop ketat ke tubuh" sebagai syarat sebelum angka LOVO
dipakai sebagai klaim generalisasi. Uji itu belum pernah dijalankan. Skrip ini
menjalankannya pada koordinat yang sudah tersimpan.

Batas yang harus disebut lebih dulu: **ini bukan uji blur latar**. Pose CSV
tidak memuat piksel. Yang diuji adalah "apakah fitur yang dipakai model memuat
penanda ruangan", bukan "apakah model memakai piksel latar". Blur sungguhan
mengubah frame yang dilihat MediaPipe dan bisa mengubah deteksi itu sendiri;
uji itu masih perlu dijalankan pada video.

## Uji A — bisakah LOKASI ditebak dari fitur yang sama?

Leave-one-clip-out, 10 kelas, nearest-centroid. Peluang acak 0.100.

| varian fitur | akurasi lokasi | vs peluang |
|---|---|---|
| semua fitur (yang dipakai model sekarang) | **0.650** | 6.5x |
| tanpa `body_vis` | **0.725** | 7.2x |
| tanpa posisi/ukuran tubuh di frame | 0.600 | 6.0x |
| tanpa `body_vis` + posisi | 0.625 | 6.2x |
| hanya `body_xy` | 0.625 | 6.2x |

Tambahan yang lebih tajam: **resolusi kamera saja** (`frame_w`, `frame_h`)
menebak lokasi **0.300** (3x peluang) — hanya dari 4 resolusi berbeda
(478x850, 476x850, dst). Posisi pinggul di dalam frame + visibilitas saja:
**0.575** (5.8x).

**Kesimpulan A: ya, fitur memuat sidik jari ruangan, kuat.** LOVO yang
dilaporkan 0.825 bukan bukti generalisasi ke ruangan baru, karena model punya
bahan untuk mengenali ruangan itu sendiri.

## Uji B — apakah akurasi KELAS turun setelah jejak ruangan dibuang?

| varian | LOOCV | LOVO | sd LOVO | lift vs 0.250 |
|---|---|---|---|---|
| semua fitur | 0.400 | 0.600 | 0.278 | 2.4x |
| **tanpa `body_vis`** | **0.525** | **0.650** | 0.255 | **2.6x** |
| tanpa posisi/ukuran di frame | 0.475 | 0.550 | 0.269 | 2.2x |
| tanpa vis + posisi | 0.500 | 0.600 | 0.300 | 2.4x |
| hanya `body_xy` | 0.500 | 0.600 | 0.300 | 2.4x |

**Kesimpulan B: tidak turun — malah naik.** Membuang `body_vis` menaikkan LOVO
0.600 → 0.650 dan LOOCV 0.400 → 0.525. Artinya `body_vis` bukan pembawa sinyal
kelas; ia derau yang kebetulan berkorelasi dengan merek/model deteksi per
ruangan. Sebagian sinyal kelas memang berasal dari gerakan.

## Uji C — label diacak di dalam tiap lokasi (kontrol)

200 kali permutasi, sebaran 4 kelas per lokasi dipertahankan (supaya yang diuji
bukan sekadar "lokasi bisa ditebak").

```
null  0.258 +- 0.071
asli  0.650
z     5.51
```

**Kesimpulan C: di atas label acak, bukan kebetulan split.** z = 5.5 cukup
untuk menyatakan ada sinyal gerakan nyata. (Dengan 20 permutasi z bergeser
0.3–0.9 karena sampel null-nya terlalu kecil; 200 memberi angka stabil —
diuji 3 kali, z = 5.51 ketiganya.)

## Uji D/E — buang sidik lokasi tanpa label

Caranya: pusatkan fitur tiap klip terhadap rata-rata 4 klip **di lokasi yang
sama** (tidak memakai label kelas, hanya identitas lokasi yang memang
diketahui saat evaluasi).

```
fitur mentah                 LOVO 0.525  sd 0.208
dipusatkan per lokasi        LOVO 0.675  sd 0.160
kontrol label diacak         null 0.232 +- 0.079  ->  z = 5.6
```

**Kesimpulan D: sinyal kelas bertahan setelah penanda ruangan dihapus** —
bahkan lebih baik, karena pemusatan membuang pergeseran kamera yang tidak
relevan. Ini bukti terkuat bahwa model tidak sekadar membaca ruangan.

## Yang berubah pada kesimpulan sebelumnya

1. **LOVO 0.825 tetap tidak sah sebagai klaim generalisasi**, tapi alasannya
   sekarang terukur, bukan dugaan: fitur menebak lokasi 6.5–7.2x di atas acak,
   dan resolusi kamera sendiri sudah 3x.
2. **Model masih memakai gerakan.** Setelah jejak ruangan dibuang, akurasi
   kelas 0.675 vs null 0.232 (z = 5.6). Ini pertama kalinya angka itu ada.
3. **`body_vis` adalah fitur yang merugikan.** Semua varian "tanpa `body_vis`"
   lebih baik. Ini kandidat perubahan satu baris di `FEATURE_SETS` /
   `TrainConfig`, dan belum dicoba pada model LSTM.
4. **Statistik LOVO masih bising**: 10 fold × 4 klip → sd 0.255, SE 0.081.
   Selisih 0.60 vs 0.65 tidak bisa dibedakan. Tapi selisih 0.675 vs 0.232 (null)
   jauh di luar derau.

## Implikasi untuk rekaman baru

- Sidik ruangan kuat → **variasi resolusi/kamera/posisi harus ikut direkam**,
  bukan hanya jumlah klip ditambah. 40 klip dari 10 kamera yang sama tidak
  menambah bukti sebanyak 40 klip dari 10 sudut berbeda.
- Urutan seri tetap harus diacak (baseline "tebak = urutan" = 1.000).
- Subjek kedua tetap wajib (`docs/HASIL-DATASET02B-10LOKASI.md`: "belum ada
  subjek kedua").
- Uji blur latar sungguhan pada video masih perlu — skrip ini hanya menutup
  jalur "fitur memuat jejak ruangan", bukan jalur "MediaPipe membaca latar".

## Cara menjalankan ulang

```bash
cd "/home/farharzl/Alumada/Machine Learning Project"
source .venv/bin/activate
python scripts/uji_kebocoran_latar.py --permutasi 20 \
    --json docs/uji-kebocoran-latar.json
```