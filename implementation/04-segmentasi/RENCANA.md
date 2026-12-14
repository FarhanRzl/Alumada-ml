# 04 — Segmentasi gerakan

Pekerjaan #3. **Tidak butuh rubrik. 1 hari.** Alatnya sudah ada dan sudah
dijalankan; hasilnya di bawah.

## Apa yang diukur, dan apa yang tidak

Mengukur **kebenaran** segmentasi butuh label batas gerakan. Label itu belum ada
satu pun. Jadi yang diukur sekarang hanya **stabilitas**: apakah batas berpindah
detik demi detik ketika satu konstanta digeser 20%.

Ini bukan kompromi malas. Segmentasi yang batasnya bergantung tajam pada satu
konstanta tidak bisa dipakai menilai apa pun, dan itu bisa diketahui tanpa label.
Sebaliknya, segmentasi yang stabil **belum tentu benar** — stabilitas adalah
syarat perlu, bukan syarat cukup. Jangan laporkan sebagai lebih dari itu.

## Hasil yang sudah terukur

```bash
source ../.venv/bin/activate
python 04-segmentasi/uji_stabilitas.py --n-klip 4 \
       --json 04-segmentasi/hasil_uji_stabilitas_4klip.json
```

Metode: `M_t = alpha*V_body + gamma*V_angle`, batas dipilih dengan DP pada valley
intensitas, syarat `N_SEGMEN = 4` dan tiap segmen >= 12% porsi rata-rata.

| klip | durasi | IoU median (10 varian) | IoU minimum | varian terburuk |
|---|---|---|---|---|
| series_01 | 66.8 s | 1.000 | 0.735 | `min_dur +20%` |
| series_02 | 47.6 s | 1.000 | **0.241** | `smooth 0.20s` |
| series_03 | 48.8 s | 1.000 | 0.943 | `smooth 0.20s` |
| series_04 | 59.5 s | 1.000 | 0.641 | `smooth 0.20s` |

**Bacaannya:** sembilan dari sepuluh varian memberi hasil identik (IoU 1.000).
Tetapi **satu varian — lebar smoothing 0.20 s vs 0.25 s — memindahkan batas
sedemikian jauh sehingga IoU turun ke 0.241 pada series_02.** Itu failure mode
yang harus ditutup sebelum segmentasi dipakai, dan ia tersembunyi di dalam angka
median 1.000.

Artinya: gerbang G4 di README (`median IoU >= 0.7`) **lulus**, tetapi gerbang itu
salah karena memakai median. Yang benar adalah **IoU minimum**, dan pada
series_02 angkanya 0.241. Gerbang di README sudah diperbaiki menjadi syarat
minimum, bukan median.

## Varian `beta` tidak menguji apa pun — dan itu temuan

Formula §6.1 rancangan: `M_t = alpha*V_body + beta*V_stick + gamma*V_angle`.
`V_stick` = 0 di seluruh klip karena modul tongkat belum ada. Karena itu
menggeser `beta` menghasilkan IoU tepat 1.000.

Jangan membaca 1.000 itu sebagai "segmentasi sangat stabil". Itu tanda **separuh
formula belum bisa diuji**. Skrip melaporkannya sebagai angka, bukan
menghilangkannya dari daftar varian.

Konsekuensi yang harus disadari: prioritas alpha/beta/gamma **belum bisa
dikalibrasi**. Saat modul tongkat selesai, ketiga bobot harus dikalibrasi
bersamaan; mengatur alpha dan gamma sekarang lalu menambahkan beta nanti berarti
mengulang.

## Gerbang G4 yang benar

| syarat | nilai | mengapa |
|---|---|---|
| `IoU_min >= 0.7` lintas varian | **gagal pada series_02 (0.241)** | median menyembunyikan varian yang memindahkan semua batas |
| jumlah segmen selalu 4 | lulus (struktural) | DP memaksa 4 |
| setiap segmen >= durasi minimum | lulus (struktural) | DP memaksa |
| `n_frame` cukup | lulus | 481-2006 frame |

Jadi **G4 belum lulus.** Yang harus dikerjakan lebih dulu:

1. **Tentukan lebar smoothing dari data, bukan dari kebiasaan.** Varian 0.20 s
   dan 0.25 s berbeda hasil; cari lebar yang membuat batas tidak bergerak saat
   nilainya digeser +-20%. Kalau tidak ada lebar yang stabil, masalahnya bukan
   lebarnya, melainkan bahwa sinyal intensitas tidak punya valley yang jelas.
2. **Uji pada klip dengan valley jelas.** Kalau klip drill berulang punya 24
   puncak, "empat valley terdalam" adalah pilihan yang sangat sensitif — itu
   persis yang terlihat di series_02.

## Tantangan struktural: 4 dari 24 puncak

Lihat `docs/AUDIT-RANCANGAN-PENILAIAN.md` §2.1: median 24 puncak gerak per klip.
Memilih 4 batas dari 24 kandidat membuat tiap batas bersaing dengan 23 kandidat
lain. Sensitivitas yang terukur di atas adalah konsekuensi aritmetika dari itu,
bukan bug implementasi.

Dua jalan, sama seperti audit:

| opsi | segmentasi jadi | yang dibutuhkan |
|---|---|---|
| A. rekam ulang 4 gerakan dengan jeda jelas | 4 valley jelas, sensitivitas turun sendiri | 40+ klip baru |
| B. unit = siklus | semua valley dipakai, `N_SEGMEN` = jumlah siklus | nol rekam; rubrik per siklus |

Untuk B, `N_SEGMEN` harus dihitung dari data (mis. jumlah valley dengan
kedalaman > ambang), bukan dipaksa 4. Skrip ini sengaja memaksa 4 karena rancangan
menetapkan 4; mengubahnya adalah keputusan produk, bukan tweak teknis.

## DTW: jangan dipakai sebelum ada >= 3 template per seri

Rancangan §6.2 menyinggung DTW untuk menyelaraskan tempo. Kondisi nyata: **belum
ada video referensi sama sekali**, dan 10 klip per seri adalah 10 pelaksanaan
berbeda, bukan 10 salinan satu gerakan.

DTW terhadap satu template memilih siapa pun yang merekam template itu sebagai
"benar". Bukti bahwa ini bukan risiko teoretis: rentang puncak per seri 6-52 pada
klip berdurasi mirip (tabel audit §2.1) — tempo antar-praktisi berbeda jauh.

Minimum sebelum DTW dipakai:

- >= 3 praktisi berbeda per seri sebagai template;
- jarak dilaporkan terhadap template **terdekat**, bukan rata-rata (rata-rata
  beberapa template tidak punya arti di ruang DTW);
- kalibrasi jarak -> skor diestimasikan dari >= 30 pasangan (jarak, skor asesor).
  Tanpa itu, fungsi jarak->skor adalah tebakan;
- DTW hanya menyelaraskan, **bukan** memberi skor. Rancangan §6.2 sudah menulis
  ini; yang belum ada adalah fungsi kalibrasinya.

## Uji penerimaan

Diperbarui 14 Des 2026: label batas manual **sudah ada** (68 klip, 368 gerakan,
453 batas internal; `segment_out/batas.csv`), jadi tabel ini sekarang mengukur
kebenaran, bukan hanya stabilitas.

| uji | syarat | status |
|---|---|---|
| F1 batas @14f terhadap manual | median >= 0,90 | **BELUM** — 0,327 |
| IoU segmen minimum per klip | >= 0,70 | **BELUM** — 0,119 (D04_seri3) |
| pangsa klip jumlah segmen sama | >= 0,80 | **BELUM** — 0,000 |
| jarak batas ke puncak terdekat | lebih dekat dari acak | **tidak informatif** (12 f vs 16 f) |
| jumlah segmen | selalu 4 (atau jumlah siklus bila opsi B) | struktural, bukan kebenaran |
| tidak memakai window LSTM sebagai batas | `seq_len` tidak ada di jalur segmentasi | lulus |

Gerbang dijalankan oleh `t06_gerbang.py` (exit 1 bila gagal). Hasil lengkap:
`T03-T06-HASIL.md`.

**Temuan yang mengubah arah pekerjaan:** pemulusan dan penyeleksian puncak
sudah disapu dalam 46 konfigurasi dan **tidak satu pun** melebihi 0,327. Plafon
teoretis setiap penyeleksian puncak berbasis ketinggian hanya **0,200**, dan
batas manual hanya 13,9% jatuh di persentil sinyal >= 0,90 (acak 10%). Artinya
asumsi "batas gerakan = puncak kecepatan pergelangan" **gugur**. Menggeser
parameter lagi sia-sia; yang harus diganti sinyalnya.

## Yang tidak dikerjakan di sini

- menilai skor gerakan (butuh rubrik)
- menyelaraskan dengan referensi (belum ada referensi)
- mengganti LSTM sebagai segmenter — **jangan**; share dominannya 0.42-0.62 dan
  labelnya berganti karena tempo, bukan karena pergantian gerakan