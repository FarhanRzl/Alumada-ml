# Orientasi Video — Temuan dan Aturan Wajib

Dokumen ini mencatat satu kegagalan **senyap** yang ditemukan saat memeriksa
video input baru, dan aturan yang mencegahnya terulang.

## Ringkasan temuan

Video ponsel sering membawa **display-matrix** (metadata `rotation = -90/90`)
sementara pikselnya masih tersimpan dalam orientasi landscape. Yang melihat
mata adalah setelah rotasi diterapkan; yang dibaca pembaca frame bisa berbeda.

Dua pembaca di lingkungan kita bersikap **berbeda**:

| pembaca | display-matrix | akibat |
|---|---|---|
| `ffmpeg` (dan karena itu `cut_two_pass` di 01b) | **diterapkan** | hasil potong tegak, ukuran ditukar (1024x576 → 720x1280) |
| `PyAV` (dipakai `posecore._video.io`) | **diabaikan** | frame dikembalikan apa adanya → tidak tegak |

`posecore.probe()` **membaca** rotasi ke `VideoMeta.rotation` tetapi **tidak
pernah menerapkannya** saat decode (`_frame_to_array` hanya
`frame.to_ndarray(rgb24)`). Jadi frame yang masuk MediaPipe adalah frame miring.

## Mengapa ini berbahaya

Measured pada satu klip nyata:

```
video mentah  (rot=-90)  -> posecore frame (576, 1024, 3)
hasil 01b     (rot=0)    -> posecore frame (1280, 720, 3)

korelasi  x_mentah ~ y_potong  = +0.918   <- TERTRANSPOS
korelasi  x_mentah ~ x_potong  = -0.292
jarak rata-rata landmark        =  0.2202 (0 = identik)
```

- Pose **tetap terdeteksi** (MediaPipe toleran rotasi: 15/16 vs 15/16 pada
  klip yang sama, terlepas diputar CW/CCW/dibiarkan).
- Karena deteksi berhasil, **tidak ada error**. Yang rusak adalah **isi
  koordinat**: sumbu x berisi gerak vertikal dan sebaliknya.
- Model yang dilatih dari koordinat tertranspos belajar gerakan yang salah,
  dan tidak ada satu pun gerbang di pipeline yang menangkapnya.

Ini kelas kegagalan yang sama dengan bug `median_fill` Stage 6: angka keluar,
tetapi maknanya runtuh.

## Apa yang sudah diamankan

**1. `scripts/stage8_guard_orientation.py`** — preflight untuk folder video:

```
python scripts/stage8_guard_orientation.py --dir <folder> --json <out.json>
```

Melaporkan per video: `rot_display`, ukuran tersimpan vs yang tampil,
orientasi, dan jumlah video ber-rotasi. Exit code 0 walau ada rotasi; yang
menentukan adalah pembacaan JSON-nya.

Teruji pada dua kasus:
- `annotasi/dataset01/clips` → 4 klip, **0 display-matrix** (hasil 01b bersih)
- folder berisi video mentah WhatsApp → **1 display-matrix, rot=-90** terbaca

**2. Notebook 08 sel 2** — sekarang menjalankan guard sebelum ekstraksi.
Kalau klip hasil 01b masih membawa display-matrix, notebook **BERHENTI**
dengan `RuntimeError` alih-alih menghasilkan CSV tertranspos.

**3. `01b` sudah aman secara default** — `cut()` memakai ffmpeg tanpa
`-noautorotate`, jadi rotasi diterapkan saat reencode. Dikonfirmasi: 7 klip yang
dipotong keluar `720x1280` tegak, bukan `576x1024`. Ini alasan
`series_01..04` lokal semuanya `rot=0`.

**4. `max_side` menyeragamkan skala** — `_resize_keep` menjaga aspek rasio dan
menyetel sisi terpanjang ke 720. Karena **semua** berkas di kedua kumpulan
bernilai 9:16, skala piksel-ke-meter sama pada seluruh klip. Kalau nanti ada
video landscape, skalanya berbeda dan itu harus dicatat sebagai pembagi.
Bukti keseragaman: `series_01..04` lokal `720x1280`; potongan dari video
WhatsApp juga `720x1280`.

## Aturan yang harus dipegang

1. **Jangan pernah arahkan skrip ekstraksi pose ke folder video mentah.**
   Selalu lewat 01b (potong) dulu — pemotongan itulah yang menerapkan rotasi.
2. **Jangan menganggap klip hasil 01b bebas rotasi tanpa memeriksa.** Jalankan
   guard; ia murah dan mencegah kerusakan senyap.
3. Kalau suatu saat perlu membaca video ber-rotasi tanpa ffmpeg, rotasinya
   harus diterapkan manual dari `VideoMeta.rotation` **sebelum** MediaPipe:
   `-90` atau `90` → `np.rot90`. `180` → `np.rot90(k=2)`.
4. **Jangan menambal** dengan mengubah `posecore` untuk memutar frame secara
   otomatis tanpa menjalankan ulang verifikasi determinisme: 3.627 frame lokal
   sudah dihasilkan dengan perilaku sekarang, jadi mengubahnya akan membuat
   CSV lama dan baru tidak sebanding. Itu keputusan terpisah dengan hash
   konfigurasi baru, bukan tambalan.

## Catatan untuk video yang datang sudah terpotong

Kalau video input sudah berupa potongan (bukan rekaman utuh satu sesi):

- **Potongan tidak menggantikan 01b.** 01b tetap dijalankan, tetapi setiap
  berkas didaftarkan sebagai satu entri `VIDEOS` dengan `expect_seconds`
  (gerbang durasi, mencegah berkas tertukar) dan `segments` **satu entri per
  berkas** `{"start": 0, "end": <durasi>, "label": ...}`.
- **Wajib masih terpotong ulang**, karena 01b-lah yang menormalkan `fps` ke
  30 (`TARGET_FPS`) dan menerapkan display-matrix. Berkas mentah ponsel bisa
  59,08 fps seperti `drill_03`; tanpa normalisasi, `seq_len=48` berarti durasi
  detik yang berbeda dan kecepatan sendi terbaca 0,51× dari sebenarnya.
- **Nomor seri tetap dari 01b**, bukan dari nama berkas. 01b menomori global
  berurutan lintas video; menamai berkas `series_01..04` di folder yang sama
  akan bertabrakan.
- **Label ditulis manusia di konfigurasi**, bukan disimpulkan dari nama berkas.
  Label di luar `CLASSES` ditolak keras.

## Batasan yang belum selesai

- Apakah 9 berkas video yang diperiksa merupakan **pecahan berurutan dari satu
  rekaman** atau **sembilan pengambilan terpisah** belum dapat dipastikan.
  Uji kesinambungan pose di batas berkas tidak konklusif: jarak
  akhir→awal antar berkas (min 0,0374, median 0,0951) tidak memisahkan satu
  rantai jelas dari pasangan acak, dan pengambilan dengan kamera tetap yang
  sama membuat pose di awal/akhir pengulangan memang mirip. Contact sheet per
  berkas sudah dibuat di `sheets/` untuk pemeriksaan mata.
- Satu berkas berdurasi 121,95s nyaris sama dengan `drill_03` yang sudah
  terdaftar di konfigurasi 01b (121,758s, selisih 0,13%), tetapi uji jeda
  **tidak cocok**: jeda ≥2s yang tercatat untuk `drill_03`
  (0,13-8,42, 10,32-13,56, 15,48-17,51, 40,17-45,46, 66,72-70,49,
  113,77-117,47) tidak muncul di berkas itu; gerak rata-rata di lima batas
  segmen `drill_03` justru **2,20× lebih tinggi** dari rata-rata keseluruhan,
  bukan lebih rendah. Jadi berkas ini **bukan** `drill_03`; durasi mirip
  kemungkinan kebetulan atau rekaman sesi lain.
