# Standar anotasi tongkat

Berlaku untuk E3 (keypoint) dan untuk anotasi validasi E4. Ditulis sebelum satu
frame pun dianotasi, karena aturan yang ditentukan setelah anotasi berjalan
selalu menghasilkan data yang tidak konsisten dan tidak bisa diaudit.

## Skema titik: 3 titik

```
      ujung badan (tip_blade)
            o
            |
            |
            o  pertemuan T (joint_head)
           / \
          /   \
         o     o
   ujung      ujung
   pegangan   pegangan
   kiri?      kanan?
```

| id | nama | definisi | catatan |
|---|---|---|---|
| `tip_blade` | ujung badan tongkat | titik terjauh dari gagang, di sumbu badan | titik yang dipakai mengukur panjang |
| `joint_head` | pertemuan T | titik potong sumbu badan dan sumbu pegangan | **titik acuan** untuk orientasi |
| `grip_end` | ujung pegangan | ujung pegangan yang dipegang tangan dominan | lihat aturan "sisi" di bawah |

Orientasi tongkat dihitung dari vektor `grip_end -> tip_blade` (arah dari
pegangan ke ujung badan), karena itu arah yang bermakna secara teknik. Jangan
memakai `tip_blade -> grip_end` — tandanya jadi terbalik 180 derajat dan
toleransi 15 derajat di rubrik tidak akan pernah terpenuhi.

## Aturan yang wajib, karena kesalahannya tidak terlihat

### 1. Nama titik mengikuti OBJEK, bukan layar

Jangan menamai `grip_kiri` / `grip_kanan` menurut posisi di gambar. Praktisi
berputar di seri 4 dan kiri/kanan di layar bertukar tanpa gerakan berubah.

Kalau tongkat T punya dua ujung pegangan, beri indeks yang stabil terhadap objek
(`grip_a`, `grip_b`) dan catat di manifest sisi mana yang dipegang. Untuk rubrik
sekarang, satu `grip_end` (yang dipegang) sudah cukup.

### 2. Oklusi ditandai, tidak diinterpolasi diam-diam

Kalau ujung tidak terlihat:

```json
{"frame": 142, "tip_blade": null, "occluded": true, "alasan": "tertutup tangan"}
```

Aturan penanganan, dan urutannya penting:

| durasi hilang | tindakan | alasan |
|---|---|---|
| 1-5 frame | interpolasi linear, tandai `interpolated` | gerakan drill lebih lambat dari 0.17 s |
| 6-10 frame | interpolasi, tandai `interpolated`, hitung sebagai `low_confidence` | batas yang sama dengan `MAX_GAP_FILL` di `features.py` |
| > 10 frame | **biarkan null**, tandai `missing` | mengisi 1 detik berarti mengarang gerakan |

Batas 10 frame itu konsisten dengan `features.MAX_GAP_FILL = 10`. Memakai angka
lain di anotasi akan membuat dua bagian sistem punya definisi "hilang" yang
berbeda.

### 3. Satu berkas anotasi per klip, jangan digabung

```
anotasi-tongkat/<clip>.json     # per klip
```

Alasan: klip yang dianotasi ulang harus bisa diganti satu per satu tanpa
menyentuh yang lain, dan waktu anotasi per klip bisa dilaporkan.

### 4. Confidence anotasi adalah metadata, bukan gerbang

Anotator menandai `yakin: true/false` per titik. Titik `yakin: false` **tetap
disimpan**, tetapi tidak dipakai menghitung `orientation_MAE` tanpa dilaporkan
jumlahnya. Membuangnya diam-diam membuat MAE terlihat lebih baik.

## Format berkas

```json
{
  "clip": "series_01",
  "sumber_video": "clips/series_01.mp4",
  "resolusi": [720, 1280],
  "fps": 30.0,
  "rotasi_diterapkan": true,
  "skema_titik": ["tip_blade", "joint_head", "grip_end"],
  "anotator": "<inisial>",
  "tanggal": "2026-12-01",
  "frames": [
    {"frame": 0, "t": 0.0,
     "tip_blade": [412.5, 220.0], "joint_head": [403.0, 330.5],
     "grip_end": [398.0, 391.0],
     "terlihat": {"tip_blade": true, "joint_head": true, "grip_end": true},
     "yakin": {"tip_blade": true, "joint_head": true, "grip_end": false},
     "status": "detected"},
    {"frame": 1, "t": 0.033,
     "tip_blade": [411.8, 221.4], "joint_head": null, "grip_end": null,
     "terlihat": {"tip_blade": true, "joint_head": false, "grip_end": false},
     "status": "partial", "alasan": "pegangan tertutup badan"}
  ]
}
```

`status` sah: `detected` | `partial` | `missing` | `interpolated`.
Nilai di luar itu ditolak loader — sama seperti label di luar `CLASSES` ditolak
01b.

## Yang harus diukur dan dilaporkan sebelum anotasi massal

Anotasi 40 klip x ~900 frame x 3 titik adalah pekerjaan besar. Sebelum itu,
anotasi **5 klip** dan ukur:

| besaran | kenapa |
|---|---|
| waktu anotasi per klip | menentukan apakah 40 klip realistis |
| konsistensi antar-anotator pada 2 klip yang sama | ICC; tanpa ini kualitas ground truth tidak diketahui |
| fraksi frame `missing` | kalau > 40%, tongkat tidak bisa diukur dengan kamera depan dan E3 harus dihentikan sebelum biaya penuh |
| `orientation_MAE` antar-anotator | batas bawah galat yang bisa dicapai; kalau dua manusia berbeda 12 derajat, toleransi 15 derajat di rubrik tidak bisa dipercaya |

Poin terakhir yang paling sering dilewatkan: **galat antar-anotator adalah lantai
untuk semua metrik deteksi.** Kalau dua anotator berbeda 12 derajat, detektor
dengan MAE 10 derajat sudah "lebih baik dari manusia" secara statistik dan itu
tanda toleransi rubrik perlu dilonggarkan atau diukur ulang — bukan tanda
detektornya hebat.

## Pembagian data

- Pisahkan berdasarkan **klip**, bukan frame. Frame berurutan dalam satu klip
  hampir identik; membaginya ke train/test = kebocoran.
- Sertakan **identitas praktisi** di manifest. Kalau praktisi yang sama muncul di
  train dan test, yang diukur adalah hafal orang, bukan tongkat.
- Untuk seri 4, sertakan frame saat berputar. Kalau tidak, detektor tidak pernah
  melihat kasus tersulit yang justru jadi alasan seri itu ada.