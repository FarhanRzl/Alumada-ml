# Dataset 02b — 10 Lokasi, 40 Klip (seri1..seri4)

Tambahan 3 lokasi rekam (folder 6, 9, 10) ke dataset02. Ringkas: **40 klip,
10 lokasi, 4 kelas seimbang 10/10/10/10**, dan LOVO menjadi 10 fold (dari 7).

## Apa yang ditambahkan, dan mengapa folder 6 BOLEH sekarang

| folder | status di dataset02 | status sekarang | alasan |
|---|---|---|---|
| 1–5, 7, 8 | dipakai (28 klip) | dipakai, tidak berubah | — |
| **6** | **dibuang** — md5 identik dengan folder 3 | **dipakai** | isinya sudah **diganti**; md5 keempat berkas berbeda dari folder 3 |
| **9** | tidak ada | dipakai (4 klip) | rekaman baru, 25 Nov |
| **10** | tidak ada | dipakai (4 klip) | rekaman baru, 25 Nov |

Catatan penting soal folder 6: alasan pembuangan dulu memang benar untuk berkas
yang ada **saat itu**. Berkas `Drill tongkat 6/*.mp4` sekarang berukuran byte
identik dengan folder 3 (5381614, 3444355, 2588607, 4489770) **tetapi md5-nya
berbeda** — sudah dibuktikan dengan sidik 8-frame yang berbeda untuk kedelapan
berkas. Jadi berkas itu bukan salinan; penjelasan yang paling masuk akal adalah
kontainer di-remux ulang. **Yang belum saya buktikan adalah apakah isi
gerakannya sama** — sidik 8-frame cukup untuk menyatakan "bukan berkas yang
sama", tidak cukup untuk menyatakan "gerakan berbeda". Karena itu:

- klip folder 6 dihitung sebagai lokasi tersendiri, dan
- kalau nanti terbukti folder 6 = folder 3 secara gerakan, hasil LOVO akan
  terlalu optimistis dan **folder 6 harus dibuang lagi**.

Jangan hapus catatan ini saat folder 6 dipakai. Ketidakpastiannya nyata.

## Konflik label yang ditemukan dan diputuskan (26 Nov)

Folder WhatsApp `13:01` berisi 9 berkas. Lima di antaranya **bit-identik**
dengan berkas yang sudah dipakai dataset02:

| berkas WhatsApp | md5 | sama dengan | label dataset02 | label yang sempat diusulkan |
|---|---|---|---|---|
| `13.01.38 (1).mp4` | 3791af70 | Drill tongkat 3 / seri 1 | `seri1` | `lalulintas` |
| `13.01.39.mp4` | e86e1631 | Drill tongkat 3 / seri 2 | `seri2` | `penangkis` |
| `13.01.40 (1).mp4` | ed0a70a5 | Drill tongkat 3 / seri 3 | `seri3` | `pemukul` |
| `13.01.38.mp4` | cb10ac2a | Drill tongkat 3 / seri 4 | `seri4` | `borgol` |

Empat pasangan, empat label berbeda untuk rekaman yang sama. **Keputusan user
(26 Nov): label dataset02 yang benar; usulan `dataset_baru` dibuang.** Seluruh
folder 13:01 tidak dipakai, termasuk 4 berkas yang tidak kembar
(`13.01.38 (2)`, `13.01.39 (1)`, `13.01.39 (2)`, `13.01.40`), karena sesi
rekamnya sama dengan berkas yang sudah terpakai — memakainya akan membuat satu
sesi masuk sebagai dua kelas berbeda.

Konsekuensi: `annotasi/dataset_baru/` (config + contact sheet 9 berkas) **tidak
dipakai** oleh pipeline mana pun. Skema `penangkis/pemukul/borgol/lalulintas`
6 tetap terdaftar di `docs/SKEMA-LABEL.md`, tetapi belum punya data.

## Cara mereproduksi konfigurasi

```bash
# 1. kumpulkan folder 6, 9, 10
mkdir -p annotasi/dataset02b/video
for d in 6 9 10; do
  mkdir -p "annotasi/dataset02b/video/Drill tongkat $d"
  cp "~/Downloads/Video/Drill tongkat dataset/Drill tongkat $d"/*.mp4 \
     "annotasi/dataset02b/video/Drill tongkat $d/"
done

# 2. konfigurasi segmen (satu berkas = satu seri = satu segmen penuh)
python scripts/stage8_segment_helper.py --apply annotasi/dataset02b/video \
    --map annotasi/dataset02b/peta_labels.csv \
    --out annotasi/dataset02b/config --classes seri1 seri2 seri3 seri4

# 3. gabung dengan dataset02 -> blok VIDEOS siap tempel
python scripts/gabung_config_video.py \
    --config annotasi/dataset02/config/videos_config.json \
             annotasi/dataset02b/config/videos_config.json \
    --out-json annotasi/gabungan/videos_10lokasi.json \
    --out-py  annotasi/gabungan/videos_blok.py \
    --min-clips 3 --path-glob

# 4. suntik ke notebook 01b (idempoten)
python action-recognition/kaggle/patch_01b_dataset02b.py

# 5. jalankan 01b lokal untuk 40 klip
python action-recognition/kaggle/uji_01b_lokal.py dataset02b
```

Langkah 3 menolak path kembar dan md5 kembar. Langkah 5 memverifikasi artefak
(jumlah klip, nomor seri, drift, rotasi, kolom manifest), bukan hanya exit code.

## Angka yang harus dibaca bersama hasil

| besaran | nilai | arti |
|---|---|---|
| kelas | 4 | peluang tebak 0.250 |
| klip / kelas | 10 | LAYAK (ambang 5) |
| lokasi | 10 | LOVO 10 fold |
| klip / kelas / lokasi | 1 | setiap kelas muncul di kesepuluh lokasi — **tidak ada** confound "kelas = lokasi" |

Baris terakhir itu perbaikan nyata dibanding dataset02 7 lokasi, dan alasan
utama 3 lokasi baru layak ditambahkan meski hanya 12 klip: kini pembanding
"selalu tebak kelas terbanyak" tidak bisa dicapai dengan menghafal satu ruangan.

## Batasan

- 1 klip per kelas per lokasi: LOVO mengukur generalisasi ruangan, tetapi
  **bukan** generalisasi antar-subjek (belum ada subjek kedua).
- Folder 6 masih tanda tanya duplikasi (lihat di atas).
- Video folder 8 punya audio 0.22s lebih panjang dari stream video
  (`format 22.215s` vs `stream 21.995s`). Segmen penuh dijepit ke durasi stream;
  tanpa itu 01b menolak dengan `end melebihi durasi video`.
- Satu klip (lokasi 3, seri 2) dan beberapa lain hanya 16–22 detik: window
  seq_len=48 @30fps = 1.6s, jadi klip terpendek hanya memberi ~10 window.
