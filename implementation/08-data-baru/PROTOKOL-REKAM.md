# 08 — Data baru: protokol rekam

Pekerjaan #8. **Opsi A di `docs/AUDIT-RANCANGAN-PENILAIAN.md` §2.1.** Menunggu SOP
dan rubrik, tetapi protokolnya harus disiapkan sebelum rekaman pertama, bukan
sesudah.

## Mengapa data lama tidak cukup

| fakta terukur | angka | sumber |
|---|---|---|
| puncak gerak per klip | median 24, rentang 6-52 | `00-tools/audit_gerakan_40klip.json` |
| durasi per klip | 16.0-66.8 s (4.2x) | sama |
| lokasi bisa ditebak dari fitur | 0.650 vs peluang 0.100 | `docs/HASIL-UJI-KEBOCORAN-LATAR.md` |
| baseline "tebak = urutan rekam" | **1.000** | `docs/HASIL-LOVO-40KLIP.md` |
| resolusi mengubah jawaban | `seri1 (0.463)` -> `seri2 (0.420)` | `docs/HASIL-SAMBUNGAN-MODEL-WEB.md` |
| subjek | **belum ada subjek kedua** | `docs/HASIL-DATASET02B-10LOKASI.md` |

Jadi menambah 40 klip dari 10 kamera yang sama, urutan yang sama, satu orang,
tidak menambah bukti apa pun — ia menambah confound yang sama.

## Protokol yang mengikat

### 1. Satu berkas = satu gerakan

Bukan satu berkas berisi empat gerakan. Alasannya terukur, bukan preferensi:

- batas segmen buatan tangan jatuh di dalam gerakan. Preseden: batas `drill_03`
  yang ditebak jatuh di wilayah gerak 2.20x rata-rata (`docs/SKEMA-LABEL.md`);
- gerbang `expect_seconds` hanya memeriksa durasi berkas +-1 s. Dalam satu berkas
  empat seri, seri 2 tertukar dengan seri 3 tidak terdeteksi apa pun;
- satu take gagal = satu gerakan hilang, bukan empat;
- tiap berkas jadi take baru: jarak, framing, posisi awal ikut bervariasi di dalam
  satu lokasi. Itu augmentasi gratis yang hilang bila satu berkas panjang.

Kalau waktu setup terbatas dan harus satu berkas berisi empat: sisipkan jeda >= 2
detik antar gerakan, dan tandai batasnya saat rekam (bukan sesudah).

### 2. Acak urutan gerakan tiap sesi

Ini menutup confound terbesar yang ada sekarang. Tanpa ini, baseline "tebak =
urutan rekam" tetap 1.000 dan keunggulan model di atas urutan tidak terbukti.

Catat urutan aktual di manifest (`urutan_dalam_sesi: 3`). Tanpa catatan itu,
confound tidak bisa dihitung ulang — hanya diasumsikan hilang.

### 3. Variasikan kamera, bukan hanya jumlah klip

| parameter | minimum yang harus ada |
|---|---|
| resolusi | 3 nilai berbeda |
| jarak kamera | 2 nilai (dekat <= 3 m, sedang 3-5 m) |
| sudut | depan lurus + satu sudut 15-30 derajat |
| tinggi kamera | setinggi dada; jangan bercampur dengan setinggi mata dalam satu set |
| pencahayaan | dalam + luar ruang |

**Jangan campur semua variasi dalam satu klip.** Satu klip = satu kondisi kamera,
dicatat di manifest. Kalau kamera berubah di tengah klip, normalisasi torso tidak
bisa mengimbanginya.

**Uji wajib setelah rekam:** satu klip yang sama diskalakan ke 3 resolusi harus
menghasilkan skor yang sama dalam batas toleransi. Kalau tidak, ambang rubrik
bergantung kamera, bukan gerakan. Ini uji yang murah dan langsung menohok.

### 4. Tiga praktisi minimum, dan tidak boleh bocor

- >= 3 orang berbeda.
- Satu orang **tidak boleh** muncul di train dan holdout. Ini kebocoran subjek,
  varian dari kebocoran klip, dan tidak muncul di metrik window apa pun.
- Catat `praktisi_id` di manifest. Tanpa identitas, kebocoran tidak bisa dicek.

### 5. Rekam juga gerakan yang SALAH

Ini yang paling sering dilupakan dan paling menentukan untuk produk penilaian.

```
untuk setiap gerakan:
  - 3 pelaksanaan sesuai standar
  - 2 pelaksanaan dengan SATU kesalahan yang disengaja
    (mis. kuda-kuda terlalu sempit, siku terlalu lurus, tempo terlalu cepat)
```

Alasannya: alur web adalah "unggah sebagai seri2, sistem menilai mutunya". Kalau
data hanya berisi pelaksanaan benar, model dan engine hanya bisa bilang "ini bukan
seri2", tidak bisa bilang "ini seri2 tapi kudanya terlalu sempit". Kesalahan yang
disengaja adalah satu-satunya cara membuat engine belajar membedakan.

Kesalahan harus **satu per klip**, bukan tiga sekaligus, supaya penyebabnya bisa
diatribusikan.

### 6. Jeda bersih sebelum dan sesudah

- mulai rekam 1 detik sebelum gerakan dimulai
- hentikan 1 detik setelah selesai
- tidak ada orang lain masuk frame

`min_dur` di kode sekarang 48 frame (1.6 s). Kalau gerakan tercepat 0.8 s + jeda
1 s di tiap sisi = 2.8 s, jadi batas bawah harus dinaikkan. Untuk gerakan
tercepat di rubrik (0.8 s), minimum adalah **~90 frame**.

## Komposisi dataset minimum

| kondisi | gerakan | praktisi | lokasi | klip |
|---|---|---|---|---|
| inti | 4 seri x 4 gerakan | 3 | 3 | 4x4x3x3 = **144** |
| minimum layak | 4 seri x 4 gerakan | 2 | 2 | 64 |
| tidak layak | < 4 gerakan per seri | 1 | 1 | < 32 |

144 klip x ~3 s rata-rata = ~7 menit rekaman bersih. Itu **jauh lebih kecil** dari
40 klip x 30 s yang ada sekarang, dan jauh lebih berguna.

## Yang harus dicatat di manifest per klip

```
clip, series, movement_id, praktisi_id, lokasi, urutan_dalam_sesi,
resolusi, fps_asli, jarak_kamera_m, sudut_kamera_deg, tinggi_kamera_m,
pencahayaan, kesalahan_disengaja, label_benar, skor_asesor
```

`kesalahan_disengaja` kosong = pelaksanaan standar. Selain itu = kode kesalahan
yang disengaja (mis. `kuda_kuda_sempit`).

`label_benar` dan `skor_asesor` diisi asesor **setelah** rekaman, bukan saat rekam.

## Setelah rekaman

1. Guard orientasi: `python scripts/stage8_guard_orientation.py --dir <folder>`
   — video ponsel membawa display-matrix; PyAV mengabaikannya sehingga pose tetap
   terdeteksi tetapi koordinat tertranspos (korelasi `x~y_potong` +0.918).
2. Peta label: `python scripts/stage8_segment_helper.py --apply <folder> --map
   peta_labels.csv --out segment_out --classes seri1 seri2 seri3 seri4`
3. Regenerate notebook: ubah `annotasi/gabungan/videos_10lokasi.json` lalu
   `python kaggle/build_01c.py`. **Jangan** sunting `.ipynb` tangan.
4. Audit skema: `python scripts/stage8_label_audit.py --manifest ... --classes
   seri1 seri2 seri3 seri4` — jangan lanjut kalau verdict `BELUM LAYAK`.
5. Ekstraksi pose → 05b → 06 di Kaggle (T4). Bukan di mesin ini.
6. Uji lokasi-tebakan di dataset gabungan (`scripts/uji_kebocoran_latar.py`).
   Angka lokasi harus turun dibanding 0.650 sebelum angka akurasi boleh dikutip.

## Uji penerimaan dataset baru

| uji | syarat | cara membuktikan bisa gagal |
|---|---|---|
| orientasi | 0 berkas ber-display-matrix tersisa sebelum ekstraksi | guard berhenti bila ada |
| urutan diacak | baseline "tebak = urutan" < 0.5 | hitung ulang pada manifest baru |
| lokasi tidak bisa ditebak | akurasi lokasi mendekati 0.100 | uji lokasi pada fitur baru |
| resolusi tidak mengubah skor | skor sama pada 3 resolusi | uji penskalaan |
| praktisi tidak bocor | irisan praktisi train/holdout kosong | cek manifest |
| kesalahan disengaja ada | >= 1 per gerakan, satu kesalahan saja per klip | cek manifest |
| minimal 5 klip per kelas | lulus | `stage8_label_audit.py` |

Baris ke-2 sampai ke-5 adalah yang membedakan dataset baru dari dataset lama.
Tanpa kelimanya, 144 klip baru akan menghasilkan angka yang sama tidak
bermaknanya dengan 40 klip lama.