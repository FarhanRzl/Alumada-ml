# Hasil F4/F5 — blok movements (segmentasi per gerakan)

**Tanggal:** 7 Des 2026
**Status:** terukur, F4 dan F5 selesai. Setiap angka di sini berasal dari perintah
yang tercantum dan dapat diulang.

---

## 1. Apa yang ditambahkan

| Lapisan | Berkas | Isi |
|---|---|---|
| Sidecar (F4) | `web/sidecar/analyze.py` | `--segmentation {off,propose,manual}` + `--batas`, blok `segmentation` di JSON |
| Tipe + invariant (F5) | `web/backend/internal/infer/segmentation.go` | `Movement`, `SegmentationBlock`, `ValidasiSegmentation` (7 invariant), `BolehBerskor`, `StatusSegmentation` |
| Penyambung | `web/backend/internal/infer/pytorch.go` | meneruskan argumen, memetakan blok, memvalidasi 422 |
| HTTP | `web/backend/internal/api/server.go` | field form `segmentation` + `batas`, penjagaan path |
| Kontrak | `web/contracts/openapi.yaml` | schema `Movement`, `Segmentation`, field `segmentation_status` |
| Uji | `internal/infer/segmentation_test.go`, `uji_segmentasi_e2e.sh` | 6 test Go + 6 kasus HTTP |

---

## 2. Aturan keras yang ditegakkan (bukan sekadar niat)

1. **Batas tidak dari LSTM.** Mode `propose` memakai detektor sinyal kecepatan
   pergelangan (`jarak_min=45`, `ambang_rel=0,30`, `halus=5`), sama dengan
   `implementation/04-segmentasi/sensus_segmen.py`.
2. **`proposed` tidak boleh berskor.** `BolehBerskor` mengembalikan false bila
   `assessment_mode=technical_quality` dan ada satu movement `proposed`.
3. **`verified` hanya dari manusia.** `batas_manual` memeriksa kolom `asesor`:
   nilai `ai_draft` (atau kosong) tetap menghasilkan `boundary_source=proposed`.
   Terukur: `segment_out/usulan/D01_seri1.csv` (33 movement, `proposed`) vs
   CSV yang asesornya diganti nama manusia (11 movement, `verified`).
4. **`observability` null, bukan 0.** Aturan `edge_margin_f < 3` → null.
5. **7 invariant F5** menolak payload di HTTP 422 — teruji dengan kasus negatif.

---

## 3. Satu koreksi terhadap dokumen rancangan (terukur)

`KEBUTUHAN-SEGMENTASI-PER-GERAKAN.md` §5.5 mendefinisikan `edge_margin_f` sebagai
"jarak ke batas tetangga terdekat". **Itu tidak bisa dipakai pada blok ini:**
segmen yang dikeluarkan kontigu (`start[i] == end[i-1]`), jadi jarak ke tetangga
NYATA 0 f untuk setiap movement.

Terukur pada `D01_seri1` (66,8 s):

| definisi | hasil |
|---|---|
| jarak ke tetangga (dokumen) | `edge_margin_f = 0` untuk **33/33** movement; `observability` null **33/33** |
| panjang segmen (dipakai) | `edge_margin_f` min **4**, median **47**, maks **322**; `observability` null **0/33** |

Definisi panjang segmen mengukur hal yang memang dimaksud ("berapa jauh batas
boleh bergeser sebelum segmen rusak") dan tidak melumpuhkan seluruh penilaian.
Alasan ditulis di docstring `blok_movements`.

---

## 4. Hasil setiap jalur (terukur, satu klip D01_seri1, 16 kelas)

| jalur | HTTP | movements | boundary_source | segmentation_status |
|---|---|---|---|---|
| `off` (perilaku lama) | 200 | — (tanpa blok) | — | — |
| `propose` | 200 | **33** | `proposed` | `segmentation_unverified` |
| `manual` + CSV `ai_draft` | 200 | 33 | `proposed` (bukan verified — benar) | `segmentation_unverified` |
| `manual` + asesor manusia | 200 | **11** | `verified` | — (normal) |
| `manual` tanpa `batas` | **400** | — | — | — |
| `batas=/etc/passwd` | **400** | — | — | — |
| `segmentation=tebak` | **400** | — | — | — |

Label `manual`+verified pada klip itu: `persiapan, transisi, penutupan,
s1_g1, s1_g2, s1_g3, s1_g4` — persis urutan yang diharapkan.

Label `propose` pada klip yang sama bercampur lintas seri
(`s1_g1..s1_g4, s2_g2, s3_g1, s4_g1..s4_g4`) karena detektor memotong pada
puncak lecutan, bukan batas gerakan — **ini bukti bahwa `propose` tidak boleh
dipakai untuk skor**, sesuai F1@14f 0,327.

---

## 5. Uji otomatis

```bash
cd web/backend
export PATH="$HOME/.local/go-toolchain/go/bin:$PATH"
GOFLAGS=-mod=mod go test ./...                       # semua paket
GOFLAGS=-mod=mod go test ./internal/infer -run Segmentation -v
bash uji_segmentasi_e2e.sh                           # 6 kasus HTTP nyata (~6 menit)
```

Hasil: `go test` 6/6 F5 lulus (termasuk 7 invariant sebagai kasus negatif);
`uji_segmentasi_e2e.sh` 6/6 sesuai harapan di tabel §4.

---

## 6. Yang BELUM dikerjakan

1. **UI** — timeline dua lapis (label model + batas gerakan) dan panel per
   gerakan belum ada di `web/frontend`. Data sudah tersedia di API.
2. **Editor batas reviewer** — geser ±1 frame, simpan CSV/JSON. Tanpa ini,
   pengguna tidak punya jalan menaikkan `proposed` → `verified` selain menulis
   berkas sendiri.
3. **Penyimpanan per job** (`movements.json` + `batas_sha256`) — belum ditulis;
   hasil sekarang hanya ada di memori selama server hidup.
4. **`findings`** — invariant #5 ("setiap `finding.timestamp` di dalam satu
   movement") belum berlaku karena belum ada temuan yang dihasilkan engine.
