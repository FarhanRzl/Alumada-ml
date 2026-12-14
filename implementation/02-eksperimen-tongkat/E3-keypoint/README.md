# E3 — YOLO keypoint 3 titik

Belum boleh dimulai sebelum:

1. jumlah titik diputuskan (rekomendasi: 3 — lihat `../RENCANA.md`);
2. `schema.STICK_POINTS`, `STICK_CSV_COLUMNS`, dan `block_width("stick_*")`
   diperbarui bersamaan;
3. keputusan E4 -> E3 diambil dengan angka di depan.

Skema titik dan standar anotasi: `../DATASET-ANOTASI.md`.

## Prasyarat skema yang harus diubah bersamaan

```
schema.STICK_POINTS                 2 -> 3
schema.STICK_CSV_COLUMNS            +3 kolom per titik
schema.block_width("stick_xy")      4 -> 6
schema.block_width("stick_polar")   3 -> 5
schema.block_width("stick_dpolar")  3 -> 5
schema.block_width("stick_vis")     2 -> 3
```

Setelah diubah, `assemble_matrix` harus tetap lulus
`X.shape[1] == out["dim"]`. Kalau tidak, perubahan skema belum konsisten dan
jangan dilanjutkan ke pelatihan.

## Urutan titik (kanonik)

```
grip_end -> joint_head -> tip_blade
```

Orientasi dihitung dari `grip_end` ke `tip_blade`. Terbalik 180 derajat akan
membuat toleransi 15 derajat di rubrik tidak pernah terpenuhi — dan itu tidak
akan terlihat sebagai error.
