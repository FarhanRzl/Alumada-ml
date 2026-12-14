"""Vendor untuk `probe` + `iter_frames` dari arn/io.py.

Dipisah sebagai paket kecil sendiri supaya `pose.py` tidak perlu menemukan
`arn/` di sys.path. `arn/__init__.py` mengimpor engine/registry yang butuh
torch dan banyak lagi; `pose.py` hanya memakai dua fungsi ini.

Asal: action-recognition/arn/io.py, disalin tanpa diubah isinya.
Hanya dua fungsi publik yang diekspor di sini: probe(), iter_frames().
"""

from __future__ import annotations

from .io import FrameBatch, VideoMeta, iter_frames, probe  # noqa: F401

__all__ = ["FrameBatch", "VideoMeta", "iter_frames", "probe"]
