"""Entry point `posecore-ekstrak`. Logika ada di ekstrak_pose.py di root."""

from __future__ import annotations

import os
import runpy
import sys


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.argv[0] = "posecore-ekstrak"
    runpy.run_path(os.path.join(root, "ekstrak_pose.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
