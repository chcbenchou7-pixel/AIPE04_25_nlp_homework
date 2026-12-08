"""PyInstaller entry point for 法律科普小助手 macOS app."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _bootstrap():
    # When frozen, sys._MEIPASS is the bundle resource dir.
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        # Ensure package imports resolve.
        if str(base) not in sys.path:
            sys.path.insert(0, str(base))
        # Avoid writing __pycache__ into read-only bundle locations.
        os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        # A stable cwd (some libs assume writable cwd).
        os.chdir(str(Path.home()))
    else:
        # Source mode: repo root.
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        os.chdir(str(root))


def main() -> int:
    _bootstrap()
    from legal_assistant.desktop import main as desktop_main

    return desktop_main()


if __name__ == "__main__":
    # Needed for PyInstaller on macOS when multiprocessing is used by libs.
    try:
        import multiprocessing

        multiprocessing.freeze_support()
    except Exception:
        pass
    raise SystemExit(main())
