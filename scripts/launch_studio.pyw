"""Windowless Windows launcher entry point for Shadow AI Studio."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from desktop.launcher import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
