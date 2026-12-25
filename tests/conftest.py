"""Every test run uses a throwaway data folder, set before shadow is imported."""
import os
import sys
import tempfile
from pathlib import Path

_DATA = tempfile.mkdtemp(prefix="shadow-test-")
os.environ["SHADOW_DATA"] = _DATA
os.environ.pop("SHADOW_DB", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
