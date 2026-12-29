"""Every test run uses a throwaway data folder, set before shadow is imported."""
import pytest
import os
import sys
import tempfile
from pathlib import Path

_DATA = tempfile.mkdtemp(prefix="shadow-test-")
os.environ["SHADOW_DATA"] = _DATA
os.environ.pop("SHADOW_DB", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def fresh_gemini_run():
    from shadow import gemini

    gemini.new_run()
    gemini.blocked.clear()
    gemini.forget_models()
