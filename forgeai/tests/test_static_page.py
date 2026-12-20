"""The hosted page builds from the committed demos and leaks no local paths."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
UI = Path(__file__).resolve().parents[1] / "ui"


def test_static_page(tmp_path):
    out = tmp_path / "index.html"
    subprocess.run([sys.executable, str(UI / "build_static.py"), str(out)], check=True, capture_output=True)
    page = out.read_text(encoding="utf-8")
    assert "{{" not in page and page.count("</script>") == 1
    assert not re.search(r"[A-Za-z]:\\\\|/Users/|/home/", page)
