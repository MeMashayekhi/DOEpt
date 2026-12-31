import re
from pathlib import Path

import doept

ROOT = Path(__file__).resolve().parent.parent


def test_versions_agree():
    version = re.search(r'^version = "(.*)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert doept.__version__ == version
    assert re.search(r"^version: (.*)", (ROOT / "CITATION.cff").read_text(), re.M).group(1) == version
