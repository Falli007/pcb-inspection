"""Committed notebooks must have been run from top to bottom without errors."""

import json
from pathlib import Path

import pytest

from pcbinspect import config


@pytest.mark.parametrize(
    "path", sorted((config.REPO / "notebooks").glob("*.ipynb")), ids=lambda p: p.stem
)
def test_notebook_was_run_in_order(path: Path) -> None:
    code = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == list(range(1, len(code) + 1))
    assert not [o for c in code for o in c["outputs"] if o["output_type"] == "error"]
