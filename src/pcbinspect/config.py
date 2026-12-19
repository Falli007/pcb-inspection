"""Paths and YAML configuration."""

import os
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"
REPORTS = REPO / "reports"
SPLITS = REPO / "splits"
DATA = Path(os.environ.get("PCBINSPECT_DATA", REPO / "data"))
ARCHIVE = DATA / "raw" / "VisA_20220922.tar"
VISA = DATA / "visa"


def load_config(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
