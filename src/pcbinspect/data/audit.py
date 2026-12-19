"""Describe what is really in the dataset, including ways it could mislead a model."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from pcbinspect.data.images import auroc, measure_all, near_duplicate_pairs, orientation
from pcbinspect.data.index import load_index, unlisted_files
from pcbinspect.data.splits import group_ids

# Properties that should say nothing about whether a board is faulty.
NUISANCES = ("turned", "brightness", "colour_cast", "texture", "n_bytes")
BOOTSTRAPS = 1000


@dataclass(frozen=True)
class Audit:
    table: pd.DataFrame  # one row per readable image, ready for splitting
    report: dict[str, Any]


def audit_board(root: Path, board: str, threshold: float, seed: int) -> Audit:
    """Measure every image of one board type, group duplicates and summarise the findings."""
    index = load_index(root, board)
    measured = measure_all(root, index["image"])
    corrupt = {m.image: m.error for m in measured if m.error}
    # Unreadable images are reported and then dropped, so they never reach a split.
    ok = [m for m in measured if not m.error]
    df = index[~index["image"].isin(corrupt)].reset_index(drop=True)

    thumbs = np.stack([m.thumb for m in ok])
    df["turned"], df["turn_margin"] = orientation(thumbs)
    for name in ("width", "height", "sha256", "pixel_sha256", *NUISANCES[1:]):
        df[name] = [getattr(m, name) for m in ok]

    # Near-duplicates and exact copies both tie images into groups that must stay together.
    pairs = near_duplicate_pairs(thumbs, np.stack([m.detail for m in ok]))
    scores = sorted((s for *_, s in pairs), reverse=True)
    close = sorted(((i, j, s) for i, j, s in pairs if s >= threshold), key=lambda p: -p[2])
    exact = [(g[0], other) for _, g in _same(df, "pixel_sha256") for other in g[1:]]
    df["group"] = group_ids(len(df), [(i, j) for i, j, _ in close] + exact)

    fault = df["is_fault"].to_numpy()
    report = {
        "board": board,
        "images": {"normal": int((~fault).sum()), "fault": int(fault.sum())},
        "sizes": {f"{w}x{h}": int(n) for (w, h), n in df.value_counts(["width", "height"]).items()},
        "fault_labels": _counts(df.loc[fault, "fault_types"]),
        "fault_strata": _counts(df.loc[fault, "stratum"]),
        "corrupt": corrupt,
        "files": unlisted_files(root, board, index),
        "masks": _audit_masks(root, df[fault]),
        "exact_duplicate_files": [list(df["image"][g]) for _, g in _same(df, "sha256")],
        "near_duplicates": {
            "threshold": threshold,
            "pairs": [
                {"a": df["image"][i], "b": df["image"][j], "score": round(s, 4)}
                for i, j, s in close
            ],
            "highest_score_below_threshold": round(
                max((s for s in scores if s < threshold), default=float("nan")), 4
            ),
        },
        "way_up": {
            "normal_turned": round(float(df["turned"][~fault].mean()), 4),
            "fault_turned": round(float(df["turned"][fault].mean()), 4),
        },
        "shortcuts": _shortcuts(df, seed),
    }
    return Audit(df, report)


def _same(df: pd.DataFrame, column: str) -> list[tuple[str, list[int]]]:
    return [(k, list(g)) for k, g in df.groupby(column).groups.items() if len(g) > 1]


def _counts(s: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in s.value_counts().items()}


def _audit_masks(root: Path, faults: pd.DataFrame) -> dict[str, Any]:
    problems, areas = {}, []
    values: dict[str, set[int]] = {}
    for row in faults.itertuples():
        # Masks hold a small integer per fault type. Zero is background.
        with Image.open(root / row.mask) as im:
            mask = np.asarray(im)
        if mask.shape != (row.height, row.width):
            problems[row.mask] = f"shape {mask.shape} does not match the image"
        elif not mask.any():
            problems[row.mask] = "empty"
        areas.append(float((mask > 0).mean()))
        if "|" not in row.fault_types:
            values.setdefault(row.fault_types, set()).update(map(int, np.unique(mask[mask > 0])))
    q = np.quantile(areas, [0, 0.5, 1])
    return {
        "problems": problems,
        "values_by_fault_type": {k: sorted(v) for k, v in sorted(values.items())},
        "fault_area_fraction": dict(
            zip(("min", "median", "max"), (round(float(x), 6) for x in q), strict=True)
        ),
    }


def _shortcuts(df: pd.DataFrame, seed: int) -> dict[str, dict[str, float]]:
    """How well do properties unrelated to faults predict a fault?

    0.5 means no signal. `separation` ignores direction: it is max(AUROC, 1 - AUROC).
    """
    fault = df["is_fault"].to_numpy()
    pos, neg = np.where(fault)[0], np.where(~fault)[0]
    out = {}
    for name in NUISANCES:
        x = df[name].to_numpy(dtype=float)
        # Resample faults and normals separately, so every replicate keeps the class sizes.
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(BOOTSTRAPS):
            idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            boot.append(auroc(x[idx], fault[idx]))
        point = auroc(x, fault)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        out[name] = {
            "auroc": round(point, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "separation": round(max(point, 1 - point), 4),
        }
    return out
