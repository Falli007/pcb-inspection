"""Leak-free train, validation and test splits.

Photos that are near-duplicates form a group, and a group is never divided. Training only
ever receives groups made up entirely of normal boards.
"""

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

SPLIT_NAMES = ("train", "val", "test")


def group_ids(n: int, pairs: Iterable[tuple[int, int]]) -> np.ndarray:
    """Connected components: if A matches B and B matches C, all three stay together."""
    parent = list(range(n))  # union-find: every image starts as its own group

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]  # shorten the path for next time
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def assign_splits(
    df: pd.DataFrame,
    normal: Mapping[str, float],
    fault: Mapping[str, float],
    seed: int,
) -> pd.Series:
    """Choose a split per row, stratified by fault type and, for normals, by way up.

    `df` needs the columns is_fault, stratum, turned and group.
    """
    for name, shares in (("normal", normal), ("fault", fault)):
        if set(shares) - set(SPLIT_NAMES) or abs(sum(shares.values()) - 1) > 1e-9:
            raise ValueError(f"{name} shares must use {SPLIT_NAMES} and sum to 1: {dict(shares)}")
    if fault.get("train", 0):
        raise ValueError("Faulty boards must never be used for training")

    # Sort groups, not images, into strata. One faulty photo makes the whole group faulty,
    # which keeps its normal-looking duplicates out of training.
    strata: dict[str, list[int]] = {}
    sizes = df.groupby("group").size()
    for group, rows in df.groupby("group"):
        faulty = rows[rows["is_fault"]]
        if len(faulty):
            key = f"fault:{faulty['stratum'].iloc[0]}"
        else:
            key = f"normal:{'turned' if rows['turned'].iloc[0] else 'usual'}"
        strata.setdefault(key, []).append(int(group))

    rng = np.random.default_rng(seed)
    chosen: dict[int, str] = {}
    for key in sorted(strata):
        shares = fault if key.startswith("fault:") else normal
        groups = list(rng.permutation(sorted(strata[key])))
        groups.sort(key=lambda g: -sizes[g])  # stable, so big groups first, then shuffled order
        total = sum(sizes[g] for g in groups)
        need = {s: shares[s] * total for s in SPLIT_NAMES if shares.get(s)}
        # Give each group to whichever split is furthest below its share.
        for g in groups:
            target = max(need, key=lambda s: need[s] / (shares[s] * total))
            chosen[g] = target
            need[target] -= sizes[g]
    return df["group"].map(chosen).rename("split")


def check_splits(df: pd.DataFrame) -> None:
    """Raise if any rule the project depends on is broken."""
    if df["image"].duplicated().any():
        raise ValueError("An image is listed more than once")
    if not df["split"].isin(SPLIT_NAMES).all():
        raise ValueError("An image has no valid split")
    if df.loc[df["split"] == "train", "is_fault"].any():
        raise ValueError("A faulty board is in the training split")
    # A group is the near-duplicate check. The hashes catch exact copies independently.
    for column in ("group", "sha256", "pixel_sha256"):
        if (df.groupby(column)["split"].nunique() > 1).any():
            raise ValueError(f"Images sharing a {column} are in different splits")
