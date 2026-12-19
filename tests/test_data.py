from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pcbinspect import config
from pcbinspect.data.audit import Audit, audit_board
from pcbinspect.data.images import auroc
from pcbinspect.data.index import load_index
from pcbinspect.data.splits import assign_splits, check_splits, group_ids

NORMAL = {"train": 0.6, "val": 0.2, "test": 0.2}
FAULT = {"val": 0.4, "test": 0.6}


@pytest.fixture(scope="session")
def audit(visa: Path) -> Audit:
    return audit_board(visa, "toy", threshold=0.8, seed=0)


@pytest.fixture
def table(audit: Audit) -> pd.DataFrame:
    df = audit.table.copy()
    df["split"] = assign_splits(df, NORMAL, FAULT, seed=1)
    return df


def test_index_reads_multiple_fault_types(visa: Path) -> None:
    df = load_index(visa, "toy")
    assert df["is_fault"].sum() == 20
    assert df["stratum"].value_counts().to_dict() == {
        "normal": 40, "melt": 10, "scratch": 8, "mixed": 2,
    }  # fmt: skip
    assert "melt|scratch" in set(df["fault_types"])


def test_audit_finds_shifted_and_turned_duplicates_only(audit: Audit) -> None:
    dup = audit.table.groupby("group").filter(lambda g: len(g) > 1)
    assert [Path(p).stem for p in dup["image"]] == ["0000", "0001", "0002"]


def test_audit_recovers_which_way_up(audit: Audit) -> None:
    names = audit.table.loc[audit.table["turned"], "image"].map(lambda p: int(Path(p).stem))
    assert sorted(names) == [2, *range(30, 40)]


def test_audit_lists_corrupt_images_and_stray_files(visa: Path, tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(visa, root)
    broken = root / "toy/Data/Images/Normal/0005.JPG"
    broken.write_bytes(broken.read_bytes()[:500])
    (root / "toy/Data/Images/Normal/extra.JPG").write_bytes(b"x")
    result = audit_board(root, "toy", threshold=0.8, seed=0)
    assert list(result.report["corrupt"]) == ["toy/Data/Images/Normal/0005.JPG"]
    assert result.report["files"]["on_disk_but_unlisted"] == ["toy/Data/Images/Normal/extra.JPG"]
    assert len(result.table) == 59


def test_groups_are_transitive() -> None:
    assert group_ids(5, [(3, 4), (0, 3)]).tolist() == [0, 1, 2, 0, 0]


def test_splits_follow_the_rules(table: pd.DataFrame) -> None:
    check_splits(table)
    normal = table[~table["is_fault"]]
    assert normal["split"].value_counts().to_dict() == pytest.approx(
        {"train": 24, "val": 8, "test": 8}, abs=2
    )
    fault = table[table["is_fault"]]
    assert set(fault["split"]) == {"val", "test"}
    for _, part in fault.groupby("stratum"):
        assert set(part["split"]) == {"val", "test"}
    assert (normal[normal["turned"]].groupby("split").size() > 0).sum() == 3


def test_splits_depend_only_on_the_seed(audit: Audit) -> None:
    a = assign_splits(audit.table, NORMAL, FAULT, seed=1)
    assert a.equals(assign_splits(audit.table, NORMAL, FAULT, seed=1))
    assert not a.equals(assign_splits(audit.table, NORMAL, FAULT, seed=2))


def test_training_on_faults_is_refused(audit: Audit) -> None:
    with pytest.raises(ValueError, match="never"):
        assign_splits(audit.table, NORMAL, {"train": 0.1, "test": 0.9}, seed=1)


def test_check_catches_a_leak(table: pd.DataFrame) -> None:
    trio = table.index[table["group"].duplicated(keep=False)]
    table.loc[trio[0], "split"] = "val"
    table.loc[trio[1], "split"] = "test"
    with pytest.raises(ValueError, match="group"):
        check_splits(table)


def test_normal_duplicate_of_a_fault_stays_out_of_training() -> None:
    df = pd.DataFrame(
        {
            "is_fault": [True, False, *[False] * 10],
            "stratum": ["melt", *["normal"] * 11],
            "turned": False,
            "group": [0, 0, *range(1, 11)],
        }
    )
    for seed in range(20):
        assert assign_splits(df, NORMAL, FAULT, seed)[:2].nunique() == 1
        assert assign_splits(df, NORMAL, FAULT, seed)[1] != "train"


def test_auroc_handles_ties_and_direction() -> None:
    y = np.array([False, False, True, True])
    assert auroc(np.array([0, 1, 2, 3]), y) == 1
    assert auroc(np.array([3, 2, 1, 0]), y) == 0
    assert auroc(np.zeros(4), y) == 0.5


SPLIT_FILES = sorted(config.SPLITS.glob("*.csv"))


@pytest.mark.parametrize("path", SPLIT_FILES, ids=lambda p: p.stem)
def test_committed_split_files_obey_the_rules(path: Path) -> None:
    check_splits(pd.read_csv(path, keep_default_na=False))


@pytest.mark.skipif(not config.VISA.exists(), reason="needs the real dataset")
@pytest.mark.parametrize("path", SPLIT_FILES, ids=lambda p: p.stem)
def test_no_near_duplicates_across_real_splits(path: Path) -> None:
    """Searches the images again instead of trusting the group column in the file."""
    from pcbinspect.data.images import measure_all, near_duplicate_pairs

    df = pd.read_csv(path, keep_default_na=False)
    measured = measure_all(config.VISA, df["image"])
    assert [m.sha256 for m in measured] == df["sha256"].tolist()
    pairs = near_duplicate_pairs(
        np.stack([m.thumb for m in measured]), np.stack([m.detail for m in measured])
    )
    limit = config.load_config("data")["near_duplicates"]["threshold"]
    close = [(i, j) for i, j, s in pairs if s >= limit]
    assert all(df["split"][i] == df["split"][j] for i, j in close)
