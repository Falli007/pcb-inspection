"""Read the VisA folder layout into a table.

Layout on disk, confirmed by inspection rather than taken from the docs:

    <object>/image_anno.csv            columns: image,label,mask (paths relative to the root)
    <object>/Data/Images/Normal/*.JPG
    <object>/Data/Images/Anomaly/*.JPG
    <object>/Data/Masks/Anomaly/*.png  one value per fault type, 0 is background

`label` is "normal" or a comma-separated list of fault types, so one board can have several.
"""

from pathlib import Path

import pandas as pd

MIXED = "mixed"


def load_index(root: Path, board: str) -> pd.DataFrame:
    """Return one row per image: image, mask, fault_types, is_fault, stratum."""
    csv_path = root / board / "image_anno.csv"
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = {"image", "label", "mask"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} lacks columns {sorted(missing)}")

    types = df["label"].map(lambda s: tuple(sorted(t.strip() for t in s.split(",") if t.strip())))
    if (types.map(len) == 0).any():
        raise ValueError(f"{csv_path} has rows with no label")
    is_fault = types.map(lambda t: t != ("normal",))
    if types[is_fault].map(lambda t: "normal" in t).any():
        raise ValueError(f"{csv_path} labels an image both normal and faulty")

    return pd.DataFrame(
        {
            "image": df["image"],
            "mask": df["mask"],
            "fault_types": types.map(lambda t: "" if t == ("normal",) else "|".join(t)),
            "is_fault": is_fault,
            "stratum": types.map(lambda t: t[0] if len(t) == 1 else MIXED),
        }
    )


def unlisted_files(root: Path, board: str, index: pd.DataFrame) -> dict[str, list[str]]:
    """Compare the annotation CSV with the files actually on disk."""
    listed = set(index["image"]) | {m for m in index["mask"] if m}
    data = root / board / "Data"
    on_disk = {
        p.relative_to(root).as_posix()
        for p in data.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    }
    return {
        "listed_but_missing": sorted(listed - on_disk),
        "on_disk_but_unlisted": sorted(on_disk - listed),
    }
