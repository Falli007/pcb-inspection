"""Command line entry point."""

import argparse
import json
from pathlib import Path

import pandas as pd

from pcbinspect import config
from pcbinspect.data.audit import audit_board
from pcbinspect.data.download import download, unpack
from pcbinspect.data.splits import SPLIT_NAMES, assign_splits, check_splits

SPLIT_COLUMNS = [
    "image", "mask", "split", "is_fault", "stratum", "fault_types", "turned", "group",
    "sha256", "pixel_sha256",
]  # fmt: skip


def run_download() -> None:
    """Fetch the archive, prove it is intact and unpack the circuit boards."""
    cfg = config.load_config("data")["dataset"]
    archive = download(
        cfg["url"], config.ARCHIVE, cfg["size_bytes"], cfg["etag"], cfg["etag_part_bytes"]
    )
    n = unpack(archive, config.VISA, cfg["unpack"])
    print(f"Verified {archive.name}; {n} files in {config.VISA}")


def run_prepare(boards: list[str]) -> None:
    """Audit each board, then write its split file and summary."""
    cfg = config.load_config("data")
    shares = cfg["splits"]
    for board in boards:
        audit = audit_board(config.VISA, board, cfg["near_duplicates"]["threshold"], shares["seed"])
        _write_json(config.REPORTS / f"audit_{board}.json", audit.report)

        df = audit.table
        df["split"] = assign_splits(df, shares["normal"], shares["fault"], shares["seed"])
        check_splits(df)  # refuse to write a split file that breaks the rules
        config.SPLITS.mkdir(exist_ok=True)
        df[SPLIT_COLUMNS].to_csv(config.SPLITS / f"{board}.csv", index=False)
        summary = summarise(df)
        _write_json(config.REPORTS / f"splits_{board}.json", summary)
        print(board, json.dumps(summary))


def summarise(df: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Count images per split, including how many are photographed the less common way up."""
    out: dict[str, dict[str, object]] = {}
    for name in SPLIT_NAMES:
        part = df[df["split"] == name]
        normal, fault = part[~part["is_fault"]], part[part["is_fault"]]
        out[name] = {
            "normal": len(normal),
            "normal_turned": int(normal["turned"].sum()),
            "fault": len(fault),
            "fault_turned": int(fault["turned"].sum()),
            "fault_strata": {k: int(v) for k, v in sorted(fault["stratum"].value_counts().items())},
        }
    return out


def _write_json(path: Path, obj: object) -> None:
    """Write indented JSON, so that changes to results are readable in a git diff."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="pcbinspect", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch, verify and unpack the dataset (about 1.9 GB)")
    prepare = sub.add_parser("prepare", help="audit the images and write the split files")
    prepare.add_argument("boards", nargs="*", default=["pcb1"])
    args = parser.parse_args()
    if args.command == "download":
        run_download()
    else:
        run_prepare(args.boards)


if __name__ == "__main__":
    main()
