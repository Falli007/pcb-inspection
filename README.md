# Circuit board visual inspection

Given a photo of a circuit board, this project will return PASS, FAIL or REVIEW and a heatmap of the
suspected fault. It is in progress: the data pipeline is finished and no model has been trained yet.
See [PROGRESS.md](PROGRESS.md) for status and [DECISIONS.md](DECISIONS.md) for the reasoning.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 3 GB of disk.

```sh
uv sync
uv run pcbinspect download   # 1.9 GB, safe to interrupt and rerun
uv run pcbinspect prepare    # audits pcb1 and writes its splits
uv run pytest                # works without the download too
```

## Data

The splits are in `splits/` and the audit is in `reports/`.

The test split is custom: training uses normal boards only, and some faulty boards are held back to
choose thresholds. **Results are therefore not directly comparable with published VisA benchmarks.**

One finding matters for reading any result. In pcb1 most normal boards are photographed the other
way up from the faulty ones, so a model could appear accurate by noticing orientation alone.
DECISIONS.md explains how this is handled.

## Credit

VisA dataset by Amazon, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zou, Y., Jeong, J., Pemula, L., Zhang, D.
and Dabeer, O. (2022), *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and
Segmentation*, [arXiv:2207.14315](https://arxiv.org/abs/2207.14315).
Source: [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff). The images are not
redistributed here.
