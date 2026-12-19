# Circuit board visual inspection

A system that looks at a photo of a circuit board and returns PASS, FAIL or REVIEW, with a heatmap of
the suspected fault.

> **Status: in progress.** The data pipeline is finished for the first board type. No model has been
> trained yet, so there are no accuracy figures. [PROGRESS.md](PROGRESS.md) lists what is left.

## The problem

Factories produce plenty of good boards and very few faulty ones, so the approach is to learn what
normal looks like and flag what does not fit. Missing a fault costs far more than rechecking a good
board, so decisions will be based on cost rather than accuracy, and uncertain boards go to a person.

## What the data showed

The first board type, pcb1, has 1,004 normal and 100 faulty photos. None are corrupt.

**The photos give the answer away.** In pcb1, 95% of faulty boards are photographed one way up, against
21% of normal ones. Orientation alone separates them with an AUROC of 0.87, without looking at any
fault. Background lighting does something similar for the other board types.

![Separation achieved by orientation and background lighting alone, for each board type](docs/shortcuts.png)

A model could score well by learning this instead of learning faults. To guard against it, boards will
be turned the same way up, and results will also be reported among boards facing the same way.

| pcb1 split | Normal | Faulty | Used for |
|---|---|---|---|
| Train | 602 | 0 | Learning what normal looks like |
| Validation | 201 | 42 | Choosing models and thresholds |
| Test | 201 | 58 | Final evaluation only |

Near-duplicate photos are always kept in the same split. VisA does not identify individual boards, so
the same board photographed twice could still appear in two splits.

These splits are custom, so **results will not be directly comparable with published VisA benchmarks**.

Numbers above come from [reports/](reports), which the commands below regenerate.

## Development and production code

| | Where | Purpose |
|---|---|---|
| Development | [notebooks/01_data_and_splits.ipynb](notebooks/01_data_and_splits.ipynb) | Trying ideas, with plots and reasoning. Readable on GitHub |
| Production | [src/pcbinspect/](src/pcbinspect) | Typed, commented and tested modules, run from the command line |

Nothing in production depends on a notebook.

```
src/pcbinspect/
  cli.py              commands
  config.py           paths and settings
  data/download.py    resumable, verified download and safe unpacking
  data/index.py       reads the dataset's labels
  data/images.py      image measurements, orientation, near-duplicates
  data/audit.py       data quality and shortcut report
  data/splits.py      leak-free splits
configs/              settings
splits/               saved split files
reports/              saved results
tests/                run on a small synthetic dataset
```

[DECISIONS.md](DECISIONS.md) records why things were done this way.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 3 GB of disk.

```sh
git clone https://github.com/Falli007/pcb-inspection.git
cd pcb-inspection
uv sync
uv run pytest                # works without the dataset
uv run pcbinspect download   # 1.9 GB, safe to interrupt and rerun
uv run pcbinspect prepare    # audits pcb1 and writes its splits
```

To open the notebook:

```sh
uv run --group notebook jupyter lab notebooks/01_data_and_splits.ipynb
```

## Credit

VisA dataset by Amazon, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zou, Y., Jeong, J., Pemula, L., Zhang, D.
and Dabeer, O. (2022), *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and
Segmentation*, [arXiv:2207.14315](https://arxiv.org/abs/2207.14315).
Source: [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff). The dataset is not
stored in this repository. The notebook shows a few photos from it, resized.
