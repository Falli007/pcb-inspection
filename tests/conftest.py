"""A tiny synthetic dataset in the VisA layout, so tests never need the real download."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SIZE = (160, 120)
N_NORMAL = 40
FAULTS = ["melt"] * 10 + ["scratch"] * 8 + ["melt,scratch"] * 2


def draw_board(rng: np.random.Generator, turned: bool = False) -> np.ndarray:
    """A blue board with pins on one edge, on cloth with texture unique to this photo."""
    w, h = SIZE
    img = rng.normal(110, 12, (h, w, 3))
    dy, dx = rng.integers(-3, 4, 2)
    img[35 + dy : 90 + dy, 30 + dx : 130 + dx] = (20, 90, 170)
    img[20 + dy : 35 + dy, 45 + dx : 95 + dx : 10] = 220
    img[50 + dy : 75 + dy, 40 + dx : 65 + dx] = 200
    img += rng.normal(0, 4, img.shape)
    if turned:
        img = img[::-1, ::-1]
    return np.clip(img, 0, 255).astype(np.uint8)


def save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, quality=95)


@pytest.fixture(scope="session")
def visa(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """40 normals (10 turned) and 20 faults. Normals 0, 1 and 2 are the same shot."""
    root = tmp_path_factory.mktemp("visa")
    rng = np.random.default_rng(0)
    rows = ["image,label,mask"]
    first = draw_board(rng)
    for i in range(N_NORMAL):
        rel = f"toy/Data/Images/Normal/{i:04d}.JPG"
        if i == 1:
            img = np.roll(first, (2, 3), axis=(0, 1))  # camera nudged slightly
        elif i == 2:
            img = first[::-1, ::-1]  # same shot, turned round
        else:
            img = first if i == 0 else draw_board(rng, turned=i >= 30)
        save(root / rel, img)
        rows.append(f"{rel},normal,")
    for i, label in enumerate(FAULTS):
        rel, mask_rel = (
            f"toy/Data/Images/Anomaly/{i:03d}.JPG",
            f"toy/Data/Masks/Anomaly/{i:03d}.png",
        )
        img, mask = draw_board(rng), np.zeros(SIZE[::-1], np.uint8)
        img[60:70, 90:105] = 255
        mask[60:70, 90:105] = 1 if label.startswith("melt") else 2
        save(root / rel, img)
        (root / mask_rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(root / mask_rel)
        rows.append(f'{rel},"{label}",{mask_rel}')
    (root / "toy/image_anno.csv").write_text("\n".join(rows) + "\n")
    return root
