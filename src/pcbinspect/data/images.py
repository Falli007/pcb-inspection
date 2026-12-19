"""Image measurements used by the audit and the splitter."""

import hashlib
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

THUMB = 64  # enough to see the layout of the board, cheap enough to compare every pair
DETAIL = (256, 192)  # width, height: enough to see cloth weave and solder texture


@dataclass(frozen=True)
class Measured:
    """Everything the audit needs from one image, so each file is decoded once."""

    image: str
    error: str | None
    width: int = 0
    height: int = 0
    sha256: str = ""
    pixel_sha256: str = ""
    n_bytes: int = 0
    brightness: float = 0.0  # background strip, not the board
    colour_cast: float = 0.0  # background red minus blue
    texture: float = 0.0  # background high-frequency energy, a proxy for focus and noise
    thumb: np.ndarray | None = None
    detail: np.ndarray | None = None


def unit(x: np.ndarray) -> np.ndarray:
    """Centre and scale to unit norm, so a dot product is a correlation."""
    x = x.astype(np.float32).ravel()
    x = x - x.mean()
    return x / max(float(np.linalg.norm(x)), 1e-8)


def high_pass(gray: np.ndarray) -> np.ndarray:
    """Keep fine texture and remove layout, which every photo of one board type shares."""
    return gray - gaussian_filter(gray, 3)


def measure(root: Path, rel: str) -> Measured:
    """Fully decode one image. Failures are returned, not raised, so the audit can list them."""
    try:
        raw = (root / rel).read_bytes()
        with Image.open(root / rel) as im:
            rgb = im.convert("RGB")
    except (OSError, SyntaxError, ValueError) as exc:
        return Measured(rel, f"{type(exc).__name__}: {exc}")
    # Measure lighting on the cloth, so that a fault on the board cannot affect it.
    full = np.asarray(rgb)
    strip = full[: full.shape[0] // 8].astype(np.float32)  # no board reaches the top eighth
    gray = np.asarray(rgb.convert("L").resize(DETAIL, Image.Resampling.BOX), dtype=np.float32)
    return Measured(
        image=rel,
        error=None,
        width=rgb.width,
        height=rgb.height,
        sha256=hashlib.sha256(raw).hexdigest(),
        pixel_sha256=hashlib.sha256(full.tobytes()).hexdigest(),
        n_bytes=len(raw),
        brightness=float(strip.mean()),
        colour_cast=float(strip[..., 0].mean() - strip[..., 2].mean()),
        texture=float(high_pass(strip.mean(-1)).std()),
        thumb=np.asarray(rgb.resize((THUMB, THUMB), Image.Resampling.BOX), dtype=np.float32),
        detail=high_pass(gray),
    )


def measure_all(root: Path, images: Iterable[str], workers: int = 4) -> list[Measured]:
    """Measure many images in parallel, keeping their order."""
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(partial(measure, root), images, chunksize=8))


def orientation(thumbs: np.ndarray, rounds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Split photos into two groups that differ by a 180 degree turn, without using labels.

    Returns a boolean "turned" flag, where False is the more common way up, and a margin:
    how much better the chosen way up matches the template. Margins near 0 are uncertain.
    """
    up = np.stack([unit(t) for t in thumbs])
    down = np.stack([unit(t[::-1, ::-1]) for t in thumbs])
    # Start from any photo, then alternate: turn each photo to match the template, and
    # rebuild the template as the mean of the turned photos. This is two-cluster k-means
    # where the clusters are tied together by the 180 degree turn.
    template = up[0]
    score = np.zeros(len(up))
    for _ in range(rounds):
        score = up @ template - down @ template
        template = unit(np.where((score < 0)[:, None], down, up).mean(0))
    # The first photo decided which way counts as up, so make the common way the default.
    turned = score < 0
    if turned.mean() > 0.5:
        turned = ~turned
    return turned, np.abs(score)


def near_duplicate_pairs(
    thumbs: np.ndarray, details: np.ndarray, neighbours: int = 20, max_shift: float = 0.1
) -> list[tuple[int, int, float]]:
    """Score likely duplicates by matching fine texture, allowing a small shift.

    Layout similarity alone leaves a thin margin: a fixed camera makes every photo look alike.
    Thumbnails therefore only shortlist candidates. The score is the peak correlation of the
    high-passed images, so it responds to the same cloth fibres and reflections.
    Each pair is also tried with one image turned by 180 degrees.
    """
    up = np.stack([unit(t) for t in thumbs])
    down = np.stack([unit(t[::-1, ::-1]) for t in thumbs])
    # Step 1: shortlist the most similar layouts for each photo. Checking every pair in
    # detail would mean about 600,000 comparisons per board type.
    k = min(neighbours, len(up) - 1)
    candidates: set[tuple[int, int, bool]] = set()
    for turned, other in ((False, up), (True, down)):
        sim = up @ other.T
        np.fill_diagonal(sim, -np.inf)  # a photo is not its own duplicate
        for i, row in enumerate(np.argpartition(-sim, k - 1, axis=1)[:, :k]):
            candidates.update((min(i, int(j)), max(i, int(j)), turned) for j in row)

    # Step 2: compare fine texture. Multiplying spectra gives the correlation at every
    # possible shift at once, so a nudged camera still produces a sharp peak.
    h, w = details.shape[1:]
    norm = np.stack([unit(d).reshape(h, w) for d in details])
    spectra = np.fft.rfft2(norm).astype(np.complex64)
    turned_spectra = np.fft.rfft2(norm[:, ::-1, ::-1]).astype(np.complex64)
    dy, dx = max(1, int(h * max_shift)), max(1, int(w * max_shift))
    best: dict[tuple[int, int], float] = {}
    for i, j, turned in sorted(candidates):
        other = turned_spectra[j] if turned else spectra[j]
        corr = np.fft.irfft2(spectra[i] * np.conj(other), s=(h, w))
        # Negative shifts wrap round to the far edge. Roll them back, then keep small shifts.
        window = np.roll(corr, (dy, dx), axis=(0, 1))[: 2 * dy + 1, : 2 * dx + 1]
        best[i, j] = max(best.get((i, j), -1.0), float(window.max()))
    return [(i, j, s) for (i, j), s in best.items()]


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Rank-based AUROC with ties counted as half."""
    from scipy.stats import rankdata

    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan")
    # Equivalent to the chance that a random fault scores above a random normal.
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
