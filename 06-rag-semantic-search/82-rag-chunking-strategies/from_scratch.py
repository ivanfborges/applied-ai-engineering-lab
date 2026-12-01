"""Educational window arithmetic and adjacent-vector boundary detection."""

from __future__ import annotations

import json
import math

import numpy as np


def integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def window_ranges(length: int, size: int, overlap: int = 0) -> list[tuple[int, int]]:
    """Return half-open windows, stopping as soon as the source is covered."""
    integer(length, "length")
    integer(size, "size", 1)
    integer(overlap, "overlap")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    result = []
    start = 0
    while start < length:
        end = min(start + size, length)
        result.append((start, end))
        if end == length:
            break
        start += size - overlap
    return result


def adjacent_distances(vectors: np.ndarray) -> np.ndarray:
    """Cosine distance; a pair involving a zero vector has distance one."""
    values = np.asarray(vectors, dtype=float)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("vectors must be a nonempty finite two-dimensional matrix")
    # Scale rows first so large, finite inputs do not overflow during normalization.
    scale = np.max(np.abs(values), axis=1, keepdims=True)
    scaled = np.divide(values, scale, out=np.zeros_like(values), where=scale != 0)
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    unit = np.divide(scaled, norms, out=np.zeros_like(values), where=norms != 0)
    similarities = np.sum(unit[:-1] * unit[1:], axis=1)
    return 1.0 - np.clip(similarities, -1.0, 1.0)


def boundary_ranges(
    vectors: np.ndarray, threshold: float = 0.7,
    min_units: int = 1, max_units: int = 3,
) -> list[tuple[int, int]]:
    """Group consecutive units; threshold is strict and the final group may be short."""
    integer(min_units, "min_units", 1)
    integer(max_units, "max_units", 1)
    if min_units > max_units:
        raise ValueError("min_units must not exceed max_units")
    if isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 <= threshold <= 2:
        raise ValueError("threshold must be finite and in [0, 2]")
    distances = adjacent_distances(vectors)
    result = []
    start = 0
    for end, distance in enumerate(distances, start=1):
        count = end - start
        if count >= max_units or (count >= min_units and distance > threshold):
            result.append((start, end))
            start = end
    result.append((start, len(distances) + 1))
    return result


def main() -> None:
    # Authored vectors isolate mechanics; they are not measured sentence embeddings.
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1]], dtype=float)
    windows = window_ranges(1600, 400, 100)
    print(json.dumps({
        "label": "synthetic arithmetic and authored-vector demonstration",
        "windows": windows,
        "indexed_units": sum(end - start for start, end in windows),
        "adjacent_distances": adjacent_distances(vectors).tolist(),
        "boundary_ranges": boundary_ranges(vectors, 0.7, 1, 3),
    }, indent=2))


if __name__ == "__main__":
    main()
