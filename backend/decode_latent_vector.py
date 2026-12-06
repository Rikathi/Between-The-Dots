"""Safety projection helpers for decoding CT-VAE latent vectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_slice_levels(path: str | Path, expected_count: int) -> np.ndarray:
    """Load one integer axial slice level for every latent-bank row."""
    records = np.load(Path(path), allow_pickle=True)
    if records.ndim != 1 or len(records) != expected_count:
        raise ValueError(
            "Slice metadata must contain exactly one record per latent: "
            f"expected {expected_count}, got shape {records.shape}."
        )

    levels = np.empty(expected_count, dtype=np.int32)
    for index, record in enumerate(records):
        if isinstance(record, np.ndarray) and record.ndim == 0:
            record = record.item()

        if isinstance(record, dict):
            if "slice_idx" not in record:
                raise ValueError(f"Slice metadata record {index} has no slice_idx.")
            value = record["slice_idx"]
        elif isinstance(record, np.void) and record.dtype.names and "slice_idx" in record.dtype.names:
            value = record["slice_idx"]
        elif np.isscalar(record):
            value = record
        else:
            raise ValueError(f"Unsupported slice metadata record at index {index}: {record!r}")

        levels[index] = int(value)

    return levels


def _projection_neighbors(
    latent: np.ndarray,
    latent_bank: np.ndarray,
    slice_levels: np.ndarray,
    neighbors: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Find the closest level, then neighbors restricted to that level."""
    squared_distances = np.sum((latent_bank - latent[None, :]) ** 2, axis=1)
    closest_index = int(np.argmin(squared_distances))
    closest_level = int(slice_levels[closest_index])

    same_level_indices = np.flatnonzero(slice_levels == closest_level)
    if same_level_indices.size == 0:
        raise ValueError(f"No latent vectors are available at slice level {closest_level}.")

    count = min(neighbors, same_level_indices.size)
    same_level_distances = squared_distances[same_level_indices]
    order = np.argsort(same_level_distances, kind="stable")[:count]
    selected_indices = same_level_indices[order]

    # Squared inverse-distance weighting: w_i is proportional to 1 / d_i^2.
    # squared_distances already contains d_i^2.
    weights = 1.0 / np.maximum(squared_distances[selected_indices], 1e-12)
    weights = weights / weights.sum()
    return closest_level, selected_indices, weights.astype(np.float32)


def pull_toward_real_latents(
    latents: np.ndarray,
    latent_bank: np.ndarray,
    neighbors: int,
    blend: float,
    slice_levels: np.ndarray,
) -> np.ndarray:
    """Project vectors toward same-level real CT latents before decoding."""
    vectors = np.asarray(latents, dtype=np.float32)
    bank = np.asarray(latent_bank, dtype=np.float32)
    levels = np.asarray(slice_levels)

    if vectors.ndim == 1:
        vectors = vectors[None, :]
    if vectors.ndim != 2 or bank.ndim != 2:
        raise ValueError("Latents and latent_bank must both have shape (N, D).")
    if vectors.shape[1] != bank.shape[1]:
        raise ValueError(
            f"Latent dimension mismatch: vectors have {vectors.shape[1]}, "
            f"bank has {bank.shape[1]}."
        )
    if len(bank) == 0 or len(levels) != len(bank):
        raise ValueError("slice_levels must contain one value per non-empty bank row.")
    if neighbors < 1:
        raise ValueError("neighbors must be at least 1.")
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be between 0 and 1.")
    if not np.isfinite(vectors).all() or not np.isfinite(bank).all():
        raise ValueError("Latent vectors must contain only finite values.")

    outputs = []
    for latent in vectors:
        _, indices, weights = _projection_neighbors(
            latent, bank, levels, neighbors
        )
        manifold_vector = np.sum(bank[indices] * weights[:, None], axis=0)
        outputs.append((1.0 - blend) * latent + blend * manifold_vector)

    return np.asarray(outputs, dtype=np.float32)

