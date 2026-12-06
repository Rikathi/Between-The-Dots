from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from train_plausibility_pipeline import extract_embeddings, reference_rows


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "backend" / "models"
EMBEDDINGS_PATH = MODEL_DIR / "reference_resnet18_embeddings.npy"
SOURCES_PATH = MODEL_DIR / "reference_resnet18_sources.npy"
SIMILARITIES_PATH = MODEL_DIR / "reference_resnet18_top5_similarities.npy"
METADATA_PATH = MODEL_DIR / "plausibility_reference_index.json"


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = reference_rows()
    embeddings = extract_embeddings(rows, device)
    sources = rows["source"].to_numpy(dtype="<U4")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norms, 1e-12)
    similarities = normalized @ normalized.T
    np.fill_diagonal(similarities, -np.inf)
    top_k = 5
    closest = np.partition(similarities, similarities.shape[1] - top_k, axis=1)[:, -top_k:]
    reference_top_k = closest.mean(axis=1)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings.astype(np.float32))
    np.save(SOURCES_PATH, sources)
    np.save(SIMILARITIES_PATH, reference_top_k.astype(np.float32))

    metadata = {
        "method": "ResNet18 512-D top-5 cosine similarity",
        "preprocessing": [
            "0.5-99.5 percentile normalization",
            "resize 224x224",
            "grayscale to 3 channels",
            "ImageNet normalization",
        ],
        "reference_samples": int(len(rows)),
        "real_samples": int(np.sum(sources == "real")),
        "fake_samples": int(np.sum(sources == "fake")),
        "top_k": top_k,
        "reference_similarity_mean": float(reference_top_k.mean() * 100.0),
        "reference_similarity_median": float(np.median(reference_top_k) * 100.0),
        "anatomy_threshold_p01": float(np.percentile(reference_top_k, 1) * 100.0),
        "reference_similarity_p95": float(np.percentile(reference_top_k, 95) * 100.0),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
