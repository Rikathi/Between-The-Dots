from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from plausibility import load_plausibility_backbone, preprocess_grayscale_batch


PROJECT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_DIR / "plausibility_resnet18.pt"
MODEL_DIR = PROJECT_DIR / "backend" / "models"
SCALER_PATH = MODEL_DIR / "plausibility_scaler.joblib"
PCA_PATH = MODEL_DIR / "plausibility_pca.joblib"
ISOLATION_FOREST_PATH = MODEL_DIR / "plausibility_isolation_forest.joblib"
REFERENCE_SCORES_PATH = MODEL_DIR / "reference_plausibility_scores.npy"
METADATA_PATH = MODEL_DIR / "plausibility_pipeline.json"

REAL_CSV = PROJECT_DIR / "Trial_3" / "real_features.csv"
FAKE_CSV = PROJECT_DIR / "Trial_3" / "fake_features.csv"
REAL_IMAGE_DIR = PROJECT_DIR / "gridimages2_npy_test_real"
FAKE_IMAGE_DIR = PROJECT_DIR / "gridimages2_npy_output_fake"

BATCH_SIZE = 32
PCA_VARIANCE = 0.95
ISOLATION_TREES = 500
RANDOM_STATE = 42


def load_slice(path: Path, slice_idx: int) -> np.ndarray:
    array = np.load(path, allow_pickle=False)
    if array.ndim == 2:
        return array
    if array.ndim == 3:
        index = max(0, min(slice_idx, array.shape[0] - 1))
        return array[index]
    if array.ndim == 4:
        index = max(0, min(slice_idx, array.shape[0] - 1))
        return array[index, :, :, 0]
    raise ValueError(f"Unsupported image shape {array.shape} for {path.name}.")


def reference_rows() -> pd.DataFrame:
    real = pd.read_csv(REAL_CSV)[["volume_file", "slice_idx"]].copy()
    real["source"] = "real"
    real["image_dir"] = str(REAL_IMAGE_DIR)
    fake = pd.read_csv(FAKE_CSV)[["volume_file", "slice_idx"]].copy()
    fake["source"] = "fake"
    fake["image_dir"] = str(FAKE_IMAGE_DIR)
    return pd.concat([real, fake], ignore_index=True)


def extract_embeddings(rows: pd.DataFrame, device: torch.device) -> np.ndarray:
    model, image_size, feature_dimension = load_plausibility_backbone(
        CHECKPOINT_PATH, device
    )
    batches: list[np.ndarray] = []
    for start in range(0, len(rows), BATCH_SIZE):
        batch_rows = rows.iloc[start : start + BATCH_SIZE]
        images = [
            load_slice(
                Path(row.image_dir) / os.path.basename(str(row.volume_file)),
                int(row.slice_idx),
            )
            for row in batch_rows.itertuples(index=False)
        ]
        tensor = preprocess_grayscale_batch(images, image_size, device)
        with torch.inference_mode():
            embeddings = model(tensor).detach().cpu().numpy().astype(np.float32)
        batches.append(embeddings)
        print(f"Embedded {min(start + BATCH_SIZE, len(rows))}/{len(rows)} images", flush=True)

    result = np.concatenate(batches, axis=0)
    if result.shape != (len(rows), feature_dimension):
        raise ValueError(f"Unexpected embedding shape: {result.shape}")
    return result


def percentile_values(raw_scores: np.ndarray, reference_scores: np.ndarray) -> np.ndarray:
    sorted_reference = np.sort(reference_scores)
    return (
        np.searchsorted(sorted_reference, raw_scores, side="right")
        / sorted_reference.size
        * 100.0
    )


def source_summary(values: np.ndarray, source: np.ndarray, name: str) -> dict:
    selected = values[source == name]
    return {
        "samples": int(selected.size),
        "mean_percentile": float(np.mean(selected)),
        "median_percentile": float(np.median(selected)),
    }


def main() -> None:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = reference_rows()
    embeddings = extract_embeddings(rows, device)

    scaler = StandardScaler()
    standardized = scaler.fit_transform(embeddings)
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=RANDOM_STATE)
    projected = pca.fit_transform(standardized)
    isolation_forest = IsolationForest(
        n_estimators=ISOLATION_TREES,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    isolation_forest.fit(projected)
    raw_scores = isolation_forest.decision_function(projected).astype(np.float64)
    percentiles = percentile_values(raw_scores, raw_scores)
    source = rows["source"].to_numpy()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(pca, PCA_PATH)
    joblib.dump(isolation_forest, ISOLATION_FOREST_PATH)
    np.save(REFERENCE_SCORES_PATH, np.sort(raw_scores))

    metadata = {
        "pipeline": [
            "0.5-99.5 percentile normalization",
            "resize 224x224",
            "grayscale to 3 channels",
            "ImageNet normalization",
            "ResNet18 512-D",
            "StandardScaler",
            "PCA",
            "IsolationForest decision_function",
            "reference-score percentile",
        ],
        "reference_samples": int(len(rows)),
        "pca_components": int(pca.n_components_),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "isolation_trees": ISOLATION_TREES,
        "real": source_summary(percentiles, source, "real"),
        "fake": source_summary(percentiles, source, "fake"),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
