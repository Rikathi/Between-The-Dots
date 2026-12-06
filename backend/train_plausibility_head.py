from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plausibility import load_plausibility_backbone, preprocess_grayscale_batch


PROJECT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_DIR / "plausibility_resnet18.pt"
OUTPUT_PATH = PROJECT_DIR / "backend" / "models" / "plausibility_linear_head.npz"
REAL_CSV = PROJECT_DIR / "Trial_3" / "real_features.csv"
FAKE_CSV = PROJECT_DIR / "Trial_3" / "fake_features.csv"
REAL_IMAGE_DIR = PROJECT_DIR / "gridimages2_npy_test_real"
FAKE_IMAGE_DIR = PROJECT_DIR / "gridimages2_npy_output_fake"
BATCH_SIZE = 32


def load_slice(path: Path, slice_idx: int) -> np.ndarray:
    array = np.load(path, allow_pickle=False)
    if array.ndim == 3:
        return array[max(0, min(slice_idx, array.shape[0] - 1))]
    if array.ndim == 2:
        return array
    if array.ndim == 4:
        index = max(0, min(slice_idx, array.shape[0] - 1))
        return array[index, :, :, 0]
    raise ValueError(f"Unsupported image shape {array.shape} for {path.name}.")


def reference_rows() -> pd.DataFrame:
    real = pd.read_csv(REAL_CSV)[["volume_file", "slice_idx"]].copy()
    real["label"] = 1
    real["image_dir"] = str(REAL_IMAGE_DIR)
    fake = pd.read_csv(FAKE_CSV)[["volume_file", "slice_idx"]].copy()
    fake["label"] = 0
    fake["image_dir"] = str(FAKE_IMAGE_DIR)
    rows = pd.concat([real, fake], ignore_index=True)
    rows["group"] = rows["volume_file"].map(
        lambda value: os.path.basename(str(value)).removeprefix("mask_")
    )
    return rows


def extract_embeddings(rows: pd.DataFrame, device: torch.device) -> np.ndarray:
    model, image_size, feature_dimension = load_plausibility_backbone(
        CHECKPOINT_PATH, device
    )
    embeddings = []
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows.iloc[start : start + BATCH_SIZE]
        images = [
            load_slice(
                Path(row.image_dir) / os.path.basename(str(row.volume_file)),
                int(row.slice_idx),
            )
            for row in batch.itertuples(index=False)
        ]
        tensor = preprocess_grayscale_batch(images, image_size, device)
        with torch.inference_mode():
            features = model(tensor).detach().cpu().numpy().astype(np.float32)
        embeddings.append(features)
        print(f"Embedded {min(start + len(batch), len(rows))}/{len(rows)} images", flush=True)

    result = np.concatenate(embeddings, axis=0)
    if result.shape != (len(rows), feature_dimension):
        raise ValueError(f"Unexpected embedding shape: {result.shape}")
    return result


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = reference_rows()
    embeddings = extract_embeddings(rows, device)
    labels = rows["label"].to_numpy(dtype=np.int32)
    groups = rows["group"].to_numpy()

    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    )
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(
        estimator,
        embeddings,
        labels,
        groups=groups,
        cv=splitter,
        method="predict_proba",
    )[:, 1]
    cv_accuracy = accuracy_score(labels, probabilities >= 0.5)
    cv_roc_auc = roc_auc_score(labels, probabilities)

    estimator.fit(embeddings, labels)
    scaler = estimator.named_steps["standardscaler"]
    classifier = estimator.named_steps["logisticregression"]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        feature_mean=scaler.mean_.astype(np.float32),
        feature_scale=scaler.scale_.astype(np.float32),
        coefficients=classifier.coef_[0].astype(np.float32),
        intercept=np.float32(classifier.intercept_[0]),
        cv_accuracy=np.float32(cv_accuracy),
        cv_roc_auc=np.float32(cv_roc_auc),
        positive_class=np.array("real"),
        checkpoint=np.array(CHECKPOINT_PATH.name),
        samples=np.int32(len(labels)),
    )
    print(f"Saved {OUTPUT_PATH}")
    print(f"Grouped 5-fold accuracy: {cv_accuracy:.4f}")
    print(f"Grouped 5-fold ROC-AUC: {cv_roc_auc:.4f}")


if __name__ == "__main__":
    main()
