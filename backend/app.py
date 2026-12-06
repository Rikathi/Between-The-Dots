from __future__ import annotations

import base64
import io
import os
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import umap
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from decode_latent_vector import load_slice_levels, pull_toward_real_latents
from plausibility import PlausibilityScorer
from animal_workspace import register_animal_routes
from face_workspace import register_face_routes


ROOT_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_DIR / "frontend"

REAL_CSV = PROJECT_DIR / "Trial_3" / "real_features.csv"
FAKE_CSV = PROJECT_DIR / "Trial_3" / "fake_features.csv"
# REAL_IMAGE_DIR = ROOT_DIR / "gridimages2_npy_test_real"
REAL_IMAGE_DIR = Path(r"D:\KLAUS\Final project Code\gridimages2_npy_test_real")
# FAKE_IMAGE_DIR = ROOT_DIR / "gridimages2_npy_output_fake"
FAKE_IMAGE_DIR = Path(r"D:\KLAUS\Final project Code\gridimages2_npy_output_fake")

# MODEL_CANDIDATES = [
#     PROJECT_DIR / "backend" / "models" / "best_autoencoder_2d.pth",
#     # ROOT_DIR / "best_autoencoder_2d.pth",
#     Path(r"D:\KLAUS\Final project Code\best_autoencoder_2d.pth"),
# ]
MODEL_CANDIDATES = [
    PROJECT_DIR / "Trial_3" / "ct_vae_output_v3" / "best_ct_vae_2d.pth",
    PROJECT_DIR / "Trial_3" / "best_ct_vae_2d.pth",
]
PLAUSIBILITY_CHECKPOINT = PROJECT_DIR / "plausibility_resnet18.pt"
PLAUSIBILITY_REFERENCE_EMBEDDINGS = PROJECT_DIR / "backend" / "models" / "reference_resnet18_embeddings.npy"
PLAUSIBILITY_REFERENCE_SOURCES = PROJECT_DIR / "backend" / "models" / "reference_resnet18_sources.npy"
PLAUSIBILITY_REFERENCE_SIMILARITIES = PROJECT_DIR / "backend" / "models" / "reference_resnet18_top5_similarities.npy"
PLAUSIBILITY_FEEDBACK_PATH = PROJECT_DIR / "backend" / "models" / "plausibility_feedback.npz"
PLAUSIBILITY_FEEDBACK_IMAGE_DIR = PROJECT_DIR / "feedback_images"
GOOD_ANATOMY_IMAGE_DIR = PLAUSIBILITY_FEEDBACK_IMAGE_DIR / "good_anatomy"
BAD_ANATOMY_IMAGE_DIR = PLAUSIBILITY_FEEDBACK_IMAGE_DIR / "bad_anatomy"

LATENT_BANK_PATH = PROJECT_DIR / "Trial_3" / "ct_vae_output_v3" / "train_features.npy"
SLICE_INFO_PATH = PROJECT_DIR / "Trial_3" / "ct_vae_output_v3" / "train_slice_info.npy"

MAX_SELECTED_IMAGES = 10
LATENT_DIM = 128
IMG_SIZE = 256
ARCHITECTURE_VERSION = 2
DBSCAN_EPS = 0.65
DBSCAN_MIN_SAMPLES = 5
DBSCAN_PARALLEL_FEATURE_COUNT = 6
DBSCAN_PARALLEL_SAMPLE_SIZE = 80
GENERATION_BLEND_ALPHA = 0.55
STRUCTURE_REFERENCE_WEIGHT = 0.45
MANIFOLD_NEIGHBORS = 2
MANIFOLD_BLEND = 1.0
REAL_GUIDANCE_STRENGTH = 0.85
REAL_GUIDANCE_ANCHOR_CANDIDATES = 8
DOMAIN_CLASSIFIER_EPOCHS = 320
DOMAIN_CLASSIFIER_LEARNING_RATE = 0.08
DOMAIN_CLASSIFIER_REGULARIZATION = 0.015
GRADCAM_CACHE: dict[tuple[str, int, int], tuple[str | None, float | None]] = {}
GRADCAM_LOCK = Lock()
PLAUSIBILITY_CACHE: dict[int, dict] = {}
GENERATED_EMBEDDINGS: OrderedDict[str, np.ndarray] = OrderedDict()
GENERATED_IMAGES: OrderedDict[str, np.ndarray] = OrderedDict()
PLAUSIBILITY_FEEDBACK: dict[str, tuple[str, np.ndarray]] = {}
PLAUSIBILITY_FEEDBACK_LOCK = Lock()
MAX_GENERATED_EMBEDDINGS = 100


def first_existing_path(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(f"None of the candidate paths exist: {paths}")


def load_checkpoint_state_dict(path: Path):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict):
        for key in ["model_state", "state_dict", "model_state_dict"]:
            nested = checkpoint.get(key)
            if isinstance(nested, dict):
                return nested

    return checkpoint


app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)


@app.after_request
def disable_frontend_cache(response):
    if request.path == "/" or request.path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Face routes initialize their checkpoint and cached projection workspace only
# when the Face Images tab is opened, leaving the Lung CT startup path intact.
face_workspace = register_face_routes(app, PROJECT_DIR)

# Animal routes are also lazy, so the new checkpoint and projection cache do
# not affect the existing Lung CT or Face Images startup paths.
animal_workspace = register_animal_routes(app, PROJECT_DIR)


real = pd.read_csv(REAL_CSV).copy()
fake = pd.read_csv(FAKE_CSV).copy()

real["type"] = "real"
fake["type"] = "fake"

df = pd.concat([real, fake], ignore_index=True).copy()
feature_cols = [c for c in df.columns if re.fullmatch(r"f\d{3}", c)]
if not feature_cols:
    raise ValueError("No feature columns found. Expected names like f000...f127.")

X_raw = df[feature_cols].values
y = df["type"].values
REAL_ROW_INDICES = np.where(y == "real")[0]

LATENT_BANK = np.load(LATENT_BANK_PATH, allow_pickle=False).astype(np.float32)
if LATENT_BANK.ndim != 2 or LATENT_BANK.shape[1] != LATENT_DIM:
    raise ValueError(
        f"Expected Trial 3 latent bank with shape (N, {LATENT_DIM}), "
        f"got {LATENT_BANK.shape}."
    )
SLICE_LEVELS = load_slice_levels(SLICE_INFO_PATH, len(LATENT_BANK))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
scaled_feature_df = pd.DataFrame(X_scaled, columns=feature_cols)


def fit_real_generated_direction(indices: np.ndarray | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    """Match the logistic direction shown by cluster_analysis.html."""
    source_indices = (
        np.arange(len(df), dtype=np.int64)
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    labels = (y[source_indices] == "fake").astype(np.float64)
    if labels.sum() < 1 or (len(labels) - labels.sum()) < 1:
        source_indices = np.arange(len(df), dtype=np.int64)
        labels = (y == "fake").astype(np.float64)

    features = X_scaled[source_indices].astype(np.float64)
    weights = np.zeros(features.shape[1], dtype=np.float64)
    bias = 0.0
    for epoch in range(DOMAIN_CLASSIFIER_EPOCHS):
        logits = features @ weights + bias
        probabilities = np.empty_like(logits)
        positive = logits >= 0
        probabilities[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        exponential = np.exp(logits[~positive])
        probabilities[~positive] = exponential / (1.0 + exponential)
        errors = probabilities - labels
        rate = DOMAIN_CLASSIFIER_LEARNING_RATE / np.sqrt(1.0 + epoch * 0.01)
        weights -= rate * (
            features.T @ errors / len(features)
            + DOMAIN_CLASSIFIER_REGULARIZATION * weights
        )
        bias -= rate * float(errors.mean())

    real_indices = source_indices[y[source_indices] == "real"]
    real_mean = X_scaled[real_indices].mean(axis=0)
    return weights.astype(np.float32), float(bias), real_mean.astype(np.float32)


def apply_real_feature_guidance(
    latent: np.ndarray, indices: np.ndarray | None = None
) -> tuple[np.ndarray, dict]:
    """Use domain guidance to choose a nearby same-level real latent anchor."""
    weights, bias, real_mean = fit_real_generated_direction(indices)
    standardized = scaler.transform(
        np.asarray(latent, dtype=np.float32).reshape(1, -1)
    )[0].astype(np.float32)
    adjusted = standardized.copy()

    positive_weights = np.maximum(weights, 0.0)
    strongest = float(positive_weights.max())
    if strongest > 0:
        relative_strength = positive_weights / strongest
        mask = (positive_weights > 0) & (adjusted > real_mean)
        adjusted[mask] += (
            REAL_GUIDANCE_STRENGTH
            * relative_strength[mask]
            * (real_mean[mask] - adjusted[mask])
        )
    else:
        mask = np.zeros_like(adjusted, dtype=bool)

    before_score = float(bias + np.dot(weights, standardized))
    guided_score = float(bias + np.dot(weights, adjusted))
    guided = scaler.inverse_transform(adjusted.reshape(1, -1))[0].astype(np.float32)

    # Coordinate-wise edits can leave the learned anatomy manifold. Use the
    # guided vector only to find nearby real training latents at the same axial
    # level, then decode the most real-associated candidate itself.
    reference_distances = np.sum((LATENT_BANK - latent[None, :]) ** 2, axis=1)
    reference_level = int(SLICE_LEVELS[int(np.argmin(reference_distances))])
    same_level_indices = np.flatnonzero(SLICE_LEVELS == reference_level)
    guided_distances = np.sum(
        (LATENT_BANK[same_level_indices] - guided[None, :]) ** 2, axis=1
    )
    candidate_count = min(REAL_GUIDANCE_ANCHOR_CANDIDATES, len(same_level_indices))
    nearest_order = np.argsort(guided_distances, kind="stable")[:candidate_count]
    candidate_indices = same_level_indices[nearest_order]
    candidate_scaled = scaler.transform(LATENT_BANK[candidate_indices])
    candidate_scores = candidate_scaled @ weights + bias
    selected_local_index = int(np.argmin(candidate_scores))
    selected_bank_index = int(candidate_indices[selected_local_index])
    anchored = LATENT_BANK[selected_bank_index].astype(np.float32).copy()
    anchored_scaled = candidate_scaled[selected_local_index].astype(np.float32)
    after_score = float(candidate_scores[selected_local_index])

    changed_indices = np.flatnonzero(
        (positive_weights > 0) & (anchored_scaled < standardized)
    )
    ranked_changes = sorted(
        changed_indices,
        key=lambda index: abs(float(anchored_scaled[index] - standardized[index])),
        reverse=True,
    )[:8]
    diagnostics = {
        "applied": True,
        "strength": REAL_GUIDANCE_STRENGTH,
        "before_score": before_score,
        "guided_score": guided_score,
        "after_score": after_score,
        "adjusted_features": [feature_cols[int(index)] for index in ranked_changes],
        "adjusted_feature_count": int(len(changed_indices)),
        "anatomy_anchor": "same-level real training latent",
        "anchor_slice_level": reference_level,
        "anchor_bank_index": selected_bank_index,
        "anchor_candidates": candidate_count,
    }
    return anchored, diagnostics

df["point_id"] = df.index.astype(int)

DBSCAN_PARALLEL_FEATURES = (
    scaled_feature_df.var()
    .sort_values(ascending=False)
    .head(DBSCAN_PARALLEL_FEATURE_COUNT)
    .index
    .tolist()
)
DBSCAN_PARALLEL_RANGES = {
    col: [float(scaled_feature_df[col].min()), float(scaled_feature_df[col].max())]
    for col in DBSCAN_PARALLEL_FEATURES
}


pca = PCA(n_components=3, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df["PC1"] = X_pca[:, 0]
df["PC2"] = X_pca[:, 1]
df["PC3"] = X_pca[:, 2]

pc1_var = float(pca.explained_variance_ratio_[0] * 100)
pc2_var = float(pca.explained_variance_ratio_[1] * 100)
pc3_var = float(pca.explained_variance_ratio_[2] * 100)

tsne_2d = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto",
)
X_tsne_2d = tsne_2d.fit_transform(X_scaled)
df["TSNE1"] = X_tsne_2d[:, 0]
df["TSNE2"] = X_tsne_2d[:, 1]

tsne_3d = TSNE(
    n_components=3,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto",
    method="exact",
)
X_tsne_3d = tsne_3d.fit_transform(X_scaled)
df["TSNE1_3D"] = X_tsne_3d[:, 0]
df["TSNE2_3D"] = X_tsne_3d[:, 1]
df["TSNE3_3D"] = X_tsne_3d[:, 2]

umap_2d = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42,
)
X_umap_2d = umap_2d.fit_transform(X_scaled)
df["UMAP1"] = X_umap_2d[:, 0]
df["UMAP2"] = X_umap_2d[:, 1]

umap_3d = umap.UMAP(
    n_components=3,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42,
)
X_umap_3d = umap_3d.fit_transform(X_scaled)
df["UMAP1_3D"] = X_umap_3d[:, 0]
df["UMAP2_3D"] = X_umap_3d[:, 1]
df["UMAP3_3D"] = X_umap_3d[:, 2]


@lru_cache(maxsize=8)
def compute_dbscan_dataframe(eps: float = DBSCAN_EPS, min_samples: int = DBSCAN_MIN_SAMPLES) -> pd.DataFrame:
    temp_df = df.copy()
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(temp_df[["PC1", "PC2"]].values)
    temp_df["cluster"] = labels
    temp_df["cluster_label"] = temp_df["cluster"].apply(
        lambda x: "noise" if x == -1 else f"cluster {x}"
    )
    return temp_df


dbscan_df = compute_dbscan_dataframe()
df["cluster"] = dbscan_df["cluster"]
df["cluster_label"] = dbscan_df["cluster_label"]


def normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    img = np.nan_to_num(img)
    p1, p99 = np.percentile(img, [1, 99])
    img = np.clip(img, p1, p99)
    img = img - img.min()
    if img.max() > 0:
        img = img / img.max()
    return (img * 255).astype(np.uint8)


def numpy_slice_to_base64(img: np.ndarray) -> str:
    pil_img = Image.fromarray(normalize_to_uint8(img))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return "data:image/png;base64," + encoded


def resolve_image_path(row: pd.Series) -> str | None:
    for col in ["full_path", "volume_file"]:
        if col not in row:
            continue

        path_value = str(row[col])
        if os.path.exists(path_value):
            return path_value

        filename = os.path.basename(path_value)
        candidate_dir = REAL_IMAGE_DIR if row["type"] == "real" else FAKE_IMAGE_DIR
        candidate = candidate_dir / filename
        if candidate.exists():
            return str(candidate)
    return None


def load_selected_image(row: pd.Series) -> tuple[str | None, str]:
    image_path = resolve_image_path(row)
    if image_path is None:
        return None, "Image file not found."

    try:
        arr = np.load(image_path)
        slice_idx = int(row["slice_idx"]) if "slice_idx" in row else None

        if arr.ndim == 3:
            if slice_idx is None:
                slice_idx = arr.shape[0] // 2
            slice_idx = max(0, min(slice_idx, arr.shape[0] - 1))
            img = arr[slice_idx]
        elif arr.ndim == 2:
            img = arr
        elif arr.ndim == 4:
            if slice_idx is None:
                slice_idx = arr.shape[0] // 2
            slice_idx = max(0, min(slice_idx, arr.shape[0] - 1))
            img = arr[slice_idx, :, :, 0]
        else:
            return None, f"Unsupported numpy shape: {arr.shape}"

        info = (
            f"Type: {row['type']}\n"
            f"File: {os.path.basename(image_path)}\n"
            f"Slice index: {slice_idx}\n"
            f"PC1: {row['PC1']:.4f}\n"
            f"PC2: {row['PC2']:.4f}\n"
            f"TSNE1: {row['TSNE1']:.4f}\n"
            f"TSNE2: {row['TSNE2']:.4f}\n"
            f"UMAP1: {row['UMAP1']:.4f}\n"
            f"UMAP2: {row['UMAP2']:.4f}"
        )
        return numpy_slice_to_base64(img), info
    except Exception as exc:
        return None, f"Error loading image: {exc}"


def group_count(channels: int) -> int:
    """Choose the same GroupNorm layout used by the trained CT VAE."""
    for groups in (16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    """Residual block used by the trained CT VAE decoder."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = group_count(channels)
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CTVariationalAutoencoder2D(nn.Module):
    """Architecture-version-2 CT VAE used by the Trial 3 checkpoint."""

    def __init__(
        self,
        latent_dim: int = 128,
        img_size: int = 256,
        architecture_version: int = 2,
    ) -> None:
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError(f"img_size must be divisible by 16, got {img_size}")
        if architecture_version not in (1, 2):
            raise ValueError("architecture_version must be 1 or 2")

        self.latent_dim = latent_dim
        self.img_size = img_size
        self.architecture_version = architecture_version
        self.base_size = img_size // 16
        flattened_dim = 256 * self.base_size * self.base_size

        def residual_stack(channels: int) -> nn.Module:
            if architecture_version == 1:
                return ResidualBlock(channels)
            return nn.Sequential(ResidualBlock(channels), ResidualBlock(channels))

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            residual_stack(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            residual_stack(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            residual_stack(128),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            residual_stack(256),
        )
        self.fc_mu = nn.Linear(flattened_dim, latent_dim)
        self.fc_logvar = nn.Linear(flattened_dim, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flattened_dim)

        self.decoder = nn.Sequential(
            residual_stack(256),
            self._upsample_block(256, 128, architecture_version),
            residual_stack(128),
            self._upsample_block(128, 64, architecture_version),
            residual_stack(64),
            self._upsample_block(64, 32, architecture_version),
            residual_stack(32),
            self._upsample_layer(architecture_version),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _upsample_layer(architecture_version: int) -> nn.Module:
        if architecture_version >= 2:
            return nn.Upsample(scale_factor=2, mode="nearest")
        return nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    @classmethod
    def _upsample_block(
        cls, in_channels: int, out_channels: int, architecture_version: int
    ) -> nn.Sequential:
        return nn.Sequential(
            cls._upsample_layer(architecture_version),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )

    def encode_distribution(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(min=-10.0, max=10.0)
        return mu, logvar

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode_distribution(x)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z)
        h = h.view(z.size(0), 256, self.base_size, self.base_size)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


class DecoderOnly(nn.Module):
    """Standalone decoder matching CTDecoderOnly2D from ct_vae_model.py."""

    def __init__(
        self,
        latent_dim: int = 128,
        img_size: int = 256,
        architecture_version: int = 2,
    ) -> None:
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError(f"img_size must be divisible by 16, got {img_size}")
        if architecture_version not in (1, 2):
            raise ValueError("architecture_version must be 1 or 2")

        self.latent_dim = latent_dim
        self.img_size = img_size
        self.architecture_version = architecture_version
        self.base_size = img_size // 16
        flattened_dim = 256 * self.base_size * self.base_size

        def residual_stack(channels: int) -> nn.Module:
            if architecture_version == 1:
                return ResidualBlock(channels)
            return nn.Sequential(ResidualBlock(channels), ResidualBlock(channels))

        self.fc_dec = nn.Linear(latent_dim, flattened_dim)
        self.decoder = nn.Sequential(
            residual_stack(256),
            self._upsample_block(256, 128, architecture_version),
            residual_stack(128),
            self._upsample_block(128, 64, architecture_version),
            residual_stack(64),
            self._upsample_block(64, 32, architecture_version),
            residual_stack(32),
            self._upsample_layer(architecture_version),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _upsample_layer(architecture_version: int) -> nn.Module:
        if architecture_version >= 2:
            return nn.Upsample(scale_factor=2, mode="nearest")
        return nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    @classmethod
    def _upsample_block(
        cls, in_channels: int, out_channels: int, architecture_version: int
    ) -> nn.Sequential:
        return nn.Sequential(
            cls._upsample_layer(architecture_version),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() != 2:
            raise ValueError("Decoder input must have shape (N, latent_dim)")
        if z.size(1) != self.latent_dim:
            raise ValueError("Decoder input has the wrong latent dimension")
        x = self.fc_dec(z)
        x = x.view(z.size(0), 256, self.base_size, self.base_size)
        return self.decoder(x)


class FeatureGradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module, _inp, out):
            self.activations = out.clone()

        def backward_hook(_module, _grad_in, grad_out):
            self.gradients = grad_out[0].clone()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x: torch.Tensor, feature_idx: int) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad()
        z = self.model(x)
        z[0, feature_idx].backward()

        assert self.activations is not None
        assert self.gradients is not None

        activations = self.activations[0]
        gradients = self.gradients[0]
        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, weight in enumerate(weights):
            cam += weight * activations[i]

        cam = torch.relu(cam).detach().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, z.detach().cpu().numpy()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
decoder_model = DecoderOnly(
    latent_dim=LATENT_DIM,
    img_size=IMG_SIZE,
    architecture_version=ARCHITECTURE_VERSION,
).to(device)
gradcam_model = CTVariationalAutoencoder2D(
    latent_dim=LATENT_DIM,
    img_size=IMG_SIZE,
    architecture_version=ARCHITECTURE_VERSION,
).to(device)

gradcam_state_dict = load_checkpoint_state_dict(first_existing_path(MODEL_CANDIDATES))
gradcam_model.load_state_dict(gradcam_state_dict, strict=True)

# Use the decoder weights from the non-GAN CT-VAE checkpoint. The standalone
# Trial 3 decoder.pth was exported from the GAN-finetuned checkpoint and is
# deliberately not loaded here.
decoder_state_dict = {
    key: value
    for key, value in gradcam_state_dict.items()
    if key.startswith("fc_dec.") or key.startswith("decoder.")
}
decoder_model.load_state_dict(decoder_state_dict, strict=True)
decoder_model.eval()
gradcam_model.eval()

try:
    plausibility_scorer = PlausibilityScorer(
        PLAUSIBILITY_CHECKPOINT,
        PLAUSIBILITY_REFERENCE_EMBEDDINGS,
        PLAUSIBILITY_REFERENCE_SOURCES,
        PLAUSIBILITY_REFERENCE_SIMILARITIES,
        device,
    )
    print("Loaded ResNet18 reference-similarity plausibility scorer.")
except Exception as plausibility_error:
    plausibility_scorer = None
    print(f"Plausibility scoring is unavailable: {plausibility_error}")


def load_plausibility_feedback() -> None:
    if plausibility_scorer is None or not PLAUSIBILITY_FEEDBACK_PATH.exists():
        return

    try:
        saved = np.load(PLAUSIBILITY_FEEDBACK_PATH, allow_pickle=False)
        identifiers = saved["identifiers"].astype(str).reshape(-1)
        labels = saved["labels"].astype(str).reshape(-1)
        embeddings = saved["embeddings"].astype(np.float32)
        expected_dimension = plausibility_scorer.reference_embeddings.shape[1]
        if (
            embeddings.ndim != 2
            or embeddings.shape[1] != expected_dimension
            or len(identifiers) != len(labels)
            or len(labels) != len(embeddings)
        ):
            raise ValueError("Saved plausibility feedback has incompatible dimensions.")

        with PLAUSIBILITY_FEEDBACK_LOCK:
            for identifier, label, embedding in zip(identifiers, labels, embeddings):
                if label in {"good", "bad"}:
                    PLAUSIBILITY_FEEDBACK[str(identifier)] = (
                        str(label),
                        embedding / max(float(np.linalg.norm(embedding)), 1e-12),
                    )
        print(f"Loaded {len(PLAUSIBILITY_FEEDBACK)} plausibility feedback examples.")
    except Exception as feedback_error:
        print(f"Could not load plausibility feedback: {feedback_error}")


def persist_plausibility_feedback() -> None:
    PLAUSIBILITY_FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    identifiers = list(PLAUSIBILITY_FEEDBACK)
    labels = [PLAUSIBILITY_FEEDBACK[identifier][0] for identifier in identifiers]
    dimension = (
        plausibility_scorer.reference_embeddings.shape[1]
        if plausibility_scorer is not None
        else 512
    )
    embeddings = (
        np.stack([PLAUSIBILITY_FEEDBACK[identifier][1] for identifier in identifiers])
        if identifiers
        else np.empty((0, dimension), dtype=np.float32)
    )
    temporary_path = PLAUSIBILITY_FEEDBACK_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary_path,
        identifiers=np.asarray(identifiers, dtype=str),
        labels=np.asarray(labels, dtype=str),
        embeddings=np.asarray(embeddings, dtype=np.float32),
    )
    temporary_path.replace(PLAUSIBILITY_FEEDBACK_PATH)


def persist_plausibility_feedback_image(
    generation_id: str, label: str, image: np.ndarray
) -> Path:
    """Save one generated PNG in exactly one anatomy-feedback category."""
    if not re.fullmatch(r"[0-9a-f]{32}", generation_id):
        raise ValueError("Invalid generated-image identifier.")
    if label not in {"good", "bad"}:
        raise ValueError("Unsupported anatomy-feedback label.")

    target_directory = (
        GOOD_ANATOMY_IMAGE_DIR if label == "good" else BAD_ANATOMY_IMAGE_DIR
    )
    opposite_directory = (
        BAD_ANATOMY_IMAGE_DIR if label == "good" else GOOD_ANATOMY_IMAGE_DIR
    )
    target_directory.mkdir(parents=True, exist_ok=True)
    opposite_path = opposite_directory / f"{generation_id}.png"
    opposite_path.unlink(missing_ok=True)

    target_path = target_directory / f"{generation_id}.png"
    temporary_path = target_directory / f"{generation_id}.tmp"
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(
        temporary_path, format="PNG"
    )
    temporary_path.replace(target_path)
    return target_path


def plausibility_feedback_arrays() -> tuple[np.ndarray | None, np.ndarray | None]:
    with PLAUSIBILITY_FEEDBACK_LOCK:
        good = [embedding for label, embedding in PLAUSIBILITY_FEEDBACK.values() if label == "good"]
        bad = [embedding for label, embedding in PLAUSIBILITY_FEEDBACK.values() if label == "bad"]
    return (
        np.stack(good) if good else None,
        np.stack(bad) if bad else None,
    )


def score_generated_embedding(embedding: np.ndarray) -> dict:
    good_embeddings, bad_embeddings = plausibility_feedback_arrays()
    return plausibility_scorer.score_embedding(
        embedding,
        good_embeddings=good_embeddings,
        bad_embeddings=bad_embeddings,
    )


load_plausibility_feedback()

target_layer = gradcam_model.encoder[6]
gradcam_engine = FeatureGradCAM(gradcam_model, target_layer)


def load_slice_for_gradcam(row: pd.Series, img_size: int = IMG_SIZE) -> tuple[torch.Tensor | None, np.ndarray | None]:
    image_path = resolve_image_path(row)
    if image_path is None:
        return None, None

    arr = np.load(image_path)
    slice_idx = int(row["slice_idx"]) if "slice_idx" in row else None

    if arr.ndim == 3:
        if slice_idx is None:
            slice_idx = arr.shape[0] // 2
        slice_idx = max(0, min(slice_idx, arr.shape[0] - 1))
        sl = arr[slice_idx]
    elif arr.ndim == 2:
        sl = arr
    elif arr.ndim == 4:
        if slice_idx is None:
            slice_idx = arr.shape[0] // 2
        slice_idx = max(0, min(slice_idx, arr.shape[0] - 1))
        sl = arr[slice_idx, :, :, 0]
    else:
        return None, None

    sl = np.nan_to_num(sl.astype(np.float32))
    if sl.max() > 1:
        sl = sl / 255.0
    sl = np.clip(sl, 0, 1)

    sl_img = Image.fromarray((sl * 255).astype(np.uint8)).resize((img_size, img_size), Image.BILINEAR)
    sl = np.array(sl_img).astype(np.float32) / 255.0

    x = np.expand_dims(np.expand_dims(sl, axis=0), axis=0)
    return torch.tensor(x, dtype=torch.float32).to(device), sl


def load_normalized_slice(row: pd.Series, img_size: int | None = IMG_SIZE) -> np.ndarray | None:
    image_path = resolve_image_path(row)
    if image_path is None:
        return None

    try:
        arr = np.load(image_path)
        slice_idx = int(row["slice_idx"]) if "slice_idx" in row else None

        if arr.ndim == 3:
            if slice_idx is None:
                slice_idx = arr.shape[0] // 2
            slice_idx = max(0, min(slice_idx, arr.shape[0] - 1))
            sl = arr[slice_idx]
        elif arr.ndim == 2:
            sl = arr
        elif arr.ndim == 4:
            if slice_idx is None:
                slice_idx = arr.shape[0] // 2
            slice_idx = max(0, min(slice_idx, arr.shape[0] - 1))
            sl = arr[slice_idx, :, :, 0]
        else:
            return None

        sl = np.nan_to_num(sl.astype(np.float32))
        if sl.max() > 1:
            sl = sl / 255.0
        sl = np.clip(sl, 0, 1)

        if img_size is None:
            return sl

        sl_img = Image.fromarray((sl * 255).astype(np.uint8)).resize((img_size, img_size), Image.BILINEAR)
        return np.array(sl_img).astype(np.float32) / 255.0
    except Exception:
        return None


def plausibility_for_row(row: pd.Series) -> dict:
    point_id = int(row["point_id"])
    if point_id in PLAUSIBILITY_CACHE:
        return PLAUSIBILITY_CACHE[point_id]

    if plausibility_scorer is None:
        result = {
            "available": False,
            "label": "Unavailable",
            "reason": "The ResNet18 plausibility scorer could not be loaded.",
        }
    else:
        image = load_normalized_slice(row, img_size=None)
        if image is None:
            result = {
                "available": False,
                "label": "Unavailable",
                "reason": "The gallery image could not be loaded for plausibility scoring.",
            }
        else:
            try:
                result = plausibility_scorer.score(
                    image,
                    exclude_reference_index=point_id,
                )
            except Exception as error:
                result = {
                    "available": False,
                    "label": "Unavailable",
                    "reason": f"Plausibility scoring failed: {error}",
                }

    PLAUSIBILITY_CACHE[point_id] = result
    return result


def gradcam_to_base64(row: pd.Series, feature_idx: int) -> tuple[str | None, float | None]:
    try:
        image_path = resolve_image_path(row)
        slice_idx = int(row["slice_idx"]) if "slice_idx" in row else -1
        cache_key = (image_path or "", slice_idx, int(feature_idx))
        if cache_key in GRADCAM_CACHE:
            return GRADCAM_CACHE[cache_key]

        x, image = load_slice_for_gradcam(row, img_size=IMG_SIZE)
        if x is None or image is None:
            return None, None

        with GRADCAM_LOCK:
            cam, z = gradcam_engine.generate(x, feature_idx)
        cam_resized = cv2.resize(cam, (image.shape[1], image.shape[0]))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        image_rgb = np.stack([image * 255] * 3, axis=-1).astype(np.uint8)
        overlay = (0.6 * image_rgb + 0.4 * heatmap).astype(np.uint8)

        buffer = io.BytesIO()
        Image.fromarray(overlay).save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        result = ("data:image/png;base64," + encoded, float(z[0, feature_idx]))
        GRADCAM_CACHE[cache_key] = result
        return result
    except Exception:
        return None, None


def generated_gradcam_to_base64(
    image: np.ndarray, feature_idx: int
) -> tuple[str | None, float | None]:
    """Run the same feature Grad-CAM pipeline on a decoded generated image."""
    try:
        normalized = np.asarray(image, dtype=np.float32)
        if normalized.max() > 1:
            normalized = normalized / 255.0
        normalized = np.clip(normalized, 0, 1)

        if normalized.shape != (IMG_SIZE, IMG_SIZE):
            normalized = cv2.resize(normalized, (IMG_SIZE, IMG_SIZE))

        x = torch.tensor(
            normalized[None, None, :, :], dtype=torch.float32, device=device
        )
        with GRADCAM_LOCK:
            cam, z = gradcam_engine.generate(x, feature_idx)
        cam_resized = cv2.resize(cam, (normalized.shape[1], normalized.shape[0]))
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_resized), cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        image_rgb = np.stack([normalized * 255] * 3, axis=-1).astype(np.uint8)
        overlay = (0.6 * image_rgb + 0.4 * heatmap).astype(np.uint8)
        return array_to_base64(overlay), float(z[0, feature_idx])
    except Exception:
        return None, None


def interpolate_latent_from_click(
    click_x: float,
    click_y: float,
    x_col: str,
    y_col: str,
    k: int = 5,
    candidate_indices=None,
):
    # Optionally restrict interpolation to a user-selected region. With no
    # candidate list this retains the original whole-feature-space behavior.
    if candidate_indices is None:
        source_indices = np.arange(len(df), dtype=np.int64)
    else:
        source_indices = np.asarray(candidate_indices, dtype=np.int64)

    if len(source_indices) == 0:
        raise ValueError("At least one candidate point is required for generation.")

    coords = df.iloc[source_indices][[x_col, y_col]].values.astype(np.float32)
    latent_source = X_raw[source_indices].astype(np.float32)

    click_point = np.array([click_x, click_y], dtype=np.float32)
    distances = np.linalg.norm(coords - click_point[None, :], axis=1)
    nearest_local_idx = np.argsort(distances)[:min(k, len(source_indices))]
    nearest_idx = source_indices[nearest_local_idx]
    nearest_distances = distances[nearest_local_idx]

    weights = 1.0 / (nearest_distances + 1e-6)
    weights = weights / weights.sum()

    nearest_latents = latent_source[nearest_local_idx]
    z_interp = np.tensordot(weights.astype(np.float32), nearest_latents, axes=(0, 0))
    return z_interp, nearest_idx, weights


def decode_latent_to_array(z_interp: np.ndarray) -> np.ndarray:
    z_tensor = torch.tensor(np.asarray(z_interp, dtype=np.float32)[None, :], dtype=torch.float32).to(device)
    with torch.no_grad():
        generated = decoder_model(z_tensor)

    img = generated[0, 0].detach().cpu().numpy()
    img = np.clip(img, 0, 1)
    img_uint8 = normalize_to_uint8(img)

    median_clean = cv2.medianBlur(img_uint8, 3)
    denoised = cv2.fastNlMeansDenoising(median_clean, None, h=3, templateWindowSize=7, searchWindowSize=21)
    denoised = cv2.bilateralFilter(denoised, d=5, sigmaColor=20, sigmaSpace=20)
    smoothed = cv2.GaussianBlur(denoised, (0, 0), 0.35)
    enhanced = cv2.addWeighted(denoised, 1.04, smoothed, -0.04, 0).astype(np.uint8)
    return enhanced


def array_to_base64(img: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(img).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def decode_latent_to_base64(z_interp: np.ndarray) -> str:
    return array_to_base64(decode_latent_to_array(z_interp))


def ct_contributor_region_overlays(
    full_image: np.ndarray,
    clicked_vector: np.ndarray,
    neighbor_ids: np.ndarray,
    weights: np.ndarray,
    guidance_indices: np.ndarray | None,
    real_guidance_requested: bool,
    feature_idx: int | None,
) -> list[str]:
    """Leave-one-out latent attribution overlaid on each source CT slice."""
    difference_maps = []
    for contributor_index in range(len(neighbor_ids)):
        keep = np.arange(len(neighbor_ids)) != contributor_index
        if not np.any(keep):
            difference_maps.append(
                np.zeros(full_image.shape[:2], dtype=np.float32)
            )
            continue

        remaining_ids = neighbor_ids[keep]
        remaining_weights = weights[keep].astype(np.float32)
        remaining_weights /= max(float(remaining_weights.sum()), 1e-8)
        counterfactual_clicked = np.tensordot(
            remaining_weights,
            X_raw[remaining_ids].astype(np.float32),
            axes=(0, 0),
        )
        counterfactual_safe = pull_toward_real_latents(
            counterfactual_clicked.reshape(1, LATENT_DIM),
            LATENT_BANK,
            neighbors=MANIFOLD_NEIGHBORS,
            blend=MANIFOLD_BLEND,
            slice_levels=SLICE_LEVELS,
        )[0]
        if real_guidance_requested:
            counterfactual_safe, _ = apply_real_feature_guidance(
                counterfactual_safe, guidance_indices
            )
        counterfactual = decode_latent_to_array(counterfactual_safe)
        difference = np.abs(
            full_image.astype(np.float32)
            - counterfactual.astype(np.float32)
        )
        difference_maps.append(
            cv2.GaussianBlur(
                difference, (0, 0), sigmaX=1.15, sigmaY=1.15
            )
        )

    positive_values = np.concatenate(
        [values.ravel() for values in difference_maps]
    )
    # CT manifold projection and real guidance can map several nearby
    # leave-one-out estimates to the same hard anatomical anchor. In that
    # case the exact end-to-end difference is effectively zero even though
    # the neighbors changed the pre-anchor latent estimate. Fall back to the
    # same leave-one-out sensitivity at that interpolation stage so the
    # contributor view remains informative without changing generation.
    if float(np.percentile(positive_values, 98.5)) < 1.0:
        attribution_full = decode_latent_to_array(clicked_vector)
        difference_maps = []
        for contributor_index in range(len(neighbor_ids)):
            keep = np.arange(len(neighbor_ids)) != contributor_index
            if not np.any(keep):
                difference_maps.append(
                    np.zeros(attribution_full.shape[:2], dtype=np.float32)
                )
                continue
            remaining_ids = neighbor_ids[keep]
            remaining_weights = weights[keep].astype(np.float32)
            remaining_weights /= max(float(remaining_weights.sum()), 1e-8)
            counterfactual_clicked = np.tensordot(
                remaining_weights,
                X_raw[remaining_ids].astype(np.float32),
                axes=(0, 0),
            )
            counterfactual = decode_latent_to_array(counterfactual_clicked)
            difference = np.abs(
                attribution_full.astype(np.float32)
                - counterfactual.astype(np.float32)
            )
            difference_maps.append(
                cv2.GaussianBlur(
                    difference, (0, 0), sigmaX=1.15, sigmaY=1.15
                )
            )
        positive_values = np.concatenate(
            [values.ravel() for values in difference_maps]
        )
    scale = max(float(np.percentile(positive_values, 98.5)), 1e-6)
    overlays = []
    for point_id, difference in zip(neighbor_ids.tolist(), difference_maps):
        if float(np.percentile(difference, 98.5)) < 1e-6 and feature_idx is not None:
            feature_overlay, _ = gradcam_to_base64(
                df.iloc[int(point_id)], feature_idx
            )
            if feature_overlay:
                overlays.append(feature_overlay)
                continue
        strength = np.clip(difference / scale, 0.0, 1.0)
        strength = np.power(strength, 0.72)
        heat = cv2.applyColorMap(
            np.uint8(strength * 255.0), cv2.COLORMAP_JET
        )
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

        source = load_normalized_slice(df.iloc[int(point_id)], img_size=IMG_SIZE)
        if source is None:
            source_uint8 = np.zeros(full_image.shape[:2], dtype=np.uint8)
        else:
            source_array = np.asarray(source, dtype=np.float32)
            if source_array.max() <= 1.0:
                source_array = source_array * 255.0
            source_uint8 = np.clip(source_array, 0, 255).astype(np.uint8)
        if source_uint8.shape != full_image.shape[:2]:
            source_uint8 = cv2.resize(
                source_uint8,
                (full_image.shape[1], full_image.shape[0]),
                interpolation=cv2.INTER_LANCZOS4,
            )
        source_rgb = np.stack([source_uint8] * 3, axis=-1)
        alpha = (0.58 * strength)[..., None]
        overlay = np.clip(
            source_rgb.astype(np.float32) * (1.0 - alpha)
            + heat.astype(np.float32) * alpha,
            0,
            255,
        ).astype(np.uint8)
        overlays.append(array_to_base64(overlay))
    return overlays


def interpolate_nearby_images_to_array(nearest_idx: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weighted_images = []
    weighted_values = []

    for idx, weight in zip(nearest_idx.tolist(), weights.tolist()):
        row = df.iloc[int(idx)]
        image = load_normalized_slice(row, img_size=IMG_SIZE)
        if image is None:
            continue
        weighted_images.append(image)
        weighted_values.append(float(weight))

    if not weighted_images:
        raise ValueError("No nearby source images could be loaded for interpolation.")

    weight_array = np.asarray(weighted_values, dtype=np.float32)
    weight_array = weight_array / weight_array.sum()
    stacked = np.stack(weighted_images, axis=0)
    blended = np.tensordot(weight_array, stacked, axes=(0, 0))

    blended_uint8 = normalize_to_uint8(np.clip(blended, 0, 1))
    softened = cv2.GaussianBlur(blended_uint8, (0, 0), 0.15)
    enhanced = cv2.addWeighted(blended_uint8, 1.08, softened, -0.08, 0).astype(np.uint8)
    return enhanced


def interpolate_nearby_images_to_base64(nearest_idx: np.ndarray, weights: np.ndarray) -> str:
    return array_to_base64(interpolate_nearby_images_to_array(nearest_idx, weights))


def match_intensity_profile(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source_f = source.astype(np.float32)
    reference_f = reference.astype(np.float32)

    source_mean = float(source_f.mean())
    source_std = float(source_f.std())
    reference_mean = float(reference_f.mean())
    reference_std = float(reference_f.std())

    if source_std < 1e-6:
        matched = np.full_like(source_f, reference_mean)
    else:
        matched = (source_f - source_mean) * (reference_std / (source_std + 1e-6)) + reference_mean

    return np.clip(matched, 0, 255).astype(np.uint8)


def enhance_ct_presentation(img: np.ndarray) -> np.ndarray:
    denoised = cv2.bilateralFilter(img, d=5, sigmaColor=18, sigmaSpace=18)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    # Gentle unsharp mask to recover local edge clarity without creating halos.
    blur = cv2.GaussianBlur(contrast, (0, 0), 0.75)
    sharpened = cv2.addWeighted(contrast, 1.22, blur, -0.22, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def extract_detail_layer(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    img_f = img.astype(np.float32)
    low = cv2.GaussianBlur(img_f, (0, 0), sigma)
    return img_f - low


def strongest_neighbor_image(nearest_idx: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if len(nearest_idx) == 0:
        raise ValueError("No nearby indices available for structure reference.")

    strongest_idx = int(nearest_idx[int(np.argmax(weights))])
    strongest_row = df.iloc[strongest_idx]
    strongest = load_normalized_slice(strongest_row, img_size=IMG_SIZE)
    if strongest is None:
        raise ValueError("Strongest nearby source image could not be loaded.")

    return normalize_to_uint8(np.clip(strongest, 0, 1))


def generate_hybrid_image_to_base64(z_interp: np.ndarray, nearest_idx: np.ndarray, weights: np.ndarray) -> str:
    decoded_img = decode_latent_to_array(z_interp)
    blended_img = interpolate_nearby_images_to_array(nearest_idx, weights)
    strongest_img = strongest_neighbor_image(nearest_idx, weights)

    # Align decoder intensity to the nearby-slice blend before fusion so the
    # two sources do not fight each other on brightness and contrast.
    decoded_matched = match_intensity_profile(decoded_img, blended_img)
    strongest_matched = match_intensity_profile(strongest_img, blended_img)

    # Preserve sharp local anatomy from the strongest real neighbor while
    # keeping the weighted blend as the global structural anchor.
    structure_base = cv2.addWeighted(
        blended_img.astype(np.float32),
        1.0 - STRUCTURE_REFERENCE_WEIGHT,
        strongest_matched.astype(np.float32),
        STRUCTURE_REFERENCE_WEIGHT,
        0,
    )

    strongest_detail = extract_detail_layer(strongest_matched, sigma=0.9)
    decoder_detail = extract_detail_layer(decoded_matched, sigma=1.05)
    blended_detail = extract_detail_layer(blended_img, sigma=1.2)

    hybrid = structure_base
    hybrid += strongest_detail * 0.42
    hybrid += blended_detail * 0.22
    hybrid += decoder_detail * (GENERATION_BLEND_ALPHA * 0.38)
    hybrid = np.clip(hybrid, 0, 255).astype(np.uint8)
    hybrid = enhance_ct_presentation(hybrid)
    return array_to_base64(hybrid)


def point_record(row: pd.Series) -> dict:
    return {
        "id": int(row["point_id"]),
        "type": row["type"],
        "PC1": float(row["PC1"]),
        "PC2": float(row["PC2"]),
        "PC3": float(row["PC3"]),
        "TSNE1": float(row["TSNE1"]),
        "TSNE2": float(row["TSNE2"]),
        "TSNE1_3D": float(row["TSNE1_3D"]),
        "TSNE2_3D": float(row["TSNE2_3D"]),
        "TSNE3_3D": float(row["TSNE3_3D"]),
        "UMAP1": float(row["UMAP1"]),
        "UMAP2": float(row["UMAP2"]),
        "UMAP1_3D": float(row["UMAP1_3D"]),
        "UMAP2_3D": float(row["UMAP2_3D"]),
        "UMAP3_3D": float(row["UMAP3_3D"]),
        "cluster": int(row["cluster"]),
        "cluster_label": row["cluster_label"],
        "slice_idx": int(row["slice_idx"]) if "slice_idx" in row and pd.notna(row["slice_idx"]) else None,
        "filename": os.path.basename(str(row["volume_file"])) if "volume_file" in row else None,
        "features": {col: float(scaled_feature_df.loc[row.name, col]) for col in DBSCAN_PARALLEL_FEATURES},
    }


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/bootstrap")
def api_bootstrap():
    cluster_ids = sorted(int(x) for x in df["cluster"].unique())
    return jsonify(
        {
            "stats": {
                "real": int(len(real)),
                "fake": int(len(fake)),
                "latentFeatures": int(len(feature_cols)),
                "linkedViews": 3,
            },
            "variance": {
                "pc1": pc1_var,
                "pc2": pc2_var,
                "pc3": pc3_var,
            },
            "gradcamFeatureOptions": [f"f{i:03d}" for i in range(LATENT_DIM)],
            "appBuild": "generation-contributors-v1",
            "dbscan": {
                "eps": DBSCAN_EPS,
                "minSamples": DBSCAN_MIN_SAMPLES,
                "parallelFeatures": DBSCAN_PARALLEL_FEATURES,
                "parallelRanges": DBSCAN_PARALLEL_RANGES,
                "clusterIds": cluster_ids,
            },
            "points": [point_record(row) for _, row in df.iterrows()],
        }
    )


@lru_cache(maxsize=3)
def embedding_clusters(projection: str) -> list[dict]:
    columns = {"PCA": ("PC1", "PC2"), "t-SNE": ("TSNE1", "TSNE2"), "UMAP": ("UMAP1", "UMAP2")}
    if projection == "PCA":
        labels = df["cluster"].to_numpy()
    else:
        coordinates = StandardScaler().fit_transform(df[list(columns[projection])].values)
        labels = DBSCAN(eps=0.18, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(coordinates)
    clusters = []
    for cluster_id in sorted(int(value) for value in np.unique(labels)):
        indices = np.flatnonzero(labels == cluster_id)
        strengths = np.mean(np.abs(X_scaled[indices]), axis=0)
        top_features = np.argsort(strengths)[::-1][:3]
        clusters.append({
            "id": cluster_id,
            "ids": [int(value) for value in df.iloc[indices]["point_id"]],
            "real": int((df.iloc[indices]["type"] == "real").sum()),
            "fake": int((df.iloc[indices]["type"] == "fake").sum()),
            "concepts": [{"feature": feature_cols[int(index)], "strength": float(strengths[index])} for index in top_features],
        })
    return clusters


@app.route("/api/clusters")
def api_clusters():
    projection = request.args.get("projection", "PCA")
    if projection not in {"PCA", "t-SNE", "UMAP"}:
        return jsonify({"error": "Unknown projection."}), 400
    return jsonify({"projection": projection, "clusters": embedding_clusters(projection)})


@app.route("/api/image/<int:point_id>")
def api_image(point_id: int):
    row = df.iloc[point_id]
    img_src, info = load_selected_image(row)
    return jsonify({"img_src": img_src, "info": info, "point_id": point_id})


@app.route("/api/gradcam/<int:point_id>")
def api_gradcam(point_id: int):
    feature_idx = int(request.args.get("feature_idx", 126))
    row = df.iloc[point_id]
    gradcam_src, feature_value = gradcam_to_base64(row, feature_idx)
    return jsonify(
        {
            "point_id": point_id,
            "feature_idx": feature_idx,
            "gradcam_src": gradcam_src,
            "feature_value": feature_value,
        }
    )


@app.route("/api/selection", methods=["POST"])
def api_selection():
    payload = request.get_json(silent=True) or {}
    point_ids = [int(x) for x in payload.get("ids", [])]
    raw_feature_idx = payload.get("feature_idx", 126)
    feature_idx = None if raw_feature_idx is None else int(raw_feature_idx)
    if feature_idx is not None and not 0 <= feature_idx < LATENT_DIM:
        return jsonify({"error": "feature_idx is outside the latent feature range."}), 400

    feature_summary = (
        "No Grad-CAM feature selected"
        if feature_idx is None
        else f"Current Grad-CAM feature: f{feature_idx:03d}"
    )

    if len(point_ids) == 0:
        return jsonify(
            {
                "gradcam_summary": feature_summary,
                "tiles": [],
            }
        )

    selected_df_all = df.iloc[point_ids].copy()
    half_n = MAX_SELECTED_IMAGES // 2
    real_df = selected_df_all[selected_df_all["type"] == "real"].head(half_n)
    fake_df = selected_df_all[selected_df_all["type"] == "fake"].head(half_n)
    selected_df = pd.concat([real_df, fake_df], ignore_index=False)

    gradcam_summary = (
        f"{feature_summary}\n\n"
        "In compare mode:\n"
        "Select dots from PCA / t-SNE / UMAP.\n"
        "The selected samples remain highlighted in red in all projections."
    )

    tiles = []
    for _, row in selected_df.iterrows():
        img_src, _ = load_selected_image(row)
        if feature_idx is None:
            gradcam_src, feature_value = None, None
        else:
            gradcam_src, feature_value = gradcam_to_base64(row, feature_idx)
        plausibility = plausibility_for_row(row)
        filename = (
            os.path.basename(str(row["volume_file"]))
            if "volume_file" in row
            else os.path.basename(str(row["full_path"]))
            if "full_path" in row
            else "unknown"
        )
        tiles.append(
            {
                "point_id": int(row["point_id"]),
                "type": row["type"],
                "slice_idx": int(row["slice_idx"]) if "slice_idx" in row and pd.notna(row["slice_idx"]) else None,
                "filename": filename,
                "original_src": img_src,
                "gradcam_src": gradcam_src,
                "feature_value": feature_value,
                "plausibility": plausibility,
            }
        )

    return jsonify(
        {
            "gradcam_summary": gradcam_summary,
            "tiles": tiles,
        }
    )


@app.route("/api/generated-gradcam/<generation_id>")
def api_generated_gradcam(generation_id: str):
    feature_idx = int(request.args.get("feature_idx", 126))
    if not 0 <= feature_idx < LATENT_DIM:
        return jsonify({"error": "feature_idx is outside the latent feature range."}), 400

    image = GENERATED_IMAGES.get(generation_id)
    if image is None:
        return jsonify({"error": "That generated image is no longer available."}), 404

    gradcam_src, feature_value = generated_gradcam_to_base64(image, feature_idx)
    return jsonify(
        {
            "generation_id": generation_id,
            "feature_idx": feature_idx,
            "gradcam_src": gradcam_src,
            "feature_value": feature_value,
        }
    )


@app.route("/api/plausibility-feedback", methods=["POST"])
def api_plausibility_feedback():
    if plausibility_scorer is None:
        return jsonify({"error": "The ResNet18 plausibility scorer is unavailable."}), 503

    payload = request.get_json(silent=True) or {}
    generation_id = str(payload.get("generation_id", "")).strip()
    label = str(payload.get("label", "")).strip().lower()
    if label not in {"good", "bad"}:
        return jsonify({"error": "label must be either 'good' or 'bad'."}), 400

    with PLAUSIBILITY_FEEDBACK_LOCK:
        embedding = GENERATED_EMBEDDINGS.get(generation_id)
        if embedding is None:
            return jsonify({"error": "That generated image is no longer available to label."}), 404
        image = GENERATED_IMAGES.get(generation_id)
        if image is None:
            return jsonify({"error": "That generated image is no longer available to save."}), 404
        try:
            saved_image_path = persist_plausibility_feedback_image(
                generation_id, label, image
            )
        except Exception as error:
            return jsonify({"error": f"Could not save the feedback image: {error}"}), 500
        PLAUSIBILITY_FEEDBACK[generation_id] = (label, embedding.copy())
        persist_plausibility_feedback()
        generated_items = list(GENERATED_EMBEDDINGS.items())

    scores = {
        identifier: score_generated_embedding(generated_embedding)
        for identifier, generated_embedding in generated_items
    }
    good_embeddings, bad_embeddings = plausibility_feedback_arrays()
    good_count = 0 if good_embeddings is None else int(len(good_embeddings))
    bad_count = 0 if bad_embeddings is None else int(len(bad_embeddings))
    return jsonify(
        {
            "saved": True,
            "generation_id": generation_id,
            "label": label,
            "saved_image": str(saved_image_path),
            "good_count": good_count,
            "bad_count": bad_count,
            "calibration_active": good_count > 0 and bad_count > 0,
            "scores": scores,
        }
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    payload = request.get_json(silent=True) or {}
    projection = payload.get("projection", "PCA")
    x = float(payload.get("x"))
    y = float(payload.get("y"))
    raw_feature_idx = payload.get("feature_idx", 126)
    feature_idx = None if raw_feature_idx is None else int(raw_feature_idx)
    if feature_idx is not None and not 0 <= feature_idx < LATENT_DIM:
        return jsonify({"error": "feature_idx is outside the latent feature range."}), 400
    real_guidance_requested = bool(payload.get("real_guidance", False))
    raw_candidate_ids = payload.get("candidate_ids")

    candidate_ids = None
    if raw_candidate_ids is not None:
        if not isinstance(raw_candidate_ids, list):
            return jsonify({"error": "candidate_ids must be a list of point IDs."}), 400

        candidate_ids = []
        seen_ids = set()
        for raw_id in raw_candidate_ids:
            point_id = int(raw_id)
            if 0 <= point_id < len(df) and point_id not in seen_ids:
                candidate_ids.append(point_id)
                seen_ids.add(point_id)

        if not candidate_ids:
            return jsonify({"error": "The selected generation region contains no valid points."}), 400

    projection_map = {
        "PCA": ("PC1", "PC2"),
        "t-SNE": ("TSNE1", "TSNE2"),
        "UMAP": ("UMAP1", "UMAP2"),
    }
    x_col, y_col = projection_map.get(projection, ("PC1", "PC2"))

    clicked_vector, clicked_neighbor_ids, clicked_neighbor_weights = interpolate_latent_from_click(
        x,
        y,
        x_col,
        y_col,
        k=5,
        candidate_indices=candidate_ids,
    )

    # A 2D projection click can produce an off-manifold latent. Detect the
    # closest anatomical level, restrict the search to that exact level, use
    # the two closest real training latents with squared inverse-distance
    # weighting, and project completely onto the learned CT manifold.
    safe_vector = pull_toward_real_latents(
        clicked_vector.reshape(1, LATENT_DIM),
        LATENT_BANK,
        neighbors=MANIFOLD_NEIGHBORS,
        blend=MANIFOLD_BLEND,
        slice_levels=SLICE_LEVELS,
    )[0]
    guidance_indices = (
        np.asarray(candidate_ids, dtype=np.int64)
        if candidate_ids is not None
        else None
    )
    if real_guidance_requested:
        safe_vector, real_guidance = apply_real_feature_guidance(
            safe_vector, guidance_indices
        )
    else:
        real_guidance = {
            "applied": False,
            "strength": 0.0,
            "adjusted_features": [],
            "adjusted_feature_count": 0,
        }

    squared_distances = np.sum((LATENT_BANK - clicked_vector[None, :]) ** 2, axis=1)
    detected_slice_level = int(SLICE_LEVELS[int(np.argmin(squared_distances))])
    same_level_bank_indices = np.flatnonzero(SLICE_LEVELS == detected_slice_level)
    safe_order = np.argsort(
        squared_distances[same_level_bank_indices], kind="stable"
    )[:MANIFOLD_NEIGHBORS]
    safe_bank_indices = same_level_bank_indices[safe_order]
    safe_weights = 1.0 / np.maximum(squared_distances[safe_bank_indices], 1e-12)
    safe_weights = safe_weights / safe_weights.sum()

    # Map the selected training-bank vectors to visible real dashboard points
    # at the same level so returned IDs remain valid for linked-view metadata.
    real_rows = REAL_ROW_INDICES
    if "slice_idx" in df.columns:
        level_mask = (
            df.iloc[real_rows]["slice_idx"].to_numpy(dtype=np.int32)
            == detected_slice_level
        )
        same_level_real_rows = real_rows[level_mask]
        if len(same_level_real_rows) > 0:
            real_rows = same_level_real_rows

    visible_neighbor_ids = []
    visible_latents = X_raw[real_rows].astype(np.float32)
    for bank_index in safe_bank_indices:
        visible_distances = np.sum(
            (visible_latents - LATENT_BANK[int(bank_index)][None, :]) ** 2,
            axis=1,
        )
        for local_index in np.argsort(visible_distances, kind="stable"):
            point_id = int(real_rows[int(local_index)])
            if point_id not in visible_neighbor_ids:
                visible_neighbor_ids.append(point_id)
                break

    # Preserve the exact visible points used for the first latent interpolation.
    # These are also the points highlighted in red by the linked projections.
    contributors = []
    for point_id, weight in zip(
        clicked_neighbor_ids.tolist(), clicked_neighbor_weights.tolist()
    ):
        row = df.iloc[int(point_id)]
        contributor_src, _ = load_selected_image(row)
        contributors.append(
            {
                "point_id": int(point_id),
                "type": str(row["type"]),
                "slice_idx": (
                    int(row["slice_idx"])
                    if "slice_idx" in row and pd.notna(row["slice_idx"])
                    else None
                ),
                "filename": (
                    os.path.basename(str(row["volume_file"]))
                    if "volume_file" in row
                    else os.path.basename(str(row["full_path"]))
                    if "full_path" in row
                    else "unknown"
                ),
                "weight": float(weight),
                "img_src": contributor_src,
            }
        )

    # Only the non-GAN CT-VAE decoder produces pixels; no source CT images are
    # blended into the result.
    generated_image = decode_latent_to_array(safe_vector)
    contribution_overlays = ct_contributor_region_overlays(
        generated_image,
        clicked_vector,
        clicked_neighbor_ids,
        clicked_neighbor_weights,
        guidance_indices,
        real_guidance_requested,
        feature_idx,
    )
    for contributor, overlay_src in zip(contributors, contribution_overlays):
        contributor["contribution_src"] = overlay_src
    img_src = array_to_base64(generated_image)
    generation_id = uuid4().hex
    GENERATED_IMAGES[generation_id] = generated_image.copy()
    while len(GENERATED_IMAGES) > MAX_GENERATED_EMBEDDINGS:
        GENERATED_IMAGES.popitem(last=False)
    if feature_idx is None:
        gradcam_src, feature_value = None, None
    else:
        gradcam_src, feature_value = generated_gradcam_to_base64(
            generated_image, feature_idx
        )

    if plausibility_scorer is None:
        plausibility = {
            "available": False,
            "label": "Unavailable",
            "reason": "The ResNet18 plausibility scorer could not be loaded.",
        }
        plausibility_info = "Plausibility check: unavailable"
    else:
        try:
            generated_embedding = plausibility_scorer.embed(generated_image)
            with PLAUSIBILITY_FEEDBACK_LOCK:
                GENERATED_EMBEDDINGS[generation_id] = generated_embedding
                while len(GENERATED_EMBEDDINGS) > MAX_GENERATED_EMBEDDINGS:
                    GENERATED_EMBEDDINGS.popitem(last=False)
            plausibility = score_generated_embedding(generated_embedding)
            calibration_description = (
                "user-approved/rejected generated anatomy"
                if plausibility["calibration_mode"] == "user_feedback"
                else "real/fake reference anatomy (feedback needs one good and one bad example)"
            )
            interpretation_description = (
                "user-calibrated ResNet18 anatomical similarity, not clinical validation"
                if plausibility["calibration_mode"] == "user_feedback"
                else "reference-calibrated anatomical similarity, not clinical validation"
            )
            plausibility_info = (
                "Plausibility check:\n"
                f"{plausibility['label']}: anatomy plausibility "
                f"{plausibility['percentage']:.1f}%\n"
                f"Calibration: {calibration_description}\n"
                f"Raw ResNet18 top-5 similarity: {plausibility['raw_similarity_percentage']:.1f}%\n"
                f"Reference anatomy threshold: {plausibility['anatomy_threshold_percentage']:.1f}%\n"
                f"Closest-real similarity: {plausibility['real_similarity_percentage']:.1f}%\n"
                f"Closest-generated similarity: {plausibility['fake_similarity_percentage']:.1f}%\n"
                f"Nearest reference source: {plausibility['nearest_reference_source']}\n"
                f"Model: {plausibility['model']}\n"
                f"Reference images: {plausibility['reference_samples']}\n"
                f"Interpretation: {interpretation_description}"
            )
        except Exception as plausibility_error:
            plausibility = {
                "available": False,
                "label": "Unavailable",
                "reason": str(plausibility_error),
            }
            plausibility_info = "Plausibility check: unavailable for this image"

    guidance_info = (
        f"Real-feature guidance: {'applied' if real_guidance['applied'] else 'not requested'}\n"
        f"Generated-associated features adjusted: {real_guidance['adjusted_feature_count']}\n"
        f"Strongest adjusted features: {real_guidance['adjusted_features']}\n"
    )
    if real_guidance["applied"]:
        guidance_info += (
            f"Anatomy anchor: {real_guidance['anatomy_anchor']} "
            f"at slice {real_guidance['anchor_slice_level']}\n"
            f"Generated-domain score: {real_guidance['before_score']:.4f} -> "
            f"{real_guidance['guided_score']:.4f} (feature guidance) -> "
            f"{real_guidance['after_score']:.4f} (real anchor)\n"
        )

    info = (
        f"Generated from {projection} using D3 interaction\n"
        f"Generation scope: {'selected region' if candidate_ids is not None else 'whole feature space'}\n"
        f"Display method: non-GAN CT-VAE decoder only\n"
        f"Source-image pixel interpolation: disabled\n\n"
        f"Coordinate:\n"
        f"x = {x:.4f}\n"
        f"y = {y:.4f}\n\n"
        f"Detected axial slice level: {detected_slice_level}\n"
        f"Same-level training-bank indices: {safe_bank_indices.tolist()}\n"
        f"Squared inverse-distance weights: "
        f"{np.round(safe_weights, 4).tolist()}\n"
        f"Manifold blend: {MANIFOLD_BLEND:.1f}\n"
        f"Latent reference count: {len(safe_bank_indices)}\n\n"
        "Contributor regions: leave-one-out latent counterfactual attribution; "
        "pre-anchor latent sensitivity is used only when hard manifold anchoring "
        "produces a near-zero spatial difference; source-feature Grad-CAM is used "
        "only for an individual contributor whose counterfactual signal is exactly zero\n\n"
        f"{guidance_info}\n"
        f"{plausibility_info}"
    )
    return jsonify(
        {
            "generation_id": generation_id,
            "img_src": img_src,
            "gradcam_src": gradcam_src,
            "feature_idx": feature_idx,
            "feature_value": feature_value,
            "real_guidance": real_guidance,
            "info": info,
            "neighbor_ids": clicked_neighbor_ids.astype(int).tolist(),
            "contributors": contributors,
            "plausibility": plausibility,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="127.0.0.1", port=5000)
