from __future__ import annotations

import base64
import io
import json
import os
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from threading import Lock
from uuid import uuid4

import cv2
import numpy as np
import torch
from flask import jsonify, request
from PIL import Image, ImageOps
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch.nn as nn
import umap


FACE_CACHE_VERSION = 2
FACE_SAMPLE_LIMIT = 900
FACE_IMAGE_SIZE = 128
FACE_LATENT_DIM = 128
FACE_NEAREST_ANCHOR = 0.18
FACE_SELECTED_CONTRIBUTOR_BOOST = 2.0
MAX_RECENT_FACE_GENERATIONS = 100
FACE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceVAE(nn.Module):
    """Architecture used by Face_train.ipynb and best_face_vae.pt."""

    def __init__(self, latent_dim: int = FACE_LATENT_DIM):
        super().__init__()
        encoder = []
        channels = [3, 32, 64, 128, 256, 256]
        for cin, cout in zip(channels[:-1], channels[1:]):
            encoder.extend(
                [
                    nn.Conv2d(cin, cout, 4, stride=2, padding=1),
                    nn.GroupNorm(8, cout),
                    nn.SiLU(),
                ]
            )
        self.encoder = nn.Sequential(*encoder)
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 256 * 4 * 4)

        decoder = []
        channels = [256, 256, 128, 64, 32, 16]
        for cin, cout in zip(channels[:-1], channels[1:]):
            decoder.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(cin, cout, 3, padding=1),
                    nn.GroupNorm(8, cout),
                    nn.SiLU(),
                ]
            )
        decoder.extend([nn.Conv2d(16, 3, 3, padding=1), nn.Sigmoid()])
        self.decoder = nn.Sequential(*decoder)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-12.0, 8.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).reshape(-1, 256, 4, 4)
        return self.decoder(h)


def _image_data_url(array: np.ndarray) -> str:
    image = Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class FaceWorkspace:
    def __init__(self, project_dir: Path):
        self.project_dir = Path(project_dir)
        self.dataset_dir = self.project_dir / "Families In the Wild (FIW) Datasets & Derivatives"
        self.image_root = self.dataset_dir / "train"
        if not self.image_root.is_dir():
            self.image_root = self.dataset_dir / "train-faces"
        self.checkpoint_path = self.project_dir / "best_face_vae.pt"
        self.cache_path = self.project_dir / "backend" / "models" / "face_workspace_cache.npz"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: FaceVAE | None = None
        self.ready = False
        self.lock = Lock()
        self.paths: list[Path] = []
        self.relative_paths: list[str] = []
        self.families: list[str] = []
        self.people: list[str] = []
        self.latents = np.empty((0, FACE_LATENT_DIM), dtype=np.float32)
        self.latent_mean = np.zeros(FACE_LATENT_DIM, dtype=np.float32)
        self.latent_std = np.ones(FACE_LATENT_DIM, dtype=np.float32)
        self.projections: dict[str, np.ndarray] = {}
        self.cluster_labels = np.empty(0, dtype=np.int32)
        self.generated_faces: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.generated_lock = Lock()

    def ensure_ready(self) -> None:
        if self.ready:
            return
        with self.lock:
            if self.ready:
                return
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"Face VAE checkpoint not found: {self.checkpoint_path}")
            if not self.image_root.is_dir():
                raise FileNotFoundError(f"FIW face image directory not found: {self.image_root}")
            self._load_model()
            if not self._load_cache():
                self._build_cache()
            self.ready = True

    def _load_model(self) -> None:
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
        latent_dim = int(config.get("latent_dim", FACE_LATENT_DIM))
        if latent_dim != FACE_LATENT_DIM:
            raise ValueError(f"Expected a 128-D face checkpoint, received {latent_dim}-D.")
        state = checkpoint.get("model_state", checkpoint)
        self.model = FaceVAE(latent_dim).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()

    def _cache_signature(self) -> tuple[int, int]:
        stat = self.checkpoint_path.stat()
        return int(stat.st_size), int(stat.st_mtime_ns)

    def _load_cache(self) -> bool:
        if not self.cache_path.is_file():
            return False
        try:
            cache = np.load(self.cache_path, allow_pickle=False)
            size, modified = self._cache_signature()
            if int(cache["version"]) != FACE_CACHE_VERSION:
                return False
            if int(cache["checkpoint_size"]) != size or int(cache["checkpoint_mtime_ns"]) != modified:
                return False
            relative_paths = cache["relative_paths"].astype(str).tolist()
            paths = [self.image_root / value for value in relative_paths]
            if not paths or any(not path.is_file() for path in paths[:10]):
                return False
            self.relative_paths = relative_paths
            self.paths = paths
            self.families = cache["families"].astype(str).tolist()
            self.people = cache["people"].astype(str).tolist()
            self.latents = cache["latents"].astype(np.float32)
            self.latent_mean = cache["latent_mean"].astype(np.float32)
            self.latent_std = cache["latent_std"].astype(np.float32)
            self.projections = {
                "PCA": cache["pca"].astype(np.float32),
                "t-SNE": cache["tsne"].astype(np.float32),
                "UMAP": cache["umap"].astype(np.float32),
            }
            self.cluster_labels = cache["cluster_labels"].astype(np.int32)
            return True
        except Exception:
            return False

    def _balanced_paths(self) -> list[Path]:
        groups: dict[str, list[Path]] = defaultdict(list)
        for path in sorted(self.image_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in FACE_EXTENSIONS:
                continue
            relative = path.relative_to(self.image_root)
            family = next(
                (part.upper() for part in relative.parts if re.fullmatch(r"F\d+", part, re.I)),
                "UNKNOWN",
            )
            groups[family].append(path)

        selected: list[Path] = []
        depth = 0
        ordered_families = sorted(groups)
        while len(selected) < FACE_SAMPLE_LIMIT:
            added = False
            for family in ordered_families:
                values = groups[family]
                if depth < len(values):
                    selected.append(values[depth])
                    added = True
                    if len(selected) >= FACE_SAMPLE_LIMIT:
                        break
            if not added:
                break
            depth += 1
        if not selected:
            raise RuntimeError(f"No face images found under {self.image_root}")
        return selected

    @staticmethod
    def _metadata(relative: Path) -> tuple[str, str]:
        family = next(
            (part.upper() for part in relative.parts if re.fullmatch(r"F\d+", part, re.I)),
            "UNKNOWN",
        )
        person = next(
            (part.upper() for part in relative.parts if re.fullmatch(r"MID\d+", part, re.I)),
            "",
        )
        return family, person

    @staticmethod
    def _load_rgb(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.fit(
                image,
                (FACE_IMAGE_SIZE, FACE_IMAGE_SIZE),
                method=Image.Resampling.BILINEAR,
            )
            return np.asarray(image, dtype=np.uint8)

    def _encode_paths(self, paths: list[Path]) -> np.ndarray:
        assert self.model is not None
        batches = []
        with torch.inference_mode():
            for start in range(0, len(paths), 32):
                images = [self._load_rgb(path) for path in paths[start : start + 32]]
                batch = np.stack(images).astype(np.float32) / 255.0
                tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(self.device)
                mu, _ = self.model.encode(tensor)
                batches.append(mu.cpu().numpy())
        return np.concatenate(batches).astype(np.float32)

    def _build_cache(self) -> None:
        self.paths = self._balanced_paths()
        self.relative_paths = [str(path.relative_to(self.image_root)) for path in self.paths]
        metadata = [self._metadata(Path(value)) for value in self.relative_paths]
        self.families = [item[0] for item in metadata]
        self.people = [item[1] for item in metadata]
        self.latents = self._encode_paths(self.paths)
        self.latent_mean = self.latents.mean(axis=0).astype(np.float32)
        self.latent_std = np.maximum(self.latents.std(axis=0), 1e-6).astype(np.float32)
        standardized = (self.latents - self.latent_mean) / self.latent_std

        self.projections["PCA"] = PCA(n_components=3, random_state=42).fit_transform(standardized).astype(np.float32)
        perplexity = min(30.0, max(5.0, (len(standardized) - 1) / 3.0))
        self.projections["t-SNE"] = TSNE(
            n_components=3,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            max_iter=750,
            random_state=42,
        ).fit_transform(standardized).astype(np.float32)
        self.projections["UMAP"] = umap.UMAP(
            n_components=3,
            n_neighbors=15,
            min_dist=0.12,
            metric="euclidean",
            random_state=42,
        ).fit_transform(standardized).astype(np.float32)

        cluster_space = StandardScaler().fit_transform(self.projections["UMAP"])
        neighbor_count = min(7, len(cluster_space))
        neighbor_distances = NearestNeighbors(n_neighbors=neighbor_count).fit(cluster_space).kneighbors()[0][:, -1]
        # A lower k-distance percentile keeps the face gallery meaningfully
        # separated instead of merging almost every portrait into one group.
        eps = float(np.percentile(neighbor_distances, 35))
        self.cluster_labels = DBSCAN(eps=max(eps, 0.12), min_samples=6).fit_predict(cluster_space).astype(np.int32)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        size, modified = self._cache_signature()
        temporary = self.cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            version=np.asarray(FACE_CACHE_VERSION),
            checkpoint_size=np.asarray(size),
            checkpoint_mtime_ns=np.asarray(modified),
            relative_paths=np.asarray(self.relative_paths),
            families=np.asarray(self.families),
            people=np.asarray(self.people),
            latents=self.latents,
            latent_mean=self.latent_mean,
            latent_std=self.latent_std,
            pca=self.projections["PCA"],
            tsne=self.projections["t-SNE"],
            umap=self.projections["UMAP"],
            cluster_labels=self.cluster_labels,
        )
        os.replace(temporary, self.cache_path)

    def _decode(self, latent: np.ndarray) -> np.ndarray:
        assert self.model is not None
        tensor = torch.from_numpy(np.asarray(latent, dtype=np.float32)[None]).to(self.device)
        with torch.inference_mode():
            image = self.model.decode(tensor)[0].cpu().permute(1, 2, 0).numpy()
        return np.clip(image * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def _enhance_generated_face(image: np.ndarray) -> np.ndarray:
        """Present a decoder-only face more clearly without copying source pixels."""
        enlarged = cv2.resize(
            np.asarray(image, dtype=np.uint8),
            (FACE_IMAGE_SIZE * 2, FACE_IMAGE_SIZE * 2),
            interpolation=cv2.INTER_LANCZOS4,
        )

        # Improve local luminance contrast conservatively so skin tones remain
        # natural and smooth VAE gradients do not turn into ringing artifacts.
        lab = cv2.cvtColor(enlarged, cv2.COLOR_RGB2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        equalized = cv2.createCLAHE(clipLimit=1.45, tileGridSize=(8, 8)).apply(lightness)
        contrast_rgb = cv2.cvtColor(
            cv2.merge((equalized, channel_a, channel_b)), cv2.COLOR_LAB2RGB
        )
        toned = cv2.addWeighted(enlarged, 0.72, contrast_rgb, 0.28, 0)

        # A restrained unsharp mask makes eyes, mouth, hair, and jaw contours
        # more legible while keeping the output recognizably VAE-generated.
        softened = cv2.GaussianBlur(toned, (0, 0), sigmaX=1.05, sigmaY=1.05)
        sharpened = cv2.addWeighted(toned, 1.58, softened, -0.58, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    @staticmethod
    def _sharpen_displayed_generated_face(image: np.ndarray) -> np.ndarray:
        """Apply a stronger generated-face-only multi-scale unsharp mask."""
        source = np.asarray(image, dtype=np.uint8)

        # The wider pass restores definition to the VAE's soft facial
        # structure; the finer pass makes eyes, lips, teeth, and hair edges
        # more prominent without altering the generated face geometry.
        wide_blur = cv2.GaussianBlur(
            source, (0, 0), sigmaX=2.05, sigmaY=2.05
        )
        structural = cv2.addWeighted(source, 2.38, wide_blur, -1.38, 0)
        fine_blur = cv2.GaussianBlur(
            structural, (0, 0), sigmaX=0.68, sigmaY=0.68
        )
        sharpened = cv2.addWeighted(
            structural, 1.42, fine_blur, -0.42, 0
        )

        # Add generated-image-only local luminance definition, then retain a
        # small amount of the pre-sharpened image to control edge halos.
        lab = cv2.cvtColor(sharpened, cv2.COLOR_RGB2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        local_lightness = cv2.createCLAHE(
            clipLimit=1.30, tileGridSize=(8, 8)
        ).apply(lightness)
        locally_defined = cv2.cvtColor(
            cv2.merge((local_lightness, channel_a, channel_b)),
            cv2.COLOR_LAB2RGB,
        )
        defined = cv2.addWeighted(sharpened, 0.78, locally_defined, 0.22, 0)
        controlled = cv2.addWeighted(defined, 0.95, source, 0.05, 0)
        return np.clip(controlled, 0, 255).astype(np.uint8)

    def _feature_influence(self, latent: np.ndarray, feature_idx: int, base: np.ndarray | None = None) -> str:
        delta = float(max(self.latent_std[feature_idx] * 0.65, 0.08))
        lower = np.asarray(latent, dtype=np.float32).copy()
        upper = lower.copy()
        lower[feature_idx] -= delta
        upper[feature_idx] += delta
        difference = np.abs(self._decode(upper).astype(np.float32) - self._decode(lower).astype(np.float32)).mean(axis=2)
        difference = difference - difference.min()
        difference = difference / max(float(difference.max()), 1e-6)
        heat = cv2.applyColorMap(np.uint8(difference * 255.0), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        if base is None:
            base = self._decode(latent)
        if heat.shape[:2] != base.shape[:2]:
            heat = cv2.resize(
                heat,
                (base.shape[1], base.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )
        overlay = np.clip(base.astype(np.float32) * 0.62 + heat.astype(np.float32) * 0.38, 0, 255).astype(np.uint8)
        return _image_data_url(overlay)

    def point_records(self) -> list[dict]:
        pca = self.projections["PCA"]
        tsne = self.projections["t-SNE"]
        umap_values = self.projections["UMAP"]
        return [
            {
                "id": index,
                "type": "face",
                "family": self.families[index],
                "person": self.people[index],
                "filename": Path(self.relative_paths[index]).name,
                "cluster": int(self.cluster_labels[index]),
                "PC1": float(pca[index, 0]),
                "PC2": float(pca[index, 1]),
                "PC3": float(pca[index, 2]),
                "TSNE1": float(tsne[index, 0]),
                "TSNE2": float(tsne[index, 1]),
                "TSNE3": float(tsne[index, 2]),
                "UMAP1": float(umap_values[index, 0]),
                "UMAP2": float(umap_values[index, 1]),
                "UMAP3": float(umap_values[index, 2]),
            }
            for index in range(len(self.paths))
        ]

    def clusters(self) -> list[dict]:
        clusters = []
        for cluster_id in sorted(int(value) for value in np.unique(self.cluster_labels)):
            indices = np.flatnonzero(self.cluster_labels == cluster_id)
            if cluster_id == -1 and len(indices) > 80:
                indices = indices[:80]
            family_count = len({self.families[int(index)] for index in indices})
            clusters.append(
                {
                    "id": cluster_id,
                    "label": "Noise / edge cases" if cluster_id == -1 else f"Cluster {cluster_id}",
                    "ids": indices.astype(int).tolist(),
                    "images": int(len(indices)),
                    "families": int(family_count),
                }
            )
        return clusters

    def bootstrap(self) -> dict:
        self.ensure_ready()
        unique_clusters = [value for value in np.unique(self.cluster_labels) if value >= 0]
        return {
            "dataset": "face",
            "datasetLabel": "Face Images",
            "stats": {
                "images": int(len(self.paths)),
                "families": int(len(set(self.families))),
                "latentFeatures": FACE_LATENT_DIM,
                "linkedViews": 3,
            },
            "featureOptions": [f"f{index:03d}" for index in range(FACE_LATENT_DIM)],
            "points": self.point_records(),
            "clusters": self.clusters(),
            "clusterCount": int(len(unique_clusters)),
            "appBuild": "face-workspace-v1",
        }

    def image_payload(self, point_id: int) -> dict:
        self.ensure_ready()
        if not 0 <= point_id < len(self.paths):
            raise IndexError("Face point ID is outside the sampled workspace.")
        image = self._load_rgb(self.paths[point_id])
        return {
            "point_id": point_id,
            "img_src": _image_data_url(image),
            "family": self.families[point_id],
            "person": self.people[point_id],
            "filename": Path(self.relative_paths[point_id]).name,
            "info": f"{self.families[point_id]} · {self.people[point_id] or 'unknown person'} · {Path(self.relative_paths[point_id]).name}",
        }

    def influence_payload(self, point_id: int, feature_idx: int) -> dict:
        self.ensure_ready()
        if not 0 <= feature_idx < FACE_LATENT_DIM:
            raise ValueError("Feature index is outside the 128-D face latent space.")
        image = self._load_rgb(self.paths[point_id])
        return {
            "point_id": point_id,
            "feature_idx": feature_idx,
            "influence_src": self._feature_influence(self.latents[point_id], feature_idx, image),
            "feature_value": float(self.latents[point_id, feature_idx]),
        }

    def generated_influence_payload(
        self, generation_id: str, feature_idx: int
    ) -> dict:
        self.ensure_ready()
        if not 0 <= feature_idx < FACE_LATENT_DIM:
            raise ValueError("Feature index is outside the 128-D face latent space.")
        with self.generated_lock:
            generated_entry = self.generated_faces.get(generation_id)
        if generated_entry is None:
            raise KeyError("That generated face is no longer available.")
        latent, generated = generated_entry
        return {
            "generation_id": generation_id,
            "feature_idx": feature_idx,
            "influence_src": self._feature_influence(
                latent, feature_idx, generated
            ),
        }

    def _latent_from_contributors(
        self, neighbor_ids: np.ndarray, weights: np.ndarray
    ) -> np.ndarray:
        """Interpolate contributors while preserving a plausible latent radius."""
        interpolated = np.tensordot(
            weights.astype(np.float32),
            self.latents[neighbor_ids],
            axes=(0, 0),
        )
        centered_neighbors = (
            self.latents[neighbor_ids] - self.latent_mean[None, :]
        )
        target_radius = float(
            np.dot(weights, np.linalg.norm(centered_neighbors, axis=1))
        )
        centered_interpolation = interpolated - self.latent_mean
        current_radius = float(np.linalg.norm(centered_interpolation))
        if current_radius > 1e-6 and target_radius > 1e-6:
            radius_preserved = self.latent_mean + centered_interpolation * (
                target_radius / current_radius
            )
        else:
            radius_preserved = interpolated
        latent = (
            (1.0 - FACE_NEAREST_ANCHOR) * radius_preserved
            + FACE_NEAREST_ANCHOR
            * self.latents[int(neighbor_ids[0])]
        )
        lower = self.latent_mean - 3.0 * self.latent_std
        upper = self.latent_mean + 3.0 * self.latent_std
        return np.clip(latent, lower, upper).astype(np.float32)

    def _contributor_region_overlays(
        self,
        full_image: np.ndarray,
        neighbor_ids: np.ndarray,
        weights: np.ndarray,
    ) -> list[str]:
        """Leave-one-out latent attribution overlaid on each source portrait."""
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
            counterfactual_latent = self._latent_from_contributors(
                remaining_ids, remaining_weights
            )
            counterfactual = self._enhance_generated_face(
                self._decode(counterfactual_latent)
            )
            difference = np.mean(
                np.abs(
                    full_image.astype(np.float32)
                    - counterfactual.astype(np.float32)
                ),
                axis=2,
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
        for point_id, difference in zip(
            neighbor_ids.tolist(), difference_maps
        ):
            strength = np.clip(difference / scale, 0.0, 1.0)
            strength = np.power(strength, 0.72)
            heat = cv2.applyColorMap(
                np.uint8(strength * 255.0), cv2.COLORMAP_JET
            )
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            source = cv2.resize(
                self._load_rgb(self.paths[int(point_id)]),
                (full_image.shape[1], full_image.shape[0]),
                interpolation=cv2.INTER_LANCZOS4,
            )
            alpha = (0.58 * strength)[..., None]
            overlay = np.clip(
                source.astype(np.float32) * (1.0 - alpha)
                + heat.astype(np.float32) * alpha,
                0,
                255,
            ).astype(np.uint8)
            overlays.append(_image_data_url(overlay))
        return overlays

    def generate(self, payload: dict) -> dict:
        self.ensure_ready()
        projection = str(payload.get("projection", "t-SNE"))
        coordinates = self.projections.get(projection, self.projections["t-SNE"])
        click = np.asarray([float(payload["x"]), float(payload["y"])], dtype=np.float32)
        feature_idx = int(payload.get("feature_idx", 126))
        if not 0 <= feature_idx < FACE_LATENT_DIM:
            raise ValueError("Feature index is outside the 128-D face latent space.")

        raw_candidates = payload.get("candidate_ids")
        if raw_candidates is None:
            candidates = np.arange(len(self.paths), dtype=np.int64)
        else:
            candidates = np.asarray(
                sorted({int(value) for value in raw_candidates if 0 <= int(value) < len(self.paths)}),
                dtype=np.int64,
            )
            if len(candidates) == 0:
                raise ValueError("The selected face cluster contains no valid images.")

        distances = np.linalg.norm(coordinates[candidates, :2] - click[None], axis=1)
        local_order = np.argsort(distances, kind="stable")[: min(5, len(candidates))]
        neighbor_ids = candidates[local_order]
        neighbor_distances = distances[local_order]
        weights = 1.0 / np.maximum(neighbor_distances, 1e-5)
        preferred_raw = payload.get("preferred_contributor_id")
        preferred_contributor_id = None
        if preferred_raw is not None:
            preferred_contributor_id = int(preferred_raw)
            preferred_matches = np.flatnonzero(
                neighbor_ids == preferred_contributor_id
            )
            if len(preferred_matches) == 0:
                raise ValueError(
                    "The preferred face is not one of the selected contributors."
                )
            weights[int(preferred_matches[0])] *= FACE_SELECTED_CONTRIBUTOR_BOOST
        weights = weights / weights.sum()
        latent = self._latent_from_contributors(neighbor_ids, weights)
        influence_base = self._enhance_generated_face(self._decode(latent))
        generated = self._sharpen_displayed_generated_face(influence_base)
        generation_id = uuid4().hex
        with self.generated_lock:
            self.generated_faces[generation_id] = (
                latent.copy(),
                influence_base.copy(),
            )
            while len(self.generated_faces) > MAX_RECENT_FACE_GENERATIONS:
                self.generated_faces.popitem(last=False)

        contributors = []
        for point_id, weight in zip(neighbor_ids.tolist(), weights.tolist()):
            contributor = self.image_payload(int(point_id))
            contributor["weight"] = float(weight)
            contributors.append(contributor)
        contribution_overlays = self._contributor_region_overlays(
            influence_base,
            neighbor_ids,
            weights,
        )
        for contributor, overlay_src in zip(
            contributors, contribution_overlays
        ):
            contributor["contribution_src"] = overlay_src

        nearest_scale = float(np.median(NearestNeighbors(n_neighbors=2).fit(coordinates[:, :2]).kneighbors()[0][:, 1]))
        confidence = float(np.exp(-float(neighbor_distances[0]) / max(nearest_scale * 3.0, 1e-6)) * 100.0)
        return {
            "generation_id": generation_id,
            "img_src": _image_data_url(generated),
            "influence_src": self._feature_influence(
                latent, feature_idx, influence_base
            ),
            "feature_idx": feature_idx,
            "preferred_contributor_id": preferred_contributor_id,
            "neighbor_ids": neighbor_ids.astype(int).tolist(),
            "contributors": contributors,
            "confidence": max(0.0, min(100.0, confidence)),
            "info": (
                f"Generated from {projection} face feature space\n"
                f"Coordinate: x={click[0]:.4f}, y={click[1]:.4f}\n"
                f"Latent neighbors: {neighbor_ids.astype(int).tolist()}\n"
                f"Interpolation weights: {np.round(weights, 4).tolist()}\n"
                + (
                    f"Selected contributor weight boost: point {preferred_contributor_id} Ã—{FACE_SELECTED_CONTRIBUTOR_BOOST:.1f}\n"
                    if preferred_contributor_id is not None
                    else ""
                )
                + f"Nearest-face manifold anchor: {FACE_NEAREST_ANCHOR:.0%}\n"
                "Presentation enhancement: 2x Lanczos, local contrast, restrained sharpening\n"
                "Generated-face display: additional multi-scale sharpening\n"
                "Contributor regions: leave-one-out latent counterfactual attribution\n"
                "Decoder: best_face_vae.pt"
            ),
        }


def register_face_routes(app, project_dir: Path) -> FaceWorkspace:
    workspace = FaceWorkspace(project_dir)

    @app.get("/api/face/bootstrap")
    def face_bootstrap():
        try:
            return jsonify(workspace.bootstrap())
        except Exception as error:
            return jsonify({"error": str(error)}), 500

    @app.get("/api/face/image/<int:point_id>")
    def face_image(point_id: int):
        try:
            return jsonify(workspace.image_payload(point_id))
        except (IndexError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    @app.get("/api/face/influence/<int:point_id>")
    def face_influence(point_id: int):
        try:
            feature_idx = int(request.args.get("feature_idx", 126))
            return jsonify(workspace.influence_payload(point_id, feature_idx))
        except (IndexError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    @app.get("/api/face/generated-influence/<generation_id>")
    def face_generated_influence(generation_id: str):
        try:
            feature_idx = int(request.args.get("feature_idx", 126))
            return jsonify(
                workspace.generated_influence_payload(
                    generation_id, feature_idx
                )
            )
        except KeyError as error:
            return jsonify({"error": error.args[0]}), 404
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/api/face/generate")
    def face_generate():
        try:
            return jsonify(workspace.generate(request.get_json(silent=True) or {}))
        except (KeyError, TypeError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    return workspace
