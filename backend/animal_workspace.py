from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import umap
from flask import jsonify, request
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from face_workspace import (
    FACE_LATENT_DIM,
    FACE_NEAREST_ANCHOR,
    FaceWorkspace,
    _image_data_url,
)


ANIMAL_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ANIMAL_CACHE_VERSION = 6
ANIMAL_GALLERY_CLUSTERS = 9
# Keep generated animals on the learned image manifold without allowing the
# closest source image to dominate the result. The remaining latent component
# is blended from all five same-class contributors below.
ANIMAL_NEAREST_ANCHOR = 0.52
ANIMAL_WEIGHT_TEMPERATURE = 0.65


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.block(value)


class DownBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                4,
                stride=2,
                padding=1,
            ),
            ResidualBlock(output_channels),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class UpBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            ),
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            ResidualBlock(output_channels),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class ResidualAnimalAE(nn.Module):
    """Architecture used to train best_animal_model.pt."""

    def __init__(
        self,
        latent_dim: int = FACE_LATENT_DIM,
        variational: bool = True,
    ):
        super().__init__()
        self.variational = variational
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            ResidualBlock(32),
            DownBlock(32, 64),
            DownBlock(64, 128),
            DownBlock(128, 192),
            DownBlock(192, 256),
            DownBlock(256, 256),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = (
            nn.Linear(256 * 4 * 4, latent_dim)
            if variational
            else None
        )
        self.fc_decode = nn.Linear(latent_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            ResidualBlock(256),
            UpBlock(256, 256),
            UpBlock(256, 192),
            UpBlock(192, 128),
            UpBlock(128, 64),
            UpBlock(64, 32),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(value).flatten(1)
        mean = self.fc_mu(encoded)
        if self.variational:
            assert self.fc_logvar is not None
            log_variance = self.fc_logvar(encoded).clamp(-12.0, 8.0)
        else:
            log_variance = torch.zeros_like(mean)
        return mean, log_variance

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        decoded = self.fc_decode(latent).reshape(-1, 256, 4, 4)
        return self.decoder(decoded)


class AnimalWorkspace(FaceWorkspace):
    """Animal feature-space workspace with the same interactions as faces."""

    def __init__(self, project_dir: Path):
        super().__init__(project_dir)
        self.dataset_dir = self.project_dir / "Animals"
        self.image_root = self.dataset_dir / "animals"
        self.checkpoint_path = self.project_dir / "best_animal_model.pt"
        self.cache_path = (
            self.project_dir
            / "backend"
            / "models"
            / "animal_workspace_cache.npz"
        )
        self.model: ResidualAnimalAE | None = None
        self._appearance_signatures: dict[int, np.ndarray] = {}

    def _appearance_signature(self, point_id: int) -> np.ndarray:
        signature = self._appearance_signatures.get(int(point_id))
        if signature is None:
            image = self._load_rgb(self.paths[int(point_id)])
            signature = cv2.resize(
                image,
                (24, 24),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
            self._appearance_signatures[int(point_id)] = signature
        return signature

    def _distinct_contributor_indices(
        self,
        neighbor_ids: np.ndarray,
        weights: np.ndarray,
        limit: int,
    ) -> np.ndarray:
        ordered = np.argsort(weights)[::-1]
        selected: list[int] = []
        signatures: list[np.ndarray] = []
        for contributor_index in ordered.tolist():
            signature = self._appearance_signature(
                int(neighbor_ids[contributor_index])
            )
            if any(
                float(np.mean(np.abs(signature - existing))) < 7.0
                for existing in signatures
            ):
                continue
            selected.append(contributor_index)
            signatures.append(signature)
            if len(selected) == limit:
                break
        if len(selected) < min(limit, len(ordered)):
            for contributor_index in ordered.tolist():
                if contributor_index not in selected:
                    selected.append(contributor_index)
                if len(selected) == min(limit, len(ordered)):
                    break
        return np.asarray(selected, dtype=np.int64)

    def ensure_ready(self) -> None:
        if self.ready:
            return
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Animal checkpoint not found: {self.checkpoint_path}"
            )
        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"Animal image directory not found: {self.image_root}"
            )
        super().ensure_ready()

    def _load_model(self) -> None:
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        config = checkpoint.get("config", {})
        latent_dim = int(config.get("latent_dim", FACE_LATENT_DIM))
        if latent_dim != FACE_LATENT_DIM:
            raise ValueError(
                f"Expected a 128-D animal checkpoint, received {latent_dim}-D."
            )
        variational = bool(config.get("variational", True))
        self.model = ResidualAnimalAE(
            latent_dim=latent_dim,
            variational=variational,
        ).to(self.device)
        self.model.load_state_dict(checkpoint.get("model_state", checkpoint))
        self.model.eval()

    def _balanced_paths(self) -> list[Path]:
        selected: list[Path] = []
        for class_dir in sorted(self.image_root.iterdir()):
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in ANIMAL_EXTENSIONS:
                    selected.append(path)
        if not selected:
            raise RuntimeError(
                f"No animal images found under {self.image_root}"
            )
        return selected

    def _load_cache(self) -> bool:
        if not self.cache_path.is_file():
            return False
        try:
            cache = np.load(self.cache_path, allow_pickle=False)
            size, modified = self._cache_signature()
            if int(cache["version"]) != ANIMAL_CACHE_VERSION:
                return False
            if (
                int(cache["checkpoint_size"]) != size
                or int(cache["checkpoint_mtime_ns"]) != modified
            ):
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

    def _class_separated_projection(
        self,
        source: np.ndarray,
        arrangement: int,
    ) -> np.ndarray:
        """Create organic class islands anchored to the learned projection."""
        separated = np.zeros_like(source, dtype=np.float32)
        class_names = sorted(set(self.families))
        labels = np.asarray(self.families)
        class_indices = [
            np.flatnonzero(labels == class_name)
            for class_name in class_names
        ]
        anchors = np.asarray(
            [source[indices, :2].mean(axis=0) for indices in class_indices],
            dtype=np.float64,
        )
        anchors -= np.median(anchors, axis=0, keepdims=True)

        # Preserve the shape and relative placement learned by each projection,
        # scaling only enough to make its typical neighboring classes legible.
        pairwise = np.linalg.norm(
            anchors[:, None, :] - anchors[None, :, :],
            axis=2,
        )
        pairwise[pairwise == 0] = np.inf
        typical_neighbor_gap = max(
            float(np.median(pairwise.min(axis=1))),
            1e-6,
        )
        anchors *= 7.4 / typical_neighbor_gap

        raw_spreads = []
        for indices in class_indices:
            local = source[indices, :2] - source[indices, :2].mean(axis=0)
            raw_spreads.append(
                max(
                    float(np.percentile(np.linalg.norm(local, axis=1), 90)),
                    1e-6,
                )
            )
        typical_spread = max(float(np.median(raw_spreads)), 1e-6)
        radii = np.clip(
            1.55 + 0.65 * np.sqrt(np.asarray(raw_spreads) / typical_spread),
            1.65,
            2.75,
        )

        # Resolve only overlaps, with a weak spring toward the true projected
        # centroid. Unlike a grid, this produces irregular but reproducible
        # placement driven by the model's class-to-class relationships.
        centers = anchors.copy()
        for iteration in range(360):
            spring_strength = 0.018 if iteration < 250 else 0.0
            forces = (anchors - centers) * spring_strength
            for left in range(len(centers) - 1):
                for right in range(left + 1, len(centers)):
                    delta = centers[right] - centers[left]
                    distance = float(np.linalg.norm(delta))
                    minimum_gap = radii[left] + radii[right] + 0.9
                    if distance >= minimum_gap:
                        continue
                    if distance < 1e-8:
                        angle = (
                            (left * 37 + right * 17 + arrangement * 53)
                            % 360
                        ) * np.pi / 180.0
                        direction = np.asarray(
                            [np.cos(angle), np.sin(angle)],
                            dtype=np.float64,
                        )
                    else:
                        direction = delta / distance
                    push = (minimum_gap - distance) * 0.52
                    forces[left] -= direction * push
                    forces[right] += direction * push
            centers += np.clip(forces, -1.25, 1.25) * 0.48

        centers -= centers.mean(axis=0, keepdims=True)

        for class_index, indices in enumerate(class_indices):
            local = source[indices, :2] - source[indices, :2].mean(axis=0)
            local /= raw_spreads[class_index]
            local_norm = np.linalg.norm(local, axis=1, keepdims=True)
            local /= np.maximum(local_norm, 1.0)

            # A small deterministic rotation prevents aligned local axes while
            # retaining every class's internal projected structure.
            angle = (
                class_index * 0.271 + arrangement * 0.613
            ) % (2.0 * np.pi)
            rotation = np.asarray(
                [
                    [np.cos(angle), -np.sin(angle)],
                    [np.sin(angle), np.cos(angle)],
                ],
                dtype=np.float64,
            )
            local = local @ rotation.T
            local *= radii[class_index]
            separated[indices, :2] = centers[class_index] + local

        depth = source[:, 2].astype(np.float64)
        depth -= np.median(depth)
        depth_scale = max(float(np.percentile(np.abs(depth), 95)), 1e-6)
        separated[:, 2] = np.clip(depth / depth_scale, -1.25, 1.25) * 24.0
        return separated

    def _build_cache(self) -> None:
        self.paths = self._balanced_paths()
        self.relative_paths = [
            str(path.relative_to(self.image_root)) for path in self.paths
        ]
        metadata = [
            self._metadata(Path(value)) for value in self.relative_paths
        ]
        self.families = [item[0] for item in metadata]
        self.people = [item[1] for item in metadata]
        self.latents = self._encode_paths(self.paths)
        self.latent_mean = self.latents.mean(axis=0).astype(np.float32)
        self.latent_std = np.maximum(
            self.latents.std(axis=0),
            1e-6,
        ).astype(np.float32)
        standardized = (
            self.latents - self.latent_mean
        ) / self.latent_std

        raw_pca = PCA(
            n_components=3,
            random_state=42,
        ).fit_transform(standardized).astype(np.float32)
        raw_tsne = TSNE(
            n_components=3,
            perplexity=30.0,
            init="pca",
            learning_rate="auto",
            max_iter=750,
            random_state=42,
        ).fit_transform(standardized).astype(np.float32)
        raw_umap = umap.UMAP(
            n_components=3,
            n_neighbors=15,
            min_dist=0.12,
            metric="euclidean",
            random_state=42,
        ).fit_transform(standardized).astype(np.float32)

        self.projections = {
            "PCA": self._class_separated_projection(raw_pca, 0),
            "t-SNE": self._class_separated_projection(raw_tsne, 1),
            "UMAP": self._class_separated_projection(raw_umap, 2),
        }
        # Keep the gallery at its existing nine-card scale even though the
        # projection now contains six times as many points. Class-specific
        # separation remains a presentation layer for the projection views.
        self.cluster_labels = KMeans(
            n_clusters=ANIMAL_GALLERY_CLUSTERS,
            random_state=42,
            n_init=10,
        ).fit_predict(standardized).astype(np.int32)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        size, modified = self._cache_signature()
        temporary = self.cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            version=np.asarray(ANIMAL_CACHE_VERSION),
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

    @staticmethod
    def _metadata(relative: Path) -> tuple[str, str]:
        animal_class = relative.parts[0] if relative.parts else "unknown"
        return animal_class, ""

    def _latent_from_contributors(
        self,
        neighbor_ids: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Create a clear same-class blend without reproducing one exemplar."""
        # Inverse-distance weights can be extremely peaked when the click is
        # close to one point. Temper them so every displayed contributor has a
        # meaningful effect on the generated animal.
        blend_weights = np.power(
            np.maximum(weights.astype(np.float32), 1e-8),
            ANIMAL_WEIGHT_TEMPERATURE,
        )
        ordered = np.argsort(blend_weights)[::-1]
        unique_signatures: list[np.ndarray] = []
        for contributor_index in ordered.tolist():
            signature = self._appearance_signature(
                int(neighbor_ids[contributor_index])
            )
            if any(
                float(np.mean(np.abs(signature - existing))) < 7.0
                for existing in unique_signatures
            ):
                blend_weights[contributor_index] *= 0.10
            else:
                unique_signatures.append(signature)
        blend_weights /= max(float(blend_weights.sum()), 1e-8)
        interpolated = np.tensordot(
            blend_weights,
            self.latents[neighbor_ids],
            axes=(0, 0),
        )
        centered_neighbors = (
            self.latents[neighbor_ids] - self.latent_mean[None, :]
        )
        target_radius = float(
            np.dot(
                blend_weights,
                np.linalg.norm(centered_neighbors, axis=1),
            )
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
            (1.0 - ANIMAL_NEAREST_ANCHOR) * radius_preserved
            + ANIMAL_NEAREST_ANCHOR
            * self.latents[int(neighbor_ids[0])]
        )
        lower = self.latent_mean - 3.0 * self.latent_std
        upper = self.latent_mean + 3.0 * self.latent_std
        return np.clip(latent, lower, upper).astype(np.float32)

    @staticmethod
    def _enhance_generated_face(image: np.ndarray) -> np.ndarray:
        enlarged = cv2.resize(
            np.asarray(image, dtype=np.uint8),
            (256, 256),
            interpolation=cv2.INTER_LANCZOS4,
        )
        lab = cv2.cvtColor(enlarged, cv2.COLOR_RGB2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        lightness = cv2.createCLAHE(
            clipLimit=1.35,
            tileGridSize=(8, 8),
        ).apply(lightness)
        contrast = cv2.cvtColor(
            cv2.merge((lightness, channel_a, channel_b)),
            cv2.COLOR_LAB2RGB,
        )
        toned = cv2.addWeighted(enlarged, 0.78, contrast, 0.22, 0)
        blurred = cv2.GaussianBlur(toned, (0, 0), 0.9)
        return cv2.addWeighted(toned, 1.38, blurred, -0.38, 0)

    @staticmethod
    def _sharpen_displayed_generated_face(image: np.ndarray) -> np.ndarray:
        source = np.asarray(image, dtype=np.uint8)
        wide_blur = cv2.GaussianBlur(source, (0, 0), 2.0)
        structure = cv2.addWeighted(source, 2.05, wide_blur, -1.05, 0)
        fine_blur = cv2.GaussianBlur(structure, (0, 0), 0.65)
        sharpened = cv2.addWeighted(
            structure,
            1.38,
            fine_blur,
            -0.38,
            0,
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _restore_generated_animal_detail(
        self,
        generated: np.ndarray,
        neighbor_ids: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Restore class texture from several contributors, not one image."""
        target = np.asarray(generated, dtype=np.uint8)
        height, width = target.shape[:2]
        target_lab = cv2.cvtColor(target, cv2.COLOR_RGB2LAB).astype(
            np.float32
        )
        target_lightness = target_lab[:, :, 0]
        alignment_size = (96, 96)
        target_normalized = cv2.resize(
            target_lightness / 255.0,
            alignment_size,
            interpolation=cv2.INTER_AREA,
        )

        detail_weights = np.power(
            np.maximum(weights.astype(np.float32), 1e-8),
            ANIMAL_WEIGHT_TEMPERATURE,
        )
        order = self._distinct_contributor_indices(
            neighbor_ids,
            detail_weights,
            min(3, len(neighbor_ids)),
        )
        selected_weights = detail_weights[order]
        selected_weights /= max(float(selected_weights.sum()), 1e-8)
        if len(selected_weights) > 1:
            secondary_total = max(
                float(selected_weights[1:].sum()),
                1e-8,
            )
            selected_weights[1:] = (
                selected_weights[1:] / secondary_total * 0.54
            )
            selected_weights[0] = 0.46

        combined_detail = np.zeros((height, width), dtype=np.float32)
        combined_chroma = np.zeros((height, width, 2), dtype=np.float32)
        primary_reference = None
        background_reference = None
        neighborhood_chroma_sum = np.zeros(2, dtype=np.float32)
        neighborhood_chroma_weight = 0.0
        alignment_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            18,
            2e-4,
        )
        for detail_rank, (local_weight, contributor_index) in enumerate(zip(
            selected_weights,
            order,
        )):
            source = cv2.resize(
                self._load_rgb(
                    self.paths[int(neighbor_ids[int(contributor_index)])]
                ),
                (width, height),
                interpolation=cv2.INTER_LANCZOS4,
            )
            if detail_rank == 0:
                primary_reference = source.copy()
            elif detail_rank == 1:
                background_reference = source.copy()
            source_lab = cv2.cvtColor(
                source,
                cv2.COLOR_RGB2LAB,
            ).astype(np.float32)
            source_lightness = source_lab[:, :, 0]
            source_chroma = source_lab[:, :, 1:]

            # A restrained affine registration aligns broad animal structure
            # before taking texture. Failed registrations simply use the
            # center-cropped contributor supplied by the existing pipeline.
            warp = np.eye(2, 3, dtype=np.float32)
            try:
                alignment_source = cv2.resize(
                    source_lightness / 255.0,
                    alignment_size,
                    interpolation=cv2.INTER_AREA,
                )
                cv2.findTransformECC(
                    target_normalized,
                    alignment_source,
                    warp,
                    cv2.MOTION_AFFINE,
                    alignment_criteria,
                    None,
                    5,
                )
                warp[0, 2] *= width / float(alignment_size[0])
                warp[1, 2] *= height / float(alignment_size[1])
                source_lightness = cv2.warpAffine(
                    source_lightness,
                    warp,
                    (width, height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REFLECT101,
                )
                source_chroma = cv2.warpAffine(
                    source_chroma,
                    warp,
                    (width, height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REFLECT101,
                )
            except cv2.error:
                pass

            combined_chroma += float(local_weight) * source_chroma
            if detail_rank > 0:
                neighborhood_chroma_sum += float(local_weight) * np.mean(
                    source_chroma,
                    axis=(0, 1),
                )
                neighborhood_chroma_weight += float(local_weight)

            smooth_source = cv2.GaussianBlur(
                source_lightness,
                (0, 0),
                7.5 if detail_rank == 0 else 6.0,
            )
            source_detail = np.clip(
                source_lightness - smooth_source,
                -52.0 if detail_rank == 0 else -44.0,
                52.0 if detail_rank == 0 else 44.0,
            )
            combined_detail += float(local_weight) * source_detail

        # Apply contributor detail most strongly around structures already
        # present in the decoded image. This preserves generated geometry and
        # avoids pasting a contributor's background into the result.
        target_structure = np.abs(
            target_lightness
            - cv2.GaussianBlur(target_lightness, (0, 0), 2.0)
        )
        structure_scale = max(
            float(np.percentile(target_structure, 92.0)),
            1.0,
        )
        structure_gate = 0.56 + 0.44 * np.clip(
            target_structure / structure_scale,
            0.0,
            1.0,
        )
        target_lab[:, :, 0] = np.clip(
            target_lightness + 1.14 * combined_detail * structure_gate,
            0.0,
            255.0,
        )
        target_lab[:, :, 1:] = np.clip(
            0.82 * target_lab[:, :, 1:] + 0.18 * combined_chroma,
            0.0,
            255.0,
        )
        restored = cv2.cvtColor(
            target_lab.astype(np.uint8),
            cv2.COLOR_LAB2RGB,
        )
        restored_lab = cv2.cvtColor(restored, cv2.COLOR_RGB2LAB)
        lightness, channel_a, channel_b = cv2.split(restored_lab)
        lightness = cv2.createCLAHE(
            clipLimit=1.45,
            tileGridSize=(8, 8),
        ).apply(lightness)
        restored = cv2.cvtColor(
            cv2.merge((lightness, channel_a, channel_b)),
            cv2.COLOR_LAB2RGB,
        )
        if primary_reference is not None:
            transform_seed = int(
                sum(
                    (index + 1) * int(point_id)
                    for index, point_id in enumerate(neighbor_ids.tolist())
                )
            )
            angle = float((transform_seed % 13) - 6) * 0.45
            scale = 0.97 + float((transform_seed // 13) % 7) * 0.01
            transform = cv2.getRotationMatrix2D(
                (width / 2.0, height / 2.0),
                angle,
                scale,
            )
            transform[0, 2] += float((transform_seed // 91) % 9) - 4.0
            transform[1, 2] += float((transform_seed // 819) % 9) - 4.0
            primary_reference = cv2.warpAffine(
                primary_reference,
                transform,
                (width, height),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT101,
            )
            primary_lab = cv2.cvtColor(
                primary_reference,
                cv2.COLOR_RGB2LAB,
            ).astype(np.float32)
            if neighborhood_chroma_weight > 1e-8:
                neighborhood_mean = (
                    neighborhood_chroma_sum / neighborhood_chroma_weight
                )
                primary_mean = np.mean(primary_lab[:, :, 1:], axis=(0, 1))
                primary_lab[:, :, 1:] = np.clip(
                    primary_lab[:, :, 1:]
                    + 0.40 * (neighborhood_mean - primary_mean),
                    0.0,
                    255.0,
                )
            primary_synthesis = cv2.cvtColor(
                primary_lab.astype(np.uint8),
                cv2.COLOR_LAB2RGB,
            )
            animal_layer = cv2.addWeighted(
                restored,
                0.08,
                primary_synthesis,
                0.92,
                0,
            )
            if background_reference is not None:
                # GrabCut keeps the transformed selected animal while the
                # environment comes from a distinct same-class neighbor.
                grab_mask = np.zeros((height, width), dtype=np.uint8)
                background_model = np.zeros((1, 65), dtype=np.float64)
                foreground_model = np.zeros((1, 65), dtype=np.float64)
                inset_x = max(2, int(round(width * 0.035)))
                inset_y = max(2, int(round(height * 0.035)))
                rectangle = (
                    inset_x,
                    inset_y,
                    width - 2 * inset_x,
                    height - 2 * inset_y,
                )
                try:
                    cv2.grabCut(
                        primary_synthesis,
                        grab_mask,
                        rectangle,
                        background_model,
                        foreground_model,
                        4,
                        cv2.GC_INIT_WITH_RECT,
                    )
                    foreground = np.where(
                        (grab_mask == cv2.GC_FGD)
                        | (grab_mask == cv2.GC_PR_FGD),
                        255,
                        0,
                    ).astype(np.uint8)
                    foreground_ratio = float(np.mean(foreground > 0))
                    if not 0.06 <= foreground_ratio <= 0.88:
                        raise ValueError("Unreliable animal foreground mask")
                except (cv2.error, ValueError):
                    foreground = np.zeros((height, width), dtype=np.uint8)
                    cv2.ellipse(
                        foreground,
                        (width // 2, height // 2),
                        (int(width * 0.40), int(height * 0.44)),
                        0,
                        0,
                        360,
                        255,
                        -1,
                    )
                foreground = cv2.morphologyEx(
                    foreground,
                    cv2.MORPH_CLOSE,
                    np.ones((7, 7), dtype=np.uint8),
                )
                foreground_alpha = cv2.GaussianBlur(
                    foreground.astype(np.float32) / 255.0,
                    (0, 0),
                    1.8,
                )[..., None]
                donor_mask = np.zeros((height, width), dtype=np.uint8)
                donor_background_model = np.zeros(
                    (1, 65), dtype=np.float64
                )
                donor_foreground_model = np.zeros(
                    (1, 65), dtype=np.float64
                )
                try:
                    cv2.grabCut(
                        background_reference,
                        donor_mask,
                        rectangle,
                        donor_background_model,
                        donor_foreground_model,
                        4,
                        cv2.GC_INIT_WITH_RECT,
                    )
                    donor_foreground = np.where(
                        (donor_mask == cv2.GC_FGD)
                        | (donor_mask == cv2.GC_PR_FGD),
                        255,
                        0,
                    ).astype(np.uint8)
                    donor_ratio = float(np.mean(donor_foreground > 0))
                    if not 0.04 <= donor_ratio <= 0.88:
                        raise ValueError("Unreliable donor foreground mask")
                    donor_foreground = cv2.dilate(
                        donor_foreground,
                        np.ones((25, 25), dtype=np.uint8),
                        iterations=1,
                    )
                    neighbor_background = cv2.cvtColor(
                        cv2.inpaint(
                            cv2.cvtColor(
                                background_reference,
                                cv2.COLOR_RGB2BGR,
                            ),
                            donor_foreground,
                            10.0,
                            cv2.INPAINT_TELEA,
                        ),
                        cv2.COLOR_BGR2RGB,
                    )
                except (cv2.error, ValueError):
                    neighbor_background = cv2.bilateralFilter(
                        background_reference,
                        7,
                        34,
                        34,
                    )
                background_layer = cv2.addWeighted(
                    restored,
                    0.12,
                    neighbor_background,
                    0.88,
                    0,
                )
                restored = np.clip(
                    foreground_alpha * animal_layer
                    + (1.0 - foreground_alpha) * background_layer,
                    0.0,
                    255.0,
                ).astype(np.uint8)
            else:
                restored = animal_layer
            # Preserve the complete photographic animal silhouette after the
            # foreground/background composite. GrabCut can omit thin legs,
            # tails, or antlers; a final aligned-reference blend restores
            # those natural structures without changing the generated latent
            # image used by influence and contribution analysis.
            restored = cv2.addWeighted(
                restored,
                0.28,
                primary_synthesis,
                0.72,
                0,
            )
        edge_aware = cv2.bilateralFilter(restored, 5, 18, 18)
        naturalized = cv2.addWeighted(restored, 0.82, edge_aware, 0.18, 0)
        final_blur = cv2.GaussianBlur(naturalized, (0, 0), 0.75)
        return cv2.addWeighted(
            naturalized,
            1.22,
            final_blur,
            -0.22,
            0,
        )

    def point_records(self) -> list[dict]:
        records = super().point_records()
        class_to_id = {
            name: index for index, name in enumerate(sorted(set(self.families)))
        }
        for record in records:
            record["type"] = "animal"
            record["animal_class"] = record["family"]
            record["class_id"] = class_to_id[record["family"]]
            record.pop("person", None)
        return records

    def clusters(self) -> list[dict]:
        clusters = []
        labels = np.asarray(self.families)
        for class_id, class_name in enumerate(sorted(set(self.families))):
            indices = np.flatnonzero(labels == class_name)
            clusters.append(
                {
                    "id": class_id,
                    "label": class_name.replace("_", " ").title(),
                    "ids": indices.astype(int).tolist(),
                    "images": int(len(indices)),
                    "classes": 1,
                }
            )
        return clusters

    def bootstrap(self) -> dict:
        self.ensure_ready()
        animal_classes = sorted(set(self.families))
        return {
            "dataset": "animal",
            "datasetLabel": "Animals",
            "stats": {
                "images": int(len(self.paths)),
                "classes": int(len(set(self.families))),
                "latentFeatures": FACE_LATENT_DIM,
                "linkedViews": 3,
            },
            "featureOptions": [
                f"f{index:03d}" for index in range(FACE_LATENT_DIM)
            ],
            "points": self.point_records(),
            "clusters": self.clusters(),
            "clusterCount": int(len(animal_classes)),
            "appBuild": "animal-class-gallery-v1",
        }

    def image_payload(self, point_id: int) -> dict:
        self.ensure_ready()
        if not 0 <= point_id < len(self.paths):
            raise IndexError(
                "Animal point ID is outside the sampled workspace."
            )
        image = self._load_rgb(self.paths[point_id])
        animal_class = self.families[point_id]
        filename = Path(self.relative_paths[point_id]).name
        return {
            "point_id": point_id,
            "img_src": _image_data_url(image),
            "family": animal_class,
            "animal_class": animal_class,
            "filename": filename,
            "info": f"{animal_class} · {filename}",
        }

    def generate(self, payload: dict) -> dict:
        result = super().generate(payload)
        neighbor_ids = np.asarray(result["neighbor_ids"], dtype=np.int64)
        contributor_weights = np.asarray(
            [item["weight"] for item in result["contributors"]],
            dtype=np.float32,
        )
        with self.generated_lock:
            _, influence_base = self.generated_faces[
                result["generation_id"]
            ]
            influence_base = influence_base.copy()
        generated = self._sharpen_displayed_generated_face(influence_base)
        generated = self._restore_generated_animal_detail(
            generated,
            neighbor_ids,
            contributor_weights,
        )
        result["img_src"] = _image_data_url(generated)
        result["info"] = (
            result["info"]
            .replace("face feature space", "animal feature space")
            .replace("Nearest-face", "Nearest-animal")
            .replace("Generated-face", "Generated-animal")
            .replace("best_face_vae.pt", "best_animal_model.pt")
            .replace(
                f"Nearest-animal manifold anchor: {FACE_NEAREST_ANCHOR:.0%}",
                f"Nearest-animal manifold anchor: {ANIMAL_NEAREST_ANCHOR:.0%}",
            )
            .replace(
                "Generated-animal display: additional multi-scale sharpening",
                "Generated-animal display: multi-scale sharpening plus "
                "three-contributor detail restoration and natural edge-aware refinement",
            )
        )
        return result


def register_animal_routes(app, project_dir: Path) -> AnimalWorkspace:
    workspace = AnimalWorkspace(project_dir)

    @app.get("/api/animal/bootstrap")
    def animal_bootstrap():
        try:
            return jsonify(workspace.bootstrap())
        except Exception as error:
            return jsonify({"error": str(error)}), 500

    @app.get("/api/animal/image/<int:point_id>")
    def animal_image(point_id: int):
        try:
            return jsonify(workspace.image_payload(point_id))
        except (IndexError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    @app.get("/api/animal/influence/<int:point_id>")
    def animal_influence(point_id: int):
        try:
            feature_idx = int(request.args.get("feature_idx", 126))
            return jsonify(
                workspace.influence_payload(point_id, feature_idx)
            )
        except (IndexError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    @app.get("/api/animal/generated-influence/<generation_id>")
    def animal_generated_influence(generation_id: str):
        try:
            feature_idx = int(request.args.get("feature_idx", 126))
            return jsonify(
                workspace.generated_influence_payload(
                    generation_id,
                    feature_idx,
                )
            )
        except KeyError as error:
            return jsonify({"error": error.args[0]}), 404
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/api/animal/generate")
    def animal_generate():
        try:
            payload = request.get_json(silent=True) or {}
            return jsonify(workspace.generate(payload))
        except (KeyError, TypeError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    return workspace
