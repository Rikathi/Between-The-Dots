from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_plausibility_backbone(checkpoint_path: Path, device: torch.device):
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Plausibility checkpoint must contain model_state_dict.")
    if checkpoint.get("architecture") != "resnet18":
        raise ValueError("Plausibility checkpoint architecture must be resnet18.")

    model = resnet18(weights=None)
    model.fc = torch.nn.Identity()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    image_size = int(checkpoint.get("image_size", 224))
    feature_dimension = int(checkpoint.get("feature_dimension", 512))
    return model, image_size, feature_dimension


def preprocess_grayscale_batch(
    images: list[np.ndarray], image_size: int, device: torch.device
) -> torch.Tensor:
    normalized = []
    for image in images:
        array = np.nan_to_num(np.asarray(image, dtype=np.float32))
        if array.ndim == 3:
            array = array[..., 0]
        if array.ndim != 2:
            raise ValueError(f"Expected a 2-D grayscale image, got shape {array.shape}.")
        low, high = np.percentile(array, (0.5, 99.5))
        if high - low <= 1e-8:
            array = np.zeros_like(array, dtype=np.float32)
        else:
            array = (array - low) / (high - low)
        normalized.append(np.clip(array, 0.0, 1.0).astype(np.float32, copy=False))

    tensor = torch.from_numpy(np.stack(normalized, axis=0)).unsqueeze(1).to(device)
    tensor = F.interpolate(
        tensor,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    tensor = tensor.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=device).view(1, 3, 1, 1)
    return (tensor - mean) / std


class PlausibilityScorer:
    """ResNet18 similarity to real and generated reference CT images."""

    def __init__(
        self,
        checkpoint_path: Path,
        reference_embeddings_path: Path,
        reference_sources_path: Path,
        reference_similarity_path: Path,
        device: torch.device,
        top_k: int = 5,
    ) -> None:
        self.device = device
        self.model, self.image_size, feature_dimension = load_plausibility_backbone(
            checkpoint_path, device
        )
        embeddings = np.load(reference_embeddings_path, allow_pickle=False).astype(np.float32)
        sources = np.load(reference_sources_path, allow_pickle=False).astype(str).reshape(-1)
        if embeddings.ndim != 2 or embeddings.shape[1] != feature_dimension:
            raise ValueError(
                "Saved reference embeddings do not match the ResNet18 feature dimension."
            )
        if embeddings.shape[0] != sources.size or embeddings.shape[0] == 0:
            raise ValueError("Reference embeddings and source labels do not align.")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.reference_embeddings = embeddings / np.maximum(norms, 1e-12)
        self.reference_sources = sources
        self.top_k = max(1, int(top_k))
        reference_similarity = np.load(
            reference_similarity_path,
            allow_pickle=False,
        ).astype(np.float32).reshape(-1)
        if reference_similarity.size != embeddings.shape[0]:
            raise ValueError("Reference anatomy-similarity calibration does not align.")
        self.anatomy_threshold = float(np.percentile(reference_similarity, 1))
        self.anatomy_upper = float(np.percentile(reference_similarity, 95))
        self.anatomy_lower = max(0.0, self.anatomy_threshold - 0.10)

    def _calibrated_anatomy_score(self, similarity: float) -> float:
        if similarity >= self.anatomy_threshold:
            relative = (similarity - self.anatomy_threshold) / max(
                self.anatomy_upper - self.anatomy_threshold,
                1e-8,
            )
            return 80.0 + 20.0 * float(np.clip(relative, 0.0, 1.0))

        relative = (similarity - self.anatomy_lower) / max(
            self.anatomy_threshold - self.anatomy_lower,
            1e-8,
        )
        return 50.0 + 30.0 * float(np.clip(relative, 0.0, 1.0))

    def _top_k_similarity(self, similarities: np.ndarray, mask: np.ndarray) -> float:
        values = similarities[mask]
        values = values[np.isfinite(values)]
        if values.size == 0:
            return 0.0
        count = min(self.top_k, values.size)
        closest = np.partition(values, values.size - count)[-count:]
        return float(np.mean(closest))

    def embed(self, image: np.ndarray) -> np.ndarray:
        """Return the normalized 512-D ResNet18 embedding used by the scorer."""
        tensor = preprocess_grayscale_batch([image], self.image_size, self.device)
        with torch.inference_mode():
            embedding = self.model(tensor)[0].detach().cpu().numpy().astype(np.float32)

        return embedding / max(float(np.linalg.norm(embedding)), 1e-12)

    @staticmethod
    def _closest_anchor_similarity(
        embedding: np.ndarray,
        anchors: np.ndarray | None,
    ) -> float | None:
        if anchors is None:
            return None
        anchors = np.asarray(anchors, dtype=np.float32)
        if anchors.ndim != 2 or anchors.shape[0] == 0 or anchors.shape[1] != embedding.size:
            return None
        norms = np.linalg.norm(anchors, axis=1, keepdims=True)
        normalized = anchors / np.maximum(norms, 1e-12)
        return float(np.max(normalized @ embedding))

    def score_embedding(
        self,
        embedding: np.ndarray,
        exclude_reference_index: int | None = None,
        good_embeddings: np.ndarray | None = None,
        bad_embeddings: np.ndarray | None = None,
    ) -> dict:
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        embedding = embedding / max(float(np.linalg.norm(embedding)), 1e-12)
        similarities = self.reference_embeddings @ embedding
        if exclude_reference_index is not None and 0 <= exclude_reference_index < similarities.size:
            similarities[int(exclude_reference_index)] = -np.inf

        real_mask = self.reference_sources == "real"
        fake_mask = self.reference_sources == "fake"
        valid_mask = np.isfinite(similarities)
        combined_similarity = self._top_k_similarity(similarities, valid_mask)
        real_similarity = self._top_k_similarity(similarities, real_mask)
        fake_similarity = self._top_k_similarity(similarities, fake_mask)
        nearest_index = int(np.argmax(similarities))
        nearest_source = str(self.reference_sources[nearest_index])
        reference_percentage = self._calibrated_anatomy_score(combined_similarity)
        good_similarity = self._closest_anchor_similarity(embedding, good_embeddings)
        bad_similarity = self._closest_anchor_similarity(embedding, bad_embeddings)

        # Once the user has identified at least one acceptable and one rejected
        # anatomy, calibrate the displayed score to those explicit examples.
        # A nearest-good result occupies 82-95%; a nearest-bad result occupies
        # 45-55%. The sign of the nearest-anchor margin selects the band, while
        # its magnitude controls confidence inside that band. This is deliberate
        # because CT ResNet cosine similarities are often numerically very close.
        if good_similarity is not None and bad_similarity is not None:
            margin = good_similarity - bad_similarity
            if margin > 1e-6:
                percentage = 82.0 + 13.0 * (1.0 - float(np.exp(-margin / 0.01)))
            elif margin < -1e-6:
                percentage = 45.0 + 10.0 * float(np.exp(margin / 0.01))
            else:
                percentage = 70.0
            calibration_mode = "user_feedback"
        else:
            percentage = reference_percentage
            calibration_mode = "reference_anatomy"

        if percentage >= 80.0:
            label = (
                "Similar to approved anatomy"
                if calibration_mode == "user_feedback"
                else "Anatomically consistent"
            )
            level = "high"
        elif percentage >= 55.0:
            label = (
                "Anatomy requires review"
                if calibration_mode == "user_feedback"
                else "Moderately plausible"
            )
            level = "good"
        else:
            label = (
                "Similar to rejected anatomy"
                if calibration_mode == "user_feedback"
                else "Anatomically different"
            )
            level = "low"

        return {
            "available": True,
            "score": percentage / 100.0,
            "percentage": percentage,
            "label": label,
            "level": level,
            "raw_similarity_percentage": float(
                np.clip(combined_similarity, 0.0, 1.0) * 100.0
            ),
            "real_similarity_percentage": float(np.clip(real_similarity, 0.0, 1.0) * 100.0),
            "fake_similarity_percentage": float(np.clip(fake_similarity, 0.0, 1.0) * 100.0),
            "anatomy_threshold_percentage": self.anatomy_threshold * 100.0,
            "reference_percentage": reference_percentage,
            "calibration_mode": calibration_mode,
            "good_similarity_percentage": (
                None if good_similarity is None else float(np.clip(good_similarity, 0.0, 1.0) * 100.0)
            ),
            "bad_similarity_percentage": (
                None if bad_similarity is None else float(np.clip(bad_similarity, 0.0, 1.0) * 100.0)
            ),
            "feedback_good_count": 0 if good_embeddings is None else int(len(good_embeddings)),
            "feedback_bad_count": 0 if bad_embeddings is None else int(len(bad_embeddings)),
            "nearest_reference_index": nearest_index,
            "nearest_reference_source": nearest_source,
            "top_k": self.top_k,
            "reference_samples": int(self.reference_embeddings.shape[0]),
            "model": (
                "ResNet18 512-D user-anchor cosine similarity"
                if calibration_mode == "user_feedback"
                else "ResNet18 512-D top-k cosine similarity"
            ),
            "meaning": (
                "User-calibrated ResNet18 similarity to approved and rejected anatomy examples"
                if calibration_mode == "user_feedback"
                else "Anatomy-calibrated score derived from ResNet18 similarity to real/fake reference CTs"
            ),
        }

    def score(
        self,
        image: np.ndarray,
        exclude_reference_index: int | None = None,
        good_embeddings: np.ndarray | None = None,
        bad_embeddings: np.ndarray | None = None,
    ) -> dict:
        return self.score_embedding(
            self.embed(image),
            exclude_reference_index=exclude_reference_index,
            good_embeddings=good_embeddings,
            bad_embeddings=bad_embeddings,
        )

