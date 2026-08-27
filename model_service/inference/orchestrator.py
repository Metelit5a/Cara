import logging
from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from shared.config import settings
from shared.schemas import (
    ModelPrediction,
    MultiLabelPrediction,
    SkinCondition,
    SkinConditionFinding,
)

logger = logging.getLogger(__name__)

ACNE_CLASSES = {0: "clear", 1: "mild", 2: "moderate", 3: "severe"}
SKIN_TYPE_CLASSES = {0: "combination", 1: "dry", 2: "normal", 3: "oily"}
SKIN_CONDITION_CLASSES = {0: "blackheads", 1: "pores"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


AnyPrediction = Union[ModelPrediction, MultiLabelPrediction]


def _build_efficientnet(num_classes: int) -> nn.Module:
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def _load_model(num_classes: int, weights_path: str, device: torch.device) -> Optional[nn.Module]:
    path = Path(weights_path)
    if not path.exists():
        logger.warning(f"Model weights not found: {path}")
        return None

    model = _build_efficientnet(num_classes)
    try:
        state_dict = torch.load(str(path), map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        logger.warning(f"Incompatible checkpoint {path.name}: {e}. Skipping.")
        return None

    model = model.to(device)
    model.eval()
    logger.info(f"Loaded model: {path.name} ({num_classes} classes)")
    return model


class InferenceOrchestrator:
    def __init__(self):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: Dict[str, nn.Module] = {}
        self._class_maps: Dict[str, Dict[int, str]] = {}
        self._multi_label: set = set()
        self.confidence_threshold = settings.confidence_threshold
        self.skin_conditions_threshold = settings.skin_conditions_threshold

        self._transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        self._load_all_models()

    def _load_all_models(self):
        model_configs = [
            ("acne", 4, settings.model_weights_path, ACNE_CLASSES, False),
            ("skin_type", 4, settings.skin_type_model_weights_path, SKIN_TYPE_CLASSES, False),
            ("skin_conditions", 2, settings.skin_conditions_model_weights_path,
             SKIN_CONDITION_CLASSES, True),
        ]

        for name, num_classes, path, class_map, multi_label in model_configs:
            model = _load_model(num_classes, path, self._device)
            if model is not None:
                self._models[name] = model
                self._class_maps[name] = class_map
                if multi_label:
                    self._multi_label.add(name)

        logger.info(f"Models loaded: {list(self._models.keys())}")

    @property
    def loaded_models(self) -> list:
        return list(self._models.keys())

    def _predict_single_label(
        self, model_name: str, image_tensor: torch.Tensor
    ) -> ModelPrediction:
        model = self._models[model_name]
        class_map = self._class_maps[model_name]

        with torch.no_grad():
            image_tensor = image_tensor.to(self._device)
            if image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)

            logits = model(image_tensor)
            probs = F.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probs, 1)

            pred_idx = predicted_class.item()
            conf = confidence.item()
            all_probs = [round(p, 4) for p in probs.squeeze().cpu().tolist()]

        return ModelPrediction(
            model_name=model_name,
            predicted_class=pred_idx,
            predicted_label=class_map[pred_idx],
            confidence=round(conf, 4),
            all_probabilities=all_probs,
        )

    def _predict_multi_label(
        self, model_name: str, image_tensor: torch.Tensor
    ) -> MultiLabelPrediction:
        model = self._models[model_name]
        class_map = self._class_maps[model_name]

        with torch.no_grad():
            image_tensor = image_tensor.to(self._device)
            if image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)

            logits = model(image_tensor)
            probs = torch.sigmoid(logits).squeeze(0).cpu().tolist()

        all_scores = {class_map[i]: round(p, 4) for i, p in enumerate(probs)}
        findings = [
            SkinConditionFinding(
                label=SkinCondition(class_map[i]),
                confidence=round(p, 4),
            )
            for i, p in enumerate(probs)
            if p >= self.skin_conditions_threshold
        ]
        findings.sort(key=lambda f: f.confidence, reverse=True)

        return MultiLabelPrediction(
            model_name=model_name,
            findings=findings,
            all_scores=all_scores,
        )

    def predict(self, model_name: str, image_tensor: torch.Tensor) -> Optional[AnyPrediction]:
        if model_name not in self._models:
            return None
        if model_name in self._multi_label:
            return self._predict_multi_label(model_name, image_tensor)
        return self._predict_single_label(model_name, image_tensor)

    def predict_all(self, image_tensor: torch.Tensor) -> Dict[str, AnyPrediction]:
        predictions: Dict[str, AnyPrediction] = {}
        for model_name in self._models:
            pred = self.predict(model_name, image_tensor)
            if pred is None:
                continue
            predictions[model_name] = pred
            if isinstance(pred, MultiLabelPrediction):
                labels = [f"{f.label.value}={f.confidence:.3f}" for f in pred.findings]
                logger.info(
                    f"  {model_name}: [{', '.join(labels) if labels else 'no findings'}] "
                    f"raw={pred.all_scores}"
                )
            else:
                logger.info(
                    f"  {model_name}: {pred.predicted_label} "
                    f"(conf={pred.confidence:.3f})"
                )
        return predictions

    @property
    def transform(self):
        return self._transform


_orchestrator: Optional[InferenceOrchestrator] = None


def get_orchestrator() -> InferenceOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = InferenceOrchestrator()
    return _orchestrator
