import io

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms
from typing import Tuple, Optional
from shared.schemas import PreprocessingResult

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_ROTATION_FALLBACK_ANGLES = (-15, 15, -30, 30, -45, 45, -90, 90, 180)


class FaceDetector:
    def __init__(self, min_size: int = 60):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        self.min_size = min_size

    def _detect_upright(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(self.min_size, self.min_size),
        )
        if len(faces) == 0:
            return None
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces[0]
        return (int(x), int(y), int(w), int(h))

    def detect(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        bbox_and_angle = self.detect_with_rotation(image)
        return bbox_and_angle[0] if bbox_and_angle else None

    def detect_with_rotation(
        self, image: np.ndarray
    ) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
        bbox = self._detect_upright(image)
        if bbox is not None:
            return bbox, 0.0

        h, w = image.shape[:2]
        centre = (w // 2, h // 2)
        for angle in _ROTATION_FALLBACK_ANGLES:
            M = cv2.getRotationMatrix2D(centre, angle, 1.0)
            rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            bbox = self._detect_upright(rotated)
            if bbox is not None:
                return bbox, float(angle)
        return None


def apply_face_mask(face_bgr: np.ndarray) -> np.ndarray:
    h, w = face_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        mask,
        center=(w // 2, h // 2),
        axes=(int(w * 0.48), int(h * 0.55)),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=255,
        thickness=-1,
    )
    mean_color = face_bgr.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    background = np.full_like(face_bgr, mean_color)
    return np.where(mask[..., None] == 255, face_bgr, background)


def _rotate_bgr(image_bgr: np.ndarray, angle: float) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def preprocess_face_array(
    image_bgr: np.ndarray,
    detector: Optional[FaceDetector] = None,
    apply_mask: bool = True,
) -> Tuple[np.ndarray, bool]:
    detector = detector or FaceDetector()
    result = detector.detect_with_rotation(image_bgr)
    face_detected = result is not None

    if face_detected:
        bbox, angle = result
        x, y, w, h = bbox
        source = _rotate_bgr(image_bgr, angle) if angle != 0.0 else image_bgr
        cropped = source[y:y + h, x:x + w]
        if cropped.size == 0:
            cropped = image_bgr
            face_detected = False
        elif apply_mask:
            cropped = apply_face_mask(cropped)
    else:
        cropped = image_bgr

    resized = cv2.resize(cropped, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), face_detected


class PreprocessingPipeline:
    def __init__(self, require_face: bool = True, apply_mask: bool = True):
        self.face_detector = FaceDetector()
        self.require_face = require_face
        self.apply_mask = apply_mask
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def _load_bgr_with_exif(self, image_bytes: bytes) -> Optional[np.ndarray]:
        try:
            pil = Image.open(io.BytesIO(image_bytes))
            pil = ImageOps.exif_transpose(pil)
            pil = pil.convert("RGB")
        except Exception:
            return None
        arr = np.array(pil)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def process(self, image_bytes: bytes) -> Tuple[PreprocessingResult, Optional[torch.Tensor]]:
        image = self._load_bgr_with_exif(image_bytes)
        if image is None:
            return PreprocessingResult(
                success=False, face_detected=False, message="Invalid image data"
            ), None

        rgb, face_detected = preprocess_face_array(
            image, detector=self.face_detector, apply_mask=self.apply_mask
        )

        if self.require_face and not face_detected:
            return PreprocessingResult(
                success=False,
                face_detected=False,
                message="No face detected in image. Please upload a clear face photo.",
            ), None

        pil_image = Image.fromarray(rgb)
        tensor = self.transform(pil_image)
        return PreprocessingResult(
            success=True,
            face_detected=face_detected,
            message="Preprocessing complete" if face_detected else "Processed without face crop",
        ), tensor


_pipeline: Optional[PreprocessingPipeline] = None


def get_pipeline() -> PreprocessingPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = PreprocessingPipeline(require_face=True, apply_mask=False)
    return _pipeline
