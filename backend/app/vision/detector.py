"""Lightweight YOLO object detection with offline/weights-unavailable demo fallback."""

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from app.domain.telemetry import BoundingBoxPx, DetectionEvent

SUPPORTED_DISASTER_CLASSES: frozenset[str] = frozenset(
    {"person", "car", "bus", "truck", "motorcycle", "bicycle", "boat"}
)

_CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (220, 38, 38),
    "car": (37, 99, 235),
    "bus": (217, 119, 6),
    "truck": (5, 150, 105),
    "motorcycle": (124, 58, 237),
    "bicycle": (14, 116, 144),
    "boat": (8, 145, 178),
}


class VisionDetectionError(RuntimeError):
    """Raised when detection fails and demo fallback is disabled."""


@dataclass(frozen=True)
class DetectionRunResult:
    """Output of a detection pass ready for UI rendering, API response, or Phase 2 georef."""

    detections: list[DetectionEvent]
    annotated_image: Image.Image
    annotated_png_bytes: bytes
    is_simulated: bool
    model_used: str
    simulation_reason: str | None = None


def _default_yolo_loader(model_name: str) -> Any:
    from ultralytics import YOLO

    return YOLO(model_name)


def _render_annotated_image(
    image: Image.Image,
    detections: list[DetectionEvent],
    *,
    is_simulated: bool,
) -> tuple[Image.Image, bytes]:
    """Draw bounding boxes, labels, confidence scores, and demo banner if simulated."""
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    line_width = max(2, min(annotated.width, annotated.height) // 240)

    for det in detections:
        color = _CLASS_COLORS.get(det.label, (16, 185, 129))
        box = det.bbox
        draw.rectangle(
            [(box.x_min, box.y_min), (box.x_max, box.y_max)],
            outline=color,
            width=line_width,
        )
        caption = f"{det.label} {det.confidence:.0%}"
        text_bbox = draw.textbbox((0, 0), caption, font=font)
        text_w = text_bbox[2] - text_bbox[0] + 8
        text_h = text_bbox[3] - text_bbox[1] + 6
        label_y = max(0.0, box.y_min - text_h)
        draw.rectangle(
            [(box.x_min, label_y), (box.x_min + text_w, label_y + text_h)],
            fill=color,
        )
        draw.text((box.x_min + 4, label_y + 3), caption, fill=(255, 255, 255), font=font)

    if is_simulated:
        banner_h = 26
        draw.rectangle([(0, 0), (annotated.width, banner_h)], fill=(180, 83, 9))
        draw.text(
            (10, 7),
            "SIMULATED / DEMO MODE - SYNTHETIC DETECTIONS (MODEL WEIGHTS UNAVAILABLE OR BYPASSED)",
            fill=(255, 255, 255),
            font=font,
        )

    buf = BytesIO()
    annotated.save(buf, format="PNG")
    return annotated, buf.getvalue()


def _build_simulated_detections(
    image: Image.Image,
    *,
    uav_id: str,
    confidence_threshold: float,
) -> list[DetectionEvent]:
    """Generate deterministic normalized detections for offline/demo evaluation."""
    w, h = image.width, image.height
    # Normalized template boxes matching common urban flood street scenes and the sample image.
    templates = [
        ("person", 0.91, (0.068, 0.395, 0.098, 0.515)),
        ("person", 0.87, (0.120, 0.395, 0.150, 0.515)),
        ("person", 0.84, (0.168, 0.395, 0.198, 0.515)),
        ("bus", 0.89, (0.435, 0.350, 0.730, 0.585)),
        ("car", 0.86, (0.275, 0.595, 0.433, 0.788)),
        ("car", 0.82, (0.540, 0.650, 0.704, 0.843)),
        ("truck", 0.79, (0.764, 0.460, 0.954, 0.695)),
    ]
    events: list[DetectionEvent] = []
    for label, conf, (nx1, ny1, nx2, ny2) in templates:
        if conf < confidence_threshold:
            continue
        x1 = max(0.0, min(float(w - 2), round(nx1 * w, 1)))
        y1 = max(0.0, min(float(h - 2), round(ny1 * h, 1)))
        x2 = max(x1 + 1.0, min(float(w), round(nx2 * w, 1)))
        y2 = max(y1 + 1.0, min(float(h), round(ny2 * h, 1)))
        events.append(
            DetectionEvent(
                uav_id=uav_id,
                label=label,
                confidence=conf,
                bbox=BoundingBoxPx(
                    x_min=x1,
                    y_min=y1,
                    x_max=x2,
                    y_max=y2,
                    image_width=w,
                    image_height=h,
                ),
            )
        )
    return events


def _extract_yolo_detections(
    results: Any,
    *,
    image_width: int,
    image_height: int,
    uav_id: str,
    confidence_threshold: float,
    allowed_classes: frozenset[str],
) -> list[DetectionEvent]:
    """Convert Ultralytics prediction objects into canonical DetectionEvent schemas."""
    events: list[DetectionEvent] = []
    for res in results:
        names: dict[int, str] = getattr(res, "names", {}) or {}
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            continue

        xyxy_list = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else list(boxes.xyxy)
        conf_list = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else list(boxes.conf)
        cls_list = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else list(boxes.cls)

        for coords, conf_val, cls_idx in zip(xyxy_list, conf_list, cls_list, strict=False):
            confidence = float(conf_val)
            if confidence < confidence_threshold:
                continue
            label = str(names.get(int(cls_idx), "")).lower().strip()
            if label not in allowed_classes:
                continue

            x1, y1, x2, y2 = (float(v) for v in coords)
            x1 = max(0.0, min(float(image_width - 1), x1))
            y1 = max(0.0, min(float(image_height - 1), y1))
            x2 = max(x1 + 1.0, min(float(image_width), x2))
            y2 = max(y1 + 1.0, min(float(image_height), y2))
            if x2 <= x1 or y2 <= y1:
                continue

            events.append(
                DetectionEvent(
                    uav_id=uav_id,
                    label=label,
                    confidence=round(confidence, 4),
                    bbox=BoundingBoxPx(
                        x_min=round(x1, 1),
                        y_min=round(y1, 1),
                        x_max=round(x2, 1),
                        y_max=round(y2, 1),
                        image_width=image_width,
                        image_height=image_height,
                    ),
                )
            )
    return events


class DisasterObjectDetector:
    """YOLO-backed detector with lazy model loading and safe simulated fallback."""

    def __init__(
        self,
        *,
        model_name: str = "yolov8n.pt",
        allowed_classes: frozenset[str] = SUPPORTED_DISASTER_CLASSES,
        allow_demo_fallback: bool = True,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._model_name = model_name
        self._allowed_classes = allowed_classes
        self._allow_demo_fallback = allow_demo_fallback
        self._model_loader = model_loader or _default_yolo_loader
        self._model: Any = None

    def _get_or_load_model(self) -> Any:
        if self._model is None:
            self._model = self._model_loader(self._model_name)
        return self._model

    def detect(
        self,
        image: Image.Image,
        *,
        confidence_threshold: float = 0.25,
        uav_id: str = "uav-chennai-upload",
        force_demo: bool = False,
    ) -> DetectionRunResult:
        """Run object detection on a validated RGB image, falling back safely if requested."""
        if force_demo:
            detections = _build_simulated_detections(
                image,
                uav_id=uav_id,
                confidence_threshold=confidence_threshold,
            )
            annotated, png_bytes = _render_annotated_image(image, detections, is_simulated=True)
            return DetectionRunResult(
                detections=detections,
                annotated_image=annotated,
                annotated_png_bytes=png_bytes,
                is_simulated=True,
                model_used=f"{self._model_name} (simulated)",
                simulation_reason="Demo mode enabled by operator.",
            )

        try:
            model = self._get_or_load_model()
            results = model.predict(source=image, conf=confidence_threshold, verbose=False)
            detections = _extract_yolo_detections(
                results,
                image_width=image.width,
                image_height=image.height,
                uav_id=uav_id,
                confidence_threshold=confidence_threshold,
                allowed_classes=self._allowed_classes,
            )
            annotated, png_bytes = _render_annotated_image(image, detections, is_simulated=False)
            return DetectionRunResult(
                detections=detections,
                annotated_image=annotated,
                annotated_png_bytes=png_bytes,
                is_simulated=False,
                model_used=self._model_name,
            )
        except Exception as exc:
            if not self._allow_demo_fallback:
                raise VisionDetectionError(
                    "Object detection model could not be loaded or executed."
                ) from exc

            detections = _build_simulated_detections(
                image,
                uav_id=uav_id,
                confidence_threshold=confidence_threshold,
            )
            annotated, png_bytes = _render_annotated_image(image, detections, is_simulated=True)
            return DetectionRunResult(
                detections=detections,
                annotated_image=annotated,
                annotated_png_bytes=png_bytes,
                is_simulated=True,
                model_used=f"{self._model_name} (simulated-fallback)",
                simulation_reason=(
                    "YOLO model weights or runtime unavailable offline; "
                    "displaying clearly labeled simulated demo detections."
                ),
            )
