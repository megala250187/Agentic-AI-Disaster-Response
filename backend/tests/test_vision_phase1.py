"""Unit and API tests for Phase 1 image validation, YOLO detection, and assessment."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from httpx import AsyncClient
from PIL import Image

from app.vision.assessment import build_assessment_summary
from app.vision.detector import DisasterObjectDetector, VisionDetectionError
from app.vision.sample_data import generate_chennai_flood_sample_image
from app.vision.validator import ImageValidationError, validate_uploaded_image


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(64, 128, 192)).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(192, 128, 64)).save(buf, format="JPEG")
    return buf.getvalue()


def test_validate_uploaded_image_accepts_png_and_jpeg() -> None:
    png_res = validate_uploaded_image(_make_png_bytes(640, 480), "flood_scene.PNG")
    assert png_res.image_format == "PNG"
    assert (png_res.width, png_res.height) == (640, 480)
    assert png_res.safe_filename == "flood_scene.PNG"

    jpg_res = validate_uploaded_image(_make_jpeg_bytes(400, 300), "../../nested/street.jpg")
    assert jpg_res.image_format == "JPEG"
    assert jpg_res.safe_filename == "street.jpg"


def test_validate_uploaded_image_rejects_invalid_inputs() -> None:
    # Empty payload
    with pytest.raises(ImageValidationError, match="empty"):
        validate_uploaded_image(b"", "empty.png")

    # Oversized payload
    with pytest.raises(ImageValidationError, match="maximum allowed size"):
        validate_uploaded_image(b"x" * (2 * 1024 * 1024), "big.png", max_size_mb=1)

    # Disallowed extension
    with pytest.raises(ImageValidationError, match="extension"):
        validate_uploaded_image(_make_png_bytes(), "payload.gif")

    # Extension spoofing (non-image bytes claiming to be .jpg)
    with pytest.raises(ImageValidationError, match="Invalid or corrupted"):
        validate_uploaded_image(b"not-actually-a-jpeg", "spoofed.jpg")

    # Pixel dimension guard
    with pytest.raises(ImageValidationError, match="exceed"):
        validate_uploaded_image(_make_png_bytes(500, 300), "wide.png", max_dimension_px=400)


def test_detector_demo_mode_and_assessment_summary() -> None:
    sample_bytes = generate_chennai_flood_sample_image()
    validated = validate_uploaded_image(sample_bytes, "chennai_sample.png")

    detector = DisasterObjectDetector(allow_demo_fallback=True)
    result = detector.detect(validated.image, confidence_threshold=0.25, force_demo=True)

    assert result.is_simulated is True
    assert len(result.detections) > 0
    assert len(result.annotated_png_bytes) > 0
    assert all(det.label in {"person", "car", "bus", "truck"} for det in result.detections)

    summary = build_assessment_summary(result)
    assert summary.is_simulated is True
    assert summary.total_detections == len(result.detections)
    assert "SIMULATED DEMO RESULT" in summary.observation_summary
    assert "NOT diagnose" in summary.limitations_disclaimer
    assert "structural integrity" in summary.limitations_disclaimer


def test_detector_automatic_offline_fallback_and_strict_failure() -> None:
    img = Image.new("RGB", (640, 480), color=(100, 120, 140))

    def _failing_loader(_model_name: str) -> object:
        raise OSError("Model weights unavailable offline")

    fallback_detector = DisasterObjectDetector(
        allow_demo_fallback=True,
        model_loader=_failing_loader,
    )
    res = fallback_detector.detect(img, confidence_threshold=0.25, force_demo=False)
    assert res.is_simulated is True
    assert res.simulation_reason is not None
    assert len(res.detections) > 0

    strict_detector = DisasterObjectDetector(
        allow_demo_fallback=False,
        model_loader=_failing_loader,
    )
    with pytest.raises(VisionDetectionError):
        strict_detector.detect(img, confidence_threshold=0.25, force_demo=False)


def test_detector_processes_yolo_results_and_filters_classes() -> None:
    img = Image.new("RGB", (800, 600), color=(120, 130, 140))

    class _FakeModel:
        def predict(self, **_kwargs: object) -> list[object]:
            fake_boxes = SimpleNamespace(
                xyxy=[
                    [10.0, 20.0, 110.0, 220.0],
                    [200.0, 150.0, 450.0, 350.0],
                    [5.0, 5.0, 50.0, 50.0],
                ],
                conf=[0.88, 0.74, 0.92],
                cls=[0, 5, 16],  # 0=person, 5=bus, 16=dog (unsupported)
            )
            return [SimpleNamespace(names={0: "person", 5: "bus", 16: "dog"}, boxes=fake_boxes)]

    detector = DisasterObjectDetector(
        allow_demo_fallback=False,
        model_loader=lambda _name: _FakeModel(),
    )
    result = detector.detect(img, confidence_threshold=0.30, force_demo=False)

    assert result.is_simulated is False
    assert [d.label for d in result.detections] == ["person", "bus"]
    summary = build_assessment_summary(result)
    assert summary.class_counts == {"bus": 1, "person": 1}
    assert summary.total_detections == 2
    assert summary.average_confidence == pytest.approx(0.81, abs=1e-4)


async def test_vision_detect_api_endpoint(client: AsyncClient) -> None:
    sample_bytes = generate_chennai_flood_sample_image()
    resp = await client.post(
        "/api/v1/vision/detect",
        files={"file": ("chennai_flood.png", sample_bytes, "image/png")},
        data={"confidence_threshold": "0.25", "demo_mode": "true"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["is_simulated"] is True
    assert payload["filename"] == "chennai_flood.png"
    assert payload["assessment"]["total_detections"] == len(payload["detections"])
    assert len(payload["annotated_image_base64"]) > 100

    bad_resp = await client.post(
        "/api/v1/vision/detect",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert bad_resp.status_code == 400
