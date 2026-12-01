"""FastAPI endpoints for secure disaster image and OpenCV video object detection."""

import base64
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel

from app.api.dependencies import get_app_settings
from app.config import Settings
from app.domain.telemetry import DetectionEvent
from app.vision.assessment import DisasterAssessmentSummary, build_assessment_summary
from app.vision.detector import DisasterObjectDetector, VisionDetectionError
from app.vision.sample_data import generate_chennai_flood_sample_image
from app.vision.validator import ImageValidationError, validate_uploaded_image
from app.vision.video import extract_video_frames

router = APIRouter(prefix="/api/v1/vision", tags=["vision"])


class VisionDetectResponse(BaseModel):
    """Structured API response containing detections, assessment, and annotated PNG."""

    filename: str
    image_format: str
    width: int
    height: int
    is_simulated: bool
    detections: list[DetectionEvent]
    assessment: DisasterAssessmentSummary
    annotated_image_base64: str


class VideoFrameDetectionResult(BaseModel):
    """Per-frame detection output for an analyzed video keyframe."""

    frame_index: int
    timestamp_offset_s: float
    timestamp_utc: datetime
    detections: list[DetectionEvent]
    annotated_image_base64: str


class VideoDetectResponse(BaseModel):
    """Structured API response for OpenCV-sampled video analysis."""

    filename: str
    native_fps: float
    total_frames: int
    duration_s: float
    frames_analyzed: int
    is_simulated: bool
    frames: list[VideoFrameDetectionResult]
    assessment: DisasterAssessmentSummary


@router.post("/detect", response_model=VisionDetectResponse)
async def detect_disaster_objects(
    settings: Annotated[Settings, Depends(get_app_settings)],
    file: Annotated[UploadFile, File(...)],
    confidence_threshold: Annotated[float | None, Form(ge=0.05, le=0.95)] = None,
    demo_mode: Annotated[bool, Form()] = False,
) -> VisionDetectResponse:
    """Validate an uploaded JPG/JPEG/PNG image and return YOLO detections and summary."""
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    try:
        validated = validate_uploaded_image(
            raw_bytes,
            file.filename,
            max_size_mb=settings.max_upload_size_mb,
            max_dimension_px=settings.max_image_dimension_px,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    detector = DisasterObjectDetector(
        model_name=settings.yolo_model_name,
        allow_demo_fallback=settings.vision_demo_mode_fallback,
    )
    conf = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.yolo_confidence_threshold
    )

    try:
        run_result = detector.detect(
            validated.image,
            confidence_threshold=conf,
            force_demo=demo_mode,
        )
    except VisionDetectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    assessment = build_assessment_summary(
        run_result,
        region=settings.default_region_name,
        scenario=settings.default_scenario,
        source_image=validated.image,
    )
    encoded_png = base64.b64encode(run_result.annotated_png_bytes).decode("ascii")

    return VisionDetectResponse(
        filename=validated.safe_filename,
        image_format=validated.image_format,
        width=validated.width,
        height=validated.height,
        is_simulated=run_result.is_simulated,
        detections=run_result.detections,
        assessment=assessment,
        annotated_image_base64=encoded_png,
    )


@router.post("/detect-video", response_model=VideoDetectResponse)
async def detect_disaster_video(
    settings: Annotated[Settings, Depends(get_app_settings)],
    file: Annotated[UploadFile, File(...)],
    confidence_threshold: Annotated[float | None, Form(ge=0.05, le=0.95)] = None,
    demo_mode: Annotated[bool, Form()] = False,
) -> VideoDetectResponse:
    """Validate an uploaded UAV video, extract OpenCV keyframes, and run YOLO detection."""
    max_bytes = settings.max_video_size_mb * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Video exceeds maximum allowed size of {settings.max_video_size_mb} MB.",
        )

    try:
        extracted = extract_video_frames(
            raw_bytes,
            file.filename,
            max_size_mb=settings.max_video_size_mb,
            sample_fps=settings.video_sample_fps,
            max_frames=settings.video_max_frames,
            max_dimension_px=settings.max_image_dimension_px,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    detector = DisasterObjectDetector(
        model_name=settings.yolo_model_name,
        allow_demo_fallback=settings.vision_demo_mode_fallback,
    )
    conf = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.yolo_confidence_threshold
    )

    base_ts = datetime.now(UTC)
    frame_results: list[VideoFrameDetectionResult] = []
    all_detections: list[DetectionEvent] = []
    any_simulated = False
    last_run = None
    peak_image = extracted.frames[0].image

    for frame in extracted.frames:
        try:
            run = detector.detect(frame.image, confidence_threshold=conf, force_demo=demo_mode)
        except VisionDetectionError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        frame_ts = base_ts + timedelta(seconds=frame.timestamp_offset_s)
        stamped_dets = [d.model_copy(update={"timestamp_utc": frame_ts}) for d in run.detections]
        all_detections.extend(stamped_dets)
        if run.is_simulated:
            any_simulated = True
        if last_run is None or len(stamped_dets) >= len(last_run.detections):
            last_run = run
            peak_image = frame.image

        frame_results.append(
            VideoFrameDetectionResult(
                frame_index=frame.frame_index,
                timestamp_offset_s=frame.timestamp_offset_s,
                timestamp_utc=frame_ts,
                detections=stamped_dets,
                annotated_image_base64=base64.b64encode(run.annotated_png_bytes).decode("ascii"),
            )
        )

    assert last_run is not None
    combined_run = type(last_run)(
        detections=all_detections,
        annotated_image=last_run.annotated_image,
        annotated_png_bytes=last_run.annotated_png_bytes,
        is_simulated=any_simulated,
        model_used=last_run.model_used,
        simulation_reason=last_run.simulation_reason,
    )
    summary = build_assessment_summary(
        combined_run,
        region=settings.default_region_name,
        scenario=settings.default_scenario,
        source_image=peak_image,
    )

    return VideoDetectResponse(
        filename=extracted.safe_filename,
        native_fps=extracted.native_fps,
        total_frames=extracted.total_frames,
        duration_s=extracted.duration_s,
        frames_analyzed=len(frame_results),
        is_simulated=any_simulated,
        frames=frame_results,
        assessment=summary,
    )


@router.get("/sample-image")
async def get_sample_flood_image() -> dict[str, str]:
    """Return the offline synthetic Chennai urban flood sample image as base64 PNG."""
    png_bytes = generate_chennai_flood_sample_image()
    return {
        "filename": "chennai_flood_sample.png",
        "image_base64": base64.b64encode(png_bytes).decode("ascii"),
    }
