"""OpenCV video upload validation and keyframe extraction for UAV footage."""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image

from app.vision.validator import ImageValidationError

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})


@dataclass(frozen=True)
class ExtractedVideoFrame:
    """Single RGB keyframe sampled from an uploaded video."""

    frame_index: int
    timestamp_offset_s: float
    image: Image.Image


@dataclass(frozen=True)
class VideoExtractionResult:
    """Validated video metadata and sampled RGB keyframes."""

    safe_filename: str
    size_bytes: int
    native_fps: float
    total_frames: int
    duration_s: float
    frames: list[ExtractedVideoFrame]


def extract_video_frames(
    raw_bytes: bytes,
    filename: str | None,
    *,
    max_size_mb: int = 50,
    sample_fps: float = 1.0,
    max_frames: int = 6,
    max_dimension_px: int = 8192,
) -> VideoExtractionResult:
    """Validate an uploaded video and sample keyframes cleanly using OpenCV."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded video file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(f"Video exceeds maximum allowed size of {max_size_mb} MB.")

    safe_name = Path(filename or "clip.mp4").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported video extension. Allowed formats: MP4, AVI, MOV, MKV."
        )

    tmp_path: Path | None = None
    cap: cv2.VideoCapture | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise ImageValidationError("Unable to decode uploaded video stream.")

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0 or native_fps > 240.0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width > max_dimension_px or height > max_dimension_px:
            raise ImageValidationError(
                f"Video resolution ({width}x{height}) exceeds {max_dimension_px}px limit."
            )

        step = max(1, int(round(native_fps / max(0.1, sample_fps))))
        extracted: list[ExtractedVideoFrame] = []
        idx = 0

        while len(extracted) < max_frames:
            ok, bgr_frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                fh, fw = bgr_frame.shape[:2]
                if fw > max_dimension_px or fh > max_dimension_px:
                    raise ImageValidationError(
                        f"Video frame ({fw}x{fh}) exceeds {max_dimension_px}px limit."
                    )
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                extracted.append(
                    ExtractedVideoFrame(
                        frame_index=idx,
                        timestamp_offset_s=round(idx / native_fps, 2),
                        image=pil_img,
                    )
                )
            idx += 1

        if not extracted:
            raise ImageValidationError("No readable video frames found in uploaded file.")

        observed_total = max(total_frames, idx)
        duration_s = round(observed_total / native_fps, 2)
        return VideoExtractionResult(
            safe_filename=safe_name,
            size_bytes=len(raw_bytes),
            native_fps=round(native_fps, 2),
            total_frames=observed_total,
            duration_s=duration_s,
            frames=extracted,
        )
    finally:
        if cap is not None:
            cap.release()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
