"""Secure image upload validation (extension, magic-bytes, size, and pixel limits)."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
ALLOWED_PIL_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG"})


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


@dataclass(frozen=True)
class ValidatedImage:
    """Sanitized, in-memory RGB image ready for object detection."""

    image: Image.Image
    safe_filename: str
    image_format: str
    size_bytes: int
    width: int
    height: int


def validate_uploaded_image(
    raw_bytes: bytes,
    filename: str | None,
    *,
    max_size_mb: int = 10,
    max_dimension_px: int = 8192,
) -> ValidatedImage:
    """Validate uploaded bytes by extension, size, PIL header signature, and pixel bounds."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(f"File exceeds maximum allowed size of {max_size_mb} MB.")

    safe_name = Path(filename or "upload.png").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported file extension. Only JPG, JPEG, and PNG images are allowed."
        )

    # Guard against decompression bombs before decoding pixel buffers.
    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_dimension_px * max_dimension_px
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            if detected_format not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError("File content does not match a valid JPEG or PNG image.")
            probe.verify()

        with Image.open(BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("Image dimensions must be positive.")
            if width > max_dimension_px or height > max_dimension_px:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed {max_dimension_px}px limit."
                )

            # Transpose per EXIF orientation, then copy to clean RGB image (strips EXIF).
            normalized = ImageOps.exif_transpose(img)
            rgb_image = normalized.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise ImageValidationError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels

    return ValidatedImage(
        image=rgb_image,
        safe_filename=safe_name,
        image_format=detected_format,
        size_bytes=len(raw_bytes),
        width=rgb_image.width,
        height=rgb_image.height,
    )
