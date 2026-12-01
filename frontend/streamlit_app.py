"""Streamlit Phase 1 Dashboard: Disaster Image Ingestion & AI Object Detection MVP."""

import sys
from pathlib import Path

import streamlit as st

# Ensure modular backend package is importable when launched from repo root.
_BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.vision.assessment import build_assessment_summary  # noqa: E402
from app.vision.detector import (  # noqa: E402
    SUPPORTED_DISASTER_CLASSES,
    DisasterObjectDetector,
    VisionDetectionError,
)
from app.vision.sample_data import generate_chennai_flood_sample_image  # noqa: E402
from app.vision.validator import ImageValidationError, validate_uploaded_image  # noqa: E402


@st.cache_resource
def _get_detector(model_name: str, allow_demo_fallback: bool) -> DisasterObjectDetector:
    """Cache the YOLO detector instance across Streamlit reruns."""
    return DisasterObjectDetector(
        model_name=model_name,
        allow_demo_fallback=allow_demo_fallback,
    )


def main() -> None:
    """Render the Streamlit Phase 1 disaster image assessment interface."""
    settings = get_settings()

    st.set_page_config(
        page_title="DisasterResponseAI — Phase 1 Vision MVP",
        page_icon="🛰️",
        layout="wide",
    )

    st.title("DisasterResponseAI — Phase 1: Image Ingestion & Object Detection MVP")
    st.caption(
        f"Active Region: **{settings.default_region_name}** | "
        f"Scenario: **{settings.default_scenario}** | "
        f"UTM Zone: **{settings.region_utm_epsg}**"
    )

    with st.sidebar:
        st.header("Detection Controls")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(settings.yolo_confidence_threshold),
            step=0.05,
        )
        force_demo = st.toggle(
            "Force Demo / Simulated Mode",
            value=False,
            help=(
                "Use deterministic simulated detections without downloading or running YOLO "
                "weights. Automatic fallback also triggers if model weights are unavailable."
            ),
        )
        st.divider()
        st.subheader("Offline Sample")
        if st.button("Load Sample Chennai Flood Image", use_container_width=True):
            st.session_state["sample_image_bytes"] = generate_chennai_flood_sample_image()
            st.session_state["sample_image_name"] = "chennai_flood_sample.png"

        if "sample_image_bytes" in st.session_state and st.button(
            "Clear Sample Image", use_container_width=True
        ):
            st.session_state.pop("sample_image_bytes", None)
            st.session_state.pop("sample_image_name", None)

        st.divider()
        st.markdown("**Supported Classes:** " + ", ".join(sorted(SUPPORTED_DISASTER_CLASSES)))
        st.markdown(f"**Upload Limits:** JPG, JPEG, PNG up to **{settings.max_upload_size_mb} MB**")
        st.info(
            "Modular Foundation: Outputs canonical `DetectionEvent` schemas ready for "
            "NavIC telemetry sync, georeferencing, NetworkX/OSMnx routing, and Gemini HITL "
            "dispatch in upcoming phases."
        )

    uploaded_file = st.file_uploader(
        "Upload a disaster / UAV / street-level image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )

    raw_bytes: bytes | None = None
    filename: str | None = None
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name
    elif "sample_image_bytes" in st.session_state:
        raw_bytes = st.session_state["sample_image_bytes"]
        filename = st.session_state.get("sample_image_name", "chennai_flood_sample.png")
        st.info(f"Using built-in offline sample image: `{filename}`")

    if raw_bytes is None:
        st.markdown(
            "Upload a `.jpg`, `.jpeg`, or `.png` image above, or click "
            "**Load Sample Chennai Flood Image** in the sidebar to test offline."
        )
        return

    try:
        validated = validate_uploaded_image(
            raw_bytes,
            filename,
            max_size_mb=settings.max_upload_size_mb,
            max_dimension_px=settings.max_image_dimension_px,
        )
    except ImageValidationError as exc:
        st.error(f"Image validation failed: {exc}")
        return
    except Exception:
        st.error("Unable to process the uploaded file safely. Please try another image.")
        return

    detector = _get_detector(settings.yolo_model_name, settings.vision_demo_mode_fallback)
    try:
        with st.spinner("Running object detection..."):
            run_result = detector.detect(
                validated.image,
                confidence_threshold=confidence_threshold,
                force_demo=force_demo,
            )
    except VisionDetectionError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("An unexpected error occurred during object detection.")
        return

    assessment = build_assessment_summary(
        run_result,
        region=settings.default_region_name,
        scenario=settings.default_scenario,
        source_image=validated.image,
    )

    if assessment.is_simulated:
        st.warning(
            f"**SIMULATED / DEMO RESULTS ACTIVE** — "
            f"{assessment.simulation_notice or 'Simulated detections shown.'}"
        )

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(
            validated.image,
            caption=f"{validated.safe_filename} ({validated.width}x{validated.height}px, "
            f"{validated.image_format})",
            use_container_width=True,
        )
    with col_ann:
        st.subheader("Annotated Detections")
        st.image(
            run_result.annotated_image,
            caption=f"Model: {assessment.model_used}",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Disaster Assessment Summary")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Detected Objects", assessment.total_detections)
    m2.metric("Distinct Classes", len(assessment.class_counts))
    m3.metric("Mean Confidence", f"{assessment.average_confidence:.1%}")

    st.write(assessment.observation_summary)
    for note in assessment.operational_notes:
        st.markdown(f"- {note}")

    st.info(assessment.limitations_disclaimer)

    st.subheader("Detection Counts & Confidence Details")
    if assessment.class_counts:
        count_cols = st.columns(min(4, len(assessment.class_counts)))
        for idx, (cls_name, cls_count) in enumerate(assessment.class_counts.items()):
            count_cols[idx % len(count_cols)].metric(cls_name.title(), cls_count)

        rows = [
            {
                "Class": det.label,
                "Confidence": f"{det.confidence:.1%}",
                "BBox (x_min, y_min, x_max, y_max)": (
                    f"({det.bbox.x_min:.0f}, {det.bbox.y_min:.0f}, "
                    f"{det.bbox.x_max:.0f}, {det.bbox.y_max:.0f})"
                ),
            }
            for det in run_result.detections
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.write("No detections above the selected confidence threshold.")


if __name__ == "__main__":
    main()
