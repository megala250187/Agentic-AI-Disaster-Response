"""Factual disaster object and visual damage heuristic assessment summary."""

from collections import Counter

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from app.vision.detector import DetectionRunResult

STRUCTURAL_LIMITATION_DISCLAIMER = (
    "Scope Notice: Object detection identifies visible people and vehicles only, and OpenCV "
    "cues are surface/color/edge heuristics. They do NOT diagnose certified structural integrity "
    "or hidden building collapse on their own. Combine with NavIC georeferencing, GIS context, "
    "and human/engineering inspection."
)


class VisualDamageCues(BaseModel):
    """Heuristic OpenCV visual cues (water/mud surface ratio, edge clutter, severity score)."""

    water_surface_ratio: float = Field(ge=0.0, le=1.0)
    edge_clutter_ratio: float = Field(ge=0.0, le=1.0)
    heuristic_damage_level: str
    heuristic_confidence: float = Field(ge=0.0, le=1.0)


def compute_visual_damage_cues(image: Image.Image) -> VisualDamageCues:
    """Estimate waterlogging & visual clutter cues via OpenCV HSV/Canny heuristics."""
    rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Approximate muddy/standing floodwater hue/saturation/value bands in HSV
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    water_mask = ((h_ch >= 80) & (h_ch <= 130) & (s_ch >= 20) & (v_ch >= 35) & (v_ch <= 210)) | (
        (h_ch >= 12) & (h_ch <= 35) & (s_ch >= 25) & (s_ch <= 165) & (v_ch >= 45) & (v_ch <= 175)
    )
    water_ratio = float(np.mean(water_mask))

    edges = cv2.Canny(gray, 80, 180)
    edge_ratio = float(np.mean(edges > 0))

    score = min(0.95, 0.35 + water_ratio * 0.45 + min(edge_ratio * 1.5, 0.2))
    if water_ratio >= 0.45:
        level = "HIGH_WATER_PRESENCE_HEURISTIC"
    elif water_ratio >= 0.20:
        level = "MODERATE_WATER_PRESENCE_HEURISTIC"
    else:
        level = "LOW_WATER_PRESENCE_HEURISTIC"

    return VisualDamageCues(
        water_surface_ratio=round(water_ratio, 4),
        edge_clutter_ratio=round(edge_ratio, 4),
        heuristic_damage_level=level,
        heuristic_confidence=round(score, 4),
    )


class DisasterAssessmentSummary(BaseModel):
    """Structured summary produced from Phase 1 object detection and OpenCV visual cues."""

    region: str = "Chennai, Tamil Nadu, India"
    scenario: str = "urban_flood"
    total_detections: int = Field(ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    average_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_simulated: bool
    model_used: str
    simulation_notice: str | None = None
    visual_cues: VisualDamageCues | None = None
    observation_summary: str
    operational_notes: list[str] = Field(default_factory=list)
    limitations_disclaimer: str = STRUCTURAL_LIMITATION_DISCLAIMER


def build_assessment_summary(
    run_result: DetectionRunResult,
    *,
    region: str = "Chennai, Tamil Nadu, India",
    scenario: str = "urban_flood",
    source_image: Image.Image | None = None,
) -> DisasterAssessmentSummary:
    """Summarize detected object counts, OpenCV visual cues, and operational context."""
    counts = dict(sorted(Counter(det.label for det in run_result.detections).items()))
    total = len(run_result.detections)
    avg_conf = (
        round(sum(det.confidence for det in run_result.detections) / total, 4) if total > 0 else 0.0
    )
    cues = compute_visual_damage_cues(source_image) if source_image is not None else None

    if total == 0:
        obs = (
            "No supported target objects (people, cars, buses, trucks, boats, or two-wheelers) "
            "were detected above the current confidence threshold."
        )
    else:
        parts = [f"{count} {label}" for label, count in counts.items()]
        obs = f"Detected {total} visible object(s): {', '.join(parts)}."

    if cues is not None:
        obs += (
            f" OpenCV visual cue: {cues.heuristic_damage_level} "
            f"(estimated surface water ratio {cues.water_surface_ratio:.0%}, "
            f"heuristic confidence {cues.heuristic_confidence:.0%})."
        )

    if run_result.is_simulated:
        obs = f"[SIMULATED DEMO RESULT] {obs}"

    notes: list[str] = []
    if counts.get("person", 0) > 0:
        notes.append(
            f"{counts['person']} person(s) observed in frame; "
            "prioritize visual verification for potential rescue or evacuation needs."
        )
    vehicle_count = sum(counts.get(k, 0) for k in ("car", "bus", "truck", "motorcycle", "bicycle"))
    if vehicle_count > 0:
        notes.append(
            f"{vehicle_count} road vehicle(s) detected; verify passability and potential road "
            "obstructions once georeferenced onto the OSM road network."
        )
    if counts.get("boat", 0) > 0:
        notes.append(f"{counts['boat']} watercraft observed in scene.")
    if not notes:
        notes.append(
            "Consider lowering the confidence threshold or inspecting higher-resolution frames."
        )
    if run_result.is_simulated:
        notes.insert(
            0,
            "Results below are SIMULATED for offline demonstration and must not drive dispatch.",
        )

    return DisasterAssessmentSummary(
        region=region,
        scenario=scenario,
        total_detections=total,
        class_counts=counts,
        average_confidence=avg_conf,
        is_simulated=run_result.is_simulated,
        model_used=run_result.model_used,
        simulation_notice=run_result.simulation_reason,
        visual_cues=cues,
        observation_summary=obs,
        operational_notes=notes,
    )
