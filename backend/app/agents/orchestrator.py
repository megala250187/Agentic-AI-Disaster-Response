"""Five coordinated disaster-response agents with Gemini + deterministic fallback."""

from typing import Any

from pydantic import BaseModel, Field

from app.agents.llm_client import GeminiStructuredClient
from app.domain.dispatch import (
    CapAlertDraft,
    DispatchProposal,
    ProposalStatus,
    ResourceUnit,
    UnitStatus,
    UnitType,
)
from app.domain.incidents import (
    AssessmentSource,
    HazardType,
    Incident,
    IncidentSeverity,
    IncidentStatus,
)
from app.domain.telemetry import GeoreferencedObject
from app.gis.crs import metric_distance_m
from app.gis.road_network import ChennaiRoadNetwork, RouteAnalysisResult
from app.gis.spatial_ops import FloodZone, find_containing_flood_zones
from app.security.pii_sanitizer import sanitize_untrusted_text
from app.vision.assessment import DisasterAssessmentSummary


class AgentStepTrace(BaseModel):
    """Explainable output record from one coordinated agent."""

    agent_name: str
    source: AssessmentSource
    summary: str
    explanation: str
    confidence: float = Field(ge=0.0, le=1.0)
    data: dict[str, Any] = Field(default_factory=dict)


class _GeminiDamageOutput(BaseModel):
    hazard_type: HazardType
    severity_score: int = Field(ge=1, le=5)
    affected_people_est: int = Field(ge=0, le=10000)
    damage_summary: str
    explanation: str
    confidence: float = Field(ge=0.0, le=1.0)


class _GeminiPriorityOutput(BaseModel):
    priority_score: int = Field(ge=0, le=100)
    severity_level: int = Field(ge=1, le=5)
    recommended_unit_type: UnitType
    rationale: str
    cap_headline: str
    cap_instruction: str


class CoordinatedResponseResult(BaseModel):
    """Full multi-agent assessment, prioritized incident, HITL proposal, and agent traces."""

    incident: Incident
    proposal: DispatchProposal | None = None
    route_analysis: RouteAnalysisResult | None = None
    agent_traces: list[AgentStepTrace]


class ImageAssessmentAgent:
    """Agent 1: Summarizes visual detections, counts, confidence, and simulation flags."""

    def run(self, vision_summary: DisasterAssessmentSummary | None) -> AgentStepTrace:
        if vision_summary is None:
            return AgentStepTrace(
                agent_name="Image Assessment Agent",
                source=AssessmentSource.RULE_FALLBACK,
                summary="No imagery provided; relying on citizen/telemetry inputs.",
                explanation="Image pipeline was not invoked for this incident.",
                confidence=0.6,
                data={"has_imagery": False, "class_counts": {}},
            )

        sim_note = (
            "SIMULATED demo detections."
            if vision_summary.is_simulated
            else "Model inference active."
        )
        return AgentStepTrace(
            agent_name="Image Assessment Agent",
            source=AssessmentSource.RULE_FALLBACK,
            summary=vision_summary.observation_summary,
            explanation=(
                f"Processed via {vision_summary.model_used}. "
                f"Detected {vision_summary.total_detections} visible object(s) "
                f"(mean confidence {vision_summary.average_confidence:.0%}). "
                f"{sim_note}"
            ),
            confidence=max(0.4, vision_summary.average_confidence or 0.65),
            data={
                "has_imagery": True,
                "is_simulated": vision_summary.is_simulated,
                "class_counts": vision_summary.class_counts,
                "total_detections": vision_summary.total_detections,
            },
        )


class DamageAnalysisAgent:
    """Agent 2: Synthesizes visual cues, water depth, and report text via Gemini or rules."""

    def __init__(self, llm: GeminiStructuredClient) -> None:
        self._llm = llm

    def run(
        self,
        *,
        report_text: str,
        water_depth_cm: float | None,
        vision_summary: DisasterAssessmentSummary | None,
    ) -> tuple[HazardType, IncidentSeverity, int, str, AgentStepTrace]:
        clean_text = sanitize_untrusted_text(report_text)
        counts = vision_summary.class_counts if vision_summary else {}
        cues = vision_summary.visual_cues if vision_summary else None
        people_detected = counts.get("person", 0)

        prompt = (
            "Analyze this Chennai urban flood report and visual object counts. "
            "Do NOT claim certified structural collapse unless explicitly stated in text.\n"
            f"DATA_TEXT: {clean_text}\n"
            f"WATER_DEPTH_CM: {water_depth_cm}\n"
            f"OBJECT_COUNTS: {counts}\n"
            f"OPENCV_WATER_RATIO: {cues.water_surface_ratio if cues else 'N/A'}"
        )
        llm_out, source, fallback_note = self._llm.generate_structured(
            system_instruction=(
                "You are an emergency flood Damage Analysis Agent for Chennai, India. "
                "Respond strictly as JSON matching the schema. Keep claims conservative."
            ),
            user_prompt=prompt,
            response_schema=_GeminiDamageOutput,
        )

        if llm_out is not None:
            sev = IncidentSeverity(llm_out.severity_score)
            trace = AgentStepTrace(
                agent_name="Damage Analysis Agent",
                source=source,
                summary=llm_out.damage_summary,
                explanation=llm_out.explanation,
                confidence=llm_out.confidence,
                data={
                    "hazard_type": llm_out.hazard_type.value,
                    "severity": int(sev),
                    "affected_people_est": llm_out.affected_people_est,
                },
            )
            return (
                llm_out.hazard_type,
                sev,
                llm_out.affected_people_est,
                llm_out.damage_summary,
                trace,
            )

        # Deterministic rule-based fallback
        lowered = clean_text.lower()
        if "medical" in lowered or "ambulance" in lowered or "injured" in lowered:
            hazard = HazardType.MEDICAL_EMERGENCY
        elif people_detected > 0 or "stranded" in lowered or "trapped" in lowered:
            hazard = HazardType.STRANDED_CIVILIANS
        elif "bridge" in lowered or "road" in lowered or "block" in lowered or "bus" in lowered:
            hazard = HazardType.ROAD_BLOCKAGE
        elif (water_depth_cm or 0.0) >= 40.0 or "flood" in lowered:
            hazard = HazardType.URBAN_FLOOD
        else:
            hazard = HazardType.WATERLOGGING

        score = 2
        if (water_depth_cm or 0.0) >= 90.0 or (cues and cues.water_surface_ratio >= 0.45):
            score += 2
        elif (water_depth_cm or 0.0) >= 40.0 or (cues and cues.water_surface_ratio >= 0.2):
            score += 1
        if people_detected >= 2 or "stranded" in lowered or "medical" in lowered:
            score += 1
        severity = IncidentSeverity(min(5, max(1, score)))

        affected_est = max(
            people_detected, 5 if "family" in lowered or "bus" in lowered else people_detected
        )
        water_desc = (
            f"reported water depth ~{water_depth_cm:.0f} cm"
            if water_depth_cm is not None
            else (
                f"OpenCV surface water ratio ~{cues.water_surface_ratio:.0%}"
                if cues
                else "visual/textual flood indicators"
            )
        )
        summary = (
            f"Assessed {hazard.value} (Severity {int(severity)}/5) based on {water_desc} "
            f"and {people_detected} visible person(s)."
        )
        explanation = (
            f"Rule-based assessment ({fallback_note or 'deterministic mode'}): "
            f"evaluated depth/water-surface heuristics and visible entity counts without "
            "overclaiming structural building failure."
        )
        conf = round(cues.heuristic_confidence if cues else 0.72, 2)
        trace = AgentStepTrace(
            agent_name="Damage Analysis Agent",
            source=AssessmentSource.RULE_FALLBACK,
            summary=summary,
            explanation=explanation,
            confidence=conf,
            data={
                "hazard_type": hazard.value,
                "severity": int(severity),
                "affected_people_est": affected_est,
                "fallback_reason": fallback_note,
            },
        )
        return hazard, severity, affected_est, summary, trace


class GISContextAgent:
    """Agent 3: Correlates location with Chennai flood polygons and georef uncertainty."""

    def run(
        self,
        *,
        latitude: float,
        longitude: float,
        georef_objects: list[GeoreferencedObject],
        flood_zones: list[FloodZone] | None = None,
    ) -> tuple[list[FloodZone], float, AgentStepTrace]:
        matched_zones = find_containing_flood_zones(latitude, longitude, flood_zones)
        max_uncert = max((obj.uncertainty_radius_m for obj in georef_objects), default=15.0)
        zone_names = [z.name for z in matched_zones]

        if matched_zones:
            max_depth = max(z.water_depth_est_cm for z in matched_zones)
            summary = (
                f"Inside {len(matched_zones)} mapped Chennai flood zone(s): "
                f"{', '.join(zone_names)} (est. depth up to {max_depth} cm)."
            )
        else:
            summary = (
                "Location outside primary mapped sample flood polygons; monitor adjacent arterials."
            )

        trace = AgentStepTrace(
            agent_name="GIS Context Agent",
            source=AssessmentSource.RULE_FALLBACK,
            summary=summary,
            explanation=(
                f"Evaluated Shapely polygon containment in EPSG:4326 and UTM Zone 44N metrics "
                f"with estimated positional uncertainty ±{max_uncert:.1f} m."
            ),
            confidence=0.9 if matched_zones else 0.78,
            data={
                "matched_zones": zone_names,
                "uncertainty_radius_m": max_uncert,
                "georef_count": len(georef_objects),
            },
        )
        return matched_zones, max_uncert, trace


class EmergencyPrioritisationAgent:
    """Agent 4: Prioritizes incidents and recommends response unit type."""

    def __init__(self, llm: GeminiStructuredClient) -> None:
        self._llm = llm

    def run(
        self,
        *,
        hazard: HazardType,
        severity: IncidentSeverity,
        affected_people_est: int,
        matched_zones: list[FloodZone],
        summary_text: str,
    ) -> tuple[int, IncidentSeverity, UnitType, str, str, str, AgentStepTrace]:
        zone_info = ", ".join(f"{z.name} ({z.severity_label})" for z in matched_zones) or "None"
        llm_out, source, fallback_note = self._llm.generate_structured(
            system_instruction=(
                "You are an Emergency Prioritisation Agent for Chennai Flood Command. "
                "Recommend priority score (0-100), unit type, rationale, and CAP alert draft."
            ),
            user_prompt=(
                f"Hazard: {hazard.value}\nSeverity: {int(severity)}/5\n"
                f"Affected people est: {affected_people_est}\n"
                f"Flood zones: {zone_info}\nSummary: {summary_text}"
            ),
            response_schema=_GeminiPriorityOutput,
        )
        if llm_out is not None:
            final_sev = IncidentSeverity(llm_out.severity_level)
            trace = AgentStepTrace(
                agent_name="Emergency Prioritisation Agent",
                source=source,
                summary=(
                    f"Priority {llm_out.priority_score}/100 — "
                    f"Recommend {llm_out.recommended_unit_type.value}"
                ),
                explanation=llm_out.rationale,
                confidence=0.85,
                data={
                    "priority_score": llm_out.priority_score,
                    "recommended_unit_type": llm_out.recommended_unit_type.value,
                },
            )
            return (
                llm_out.priority_score,
                final_sev,
                llm_out.recommended_unit_type,
                llm_out.rationale,
                llm_out.cap_headline,
                llm_out.cap_instruction,
                trace,
            )

        # Deterministic rule-based prioritisation
        zone_bonus = 18 if matched_zones else 0
        priority_score = min(
            100, int(severity) * 16 + min(affected_people_est * 3, 20) + zone_bonus
        )
        elevated_sev = IncidentSeverity(
            min(5, int(severity) + (1 if matched_zones and severity < 4 else 0))
        )

        if hazard == HazardType.MEDICAL_EMERGENCY:
            unit_type = UnitType.AMBULANCE
        elif matched_zones or hazard in {HazardType.URBAN_FLOOD, HazardType.STRANDED_CIVILIANS}:
            unit_type = UnitType.NDRF_BOAT_TEAM
        elif hazard == HazardType.ROAD_BLOCKAGE:
            unit_type = UnitType.FIRE_RESCUE
        else:
            unit_type = UnitType.PUMP_CREW

        rationale = (
            f"Priority {priority_score}/100 ({elevated_sev.name}): {hazard.value} with "
            f"~{affected_people_est} affected person(s); matched flood zones: {zone_info}. "
            f"Recommending {unit_type.value} subject to human operator approval."
        )
        headline = f"Chennai Flood Response Advisory: {hazard.value.replace('_', ' ').title()}"
        instruction = (
            "Avoid submerged arterial roads and underpasses. Move to elevated structures and await "
            "authorized rescue teams."
        )
        trace = AgentStepTrace(
            agent_name="Emergency Prioritisation Agent",
            source=AssessmentSource.RULE_FALLBACK,
            summary=f"Priority {priority_score}/100 — Recommend {unit_type.value}",
            explanation=f"{rationale} ({fallback_note or 'deterministic scoring'})",
            confidence=0.82,
            data={
                "priority_score": priority_score,
                "recommended_unit_type": unit_type.value,
                "severity": int(elevated_sev),
            },
        )
        return priority_score, elevated_sev, unit_type, rationale, headline, instruction, trace


class ResourceAllocationAgent:
    """Agent 5: Selects nearest unit, runs NetworkX/OSMnx routing, and queues HITL proposal."""

    def __init__(self, road_network: ChennaiRoadNetwork) -> None:
        self._road_network = road_network

    def run(
        self,
        *,
        incident: Incident,
        preferred_unit_type: UnitType,
        units: list[ResourceUnit],
        rationale: str,
        cap_headline: str,
        cap_instruction: str,
        assessment_source: AssessmentSource,
        flood_zones: list[FloodZone] | None = None,
    ) -> tuple[DispatchProposal | None, RouteAnalysisResult | None, AgentStepTrace]:
        available = [u for u in units if u.status == UnitStatus.AVAILABLE]
        if not available:
            trace = AgentStepTrace(
                agent_name="Resource Allocation Agent",
                source=AssessmentSource.RULE_FALLBACK,
                summary="No AVAILABLE units currently staged for dispatch.",
                explanation=(
                    "All emergency units are currently busy or offline; "
                    "manual reallocation required."
                ),
                confidence=0.95,
                data={"available_units": 0},
            )
            return None, None, trace

        # Prefer matching unit type, otherwise select nearest available unit
        matching = [u for u in available if u.unit_type == preferred_unit_type]
        pool = matching or available
        chosen = min(
            pool,
            key=lambda u: metric_distance_m(
                u.latitude, u.longitude, incident.latitude, incident.longitude
            ),
        )

        route_result = self._road_network.compute_safe_route(
            chosen.latitude,
            chosen.longitude,
            incident.latitude,
            incident.longitude,
            flood_zones=flood_zones,
        )

        full_rationale = (
            f"{rationale} Staged unit {chosen.callsign} ({chosen.unit_type.value} from "
            f"{chosen.station_name}) selected. Route: {route_result.route.distance_m:.0f} m, "
            f"ETA ~{route_result.route.duration_s / 60:.1f} min. {route_result.advisory}"
        )

        proposal = DispatchProposal(
            incident_id=incident.incident_id,
            unit_id=chosen.unit_id,
            status=ProposalStatus.PENDING_APPROVAL,
            rationale=full_rationale,
            assessment_source=assessment_source,
            route=route_result.route,
            cap_alert=CapAlertDraft(
                headline=cap_headline,
                area_desc=f"{incident.region} ({incident.latitude:.4f}, {incident.longitude:.4f})",
                latitude=incident.latitude,
                longitude=incident.longitude,
                radius_m=max(300.0, incident.uncertainty_radius_m * 10.0),
                instruction=cap_instruction,
            ),
        )

        trace = AgentStepTrace(
            agent_name="Resource Allocation Agent",
            source=AssessmentSource.RULE_FALLBACK,
            summary=(
                f"Queued HITL Proposal for {chosen.callsign} "
                f"({route_result.route.distance_m:.0f} m, avoided "
                f"{route_result.route.blocked_edges_avoided} flooded edge(s))"
            ),
            explanation=(
                f"Computed shortest safe path via {route_result.graph_source}. "
                "Proposal locked in PENDING_APPROVAL until human operator authorization."
            ),
            confidence=0.88,
            data={
                "proposal_id": proposal.proposal_id,
                "unit_callsign": chosen.callsign,
                "accessible": route_result.accessible,
                "distance_m": route_result.route.distance_m,
                "blocked_edges_avoided": route_result.route.blocked_edges_avoided,
                "graph_source": route_result.graph_source,
            },
        )
        return proposal, route_result, trace


class DisasterAgentOrchestrator:
    """Coordinates all 5 agents sequentially with bounded deterministic state."""

    def __init__(
        self,
        *,
        gemini_api_key: str = "",
        gemini_model: str = "gemini-2.5-flash",
        road_network: ChennaiRoadNetwork | None = None,
    ) -> None:
        self._llm = GeminiStructuredClient(api_key=gemini_api_key, model=gemini_model)
        self._road_network = road_network or ChennaiRoadNetwork()
        self._image_agent = ImageAssessmentAgent()
        self._damage_agent = DamageAnalysisAgent(self._llm)
        self._gis_agent = GISContextAgent()
        self._priority_agent = EmergencyPrioritisationAgent(self._llm)
        self._alloc_agent = ResourceAllocationAgent(self._road_network)

    def run_pipeline(
        self,
        *,
        title: str,
        report_text: str,
        latitude: float,
        longitude: float,
        water_depth_cm: float | None = None,
        vision_summary: DisasterAssessmentSummary | None = None,
        georef_objects: list[GeoreferencedObject] | None = None,
        units: list[ResourceUnit] | None = None,
        region: str = "Chennai, Tamil Nadu, India",
        scenario: str = "urban_flood",
        flood_zones: list[FloodZone] | None = None,
    ) -> CoordinatedResponseResult:
        """Execute all 5 agents and emit an Incident + PENDING_APPROVAL DispatchProposal."""
        georefs = georef_objects or []
        trace_1 = self._image_agent.run(vision_summary)

        hazard, severity, affected_est, damage_summary, trace_2 = self._damage_agent.run(
            report_text=report_text,
            water_depth_cm=water_depth_cm,
            vision_summary=vision_summary,
        )

        matched_zones, uncert_m, trace_3 = self._gis_agent.run(
            latitude=latitude,
            longitude=longitude,
            georef_objects=georefs,
            flood_zones=flood_zones,
        )

        _, final_sev, unit_type, rationale, cap_headline, cap_instruction, trace_4 = (
            self._priority_agent.run(
                hazard=hazard,
                severity=severity,
                affected_people_est=affected_est,
                matched_zones=matched_zones,
                summary_text=damage_summary,
            )
        )

        # Determine primary assessment source across Gemini-enabled agents
        primary_source = (
            AssessmentSource.GEMINI_AI
            if AssessmentSource.GEMINI_AI in {trace_2.source, trace_4.source}
            else AssessmentSource.RULE_FALLBACK
        )

        incident = Incident(
            region=region,
            scenario=scenario,
            title=title,
            hazard_type=hazard,
            severity=final_sev,
            status=IncidentStatus.AWAITING_APPROVAL,
            confidence=round(
                (trace_1.confidence + trace_2.confidence + trace_3.confidence) / 3.0, 2
            ),
            latitude=latitude,
            longitude=longitude,
            uncertainty_radius_m=uncert_m,
            affected_people_est=affected_est,
            assessment_source=primary_source,
            georef_object_ids=[g.object_id for g in georefs],
            summary=damage_summary,
        )

        proposal, route_res, trace_5 = self._alloc_agent.run(
            incident=incident,
            preferred_unit_type=unit_type,
            units=units or [],
            rationale=rationale,
            cap_headline=cap_headline,
            cap_instruction=cap_instruction,
            assessment_source=primary_source,
            flood_zones=flood_zones,
        )

        return CoordinatedResponseResult(
            incident=incident,
            proposal=proposal,
            route_analysis=route_res,
            agent_traces=[trace_1, trace_2, trace_3, trace_4, trace_5],
        )
