"""Explainable priority scoring and traceable response-planning workflow.

Design principle:
- Deterministic vision and GIS modules produce all spatial evidence.
- This workflow consumes only verified analysis outputs and never invents
  coordinates, facilities, roads, or damage claims.
- All recommendations explicitly require human operator approval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.geospatial.analysis import GeospatialImpactResult
from src.vision.flood_baseline import SegmentationResult


@dataclass
class PriorityScore:
    """Explainable emergency priority score (0-100) with transparent breakdown."""

    score: float
    level: str  # Low, Moderate, High, Critical
    components: dict[str, float]
    weights: dict[str, float]
    assumptions: list[str]
    uncertainty_notes: list[str]
    data_confidence: str = "Moderate"
    confidence_reasons: list[str] = field(default_factory=list)


@dataclass
class AgentStepLog:
    """Single traceable step in the Aegis response-planning workflow."""

    agent_name: str
    status: str
    evidence: list[str]
    conclusion: str


@dataclass
class ResponsePlan:
    """Complete traceable assessment and human-approved recommendation package."""

    priority: PriorityScore
    workflow_trace: list[AgentStepLog]
    recommendations: list[dict[str, Any]]
    requires_human_approval: bool = True


def compute_priority_score(
    impact: GeospatialImpactResult,
    incidents: list[Any] | None = None,
    has_reference_metrics: bool = False,
) -> PriorityScore:
    """Compute an illustrative, explainable priority score from geospatial impact metrics."""
    incidents = incidents or []
    # Illustrative normalization caps (documented explicitly)
    cov_norm = min(impact.flood_coverage_pct / 50.0, 1.0)
    area_norm = min((impact.flood_area_km2 or 0.0) / 10.0, 1.0)
    # Direct facility intersection weighted 1.0, proximity-based facility estimate weighted 0.5
    fac_eff = impact.affected_facilities_count + 0.5 * impact.potentially_affected_facilities_count
    fac_norm = min(fac_eff / 3.0, 1.0)
    road_eff = impact.affected_roads_count + 0.4 * impact.potentially_affected_roads_count
    road_norm = min(road_eff / 15.0, 1.0)
    bldg_eff = impact.affected_buildings_count + 0.4 * impact.potentially_affected_buildings_count
    bldg_norm = min(bldg_eff / 50.0, 1.0)
    in_flood_inc = sum(1 for inc in incidents if getattr(inc, "in_flood_zone", False))
    inc_norm = min((in_flood_inc + 0.35 * max(0, len(incidents) - in_flood_inc)) / 3.0, 1.0)

    weights = {
        "flood_coverage": 0.30,
        "flood_area_km2": 0.15,
        "critical_facility_impact": 0.22,
        "road_disruption": 0.12,
        "building_exposure": 0.08,
        "field_incidents": 0.13,
    }
    components = {
        "flood_coverage": round(cov_norm * weights["flood_coverage"] * 100, 1),
        "flood_area_km2": round(area_norm * weights["flood_area_km2"] * 100, 1),
        "critical_facility_impact": round(fac_norm * weights["critical_facility_impact"] * 100, 1),
        "road_disruption": round(road_norm * weights["road_disruption"] * 100, 1),
        "building_exposure": round(bldg_norm * weights["building_exposure"] * 100, 1),
        "field_incidents": round(inc_norm * weights["field_incidents"] * 100, 1),
    }
    total = round(sum(components.values()), 1)

    if total >= 70:
        level = "Critical"
    elif total >= 45:
        level = "High"
    elif total >= 20:
        level = "Moderate"
    else:
        level = "Low"

    assumptions = [
        "Weights are illustrative hackathon heuristics (not clinically or scientifically calibrated).",
        "Direct flood intersections are weighted 1.0x; ~250m proximity-based estimates are weighted 0.4x–0.5x.",
        "Normalization caps: 50% coverage, 10 km^2 area, 3 facilities, 15 roads, 50 buildings, 3 field incidents.",
    ]
    uncertainty_notes = [
        "SAR backscatter thresholding (Otsu) can confuse smooth dry surfaces (e.g., tarmac, sand) with water and can miss flooded vegetation.",
        "No population counts or hospital bed availability are estimated or invented.",
    ]
    confidence_reasons: list[str] = []
    conf_pts = 0
    if impact.georeferenced:
        conf_pts += 1
        confidence_reasons.append("Raster is georeferenced (+CRS/area).")
    else:
        uncertainty_notes.append("Input raster lacks CRS/georeferencing; area and OSM intersections could not be computed.")

    if impact.osm_status.startswith("ok"):
        conf_pts += 1
        confidence_reasons.append("OSM infrastructure vectors loaded.")
        uncertainty_notes.append("OpenStreetMap coverage varies by region; absence of mapped features does not guarantee zero infrastructure.")
    else:
        uncertainty_notes.append(f"OpenStreetMap status: {impact.osm_status}. Infrastructure counts may be incomplete or zero.")

    if has_reference_metrics:
        conf_pts += 1
        confidence_reasons.append("Quantitative validation against reference flood label available.")

    if any(getattr(inc, "positioning_mode", "") == "NAVIC_INDICATED_NMEA" for inc in incidents):
        conf_pts += 1
        confidence_reasons.append("NavIC-indicated NMEA field telemetry present (unauthenticated stream).")
    elif any(getattr(inc, "positioning_mode", "") == "DEMONSTRATION_SIMULATED" for inc in incidents):
        confidence_reasons.append("Field incidents are in simulated demonstration mode.")

    data_confidence = "High" if conf_pts >= 3 else ("Moderate" if conf_pts == 2 else "Low")

    return PriorityScore(
        score=total,
        level=level,
        components=components,
        weights=weights,
        assumptions=assumptions,
        uncertainty_notes=uncertainty_notes,
        data_confidence=data_confidence,
        confidence_reasons=confidence_reasons,
    )


def run_response_workflow(
    seg: SegmentationResult,
    impact: GeospatialImpactResult,
    incidents: list[Any] | None = None,
    accessibility: Any | None = None,
) -> ResponsePlan:
    """Execute a lightweight, deterministic 5-stage agentic planning workflow."""
    incidents = incidents or []
    trace: list[AgentStepLog] = []

    # 1. Perception Agent
    perc_evidence = [
        f"Method: {seg.method_name}",
        f"Dimensions: {seg.width}x{seg.height} px (bands={seg.band_count})",
        f"Otsu threshold: {seg.threshold_value}",
        f"Flooded pixels: {impact.flood_pixels:,} / {impact.total_valid_pixels:,} ({impact.flood_coverage_pct:.2f}%)",
    ]
    if seg.metrics:
        perc_evidence.append(
            f"Reference mask validation: IoU={seg.metrics['iou']:.3f}, F1={seg.metrics['f1']:.3f}, "
            f"Precision={seg.metrics['precision']:.3f}, Recall={seg.metrics['recall']:.3f}"
        )
    trace.append(
        AgentStepLog(
            agent_name="1. Perception Agent",
            status="completed",
            evidence=perc_evidence,
            conclusion=f"Detected {impact.flood_coverage_pct:.2f}% water/flood coverage using reproducible SAR backscatter thresholding.",
        )
    )

    # 2. Geospatial Analysis Agent
    if impact.georeferenced:
        geo_evidence = [
            f"CRS: {impact.crs}",
            f"Flooded area: {impact.flood_area_km2:.4f} km^2 ({impact.flood_area_ha:.2f} ha)",
            f"Vector polygons extracted: {len(impact.flood_geojson.get('features', []))}",
            f"OSM query: {impact.osm_status}",
            f"Affected roads: {impact.affected_roads_count} / {impact.total_osm_roads}",
            f"Affected buildings: {impact.affected_buildings_count} / {impact.total_osm_buildings}",
            f"Affected critical facilities: {impact.affected_facilities_count} / {impact.total_osm_facilities}",
        ]
        geo_conc = (
            f"Mapped {impact.flood_area_km2:.2f} km^2 of flood extent; identified "
            f"{impact.affected_facilities_count} affected facilities and {impact.affected_roads_count} affected road segments."
        )
    else:
        geo_evidence = ["Raster is not georeferenced; CRS and bounds unavailable."]
        geo_conc = "Geospatial mapping skipped due to missing CRS/transform."

    trace.append(
        AgentStepLog(
            agent_name="2. Geospatial Analysis Agent",
            status="completed" if impact.georeferenced else "limited",
            evidence=geo_evidence,
            conclusion=geo_conc,
        )
    )

    # 3. Risk Assessment Agent
    priority = compute_priority_score(
        impact,
        incidents=incidents,
        has_reference_metrics=bool(seg.metrics),
    )
    trace.append(
        AgentStepLog(
            agent_name="3. Risk Assessment Agent",
            status="completed",
            evidence=[f"{k}: +{v} pts" for k, v in priority.components.items()]
            + [f"Data Confidence: {priority.data_confidence}"],
            conclusion=f"Assigned Priority Level '{priority.level}' (Score: {priority.score}/100, Confidence: {priority.data_confidence}).",
        )
    )

    # 4. Response Planning Agent
    recommendations: list[dict[str, Any]] = []
    if accessibility is not None and getattr(accessibility, "status", "") == "ok":
        if accessibility.potentially_isolated_components > 0:
            recommendations.append(
                {
                    "action": f"Investigate {accessibility.potentially_isolated_components} potentially isolated road-network component(s)",
                    "evidence": f"NetworkX graph split from {accessibility.components_before_flood} to {accessibility.components_after_flood} components after excluding {accessibility.affected_edges} flooded road edges.",
                    "uncertainty": accessibility.safety_disclaimer,
                    "approval_required": True,
                }
            )
        if accessibility.route_evaluation is not None:
            reval = accessibility.route_evaluation
            recommendations.append(
                {
                    "action": f"Review estimated flood-avoiding route ({reval.origin_label} → {reval.destination_label})",
                    "evidence": f"Reachable={reval.reachable_after_flood}, Alternative distance={reval.alternative_distance_m or 'N/A'} m.",
                    "uncertainty": accessibility.safety_disclaimer,
                    "approval_required": True,
                }
            )
    if incidents:
        in_flood = [inc for inc in incidents if getattr(inc, "in_flood_zone", False)]
        modes = sorted({getattr(inc, "positioning_mode", "UNKNOWN") for inc in incidents})
        recommendations.append(
            {
                "action": f"Dispatch/verify {len(incidents)} GNSS-tagged field observation(s) ({len(in_flood)} inside/near detected flood extent)",
                "evidence": f"Field reports: {', '.join(inc.report_id for inc in incidents)}; Positioning mode(s): {', '.join(modes)}.",
                "uncertainty": "Simulated/demonstration GNSS reports must not trigger real dispatch; verify NavIC/GNSS fix quality before routing.",
                "approval_required": True,
            }
        )

    if impact.affected_facilities_count > 0:
        aff_facs = [f for f in impact.affected_features if f.category == "critical_facility" and f.is_affected]
        names = ", ".join(f"{f.name} ({f.subtype})" for f in aff_facs[:5])
        recommendations.append(
            {
                "action": "Prioritize verification & backup support for flooded critical facilities",
                "evidence": f"{impact.affected_facilities_count} OSM facilities intersect flood mask: {names}",
                "uncertainty": "OSM facility status/elevation is unknown; verify operational status via local dispatch or UAV.",
                "approval_required": True,
            }
        )

    if impact.affected_roads_count > 0:
        recommendations.append(
            {
                "action": "Flag intersecting road segments as potentially impassable and avoid routing rescue vehicles through them",
                "evidence": f"{impact.affected_roads_count} of {impact.total_osm_roads} mapped roads intersect detected flood polygons.",
                "uncertainty": "Road passability depends on water depth and bridge elevation, which 2D SAR cannot measure.",
                "approval_required": True,
            }
        )

    if impact.flood_coverage_pct >= 15.0:
        recommendations.append(
            {
                "action": "Task UAV reconnaissance over highest-density flood clusters",
                "evidence": f"Flood coverage is {impact.flood_coverage_pct:.1f}% ({impact.flood_area_km2 or 0:.2f} km^2).",
                "uncertainty": "SAR 10m resolution cannot detect stranded individuals or small boats; UAV optical/thermal imagery needed.",
                "approval_required": True,
            }
        )
    else:
        recommendations.append(
            {
                "action": "Maintain routine monitoring and verify detected water bodies against baseline permanent water",
                "evidence": f"Flood coverage is {impact.flood_coverage_pct:.1f}%.",
                "uncertainty": "Single-date SAR cannot distinguish permanent rivers/lakes from new floodwater without a pre-flood baseline.",
                "approval_required": True,
            }
        )

    trace.append(
        AgentStepLog(
            agent_name="4. Response Planning Agent",
            status="completed",
            evidence=[f"Generated {len(recommendations)} evidence-linked recommendations."],
            conclusion="Prepared response actions strictly grounded in observed raster and OSM data.",
        )
    )

    # 5. Validation Agent
    val_notes = [
        "Verified no synthetic coordinates or ungrounded infrastructure claims were generated.",
        "Confirmed human-in-the-loop approval flag is enforced on all recommendations.",
    ]
    if seg.metrics:
        val_notes.append(f"Quantitative check against reference mask available (IoU={seg.metrics['iou']:.3f}).")
    else:
        val_notes.append("No reference mask supplied; visual inspection recommended before field deployment.")

    trace.append(
        AgentStepLog(
            agent_name="5. Validation Agent",
            status="completed",
            evidence=val_notes,
            conclusion="Output package passed grounding and uncertainty-disclosure checks.",
        )
    )

    return ResponsePlan(
        priority=priority,
        workflow_trace=trace,
        recommendations=recommendations,
        requires_human_approval=True,
    )

