"""NetworkX-based road accessibility and flood-aware routing intelligence.

Design & integrity rules:
- Builds a road graph only from actual OSM road geometries when available.
- Excludes road edges intersecting detected flood polygons to identify
  potentially disconnected components and alternative paths.
- Never claims a route is safe based solely on flood polygon intersection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx

from src.geospatial.analysis import AffectedFeature, GeospatialImpactResult


@dataclass
class RouteEvaluation:
    """Comparison between baseline and flood-excluding road path."""

    origin_label: str
    destination_label: str
    baseline_distance_m: Optional[float]
    alternative_distance_m: Optional[float]
    reachable_after_flood: bool
    alternative_geojson: Optional[dict[str, Any]]
    note: str


@dataclass
class AccessibilityResult:
    """Structured road network accessibility and isolation assessment."""

    status: str  # "ok" | "unavailable (no road network data)"
    total_nodes: int = 0
    total_edges: int = 0
    affected_edges: int = 0
    potentially_affected_edges: int = 0
    components_before_flood: int = 0
    components_after_flood: int = 0
    potentially_isolated_components: int = 0
    route_evaluation: Optional[RouteEvaluation] = None
    safety_disclaimer: str = (
        "Excluding flood-intersecting edges does not guarantee a route is safe; "
        "water depth, bridge damage, and unmapped obstructions require field verification."
    )
    notes: list[str] = field(default_factory=list)


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance in meters between two WGS84 points."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _snap_node(lon: float, lat: float) -> tuple[float, float]:
    return (round(lon, 5), round(lat, 5))


def build_road_graph(features: list[AffectedFeature]) -> nx.Graph:
    """Build an undirected NetworkX road graph from OSM road LineStrings."""
    g = nx.Graph()
    for feat in features:
        if feat.category != "road":
            continue
        geom = feat.geometry_geojson
        gtype = geom.get("type")
        lines = (
            [geom["coordinates"]]
            if gtype == "LineString"
            else (geom.get("coordinates", []) if gtype == "MultiLineString" else [])
        )
        for coords in lines:
            for i in range(len(coords) - 1):
                lon1, lat1 = coords[i][0], coords[i][1]
                lon2, lat2 = coords[i + 1][0], coords[i + 1][1]
                u = _snap_node(lon1, lat1)
                v = _snap_node(lon2, lat2)
                if u == v:
                    continue
                dist_m = _haversine_m(u[0], u[1], v[0], v[1])
                g.add_edge(
                    u,
                    v,
                    weight=dist_m,
                    osm_id=feat.osm_id,
                    name=feat.name,
                    subtype=feat.subtype,
                    impact_status=feat.impact_status,
                )
    return g


def _nearest_graph_node(g: nx.Graph, lon: float, lat: float, max_dist_m: float = 2000.0) -> Optional[tuple[float, float]]:
    best_node = None
    best_d = max_dist_m
    for node in g.nodes:
        d = _haversine_m(lon, lat, node[0], node[1])
        if d < best_d:
            best_d = d
            best_node = node
    return best_node


def analyze_accessibility(
    impact: GeospatialImpactResult,
    incidents: list[Any] | None = None,
) -> AccessibilityResult:
    """Evaluate road network connectivity and flood-excluding alternative routing."""
    incidents = incidents or []
    if not impact.flood_geojson.get("features"):
        return AccessibilityResult(
            status="unavailable (no flood geometry available)",
            notes=["NetworkX flood-exclusion routing requires detected flood polygons."],
        )

    full_g = build_road_graph(impact.affected_features)
    if full_g.number_of_edges() == 0:
        return AccessibilityResult(
            status="unavailable (no road network data)",
            notes=[
                "Road graph could not be constructed because no OSM road geometries were loaded.",
                "Enable live Overpass API (when online) or upload an OSM GeoJSON extract to run NetworkX routing.",
            ],
        )

    affected_edges = sum(1 for _, _, d in full_g.edges(data=True) if d.get("impact_status") == "affected")
    pot_edges = sum(1 for _, _, d in full_g.edges(data=True) if d.get("impact_status") == "potentially_affected")

    passable_g = nx.Graph()
    passable_g.add_nodes_from(full_g.nodes(data=True))
    for u, v, d in full_g.edges(data=True):
        if d.get("impact_status") != "affected":
            passable_g.add_edge(u, v, **d)

    comp_before = nx.number_connected_components(full_g)
    comp_after = nx.number_connected_components(passable_g)
    isolated_delta = max(0, comp_after - comp_before)

    # Attempt route evaluation only if valid origin and destination exist on the road graph
    route_eval: Optional[RouteEvaluation] = None
    clear_facilities = [
        f
        for f in impact.affected_features
        if f.category == "critical_facility" and f.impact_status != "affected" and f.geometry_geojson.get("type") == "Point"
    ]

    origin_node = None
    origin_label = ""
    if incidents:
        inc0 = incidents[0]
        origin_node = _nearest_graph_node(full_g, inc0.longitude, inc0.latitude)
        origin_label = f"Incident {inc0.report_id}"

    dest_node = None
    dest_label = ""
    if clear_facilities:
        fac = clear_facilities[0]
        flon, flat = fac.geometry_geojson["coordinates"]
        dest_node = _nearest_graph_node(full_g, flon, flat)
        dest_label = f"Facility: {fac.name}"

    if origin_node is not None and dest_node is not None and origin_node != dest_node:
        try:
            base_len = float(nx.shortest_path_length(full_g, origin_node, dest_node, weight="weight"))
        except nx.NetworkXNoPath:
            base_len = None

        try:
            alt_path = nx.shortest_path(passable_g, origin_node, dest_node, weight="weight")
            alt_len = float(nx.shortest_path_length(passable_g, origin_node, dest_node, weight="weight"))
            alt_geojson = {
                "type": "Feature",
                "properties": {"type": "estimated_alternative_route", "distance_m": round(alt_len, 1)},
                "geometry": {"type": "LineString", "coordinates": [[n[0], n[1]] for n in alt_path]},
            }
            route_eval = RouteEvaluation(
                origin_label=origin_label,
                destination_label=dest_label,
                baseline_distance_m=round(base_len, 1) if base_len is not None else None,
                alternative_distance_m=round(alt_len, 1),
                reachable_after_flood=True,
                alternative_geojson=alt_geojson,
                note="Estimated alternative path excluding flood-intersecting road edges (requires field verification).",
            )
        except nx.NetworkXNoPath:
            route_eval = RouteEvaluation(
                origin_label=origin_label,
                destination_label=dest_label,
                baseline_distance_m=round(base_len, 1) if base_len is not None else None,
                alternative_distance_m=None,
                reachable_after_flood=False,
                alternative_geojson=None,
                note="Destination unreachable on road graph after excluding flood-intersecting edges (potential isolation).",
            )

    notes = [
        f"Constructed road graph with {full_g.number_of_nodes()} nodes and {full_g.number_of_edges()} edges.",
        f"Excluded {affected_edges} flood-intersecting edge(s); {pot_edges} edge(s) are within ~250m proximity buffer.",
    ]
    if isolated_delta > 0:
        notes.append(f"Road network split into {isolated_delta} additional disconnected component(s) after excluding flooded edges.")
    if route_eval is None:
        notes.append("Alternative route not computed (requires both an origin incident and a destination facility snapped within 2 km of the road graph).")

    return AccessibilityResult(
        status="ok",
        total_nodes=full_g.number_of_nodes(),
        total_edges=full_g.number_of_edges(),
        affected_edges=affected_edges,
        potentially_affected_edges=pot_edges,
        components_before_flood=comp_before,
        components_after_flood=comp_after,
        potentially_isolated_components=isolated_delta,
        route_evaluation=route_eval,
        notes=notes,
    )

