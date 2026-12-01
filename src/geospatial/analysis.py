"""Geospatial flood extent vectorization, area calculation, and OSM impact analysis."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyproj
import rasterio.features
import requests
import shapely
from rasterio.transform import Affine
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union

MAX_GEOJSON_FEATURES = 10_000


def sanitize_run_id(run_id: str) -> str:
    """Sanitize a run identifier so it cannot escape output directories."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(run_id)).strip("_")
    return cleaned[:64] or "aegis_run"


@dataclass
class AffectedFeature:
    """An OpenStreetMap feature intersecting or near the flooded area."""

    osm_id: str
    category: str  # "road", "building", "critical_facility"
    name: str
    subtype: str
    is_affected: bool
    geometry_geojson: dict[str, Any]
    impact_status: str = "clear"  # "affected" (direct) | "potentially_affected" (proximity) | "clear"
    distance_m_approx: Optional[float] = None


@dataclass
class GeospatialImpactResult:
    """Structured geospatial metrics, vectorized flood extent, and OSM impacts."""

    georeferenced: bool
    crs: Optional[str]
    bounds_wgs84: Optional[tuple[float, float, float, float]]  # (min_lon, min_lat, max_lon, max_lat)
    total_valid_pixels: int
    flood_pixels: int
    flood_coverage_pct: float
    flood_area_km2: Optional[float]
    flood_area_ha: Optional[float]
    flood_geojson: dict[str, Any]
    osm_status: str
    affected_features: list[AffectedFeature] = field(default_factory=list)
    total_osm_roads: int = 0
    total_osm_buildings: int = 0
    total_osm_facilities: int = 0
    affected_roads_count: int = 0
    affected_buildings_count: int = 0
    affected_facilities_count: int = 0
    potentially_affected_roads_count: int = 0
    potentially_affected_buildings_count: int = 0
    potentially_affected_facilities_count: int = 0


def _make_transformer(src_crs: str, dst_crs: str) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)


def _transform_geom(geom: Any, transformer: pyproj.Transformer) -> Any:
    """Vectorized coordinate transform via shapely.transform."""
    return shapely.transform(
        geom,
        lambda coords: np.column_stack(transformer.transform(coords[:, 0], coords[:, 1])),
    )


def vectorize_flood_mask(
    flood_mask: np.ndarray,
    transform: Optional[Affine],
    src_crs: Optional[str],
    min_area_m2: float = 400.0,
) -> tuple[list[Polygon], Optional[tuple[float, float, float, float]], Optional[float]]:
    """Convert binary flood mask to WGS84 polygons and compute equal-area km^2."""
    if transform is None or src_crs is None:
        return [], None, None

    mask_uint8 = flood_mask.astype(np.uint8)
    raw_shapes = rasterio.features.shapes(mask_uint8, mask=(mask_uint8 == 1), transform=transform)

    to_wgs84 = _make_transformer(src_crs, "EPSG:4326")
    to_equal_area = _make_transformer(src_crs, "EPSG:6933")

    polygons_wgs84: list[Polygon] = []
    total_area_m2 = 0.0

    for geom_dict, val in raw_shapes:
        if val != 1:
            continue
        geom_src = shape(geom_dict)
        if geom_src.is_empty:
            continue
        geom_eq = _transform_geom(geom_src, to_equal_area)
        area_m2 = float(geom_eq.area)
        if area_m2 < min_area_m2:
            continue
        total_area_m2 += area_m2
        geom_wgs = _transform_geom(geom_src, to_wgs84)
        if not geom_wgs.is_valid:
            geom_wgs = geom_wgs.buffer(0)
        if isinstance(geom_wgs, Polygon):
            polygons_wgs84.append(geom_wgs)
        elif isinstance(geom_wgs, MultiPolygon):
            polygons_wgs84.extend(list(geom_wgs.geoms))

    # Compute raster bounding box in WGS84
    h, w = flood_mask.shape
    xs = [transform.c, transform.c + w * transform.a]
    ys = [transform.f, transform.f + h * transform.e]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    lon_min, lat_min = to_wgs84.transform(min_x, min_y)
    lon_max, lat_max = to_wgs84.transform(max_x, max_y)
    bounds_wgs84 = (
        float(min(lon_min, lon_max)),
        float(min(lat_min, lat_max)),
        float(max(lon_min, lon_max)),
        float(max(lat_min, lat_max)),
    )

    area_km2 = total_area_m2 / 1_000_000.0
    return polygons_wgs84, bounds_wgs84, area_km2


def query_osm_overpass(
    bounds_wgs84: tuple[float, float, float, float],
    timeout_sec: int = 12,
) -> tuple[str, list[tuple[str, str, str, str, Any]]]:
    """Query OpenStreetMap Overpass API for roads, buildings, and critical facilities.

    Returns (status_message, list of (osm_id, category, name, subtype, shapely_geom)).
    """
    min_lon, min_lat, max_lon, max_lat = bounds_wgs84
    bbox_str = f"{min_lat},{min_lon},{max_lat},{max_lon}"

    query = f"""
    [out:json][timeout:{timeout_sec}];
    (
      way["highway"]({bbox_str});
      way["building"]({bbox_str});
      node["amenity"~"hospital|clinic|doctors|school|fire_station|police|shelter"]({bbox_str});
      way["amenity"~"hospital|clinic|doctors|school|fire_station|police|shelter"]({bbox_str});
    );
    out body geom;
    """

    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]

    data = None
    last_err = "unknown error"
    headers = {"User-Agent": "Aegis-Chennai-FloodLens/0.1 (hackathon-mvp)"}
    for url in endpoints:
        try:
            resp = requests.post(url, data={"data": query}, headers=headers, timeout=timeout_sec + 3)
            if resp.status_code == 200:
                data = resp.json()
                break
            last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)

    if data is None:
        return f"unavailable ({last_err})", []

    elements = data.get("elements", [])
    parsed: list[tuple[str, str, str, str, Any]] = []

    for el in elements:
        tags = el.get("tags", {})
        osm_id = f"{el.get('type', 'el')}/{el.get('id', '')}"
        name = tags.get("name", "Unnamed")

        geom = None
        if el.get("type") == "node" and "lon" in el and "lat" in el:
            geom = Point(el["lon"], el["lat"])
        elif "geometry" in el and len(el["geometry"]) >= 2:
            coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
            if "building" in tags and len(coords) >= 4 and coords[0] == coords[-1]:
                geom = Polygon(coords)
            else:
                geom = LineString(coords)

        if geom is None or geom.is_empty:
            continue

        if "amenity" in tags:
            parsed.append((osm_id, "critical_facility", name, tags["amenity"], geom))
        elif "highway" in tags:
            parsed.append((osm_id, "road", name, tags["highway"], geom))
        elif "building" in tags:
            parsed.append((osm_id, "building", name, tags["building"], geom))

    return f"ok ({len(parsed)} OSM features retrieved)", parsed


def parse_osm_geojson(geojson_data: dict[str, Any]) -> list[tuple[str, str, str, str, Any]]:
    """Validate and parse an uploaded OSM GeoJSON FeatureCollection."""
    if not isinstance(geojson_data, dict) or geojson_data.get("type") != "FeatureCollection":
        raise ValueError("GeoJSON must be a valid FeatureCollection object.")
    features = geojson_data.get("features")
    if not isinstance(features, list):
        raise ValueError("GeoJSON FeatureCollection must contain a 'features' list.")
    if len(features) > MAX_GEOJSON_FEATURES:
        raise ValueError(f"GeoJSON exceeds maximum allowed feature count ({MAX_GEOJSON_FEATURES:,}).")

    parsed: list[tuple[str, str, str, str, Any]] = []
    for idx, feat in enumerate(features):
        if not isinstance(feat, dict):
            continue
        props = feat.get("properties") or {}
        if not isinstance(props, dict):
            props = {}
        geom_dict = feat.get("geometry")
        if not isinstance(geom_dict, dict):
            continue
        try:
            geom = shape(geom_dict)
        except Exception:
            continue
        if geom.is_empty:
            continue
        osm_id = str(props.get("osm_id") or props.get("id") or f"geojson/{idx}")
        name = str(props.get("name") or "Unnamed")
        if "amenity" in props or props.get("category") == "critical_facility":
            parsed.append((osm_id, "critical_facility", name, str(props.get("amenity") or props.get("subtype") or "facility"), geom))
        elif "highway" in props or props.get("category") == "road":
            parsed.append((osm_id, "road", name, str(props.get("highway") or props.get("subtype") or "road"), geom))
        elif "building" in props or props.get("category") == "building":
            parsed.append((osm_id, "building", name, str(props.get("building") or props.get("subtype") or "building"), geom))
    return parsed


def classify_osm_items(
    osm_items: list[tuple[str, str, str, str, Any]],
    polygons: list[Polygon],
    proximity_buffer_deg: float = 0.0022,  # ~250 m
) -> tuple[list[AffectedFeature], dict[str, int]]:
    """Classify OSM features as affected (direct intersection), potentially_affected (proximity), or clear."""
    flood_union = unary_union(polygons) if polygons else None
    affected_list: list[AffectedFeature] = []
    counts = {
        "total_roads": 0,
        "total_buildings": 0,
        "total_facilities": 0,
        "aff_roads": 0,
        "aff_buildings": 0,
        "aff_facilities": 0,
        "pot_roads": 0,
        "pot_buildings": 0,
        "pot_facilities": 0,
    }

    for osm_id, category, name, subtype, geom in osm_items:
        dist_m = None
        impact_status = "clear"
        is_affected = False

        if flood_union is not None:
            if flood_union.intersects(geom):
                is_affected = True
                impact_status = "affected"
                dist_m = 0.0
            else:
                dist_deg = float(flood_union.distance(geom))
                dist_m = round(dist_deg * 111_320.0, 1)
                if dist_deg <= proximity_buffer_deg:
                    impact_status = "potentially_affected"

        if category == "road":
            counts["total_roads"] += 1
            if impact_status == "affected":
                counts["aff_roads"] += 1
            elif impact_status == "potentially_affected":
                counts["pot_roads"] += 1
        elif category == "building":
            counts["total_buildings"] += 1
            if impact_status == "affected":
                counts["aff_buildings"] += 1
            elif impact_status == "potentially_affected":
                counts["pot_buildings"] += 1
        elif category == "critical_facility":
            counts["total_facilities"] += 1
            if impact_status == "affected":
                counts["aff_facilities"] += 1
            elif impact_status == "potentially_affected":
                counts["pot_facilities"] += 1

        affected_list.append(
            AffectedFeature(
                osm_id=osm_id,
                category=category,
                name=name,
                subtype=subtype,
                is_affected=is_affected,
                geometry_geojson=mapping(geom),
                impact_status=impact_status,
                distance_m_approx=dist_m,
            )
        )
    return affected_list, counts


def analyze_geospatial_impact(
    flood_mask: np.ndarray,
    valid_mask: np.ndarray,
    transform: Optional[Affine],
    crs: Optional[str],
    fetch_osm: bool = True,
    osm_geojson_override: Optional[dict[str, Any]] = None,
) -> GeospatialImpactResult:
    """Compute flood area, GeoJSON polygons, and affected/potentially affected OSM features."""
    total_valid = int(np.sum(valid_mask))
    flood_pixels = int(np.sum(flood_mask & valid_mask))
    coverage_pct = (flood_pixels / total_valid * 100.0) if total_valid > 0 else 0.0

    georeferenced = transform is not None and crs is not None
    if not georeferenced:
        return GeospatialImpactResult(
            georeferenced=False,
            crs=None,
            bounds_wgs84=None,
            total_valid_pixels=total_valid,
            flood_pixels=flood_pixels,
            flood_coverage_pct=round(coverage_pct, 2),
            flood_area_km2=None,
            flood_area_ha=None,
            flood_geojson={"type": "FeatureCollection", "features": []},
            osm_status="skipped (raster has no CRS/georeferencing)",
        )

    polygons, bounds_wgs84, area_km2 = vectorize_flood_mask(flood_mask, transform, crs)
    area_ha = area_km2 * 100.0 if area_km2 is not None else None

    features = [
        {"type": "Feature", "properties": {"id": idx, "class": "flood_water"}, "geometry": mapping(poly)}
        for idx, poly in enumerate(polygons)
    ]
    flood_geojson = {"type": "FeatureCollection", "features": features}

    osm_status = "skipped (disabled by user)"
    osm_items: list[tuple[str, str, str, str, Any]] = []
    if osm_geojson_override is not None:
        osm_items = parse_osm_geojson(osm_geojson_override)
        osm_status = f"ok (uploaded GeoJSON: {len(osm_items)} features)"
    elif fetch_osm and bounds_wgs84 is not None:
        osm_status, osm_items = query_osm_overpass(bounds_wgs84)

    affected_list, counts = classify_osm_items(osm_items, polygons)

    return GeospatialImpactResult(
        georeferenced=True,
        crs=crs,
        bounds_wgs84=bounds_wgs84,
        total_valid_pixels=total_valid,
        flood_pixels=flood_pixels,
        flood_coverage_pct=round(coverage_pct, 2),
        flood_area_km2=round(area_km2, 4) if area_km2 is not None else None,
        flood_area_ha=round(area_ha, 2) if area_ha is not None else None,
        flood_geojson=flood_geojson,
        osm_status=osm_status,
        affected_features=affected_list,
        total_osm_roads=counts["total_roads"],
        total_osm_buildings=counts["total_buildings"],
        total_osm_facilities=counts["total_facilities"],
        affected_roads_count=counts["aff_roads"],
        affected_buildings_count=counts["aff_buildings"],
        affected_facilities_count=counts["aff_facilities"],
        potentially_affected_roads_count=counts["pot_roads"],
        potentially_affected_buildings_count=counts["pot_buildings"],
        potentially_affected_facilities_count=counts["pot_facilities"],
    )


def export_geospatial_outputs(
    impact: GeospatialImpactResult,
    output_dir: Path | str,
    run_id: str,
) -> tuple[Path, Path]:
    """Save flood GeoJSON and impact summary CSV safely inside output_dir."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    safe_id = sanitize_run_id(run_id)

    geojson_path = (out / f"{safe_id}_flood_extent.geojson").resolve()
    csv_path = (out / f"{safe_id}_impact_summary.csv").resolve()
    if geojson_path.parent != out or csv_path.parent != out:
        raise ValueError("Resolved export path escaped output directory.")

    geojson_path.write_text(json.dumps(impact.flood_geojson, indent=2), encoding="utf-8")

    summary_rows = [
        {
            "run_id": safe_id,
            "georeferenced": impact.georeferenced,
            "crs": impact.crs or "N/A",
            "flood_coverage_pct": impact.flood_coverage_pct,
            "flood_area_km2": impact.flood_area_km2 if impact.flood_area_km2 is not None else "N/A",
            "flood_area_ha": impact.flood_area_ha if impact.flood_area_ha is not None else "N/A",
            "osm_status": impact.osm_status,
            "affected_roads": impact.affected_roads_count,
            "total_osm_roads": impact.total_osm_roads,
            "affected_buildings": impact.affected_buildings_count,
            "total_osm_buildings": impact.total_osm_buildings,
            "affected_critical_facilities": impact.affected_facilities_count,
            "total_osm_facilities": impact.total_osm_facilities,
        }
    ]
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
    return geojson_path, csv_path


CHENNAI_CENTER = (13.0500, 80.2400)  # (lat, lon) covering Adyar & Cooum corridors
CHENNAI_BBOX_WGS84 = (80.17, 12.98, 80.29, 13.10)  # (min_lon, min_lat, max_lon, max_lat)
CHENNAI_OSM_CACHE = Path(__file__).resolve().parents[2] / "data/processed/chennai_osm_corridors.json"


def load_chennai_osm_context() -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load real OpenStreetMap Chennai river corridors and critical facilities from cache.

    Returns (status, river_features, facility_features). Never fabricates OSM data.
    """
    if not CHENNAI_OSM_CACHE.exists():
        return "unavailable (cached Chennai OSM file not found)", [], []

    try:
        raw = json.loads(CHENNAI_OSM_CACHE.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"unavailable (failed to read cache: {exc})", [], []

    elements = raw.get("elements", [])
    rivers: list[dict[str, Any]] = []
    facilities: list[dict[str, Any]] = []

    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name", "Unnamed")
        if el.get("type") == "way" and "waterway" in tags and "geometry" in el:
            coords = [[pt["lon"], pt["lat"]] for pt in el["geometry"]]
            if len(coords) >= 2:
                rivers.append(
                    {
                        "type": "Feature",
                        "properties": {"name": name, "waterway": tags.get("waterway", "river"), "osm_id": f"way/{el.get('id')}"},
                        "geometry": {"type": "LineString", "coordinates": coords},
                    }
                )
        elif el.get("type") == "node" and "amenity" in tags and "lat" in el and "lon" in el:
            facilities.append(
                {
                    "osm_id": f"node/{el.get('id')}",
                    "name": name,
                    "amenity": tags.get("amenity", "facility"),
                    "lat": float(el["lat"]),
                    "lon": float(el["lon"]),
                }
            )

    return f"ok (cached OSM: {len(rivers)} river ways, {len(facilities)} facilities)", rivers, facilities


def correlate_incidents_with_flood(
    incidents: list[Any],
    flood_geojson: dict[str, Any],
) -> None:
    """Check whether each GNSS incident point falls inside or within ~250m of flood polygons."""
    features = flood_geojson.get("features", [])
    if not features:
        for inc in incidents:
            inc.in_flood_zone = False
        return

    flood_union = unary_union([shape(f["geometry"]) for f in features if f.get("geometry")])
    for inc in incidents:
        pt = Point(inc.longitude, inc.latitude)
        # ~0.0022 deg is roughly 250m near Chennai latitude (13 N)
        inc.in_flood_zone = bool(flood_union.intersects(pt) or flood_union.distance(pt) <= 0.0022)


