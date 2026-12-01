"""End-to-end tests for Aegis flood assessment MVP."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geospatial.analysis import (
    analyze_geospatial_impact,
    correlate_incidents_with_flood,
    export_geospatial_outputs,
)
from src.geospatial.navic_gnss import (
    check_local_gnss_hardware,
    get_demo_chennai_incidents,
    get_demo_chennai_nmea_sample,
    parse_nmea_sentences,
)
from src.planning.response_agent import run_response_workflow
from src.vision.flood_baseline import save_side_by_side_visualization, segment_flood_otsu

import os

_DATA_ROOT = (
    Path(os.environ["AEGIS_DATA_DIR"])
    if "AEGIS_DATA_DIR" in os.environ
    else (Path("/data/Aegis") if Path("/data/Aegis").exists() else PROJECT_ROOT / "data")
)
SAMPLE_S1 = _DATA_ROOT / "raw/sen1floods11_samples/Bolivia_103757_S1Hand.tif"
SAMPLE_LABEL = _DATA_ROOT / "raw/sen1floods11_samples/Bolivia_103757_LabelHand.tif"
OUTPUT_DIR = _DATA_ROOT / "outputs"


def test_sen1floods11_end_to_end_offline_osm():
    assert SAMPLE_S1.exists(), f"Missing sample S1 raster: {SAMPLE_S1}"
    assert SAMPLE_LABEL.exists(), f"Missing sample label raster: {SAMPLE_LABEL}"

    seg = segment_flood_otsu(
        raster_path=SAMPLE_S1,
        band_index=1,
        apply_morphology=True,
        morph_radius=2,
        ground_truth_path=SAMPLE_LABEL,
    )
    assert seg.flood_mask.shape == (512, 512)
    assert seg.metrics is not None
    assert 0.0 <= seg.metrics["iou"] <= 1.0

    impact = analyze_geospatial_impact(
        flood_mask=seg.flood_mask,
        valid_mask=seg.valid_mask,
        transform=seg.transform,
        crs=seg.crs,
        fetch_osm=False,
    )
    assert impact.georeferenced is True
    assert impact.flood_area_km2 is not None and impact.flood_area_km2 > 0
    assert len(impact.flood_geojson["features"]) > 0

    plan = run_response_workflow(seg, impact, incidents=get_demo_chennai_incidents())
    assert 0.0 <= plan.priority.score <= 100.0
    assert plan.requires_human_approval is True
    assert len(plan.workflow_trace) == 5
    assert len(plan.recommendations) >= 1

    viz_path = save_side_by_side_visualization(seg, OUTPUT_DIR / "test_bolivia_viz.png")
    geojson_path, csv_path = export_geospatial_outputs(impact, OUTPUT_DIR, "test_bolivia")
    assert viz_path.exists()
    assert geojson_path.exists()
    assert csv_path.exists()


def test_navic_nmea_parser_and_hardware_honesty():
    hw = check_local_gnss_hardware()
    assert isinstance(hw.status_summary, str)

    demo_nmea = get_demo_chennai_nmea_sample()
    demo_inc = parse_nmea_sentences(demo_nmea, is_demo=True)
    assert demo_inc.positioning_mode == "DEMONSTRATION_SIMULATED"
    assert abs(demo_inc.latitude - 13.0125) < 0.001
    assert abs(demo_inc.longitude - 80.2465) < 0.001
    assert demo_inc.navic_satellites_in_view == 5

    # Non-demo NMEA with GI talker -> NAVIC_INDICATED_NMEA (checksum verifies syntax, not physical hardware)
    navic_inc = parse_nmea_sentences(demo_nmea, is_demo=False)
    assert navic_inc.positioning_mode == "NAVIC_INDICATED_NMEA"

    # Standard GPS-only NMEA -> STANDARD_GNSS
    from src.geospatial.navic_gnss import _with_nmea_checksum

    gps_only = _with_nmea_checksum("GPGGA,044510.00,1300.7500,N,08014.7900,E,1,06,1.3,12.4,M,-89.5,M,,")
    std_inc = parse_nmea_sentences(gps_only, is_demo=False)
    assert std_inc.positioning_mode == "STANDARD_GNSS"

    correlate_incidents_with_flood([std_inc], {"type": "FeatureCollection", "features": []})
    assert std_inc.in_flood_zone is False


def test_region_config_assam_and_provenance():
    from src.geospatial.navic_gnss import get_demo_incidents_from_region, get_demo_nmea_for_coords
    from src.geospatial.regions import SUPPORTED_REGIONS, get_region_config, is_raster_in_region

    assam = get_region_config("assam_brahmaputra")
    assert assam.status == "active"
    assert "Majuli" in assam.admin_focus
    assert len(assam.corridors) == 3

    # Bolivia bounds should NOT overlap Assam
    assert is_raster_in_region((-65.1, -14.9, -64.9, -14.7), assam) is False
    # Majuli bounds DO overlap Assam
    assert is_raster_in_region((94.1, 26.9, 94.3, 27.1), assam) is True

    assam_incs = get_demo_incidents_from_region(assam)
    assert len(assam_incs) == 3
    assert all(inc.positioning_mode == "DEMONSTRATION_SIMULATED" for inc in assam_incs)

    nmea_assam = get_demo_nmea_for_coords(assam.center_lat, assam.center_lon)
    parsed = parse_nmea_sentences(nmea_assam, is_demo=True)
    assert abs(parsed.latitude - assam.center_lat) < 0.001
    assert abs(parsed.longitude - assam.center_lon) < 0.001
    assert len(SUPPORTED_REGIONS) >= 6


def test_accessibility_and_direct_vs_proximity_impact():
    from shapely.geometry import Polygon, mapping
    from src.geospatial.accessibility import analyze_accessibility
    from src.geospatial.analysis import GeospatialImpactResult, classify_osm_items, parse_osm_geojson
    from src.geospatial.navic_gnss import GNSSIncidentReport
    from src.planning.response_agent import compute_priority_score

    # Synthetic unit-test geometry: 2 parallel paths from A to B; one flooded, one clear
    flood_poly = Polygon([(94.100, 26.950), (94.102, 26.950), (94.102, 26.952), (94.100, 26.952)])
    osm_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"osm_id": "way/1", "highway": "primary", "name": "Flooded Bridge Rd"},
                "geometry": {"type": "LineString", "coordinates": [[94.099, 26.951], [94.101, 26.951], [94.105, 26.951]]},
            },
            {
                "type": "Feature",
                "properties": {"osm_id": "way/2", "highway": "secondary", "name": "Northern Detour Rd"},
                "geometry": {"type": "LineString", "coordinates": [[94.099, 26.951], [94.099, 26.955], [94.105, 26.955], [94.105, 26.951]]},
            },
            {
                "type": "Feature",
                "properties": {"osm_id": "way/3", "building": "yes", "name": "Nearby School"},
                "geometry": {"type": "Point", "coordinates": [94.103, 26.951]},  # ~110m from flood -> potentially_affected
            },
            {
                "type": "Feature",
                "properties": {"osm_id": "node/10", "amenity": "hospital", "name": "District Hospital"},
                "geometry": {"type": "Point", "coordinates": [94.105, 26.951]},  # clear
            },
        ],
    }

    items = parse_osm_geojson(osm_geojson)
    affected_list, counts = classify_osm_items(items, [flood_poly])
    assert counts["aff_roads"] == 1
    assert counts["pot_buildings"] == 1
    assert counts["total_facilities"] == 1

    impact = GeospatialImpactResult(
        georeferenced=True,
        crs="EPSG:4326",
        bounds_wgs84=(94.09, 26.94, 94.11, 26.96),
        total_valid_pixels=1000,
        flood_pixels=100,
        flood_coverage_pct=10.0,
        flood_area_km2=0.5,
        flood_area_ha=50.0,
        flood_geojson={"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": mapping(flood_poly)}]},
        osm_status="ok (unit test)",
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

    inc = GNSSIncidentReport(
        report_id="TEST-INC-1",
        timestamp_utc="2026-12-01T05:00:00Z",
        latitude=26.951,
        longitude=94.099,
        accuracy_m=3.0,
        constellation="GPS",
        positioning_mode="STANDARD_GNSS",
        source_label="Test",
        observer_type="Ground Team",
        notes="Origin check",
        in_flood_zone=True,
    )

    acc = analyze_accessibility(impact, incidents=[inc])
    assert acc.status == "ok"
    assert acc.affected_edges >= 1
    assert acc.route_evaluation is not None
    assert acc.route_evaluation.reachable_after_flood is True
    assert acc.route_evaluation.alternative_distance_m > acc.route_evaluation.baseline_distance_m

    prio = compute_priority_score(impact, incidents=[inc], has_reference_metrics=True)
    assert prio.data_confidence == "High"
    assert prio.components["field_incidents"] > 0

    # Offline / empty road network -> honest unavailable status
    empty_impact = GeospatialImpactResult(
        georeferenced=True, crs="EPSG:4326", bounds_wgs84=None,
        total_valid_pixels=100, flood_pixels=10, flood_coverage_pct=10.0,
        flood_area_km2=0.1, flood_area_ha=10.0,
        flood_geojson={"type": "FeatureCollection", "features": []},
        osm_status="unavailable",
    )
    assert analyze_accessibility(empty_impact).status == "unavailable (no flood geometry available)"

    # Roads exist, but no flood geometry -> unavailable
    no_flood_impact = GeospatialImpactResult(
        georeferenced=True, crs="EPSG:4326", bounds_wgs84=(94.09, 26.94, 94.11, 26.96),
        total_valid_pixels=100, flood_pixels=0, flood_coverage_pct=0.0,
        flood_area_km2=0.0, flood_area_ha=0.0,
        flood_geojson={"type": "FeatureCollection", "features": []},
        osm_status="ok", affected_features=affected_list,
    )
    assert analyze_accessibility(no_flood_impact).status == "unavailable (no flood geometry available)"


def test_security_and_invalid_inputs(tmp_path):
    import pytest
    from rasterio.errors import RasterioIOError
    from src.geospatial.analysis import parse_osm_geojson, sanitize_run_id
    from src.geospatial.navic_gnss import _with_nmea_checksum

    # 1. Path traversal sanitization
    safe = sanitize_run_id("../../etc/passwd;rm -rf")
    assert "/" not in safe and ".." not in safe

    # 2. Invalid GeoTIFF input
    bad_tif = tmp_path / "corrupt.tif"
    bad_tif.write_text("not a geotiff", encoding="utf-8")
    with pytest.raises((RasterioIOError, ValueError)):
        segment_flood_otsu(bad_tif)

    # 3. Invalid GeoJSON structure & malformed geometry
    with pytest.raises(ValueError):
        parse_osm_geojson({"type": "Point", "coordinates": [0, 0]})

    partial = parse_osm_geojson(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {"highway": "primary"}, "geometry": {"type": "BadType"}},
                {"type": "Feature", "properties": {"amenity": "hospital", "name": "OK"}, "geometry": {"type": "Point", "coordinates": [94.1, 26.9]}},
            ],
        }
    )
    assert len(partial) == 1

    # 4. Bad NMEA checksum and missing coordinates
    bad_cksum = "$GPGGA,044510.00,1300.7500,N,08014.7900,E,1,06,1.3,12.4,M,-89.5,M,,*00"
    with pytest.raises(ValueError):
        parse_nmea_sentences(bad_cksum, is_demo=False)

    # 5. NMEA 4.11 GSA System ID 6 indicates NavIC
    gsa_sys6 = "\n".join([
        _with_nmea_checksum("GNGGA,044510.00,2657.1200,N,09409.9000,E,1,08,1.1,85.0,M,-52.0,M,,"),
        _with_nmea_checksum("GNGSA,A,3,01,02,03,,,,,,,,,,,1.5,1.1,1.0,6"),
    ])
    inc_gsa = parse_nmea_sentences(gsa_sys6, is_demo=False)
    assert inc_gsa.positioning_mode == "NAVIC_INDICATED_NMEA"


def test_operational_map_renders_without_raster():
    from src.geospatial.map_view import build_operational_map
    from src.geospatial.navic_gnss import get_demo_incidents_from_region
    from src.geospatial.regions import get_region_config

    assam = get_region_config("assam_brahmaputra")
    incidents = get_demo_incidents_from_region(assam)
    m = build_operational_map(
        region=assam,
        incidents=incidents,
        impact=None,
        accessibility=None,
        is_region_view=True,
        raster_in_region=False,
    )
    html = m.get_root().render()
    assert "leaflet" in html.lower()
    assert "Majuli Island" in html
    assert "DEMO-MAJULI-01" in html


def test_streamlit_app_renders_without_raster(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("AEGIS_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Operational Map",
        "Impact & Accessibility",
        "NavIC / GNSS Positioning",
        "SAR Imagery & Mask",
        "Priority & Response Plan",
        "Exports",
    ]




