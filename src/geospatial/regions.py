"""Region configuration system for AEGIS — Disaster-Zone Intelligence & Response System.

Keeps regional geography, corridors, data sources, and demo telemetry separate
from flood detection and risk-scoring logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CorridorSpec:
    """Reference river or hazard corridor bounding box."""

    name: str
    bounds: list[list[float]]  # [[min_lat, min_lon], [max_lat, max_lon]]
    color: str


@dataclass(frozen=True)
class RegionConfig:
    """Configuration for an operational or planned disaster-prone region."""

    region_id: str
    name: str
    state: str
    hazard_type: str
    status: str  # "active" | "planned"
    center_lat: float
    center_lon: float
    default_zoom: int
    bbox_wgs84: tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    corridors: list[CorridorSpec] = field(default_factory=list)
    admin_focus: list[str] = field(default_factory=list)
    data_sources: list[str] = field(default_factory=list)
    infrastructure_layers: list[str] = field(default_factory=list)
    demo_incidents: list[dict[str, Any]] = field(default_factory=list)


SUPPORTED_REGIONS: dict[str, RegionConfig] = {
    "assam_brahmaputra": RegionConfig(
        region_id="assam_brahmaputra",
        name="Brahmaputra Floodplain",
        state="Assam, India",
        hazard_type="Riverine & Monsoon Flooding",
        status="active",
        center_lat=27.1500,
        center_lon=94.5500,
        default_zoom=9,
        bbox_wgs84=(93.80, 26.65, 95.25, 27.65),
        corridors=[
            CorridorSpec(
                name="Majuli Island & Brahmaputra Main Channel",
                bounds=[[26.82, 93.98], [27.12, 94.45]],
                color="#1f77b4",
            ),
            CorridorSpec(
                name="Dhemaji Floodplain Corridor",
                bounds=[[27.32, 94.35], [27.60, 94.80]],
                color="#9467bd",
            ),
            CorridorSpec(
                name="Dibrugarh Riverbank Corridor",
                bounds=[[27.38, 94.82], [27.58, 95.12]],
                color="#17becf",
            ),
        ],
        admin_focus=["Majuli", "Dhemaji", "Dibrugarh"],
        data_sources=[
            "OpenStreetMap (Basemap & Infrastructure Vectors)",
            "Sentinel-1 SAR GeoTIFF (Upload / Benchmark Validation)",
            "NavIC / GNSS Field & UAV Telemetry",
        ],
        infrastructure_layers=["Roads", "Buildings", "Hospitals & Emergency Facilities"],
        demo_incidents=[
            {
                "report_id": "DEMO-MAJULI-01",
                "timestamp_utc": "2026-12-01T04:45:10Z",
                "latitude": 26.9520,
                "longitude": 94.1650,
                "accuracy_m": 2.8,
                "observer_type": "Ground Team",
                "corridor": "Majuli Island & Brahmaputra Main Channel",
                "notes": "Simulated field report: Embankment seepage & ferry-ghat waterlogging check near Kamalabari, Majuli.",
                "navic_sats": 5,
                "sats_used": 8,
                "hdop": 1.1,
            },
            {
                "report_id": "DEMO-DHEMAJI-02",
                "timestamp_utc": "2026-12-01T04:50:22Z",
                "latitude": 27.4790,
                "longitude": 94.5560,
                "accuracy_m": 3.4,
                "observer_type": "UAV",
                "corridor": "Dhemaji Floodplain Corridor",
                "notes": "Simulated UAV observation: Tributary overflow assessment along Dhemaji–NH15 approach.",
                "navic_sats": 4,
                "sats_used": 9,
                "hdop": 1.3,
            },
            {
                "report_id": "DEMO-DIBRUGARH-03",
                "timestamp_utc": "2026-12-01T04:55:05Z",
                "latitude": 27.4728,
                "longitude": 94.9120,
                "accuracy_m": 2.5,
                "observer_type": "Emergency Dispatch",
                "corridor": "Dibrugarh Riverbank Corridor",
                "notes": "Simulated staging check: Dibrugarh riverbank relief & medical staging point.",
                "navic_sats": 5,
                "sats_used": 10,
                "hdop": 1.0,
            },
        ],
    ),
    "bihar_kosi_ganga": RegionConfig(
        region_id="bihar_kosi_ganga",
        name="Kosi & Ganga Floodplain",
        state="Bihar, India",
        hazard_type="Riverine & Embankment Breach Floods",
        status="planned",
        center_lat=25.8500,
        center_lon=86.7500,
        default_zoom=9,
        bbox_wgs84=(85.80, 25.20, 87.60, 26.60),
        admin_focus=["Supaul", "Saharsa", "Khagaria", "Bhagalpur"],
        data_sources=["Planned: Sentinel-1 SAR, OSM, NavIC Telemetry"],
        infrastructure_layers=["Roads", "Buildings", "Hospitals & Shelters"],
    ),
    "kerala_monsoon": RegionConfig(
        region_id="kerala_monsoon",
        name="Monsoon Floods & Landslides",
        state="Kerala, India",
        hazard_type="Monsoon Flooding & Slope Failure",
        status="planned",
        center_lat=10.5276,
        center_lon=76.2144,
        default_zoom=8,
        bbox_wgs84=(75.60, 9.20, 77.20, 11.80),
        admin_focus=["Wayanad", "Idukki", "Thrissur", "Ernakulam"],
        data_sources=["Planned: Sentinel-1 SAR, DEM, OSM, NavIC Telemetry"],
        infrastructure_layers=["Roads", "Buildings", "Hospitals & Relief Camps"],
    ),
    "odisha_coastal": RegionConfig(
        region_id="odisha_coastal",
        name="Cyclones & Coastal Flooding",
        state="Odisha, India",
        hazard_type="Cyclonic Storm Surge & Coastal Inundation",
        status="planned",
        center_lat=20.2961,
        center_lon=85.8245,
        default_zoom=8,
        bbox_wgs84=(84.80, 19.30, 87.10, 21.60),
        admin_focus=["Puri", "Kendrapara", "Balasore", "Jagatsinghpur"],
        data_sources=["Planned: Sentinel-1 SAR, OSM, NavIC Telemetry"],
        infrastructure_layers=["Roads", "Cyclone Shelters", "Hospitals"],
    ),
    "uttarakhand_flash": RegionConfig(
        region_id="uttarakhand_flash",
        name="Flash Floods & Landslides",
        state="Uttarakhand, India",
        hazard_type="Himalayan Flash Floods & Road Cutoffs",
        status="planned",
        center_lat=30.3165,
        center_lon=78.0322,
        default_zoom=8,
        bbox_wgs84=(77.60, 29.30, 80.20, 31.30),
        admin_focus=["Chamoli", "Rudraprayag", "Uttarkashi"],
        data_sources=["Planned: Sentinel-1 SAR, DEM, OSM, NavIC Telemetry"],
        infrastructure_layers=["Mountain Highways", "Bridges", "Hospitals"],
    ),
    "tamilnadu_chennai": RegionConfig(
        region_id="tamilnadu_chennai",
        name="Urban & Riverine Floods (Chennai)",
        state="Tamil Nadu, India",
        hazard_type="Urban & Coastal Riverine Flooding",
        status="planned",
        center_lat=13.0500,
        center_lon=80.2400,
        default_zoom=12,
        bbox_wgs84=(80.17, 12.98, 80.29, 13.10),
        admin_focus=["Adyar Corridor", "Cooum Corridor"],
        data_sources=["Planned: Sentinel-1 SAR, OSM, NavIC Telemetry"],
        infrastructure_layers=["Roads", "Buildings", "Hospitals & Shelters"],
    ),
}


def get_region_config(region_id: str) -> RegionConfig:
    """Return a RegionConfig by ID, defaulting to Assam Brahmaputra."""
    return SUPPORTED_REGIONS.get(region_id, SUPPORTED_REGIONS["assam_brahmaputra"])


def is_raster_in_region(
    raster_bounds: tuple[float, float, float, float] | None,
    region: RegionConfig,
) -> bool:
    """Check whether raster WGS84 bounds overlap the region's bounding box."""
    if raster_bounds is None:
        return False
    r_min_lon, r_min_lat, r_max_lon, r_max_lat = raster_bounds
    reg_min_lon, reg_min_lat, reg_max_lon, reg_max_lat = region.bbox_wgs84
    lon_overlap = r_min_lon <= reg_max_lon and r_max_lon >= reg_min_lon
    lat_overlap = r_min_lat <= reg_max_lat and r_max_lat >= reg_min_lat
    return lon_overlap and lat_overlap

