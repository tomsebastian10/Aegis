"""AEGIS — Disaster-Zone Intelligence & Response System
NavIC-Aware Geospatial Intelligence for Disaster-Prone Regions.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geospatial.accessibility import analyze_accessibility
from src.geospatial.analysis import (
    analyze_geospatial_impact,
    correlate_incidents_with_flood,
    export_geospatial_outputs,
    sanitize_run_id,
)
from src.geospatial.navic_gnss import (
    GNSSIncidentReport,
    check_local_gnss_hardware,
    get_demo_incidents_from_region,
    get_demo_nmea_for_coords,
    parse_nmea_sentences,
)
from src.geospatial.regions import SUPPORTED_REGIONS, get_region_config, is_raster_in_region
from src.planning.response_agent import run_response_workflow
from src.vision.flood_baseline import save_side_by_side_visualization, segment_flood_otsu

DATA_ROOT = (
    Path(os.environ["AEGIS_DATA_DIR"])
    if "AEGIS_DATA_DIR" in os.environ
    else (Path("/data/Aegis") if Path("/data/Aegis").exists() else PROJECT_ROOT / "data")
)
SAMPLE_S1 = DATA_ROOT / "raw/sen1floods11_samples/Bolivia_103757_S1Hand.tif"
SAMPLE_LABEL = DATA_ROOT / "raw/sen1floods11_samples/Bolivia_103757_LabelHand.tif"
OUTPUT_DIR = DATA_ROOT / "outputs"

st.set_page_config(page_title="AEGIS — Disaster-Zone Intelligence", layout="wide")

# Sidebar: 0. Operational Region Selector
st.sidebar.header("0. Operational Region")
region_options = list(SUPPORTED_REGIONS.keys())
selected_region_id = st.sidebar.selectbox(
    "Select Disaster-Prone Region",
    options=region_options,
    index=0,
    format_func=lambda rid: (
        f"{SUPPORTED_REGIONS[rid].state} — {SUPPORTED_REGIONS[rid].name} "
        f"({'Verified Demo' if SUPPORTED_REGIONS[rid].status == 'active' else 'Planned Support'})"
    ),
)
region = get_region_config(selected_region_id)

# Header & Operational Identity
st.title("AEGIS — Disaster-Zone Intelligence & Response System")
st.markdown(
    f"**NavIC-Aware Geospatial Intelligence for Disaster-Prone Regions** · "
    f"Operational Region: `{region.state} — {region.name}` "
    f"(`{', '.join(region.admin_focus)}`)"
)

if region.status != "active":
    st.warning(
        f"**Planned Support Region:** `{region.state} — {region.name}` ({region.hazard_type}) is configured as a planned regional profile. "
        "For this hackathon demonstration, **Assam — Brahmaputra Floodplain** is the primary verified operational configuration."
    )

# End-to-End Operational Workflow Strip
wf_cols = st.columns(5)
wf_steps = [
    ("1. Region & Raster", f"{region.state.split(',')[0]} focus + SAR input"),
    ("2. Flood Detection", "Otsu + Morphology baseline"),
    ("3. GIS & Infra", "EPSG:6933 area & OSM layers"),
    ("4. NavIC / GNSS", "NMEA 0183 / field telemetry"),
    ("5. Response Plan", "Explainable, human-approved"),
]
for col, (title_txt, desc_txt) in zip(wf_cols, wf_steps):
    col.info(f"**{title_txt}**\n\n{desc_txt}")

# Sidebar: 1. Satellite Raster Input
st.sidebar.header("1. Satellite Raster Input")
input_mode = st.sidebar.radio(
    "Raster Source",
    options=["Benchmark Sample (Sen1Floods11 Bolivia_103757)", "Upload Regional / Custom GeoTIFF"],
)

uploaded_raster = None
uploaded_gt = None
if input_mode == "Upload Regional / Custom GeoTIFF":
    uploaded_raster = st.sidebar.file_uploader("Upload Satellite GeoTIFF (.tif / .tiff)", type=["tif", "tiff"])
    uploaded_gt = st.sidebar.file_uploader("Optional Reference / Label Mask (.tif)", type=["tif", "tiff"])
else:
    if SAMPLE_S1.exists():
        st.sidebar.info("Benchmark chip: `Bolivia_103757_S1Hand.tif` (validates SAR pipeline; located in Bolivia).")
    else:
        st.sidebar.warning("Benchmark sample is not bundled in this deployment. Switch to 'Upload Regional / Custom GeoTIFF' above to analyse a GeoTIFF.")

st.sidebar.header("2. Segmentation & Map Focus")
band_index = st.sidebar.selectbox("SAR Band (1=VV, 2=VH)", options=[1, 2], index=0)
apply_morph = st.sidebar.checkbox("Apply Morphological Cleanup", value=True)
morph_radius = st.sidebar.slider("Morphology Radius (px)", min_value=1, max_value=5, value=2, disabled=not apply_morph)
fetch_osm = st.sidebar.checkbox("Query Live OpenStreetMap (Overpass API)", value=False)
uploaded_osm_geojson = st.sidebar.file_uploader("Optional OSM GeoJSON Extract (.geojson)", type=["geojson", "json"])
map_focus = st.sidebar.radio(
    "Map Focus",
    options=[f"Operational Region ({region.state.split(',')[0]})", "Satellite Raster Extent"],
    index=0,
)

st.sidebar.header("3. NavIC / GNSS Positioning")
hw_status = check_local_gnss_hardware()
st.sidebar.caption(f"Host Receiver: {hw_status.status_summary}")
gnss_mode = st.sidebar.selectbox(
    "GNSS Input Mode",
    options=["Demonstration Mode (Simulated Region)", "Parse NMEA 0183 Stream", "Manual Field Entry"],
)

run_btn = st.sidebar.button("Run / Refresh Assessment", type="primary", use_container_width=True)


MAX_RASTER_BYTES = 100 * 1024 * 1024  # 100 MB safety limit
MAX_GEOJSON_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


def _save_upload_to_temp(uploaded_file, max_bytes: int = MAX_RASTER_BYTES) -> tuple[Path, str]:
    """Validate uploaded file size and store deterministically in temp directory."""
    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) == 0:
        raise ValueError(f"Uploaded file '{uploaded_file.name}' is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Uploaded file '{uploaded_file.name}' ({len(raw_bytes) / (1024*1024):.1f} MB) "
            f"exceeds maximum limit ({max_bytes // (1024*1024)} MB)."
        )
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in (".tif", ".tiff"):
        suffix = ".tif"
    target = Path(tempfile.gettempdir()) / f"aegis_upload_{digest}{suffix}"
    if not target.exists():
        target.write_bytes(raw_bytes)
    return target, digest


@st.cache_data(show_spinner=False)
def _run_raster_pipeline(
    raster_path_str: str,
    gt_path_str: str | None,
    band_idx: int,
    morph: bool,
    radius: int,
    osm_enabled: bool,
    osm_geojson_str: str | None,
    run_id: str,
):
    seg = segment_flood_otsu(
        raster_path=raster_path_str,
        band_index=band_idx,
        apply_morphology=morph,
        morph_radius=radius,
        ground_truth_path=gt_path_str,
    )
    osm_override = json.loads(osm_geojson_str) if osm_geojson_str else None
    impact = analyze_geospatial_impact(
        flood_mask=seg.flood_mask,
        valid_mask=seg.valid_mask,
        transform=seg.transform,
        crs=seg.crs,
        fetch_osm=osm_enabled,
        osm_geojson_override=osm_override,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = sanitize_run_id(run_id)
    viz_path = save_side_by_side_visualization(
        seg,
        OUTPUT_DIR / f"{safe_id}_visualization.png",
        title=f"AEGIS Assessment ({safe_id})",
    )
    geojson_path, csv_path = export_geospatial_outputs(impact, OUTPUT_DIR, safe_id)
    return seg, impact, str(viz_path), str(geojson_path), str(csv_path)


# Resolve raster paths
raster_to_run: Path | None = None
gt_to_run: Path | None = None
run_label = "sen1floods11_bolivia_103757"
content_sig = "builtin"

if input_mode.startswith("Benchmark Sample"):
    if SAMPLE_S1.exists():
        raster_to_run = SAMPLE_S1
        gt_to_run = SAMPLE_LABEL if SAMPLE_LABEL.exists() else None
else:
    if uploaded_raster is not None:
        try:
            raster_to_run, content_sig = _save_upload_to_temp(uploaded_raster)
            run_label = sanitize_run_id(Path(uploaded_raster.name).stem)
            if uploaded_gt is not None:
                gt_to_run, _ = _save_upload_to_temp(uploaded_gt)
        except ValueError as exc:
            st.error(f"Upload validation error: {exc}")
            st.stop()

if raster_to_run is None:
    st.info(
        "No satellite raster is currently loaded. Select **Upload Regional / Custom GeoTIFF** in the sidebar "
        "to upload a Sentinel-1 GeoTIFF (or place the Sen1Floods11 `Bolivia_103757` benchmark in `data/raw/sen1floods11_samples/`)."
    )
    st.stop()

# Deterministic run_id enables effective @st.cache_data reuse across tab/GNSS changes
deterministic_run_id = sanitize_run_id(f"{run_label}_{content_sig}")
st.session_state["last_run_id"] = deterministic_run_id

osm_geojson_str: str | None = None
if uploaded_osm_geojson is not None:
    raw_osm_bytes = uploaded_osm_geojson.getvalue()
    if len(raw_osm_bytes) > MAX_GEOJSON_BYTES:
        st.error(f"Uploaded GeoJSON exceeds {MAX_GEOJSON_BYTES // (1024*1024)} MB limit.")
        st.stop()
    try:
        osm_geojson_str = raw_osm_bytes.decode("utf-8")
        parsed_check = json.loads(osm_geojson_str)
        if not isinstance(parsed_check, dict) or parsed_check.get("type") != "FeatureCollection":
            raise ValueError("GeoJSON root must be a FeatureCollection.")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Invalid OSM GeoJSON upload: {exc}")
        st.stop()

try:
    with st.spinner("Running SAR segmentation & geospatial analysis..."):
        seg, impact, viz_path, geojson_path, csv_path = _run_raster_pipeline(
            str(raster_to_run),
            str(gt_to_run) if gt_to_run else None,
            band_index,
            apply_morph,
            morph_radius,
            fetch_osm,
            osm_geojson_str,
            deterministic_run_id,
        )
except Exception as exc:
    st.error(f"Raster processing failed: {exc}")
    st.stop()

# Collect GNSS / NavIC incidents
incidents: list[GNSSIncidentReport] = []
nmea_error: str | None = None
default_nmea_sample = get_demo_nmea_for_coords(region.center_lat, region.center_lon)

if gnss_mode == "Demonstration Mode (Simulated Region)":
    incidents = get_demo_incidents_from_region(region)
elif gnss_mode == "Parse NMEA 0183 Stream":
    nmea_input = st.sidebar.text_area(
        "Paste NMEA 0183 Sentences ($GIGGA, $GNGGA, $GIGSV, $GNRMC)",
        value=default_nmea_sample,
        height=110,
    )
    is_sample_nmea = nmea_input.strip() == default_nmea_sample.strip()
    obs_type = st.sidebar.selectbox("Observer Type", ["Ground Team", "UAV", "Emergency Dispatch"])
    obs_notes = st.sidebar.text_input("Observation Notes", value="Field water-level check")
    try:
        parsed_inc = parse_nmea_sentences(
            nmea_input,
            is_demo=is_sample_nmea,
            observer_type=obs_type,
            notes=obs_notes,
            report_id="NMEA-FIELD-01",
        )
        incidents = [parsed_inc]
    except Exception as exc:
        nmea_error = str(exc)
else:
    man_lat = st.sidebar.number_input("Latitude", value=region.center_lat, format="%.6f")
    man_lon = st.sidebar.number_input("Longitude", value=region.center_lon, format="%.6f")
    man_acc = st.sidebar.number_input("Reported Accuracy (m)", value=5.0, min_value=0.1)
    man_const = st.sidebar.selectbox(
        "Constellation",
        ["Standard GNSS (GPS/GLONASS)", "NavIC-Capable Receiver (Unverified)", "Unverified Manual Entry"],
    )
    man_obs = st.sidebar.selectbox("Observer Type", ["Ground Team", "UAV", "Emergency Dispatch"])
    man_notes = st.sidebar.text_input("Observation Notes", value="Manual field report")
    incidents = [
        GNSSIncidentReport(
            report_id="MANUAL-FIELD-01",
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            latitude=man_lat,
            longitude=man_lon,
            accuracy_m=man_acc,
            constellation=man_const,
            positioning_mode="MANUAL_ENTRY",
            source_label="Manual Field Entry",
            observer_type=man_obs,
            notes=man_notes,
        )
    ]

correlate_incidents_with_flood(incidents, impact.flood_geojson)
accessibility = analyze_accessibility(impact, incidents=incidents)
plan = run_response_workflow(seg, impact, incidents=incidents, accessibility=accessibility)
raster_in_region = is_raster_in_region(impact.bounds_wgs84, region)

# Top Operational KPIs (strictly scoped to selected operational region)
k1, k2, k3, k4 = st.columns(4)
if raster_in_region:
    k1.metric(
        f"Regional Flooded Area ({region.state.split(',')[0]})",
        f"{impact.flood_area_km2:.2f} km²" if impact.flood_area_km2 is not None else "N/A",
        f"{impact.flood_coverage_pct:.1f}% of valid pixels",
    )
    k2.metric("Regional Priority", plan.priority.level, f"Score: {plan.priority.score}/100")
else:
    k1.metric(
        f"Regional Flood ({region.state.split(',')[0]})",
        "No regional flood observation loaded",
        "Upload regional GeoTIFF for local stats",
    )
    k2.metric(
        f"Regional Priority ({region.state.split(',')[0]})",
        "Awaiting Regional Raster",
        "Benchmark metrics separated below",
    )

if impact.osm_status.startswith("ok"):
    k3.metric(
        "OSM Roads / Facilities Affected",
        f"{impact.affected_roads_count} / {impact.affected_facilities_count}",
        f"{impact.total_osm_roads} roads, {impact.total_osm_facilities} facilities loaded",
    )
else:
    k3.metric(
        "OSM Infrastructure",
        "Unavailable / Skipped",
        impact.osm_status,
    )

if incidents:
    mode_val = incidents[0].positioning_mode
    gnss_label_map = {
        "NAVIC_INDICATED_NMEA": "NavIC-Indicated NMEA (Unauthenticated)",
        "STANDARD_GNSS": "Standard GNSS (No NavIC)",
        "MANUAL_ENTRY": "Manual Entry (Unverified)",
        "DEMONSTRATION_SIMULATED": "Simulated Demo (Not Live NavIC)",
    }
    k4.metric(
        "GNSS / NavIC Telemetry",
        f"{len(incidents)} {'simulated' if mode_val == 'DEMONSTRATION_SIMULATED' else 'active'}",
        gnss_label_map.get(mode_val, mode_val),
    )
else:
    k4.metric("GNSS / NavIC Telemetry", "0 active", "Parse error" if nmea_error else "None")

# Separate Benchmark Validation Strip when loaded raster is outside the operational region
if not raster_in_region and impact.georeferenced:
    st.caption(
        f"**Benchmark Validation Metrics (Sen1Floods11 — Bolivia, outside {region.state})** · "
        "Separated from operational region metrics:"
    )
    b1, b2, b3 = st.columns(3)
    b1.metric(
        "Benchmark Flood Area (Bolivia)",
        f"{impact.flood_area_km2:.2f} km²" if impact.flood_area_km2 is not None else "N/A",
        f"{impact.flood_coverage_pct:.1f}% of valid pixels",
    )
    b2.metric(
        "Benchmark Priority (Bolivia)",
        plan.priority.level,
        f"Score: {plan.priority.score}/100 (Confidence: {plan.priority.data_confidence})",
    )
    if seg.metrics:
        b3.metric("Benchmark IoU vs. Label (Bolivia)", f"{seg.metrics['iou']:.3f}", f"F1: {seg.metrics['f1']:.3f}")
    else:
        b3.metric("Benchmark Reference Label", "Not provided", "Upload label mask to score")

if nmea_error:
    st.error(f"NMEA Parse Error: {nmea_error}")

# Data Provenance & Demo Walkthrough Panels
col_prov, col_demo = st.columns(2)
with col_prov:
    with st.expander("Data Source & Provenance Status (Real vs. Calculated vs. Simulated)", expanded=False):
        prov_df = pd.DataFrame(
            [
                {
                    "Component": "Operational Region",
                    "Source": f"{region.state} — {region.name}",
                    "Status": f"{region.status.upper()} | Focus: {', '.join(region.admin_focus)}",
                },
                {
                    "Component": "Satellite Imagery",
                    "Source": "Sen1Floods11 Bolivia_103757 (Benchmark)" if input_mode.startswith("Benchmark") else "User Uploaded GeoTIFF",
                    "Status": f"Real Raster (Inside {region.state})" if raster_in_region else f"Real Benchmark Raster (Outside {region.state})",
                },
                {
                    "Component": "Flood Segmentation",
                    "Source": seg.method_name,
                    "Status": "Calculated (Image-Processing Baseline, not DL)",
                },
                {
                    "Component": "OSM Infrastructure Vectors",
                    "Source": "Overpass API / Uploaded GeoJSON",
                    "Status": impact.osm_status,
                },
                {
                    "Component": "NavIC / GNSS Incidents",
                    "Source": incidents[0].source_label if incidents else "None",
                    "Status": incidents[0].positioning_mode if incidents else "N/A",
                },
            ]
        )
        st.dataframe(prov_df, use_container_width=True, hide_index=True)

with col_demo:
    with st.expander("Hackathon Demo Walkthrough (8-Step Guide)", expanded=False):
        st.markdown(
            "1. **Select Assam** (`Assam, India — Brahmaputra Floodplain`) in the sidebar.\n"
            "2. **Inspect Operational Map**: Majuli, Dhemaji & Dibrugarh corridors + simulated NavIC incidents.\n"
            "3. **Bolivia Benchmark**: Switch **Map Focus** to `Satellite Raster Extent` to show `Bolivia_103757` at its true coordinates.\n"
            "4. **SAR Imagery & Mask**: Show Otsu + morphology mask vs. Sen1Floods11 reference label (IoU/F1).\n"
            "5. **Impact & Accessibility**: Show honest OSM status / GeoJSON upload & `NetworkX` routing.\n"
            "6. **NavIC / GNSS Positioning**: Switch **GNSS Input Mode** to `Parse NMEA 0183 Stream` (`$GIGGA`, `$GIGSV`).\n"
            "7. **Priority & Response Plan**: Show explainable 0–100 score, confidence & 5-stage trace.\n"
            "8. **Exports & Approval**: Approve recommendations and download `.geojson`, `.csv`, and `.json`."
        )

tab_map, tab_impact, tab_gnss, tab_viz, tab_plan, tab_export = st.tabs(
    [
        "Operational Map",
        "Impact & Accessibility",
        "NavIC / GNSS Positioning",
        "SAR Imagery & Mask",
        "Priority & Response Plan",
        "Exports",
    ]
)

with tab_map:
    is_region_view = map_focus.startswith("Operational Region") or not impact.georeferenced or impact.bounds_wgs84 is None
    if is_region_view:
        center_lat, center_lon = region.center_lat, region.center_lon
        zoom_start = region.default_zoom
        if not raster_in_region and impact.georeferenced:
            st.info(
                f"**Geographic Honesty Notice:** Showing **{region.state} — {region.name}** operational view. "
                "The active `Bolivia_103757` benchmark chip is located in Bolivia, so its flood polygons are **not** overlaid onto this region. "
                "Switch **Map Focus** in the sidebar to `Satellite Raster Extent` to inspect the Bolivia flood polygons, or upload a regional GeoTIFF."
            )
    else:
        min_lon, min_lat, max_lon, max_lat = impact.bounds_wgs84
        center_lat = (min_lat + max_lat) / 2.0
        center_lon = (min_lon + max_lon) / 2.0
        zoom_start = 13

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        attr="© OpenStreetMap contributors",
    )

    # 1. Region Bounding Box & Reference Corridors
    reg_group = folium.FeatureGroup(name=f"[Reference Region] {region.name} Bounds")
    r_min_lon, r_min_lat, r_max_lon, r_max_lat = region.bbox_wgs84
    folium.Rectangle(
        bounds=[[r_min_lat, r_min_lon], [r_max_lat, r_max_lon]],
        color="#555555",
        weight=1.5,
        dash_array="4, 4",
        fill=False,
        tooltip=f"{region.state} — {region.name} Operational Bounding Box",
    ).add_to(reg_group)
    reg_group.add_to(m)

    for corr in region.corridors:
        c_grp = folium.FeatureGroup(name=f"[Reference Corridor] {corr.name}")
        folium.Rectangle(
            bounds=corr.bounds,
            color=corr.color,
            weight=2,
            dash_array="5, 5",
            fill=True,
            fill_opacity=0.07,
            tooltip=f"{corr.name} (Reference Corridor)",
        ).add_to(c_grp)
        c_grp.add_to(m)

    # 2. Flood polygons (only render on Region View if raster overlaps region, or always on Raster Extent view)
    if impact.georeferenced and impact.bounds_wgs84 is not None and (not is_region_view or raster_in_region):
        min_lon, min_lat, max_lon, max_lat = impact.bounds_wgs84
        bounds_group = folium.FeatureGroup(name="[Real Raster] Satellite Bounds")
        folium.Rectangle(
            bounds=[[min_lat, min_lon], [max_lat, max_lon]],
            color="#3388ff",
            weight=2,
            fill=False,
            tooltip="Satellite Raster Bounds",
        ).add_to(bounds_group)
        bounds_group.add_to(m)

        if impact.flood_geojson["features"]:
            folium.GeoJson(
                impact.flood_geojson,
                name="[SAR Baseline] Detected Flood Extent",
                style_function=lambda _: {
                    "fillColor": "#00bfff",
                    "color": "#0077be",
                    "weight": 1,
                    "fillOpacity": 0.45,
                },
            ).add_to(m)

    # 3. Separate toggleable OSM layers (when available)
    if impact.affected_features:
        roads_grp = folium.FeatureGroup(name="[OSM Real Data] Roads")
        bldgs_grp = folium.FeatureGroup(name="[OSM Real Data] Buildings")
        facs_grp = folium.FeatureGroup(name="[OSM Real Data] Hospitals & Critical Facilities")

        for feat in impact.affected_features[:400]:
            col = "#d62728" if feat.is_affected else "#2ca02c"
            lbl = f"[{'AFFECTED' if feat.is_affected else 'Clear'}] {feat.category}: {feat.name} ({feat.subtype})"
            target_grp = facs_grp if feat.category == "critical_facility" else (roads_grp if feat.category == "road" else bldgs_grp)
            if feat.geometry_geojson.get("type") == "Point":
                lon, lat = feat.geometry_geojson["coordinates"]
                folium.CircleMarker(location=[lat, lon], radius=5, color=col, fill=True, popup=lbl).add_to(target_grp)
            else:
                folium.GeoJson(feat.geometry_geojson, style_function=lambda _, c=col: {"color": c, "weight": 2}, tooltip=lbl).add_to(target_grp)

        roads_grp.add_to(m)
        bldgs_grp.add_to(m)
        facs_grp.add_to(m)

    # 4. GNSS / NavIC Incident Markers
    if incidents:
        mode_tag = incidents[0].positioning_mode
        inc_group = folium.FeatureGroup(name=f"[{mode_tag}] GNSS / NavIC Field Incidents")
        for inc in incidents:
            color = (
                "green"
                if inc.positioning_mode == "NAVIC_INDICATED_NMEA"
                else ("orange" if inc.positioning_mode == "DEMONSTRATION_SIMULATED" else "blue")
            )
            popup_html = (
                f"<b>{inc.report_id}</b> ({inc.observer_type})<br>"
                f"Mode: <code>{inc.positioning_mode}</code><br>"
                f"Constellation: {inc.constellation}<br>"
                f"Time: {inc.timestamp_utc}<br>"
                f"Accuracy: {inc.accuracy_m or 'N/A'} m<br>"
                f"In Flood Zone: {inc.in_flood_zone}<br>"
                f"Notes: {inc.notes}"
            )
            icon_name = (
                "ok-sign"
                if inc.positioning_mode == "NAVIC_INDICATED_NMEA"
                else ("exclamation-sign" if inc.positioning_mode == "DEMONSTRATION_SIMULATED" else "info-sign")
            )
            folium.Marker(
                location=[inc.latitude, inc.longitude],
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"{inc.report_id} [{inc.positioning_mode}]",
                icon=folium.Icon(color=color, icon=icon_name),
            ).add_to(inc_group)
        inc_group.add_to(m)

    # 5. Estimated Alternative Route (only when road network + valid origin/dest exist)
    if accessibility.route_evaluation and accessibility.route_evaluation.alternative_geojson:
        route_grp = folium.FeatureGroup(name="[Estimated Route] Flood-Excluding Path (Unverified)")
        folium.GeoJson(
            accessibility.route_evaluation.alternative_geojson,
            style_function=lambda _: {"color": "#10b981", "weight": 4, "dash_array": "6, 4"},
            tooltip=accessibility.route_evaluation.note,
        ).add_to(route_grp)
        route_grp.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, width=None, height=520, returned_objects=[])
    st.markdown(
        "**Map Legend:** `Dashed boxes` = Regional Reference Corridors · "
        "`Cyan` = SAR Baseline Flood Extent · `Orange Pin` = Simulated Demo GNSS · "
        "`Blue Pin` = Standard GNSS / Manual · `Green Pin` = NavIC-Indicated NMEA · "
        "`Attribution:` © OpenStreetMap contributors"
    )

with tab_impact:
    st.subheader("Flood Impact & Accessibility Intelligence")
    st.caption(
        "Distinguishes **Calculated** (direct flood-polygon intersections), **Estimated** (~250 m proximity buffer), "
        "and **Simulated** (demo telemetry). Never invents population, hospital availability, or safe routes. "
        f"OSM Source Status: `{impact.osm_status}`"
    )

    osm_loaded = impact.osm_status.startswith("ok")
    i1, i2, i3, i4 = st.columns(4)
    if osm_loaded:
        i1.metric(
            "Affected Roads [Calculated / Est.]",
            f"{impact.affected_roads_count} direct",
            f"+{impact.potentially_affected_roads_count} proximity (~250m) of {impact.total_osm_roads}",
        )
        i2.metric(
            "Affected Buildings [Calculated / Est.]",
            f"{impact.affected_buildings_count} direct",
            f"+{impact.potentially_affected_buildings_count} proximity (~250m) of {impact.total_osm_buildings}",
        )
        i3.metric(
            "Critical Facilities [Calculated / Est.]",
            f"{impact.affected_facilities_count} direct",
            f"+{impact.potentially_affected_facilities_count} nearby of {impact.total_osm_facilities} mapped",
        )
    else:
        i1.metric("Affected Roads", "Data Unavailable", "Enable Overpass or upload GeoJSON")
        i2.metric("Affected Buildings", "Data Unavailable", "Enable Overpass or upload GeoJSON")
        i3.metric("Critical Facilities", "Data Unavailable", "Enable Overpass or upload GeoJSON")

    i4.metric(
        "Data Confidence",
        plan.priority.data_confidence,
        f"Priority: {plan.priority.score}/100 ({'Benchmark' if not raster_in_region else 'Regional'})",
    )

    col_imp, col_acc = st.columns(2)
    with col_imp:
        st.markdown("### Infrastructure Impact Summary")
        if osm_loaded and impact.affected_features:
            summary_df = pd.DataFrame(
                [
                    {
                        "Category": "Roads",
                        "Total Mapped": impact.total_osm_roads,
                        "Direct Intersection (Calculated)": impact.affected_roads_count,
                        "~250m Proximity (Estimate)": impact.potentially_affected_roads_count,
                    },
                    {
                        "Category": "Buildings",
                        "Total Mapped": impact.total_osm_buildings,
                        "Direct Intersection (Calculated)": impact.affected_buildings_count,
                        "~250m Proximity (Estimate)": impact.potentially_affected_buildings_count,
                    },
                    {
                        "Category": "Critical Facilities",
                        "Total Mapped": impact.total_osm_facilities,
                        "Direct Intersection (Calculated)": impact.affected_facilities_count,
                        "~250m Proximity (Estimate)": impact.potentially_affected_facilities_count,
                    },
                ]
            )
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            imp_rows = [
                {
                    "Category": f.category,
                    "Name": f.name,
                    "Type": f.subtype,
                    "Impact Status": f.impact_status,
                    "Approx. Dist (m)": f.distance_m_approx,
                }
                for f in impact.affected_features
                if f.impact_status != "clear" or f.category == "critical_facility"
            ]
            if imp_rows:
                st.dataframe(pd.DataFrame(imp_rows[:100]), use_container_width=True, hide_index=True)
            else:
                st.info("No loaded OSM features intersected or fell within 250 m of the detected flood polygons.")
        else:
            st.info(
                "No OSM infrastructure data is currently loaded. To run intersection analysis, either enable "
                "**Query Live OpenStreetMap (Overpass API)** or upload a local **OSM GeoJSON Extract (.geojson)** in the sidebar."
            )

    with col_acc:
        st.markdown("### NetworkX Road Accessibility & Routing")
        if accessibility.status == "ok":
            a1, a2, a3 = st.columns(3)
            a1.metric("Road Graph (Calculated)", f"{accessibility.total_nodes} nodes", f"{accessibility.total_edges} edges")
            a2.metric("Flooded Edges (Calculated)", f"{accessibility.affected_edges} excluded", f"+{accessibility.potentially_affected_edges} nearby")
            a3.metric("Potentially Isolated (Est.)", f"{accessibility.potentially_isolated_components} new split(s)", f"{accessibility.components_before_flood} → {accessibility.components_after_flood} comps")

            if accessibility.route_evaluation is not None:
                reval = accessibility.route_evaluation
                is_sim_origin = any(inc.positioning_mode == "DEMONSTRATION_SIMULATED" for inc in incidents)
                route_tag = "Simulated Origin / Estimated Route" if is_sim_origin else "Estimated Alternative Route"
                st.markdown(f"**{route_tag}:** `{reval.origin_label}` → `{reval.destination_label}`")
                st.markdown(
                    f"- Baseline distance: `{reval.baseline_distance_m or 'N/A'} m` | "
                    f"Flood-excluding distance: `{reval.alternative_distance_m or 'N/A'} m` | "
                    f"Reachable: `{reval.reachable_after_flood}`"
                )
                st.caption(reval.note)
            else:
                st.info("Alternative route not computed (requires both an origin incident and a clear destination facility within 2 km of the road graph).")

            st.warning(accessibility.safety_disclaimer)
        else:
            st.info(f"Route Analysis Status: `{accessibility.status}`")
            for n in accessibility.notes:
                st.markdown(f"- {n}")

    with st.expander("Explanation of Calculations, Estimates & Uncertainty", expanded=False):
        for r in plan.priority.confidence_reasons + plan.priority.assumptions + plan.priority.uncertainty_notes:
            st.markdown(f"- {r}")

with tab_gnss:
    st.subheader("NavIC / GNSS Positioning & Field Telemetry")
    st.info(f"**Host Hardware Status:** {hw_status.status_summary}")

    g1, g2, g3 = st.columns(3)
    g1.markdown("**NAVIC_INDICATED_NMEA**\n\nNMEA stream contains `GI` talker or NMEA 4.11 GSA System ID `6`. Checksum validates syntax only — does not authenticate physical receiver hardware.")
    g2.markdown("**STANDARD_GNSS**\n\nStandard GPS/GLONASS/Galileo (`GP`/`GL`/`GA`/`GN`) without NavIC talker IDs.")
    g3.markdown("**DEMONSTRATION_SIMULATED**\n\nSimulated regional coordinates for demonstration only — never claimed as live NavIC hardware.")

    if incidents:
        inc_rows = [
            {
                "Report ID": inc.report_id,
                "Positioning Mode": inc.positioning_mode,
                "Source": inc.source_label,
                "Constellation": inc.constellation,
                "Lat": inc.latitude,
                "Lon": inc.longitude,
                "Est. Accuracy (m)": inc.accuracy_m,
                "HDOP": inc.hdop,
                "Sats Used": inc.satellites_used,
                "NavIC Sats in View": inc.navic_satellites_in_view,
                "In Flood Zone": inc.in_flood_zone,
                "Timestamp (UTC)": inc.timestamp_utc,
                "Notes": inc.notes,
            }
            for inc in incidents
        ]
        st.dataframe(pd.DataFrame(inc_rows), use_container_width=True, hide_index=True)
    else:
        st.warning("No valid GNSS incidents loaded.")

with tab_viz:
    st.caption(f"Method: **{seg.method_name}** (Reproducible image-processing baseline — not a trained deep learning model)")
    st.image(viz_path, use_container_width=True)
    if seg.metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("IoU vs Label", f"{seg.metrics['iou']:.3f}")
        m2.metric("F1 Score", f"{seg.metrics['f1']:.3f}")
        m3.metric("Precision", f"{seg.metrics['precision']:.3f}")
        m4.metric("Recall", f"{seg.metrics['recall']:.3f}")

with tab_plan:
    scope_label = f"{region.state} Operational" if raster_in_region else "Bolivia Benchmark Validation"
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader(f"Explainable Priority: {plan.priority.score}/100 ({plan.priority.level})")
        st.caption(f"Evaluation Scope: **{scope_label}** · Data Confidence: **{plan.priority.data_confidence}**")
        comp_df = pd.DataFrame(
            [{"Factor": k, "Points": v, "Weight": plan.priority.weights[k]} for k, v in plan.priority.components.items()]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.markdown("**Confidence, Assumptions & Uncertainty**")
        for item in plan.priority.confidence_reasons + plan.priority.assumptions + plan.priority.uncertainty_notes:
            st.markdown(f"- {item}")

    with col_r:
        st.subheader("Traceable Response Workflow")
        for step in plan.workflow_trace:
            with st.expander(f"{step.agent_name} — {step.status.upper()}", expanded=True):
                st.write(step.conclusion)
                for ev in step.evidence:
                    st.markdown(f"- `{ev}`")

    st.divider()
    st.subheader("Human-Approved Emergency Recommendations")
    st.warning("All recommendations require human operator verification and approval before field dispatch.")
    for idx, rec in enumerate(plan.recommendations):
        st.checkbox(f"Approve Action {idx + 1}: {rec['action']}", key=f"approve_act_{idx}")
        st.markdown(f"  - **Evidence:** {rec['evidence']}")
        st.markdown(f"  - **Uncertainty:** {rec['uncertainty']}")

with tab_export:
    st.write("Generated outputs (ready for download):")
    st.code(f"{Path(geojson_path).name}\n{Path(csv_path).name}\n{Path(viz_path).name}")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Download Flood Extent (.geojson)",
            data=Path(geojson_path).read_text(encoding="utf-8"),
            file_name=Path(geojson_path).name,
            mime="application/geo+json",
        )
    with e2:
        st.download_button(
            "Download Impact Summary (.csv)",
            data=Path(csv_path).read_text(encoding="utf-8"),
            file_name=Path(csv_path).name,
            mime="text/csv",
        )
    with e3:
        report_payload = {
            "application": "AEGIS — Disaster-Zone Intelligence & Response System",
            "operational_region": f"{region.state} — {region.name}",
            "run_id": st.session_state["last_run_id"],
            "method": seg.method_name,
            "priority": {"score": plan.priority.score, "level": plan.priority.level},
            "incidents": [inc.__dict__ for inc in incidents],
            "recommendations": plan.recommendations,
        }
        st.download_button(
            "Download Operations Report (.json)",
            data=json.dumps(report_payload, indent=2),
            file_name=f"{st.session_state['last_run_id']}_operations_report.json",
            mime="application/json",
        )
