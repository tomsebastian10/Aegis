"""Folium operational map builder for AEGIS.

Decouples operational map rendering from satellite raster availability so
the selected operational region (e.g., Assam — Brahmaputra Floodplain),
reference corridors, and GNSS/NavIC telemetry always render.
"""

from __future__ import annotations

from typing import Any, Optional

import folium

from src.geospatial.regions import RegionConfig


def build_operational_map(
    region: RegionConfig,
    incidents: list[Any],
    impact: Optional[Any] = None,
    accessibility: Optional[Any] = None,
    is_region_view: bool = True,
    raster_in_region: bool = False,
) -> folium.Map:
    """Build the Folium operational map with fallback basemap and optional raster/OSM overlays."""
    if is_region_view or impact is None or not impact.georeferenced or impact.bounds_wgs84 is None:
        center_lat, center_lon = region.center_lat, region.center_lon
        zoom_start = region.default_zoom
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
    # Public fallback basemap (no API key required)
    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        name="OpenTopoMap (Fallback Basemap)",
        attr="Map data: © OpenStreetMap contributors, SRTM | Map style: © OpenTopoMap (CC-BY-SA)",
    ).add_to(m)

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
    if (
        impact is not None
        and impact.georeferenced
        and impact.bounds_wgs84 is not None
        and (not is_region_view or raster_in_region)
    ):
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

        if impact.flood_geojson.get("features"):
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
    if impact is not None and impact.affected_features:
        roads_grp = folium.FeatureGroup(name="[OSM Real Data] Roads")
        bldgs_grp = folium.FeatureGroup(name="[OSM Real Data] Buildings")
        facs_grp = folium.FeatureGroup(name="[OSM Real Data] Hospitals & Critical Facilities")

        for feat in impact.affected_features[:400]:
            col = "#d62728" if feat.is_affected else "#2ca02c"
            lbl = f"[{'AFFECTED' if feat.is_affected else 'Clear'}] {feat.category}: {feat.name} ({feat.subtype})"
            target_grp = (
                facs_grp
                if feat.category == "critical_facility"
                else (roads_grp if feat.category == "road" else bldgs_grp)
            )
            if feat.geometry_geojson.get("type") == "Point":
                lon, lat = feat.geometry_geojson["coordinates"]
                folium.CircleMarker(location=[lat, lon], radius=5, color=col, fill=True, popup=lbl).add_to(target_grp)
            else:
                folium.GeoJson(
                    feat.geometry_geojson,
                    style_function=lambda _, c=col: {"color": c, "weight": 2},
                    tooltip=lbl,
                ).add_to(target_grp)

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
    if accessibility is not None and accessibility.route_evaluation and accessibility.route_evaluation.alternative_geojson:
        route_grp = folium.FeatureGroup(name="[Estimated Route] Flood-Excluding Path (Unverified)")
        folium.GeoJson(
            accessibility.route_evaluation.alternative_geojson,
            style_function=lambda _: {"color": "#10b981", "weight": 4, "dash_array": "6, 4"},
            tooltip=accessibility.route_evaluation.note,
        ).add_to(route_grp)
        route_grp.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m
