# AEGIS Architecture

AEGIS is implemented as a **modular Python monolith** designed for reliability, geographic honesty, and low-resource execution.

## High-Level Data Flow

```mermaid
flowchart LR
    R["Region Config (regions.py)"] --> UI["Streamlit Dashboard (app.py)"]
    S["Satellite GeoTIFF (SAR)"] --> V["Otsu + Morphology Baseline (flood_baseline.py)"]
    V --> G["GIS Vectorization & OSM Impact (analysis.py)"]
    N["NavIC / GNSS NMEA or Manual (navic_gnss.py)"] --> G
    G --> A["NetworkX Accessibility (accessibility.py)"]
    G --> P["Explainable Priority & 5-Stage Workflow (response_agent.py)"]
    A --> P
    P --> UI
    G --> E["GeoJSON / CSV / PNG Outputs (/data/Aegis/outputs)"]
```

## Module Responsibilities

1. **Region Configuration ([regions.py](file:///home/tomsebastian10/Projects/Aegis/src/geospatial/regions.py))**
   - Decouples regional geography (`RegionConfig`, `CorridorSpec`) from detection and scoring logic.
   - Defines **Assam — Brahmaputra Floodplain** (`status="active"`) with reference corridors (`Majuli`, `Dhemaji`, `Dibrugarh`) and 5 `planned` Indian disaster-prone regions.
   - Provides `is_raster_in_region()` to prevent benchmark rasters from being misattributed to an operational region.

2. **Computer Vision Baseline ([flood_baseline.py](file:///home/tomsebastian10/Projects/Aegis/src/vision/flood_baseline.py))**
   - Loads single- or multi-band GeoTIFFs via `rasterio`, masking `NaN` and `nodata`.
   - Applies 1st–99th percentile clipping, Otsu thresholding (`skimage.filters.threshold_otsu`), and optional disk-kernel morphological opening/closing.
   - Computes IoU, F1, Precision, and Recall when a reference mask is supplied.

3. **Geospatial Impact ([analysis.py](file:///home/tomsebastian10/Projects/Aegis/src/geospatial/analysis.py))**
   - Vectorizes flood masks to `EPSG:4326` GeoJSON polygons and computes flooded area in `km²` and `ha` using equal-area projection (`EPSG:6933`).
   - Classifies OpenStreetMap features (via Overpass API or uploaded `.geojson`) into `affected` (direct intersection), `potentially_affected` (~250 m buffer), or `clear`.

4. **Accessibility & Routing ([accessibility.py](file:///home/tomsebastian10/Projects/Aegis/src/geospatial/accessibility.py))**
   - Constructs an undirected `NetworkX` road graph weighted by Haversine distance (`m`) only when road geometries and flood polygons exist.
   - Excludes flood-intersecting edges to detect disconnected components (potential isolation) and compute alternative paths between incident origins and clear critical facilities.
   - Enforces an explicit safety disclaimer: excluding flooded edges does not guarantee passability.

5. **NavIC / GNSS Positioning ([navic_gnss.py](file:///home/tomsebastian10/Projects/Aegis/src/geospatial/navic_gnss.py))**
   - Checks `/dev/ttyACM*`, `/dev/ttyUSB*`, and `/dev/gps*` for local serial receivers without faking hardware.
   - Validates NMEA 0183 XOR checksums (integrity check only, not hardware authentication) and parses `GGA`, `RMC`, `GSA`, and `GSV` sentences.
   - Distinguishes `NAVIC_INDICATED_NMEA` (NMEA talker `GI` or NMEA 4.11 GSA System ID `6`), `STANDARD_GNSS`, `MANUAL_ENTRY`, and `DEMONSTRATION_SIMULATED`.

6. **Explainable Priority & Response Planning ([response_agent.py](file:///home/tomsebastian10/Projects/Aegis/src/planning/response_agent.py))**
   - Computes an illustrative `0–100` priority score from flood coverage, flooded area, direct vs. proximity facility/road/building impact, and field incidents, alongside a `data_confidence` rating (`High`/`Moderate`/`Low`).
   - Executes a deterministic 5-stage traceable workflow (`Perception` → `Geospatial Analysis` → `Risk Assessment` → `Response Planning` → `Validation`) with human-in-the-loop approval required on all recommendations.

