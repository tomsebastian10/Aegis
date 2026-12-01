# AEGIS Datasets & Data Provenance

AEGIS enforces strict separation between **real observations**, **calculated outputs**, **simulated demonstration data**, and **unavailable sources**.

## 1. Sen1Floods11 Benchmark Sample (Real Satellite Data — Outside Assam)
- **Source:** Cloud to Street — [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (`v1.1` public GCS bucket)
- **Files:**
  - `/data/Aegis/raw/sen1floods11_samples/Bolivia_103757_S1Hand.tif` (683 KB, Sentinel-1 SAR VV/VH in dB, `512x512` px, `EPSG:4326`, ~10 m resolution)
  - `/data/Aegis/raw/sen1floods11_samples/Bolivia_103757_LabelHand.tif` (7.5 KB, hand-labeled mask: `-1` = NoData, `0` = Dry, `1` = Water)
- **Role in AEGIS:** Validates the end-to-end SAR segmentation, `EPSG:6933` area calculation, GeoJSON export, and IoU/F1 scoring pipeline.
- **Geographic Provenance:** Located in Bolivia (`~-65.0° lon, -14.8° lat`). Never overlaid onto Assam or reported as Assam flood statistics.

## 2. OpenStreetMap (Basemap & Infrastructure Vectors)
- **Attribution:** `© OpenStreetMap contributors`
- **Basemap:** Rendered via Folium `OpenStreetMap` tiles.
- **Vector Infrastructure:** Queryable via Overpass API (`User-Agent: Aegis-Chennai-FloodLens/0.1`) or via user-uploaded local `.geojson` extracts (`highway`, `building`, `amenity`).
- **Offline / Timeout Handling:** When Overpass is unreachable and no local `.geojson` is uploaded, AEGIS reports `Unavailable / Skipped` and disables road/building/facility counts and `NetworkX` routing.

## 3. NavIC / GNSS Telemetry
- **NMEA 0183 Streams:** Supports real uploaded/pasted NMEA logs (`$GIGGA`, `$GIGSV`, `$GNRMC`, `$GPGGA`) with XOR checksum verification.
- **Demonstration Mode:** Built-in simulated incidents for Majuli, Dhemaji, and Dibrugarh (Assam) are explicitly tagged `DEMONSTRATION_SIMULATED` and are never claimed as live NavIC hardware measurements.

## 4. Generated Outputs (`/data/Aegis/outputs`)
- `*_visualization.png`: Side-by-side SAR input, Otsu baseline mask, and reference label (when provided).
- `*_flood_extent.geojson`: `EPSG:4326` flood polygons.
- `*_impact_summary.csv`: Tabular summary of flood coverage, area (`km²` / `ha`), and OSM impact counts.

