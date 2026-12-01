# AEGIS — Disaster-Zone Intelligence & Response System

**NavIC-Aware Geospatial Intelligence for Disaster-Prone Regions**

AEGIS is a modular geospatial emergency-intelligence platform built for flood disaster assessment and human-approved response coordination. It combines Sentinel-1 SAR flood segmentation, equal-area GIS vectorization, OpenStreetMap infrastructure & `NetworkX` road accessibility analysis, India's **NavIC (IRNSS)** NMEA 0183 positioning, and an explainable 5-stage response-planning workflow.

## Primary Operational Focus
- **Verified Demo Region:** **Assam — Brahmaputra Floodplain, India** (Majuli, Dhemaji, Dibrugarh)
- **Planned Regional Profiles:** Bihar (Kosi & Ganga), Kerala, Odisha, Uttarakhand, Tamil Nadu (Chennai)

> **Data Integrity Principle:** AEGIS strictly separates regional operational geography from benchmark validation data. The bundled `Sen1Floods11` `Bolivia_103757` sample is labeled as a Bolivia benchmark and is never overlaid onto Assam or presented as Assam flood observations.

---

## Quickstart

```bash
cd ~/Projects/Aegis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser. Optionally set `AEGIS_DATA_DIR` to store data and outputs in a custom directory (defaults to `/data/Aegis` if present, otherwise `./data`).

## Run Tests

```bash
cd ~/Projects/Aegis
.venv/bin/pytest -v tests/test_pipeline.py
```

---

## Project Structure

```text
Aegis/
├── app.py                          # Streamlit + Folium operational dashboard
├── README.md
├── docs/
│   ├── ARCHITECTURE.md             # System design & data flow
│   ├── DATASETS.md                 # Data sources, formats, licenses & provenance
│   └── DEVELOPMENT_LOG.md          # Completed milestones, decisions & next steps
├── src/
│   ├── vision/
│   │   └── flood_baseline.py       # SAR backscatter Otsu + morphology baseline
│   ├── geospatial/
│   │   ├── regions.py              # Region configurations (Assam active + 5 planned)
│   │   ├── analysis.py             # EPSG:6933 area, GeoJSON, OSM impact classification
│   │   ├── accessibility.py        # NetworkX road graph, isolation & detour routing
│   │   └── navic_gnss.py           # NMEA 0183 parser & hardware honesty checks
│   └── planning/
│       └── response_agent.py       # Explainable priority scoring & 5-stage workflow
└── tests/
    └── test_pipeline.py            # End-to-end & unit test suite (4 tests)
```

Large datasets and generated outputs (`.png`, `.geojson`, `.csv`) are stored under `/data/Aegis/{raw,processed,outputs}`.

---

## Installed Dependencies (Python 3.13.18 `.venv`)
- **UI & Mapping:** `streamlit`, `folium`, `streamlit-folium`
- **Geospatial & Graph:** `rasterio`, `shapely`, `pyproj`, `networkx`, `requests`
- **Image Processing & Data:** `scikit-image`, `numpy`, `pandas`, `matplotlib`
- **Testing:** `pytest`

## Dataset Attribution & Licensing
- **Sen1Floods11**: Cloud to Street ([GitHub](https://github.com/cloudtostreet/Sen1Floods11)); underlying Sentinel-1 SAR imagery provided under Copernicus/ESA open data terms.
- **OpenStreetMap**: Map tiles and vector infrastructure data `© OpenStreetMap contributors`, available under the Open Database License (ODbL).
- See [DATASETS.md](file:///home/tomsebastian10/Projects/Aegis/docs/DATASETS.md) for full provenance and format details.

## Known Limitations (Hackathon MVP)
1. **Segmentation Model:** Uses a reproducible SAR backscatter thresholding baseline (Otsu + morphological opening/closing), not a trained deep-learning model.
2. **Assam Satellite Imagery:** No local Assam GeoTIFF is bundled; the built-in `Sen1Floods11` sample is from Bolivia (`Bolivia_103757`) for pipeline validation. Upload an Assam GeoTIFF in the sidebar to run live regional flood mapping.
3. **NavIC Hardware:** Host hardware checks (`/dev/ttyACM*`, `/dev/ttyUSB*`, `/dev/gps*`) found no attached serial receiver; demonstration incidents are explicitly labeled `DEMONSTRATION_SIMULATED`.
4. **Live Overpass API:** Public Overpass endpoints may time out under heavy load or restricted networks; AEGIS supports uploading a local `.geojson` infrastructure extract as a fallback.
