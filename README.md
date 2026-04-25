# 🛸 UAV Network Coverage Analyzer

A fully local desktop tool that analyzes cellular network coverage screenshots
(from nPerf, Opensignal, etc.) and automatically generates UAV flight regions
where strong network connectivity is likely to exist.

---

## 📁 Project Structure

```
uav_coverage_tool/
├── app.py              # Main Streamlit UI application
├── cv_processor.py     # OpenCV computer vision pipeline
├── ocr_extractor.py    # Tesseract OCR metadata extraction
├── geo_mapper.py       # Geo-coordinates, Folium map, export
├── generate_demo.py    # Script to create test images
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## ⚡ Quick Start

### 1. Install Python dependencies

```bash
cd uav_coverage_tool
pip install -r requirements.txt
```

### 2. Install Tesseract OCR (optional but recommended)

**Linux (Ubuntu/Debian):**
```bash
sudo apt update && sudo apt install -y tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

**Windows:**
Download and install from: https://github.com/UB-Mannheim/tesseract/wiki  
Then add to PATH or set `pytesseract.pytesseract.tesseract_cmd` in `ocr_extractor.py`.

### 3. Run the application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

### 4. Generate demo images (optional)

```bash
python generate_demo.py
```
This creates `demo_airtel.png`, `demo_jio.png`, and `demo_vi.png` you can
upload into the app to test the full pipeline.

---

## 🔄 Full Analysis Pipeline

```
Screenshot Upload
      │
      ▼
OCR Metadata Extraction        ← pytesseract reads lat/lng/zoom from URL bar
      │
      ▼
Map Region Isolation           ← Remove browser chrome, focus on map area
      │
      ▼
Signal Color Detection         ← HSV color detection per network
 (Airtel / Jio / Vi)
      │
      ▼
Multi-Network Fusion           ← pixel-wise max(airtel, jio, vi)
      │
      ▼
Binary Mask + Morphology       ← Threshold + clean noise
      │
      ▼
Contour Detection              ← OpenCV findContours
      │
      ▼
Pixel → Geo Coordinate         ← Web Mercator projection
      │
      ▼
Polygon Simplification         ← Ramer-Douglas-Peucker
      │
      ▼
Folium Interactive Map         ← Saved as flight_region_map.html
      │
      ▼
CSV / GeoJSON Export           ← For UAV mission planners
```

---

## 🎨 Signal Color Mapping

| Color   | Signal Level | Score | HSV Range           |
|---------|-------------|-------|---------------------|
| Purple  | Strong       | 1.0   | H: 120–160          |
| Blue    | Good         | 0.8   | H: 90–120           |
| Green   | Medium       | 0.6   | H: 40–90            |
| Yellow  | Fair         | 0.4   | H: 20–40            |
| Orange  | Weak         | 0.25  | H: 8–20             |
| Red     | Poor         | 0.1   | H: 0–8 / 170–180    |

Adjust the **Signal Strength Threshold** slider (default: 0.55) to control
which signal levels qualify as "suitable for UAV flight."

---

## 📤 Output Files

| File                       | Format  | Description                             |
|----------------------------|---------|-----------------------------------------|
| `flight_region_map.html`   | HTML    | Interactive Folium map                  |
| `flight_regions.csv`       | CSV     | Polygon vertices with lat/lng           |
| `flight_regions.geojson`   | GeoJSON | Standard geospatial format              |
| `uav_waypoints.csv`        | CSV     | Lawn-mower grid waypoints               |

---

## ⚙️ Sidebar Settings

| Setting                  | Default | Description                              |
|--------------------------|---------|------------------------------------------|
| Signal Strength Threshold| 0.55    | Minimum score to count as strong signal  |
| Min Region Area (px²)    | 500     | Discard regions smaller than this        |
| Zoom Level Override      | 0       | Force a zoom level (0 = auto-detect)     |
| Generate Flight Waypoints| ✓       | Enable lawn-mower waypoint generation    |
| Grid Spacing (m)         | 100     | Distance between scan lines              |

---

## 🔧 Troubleshooting

**App won't start:**
```bash
pip install --upgrade streamlit
streamlit run app.py
```

**OCR not detecting coordinates:**
- Make sure the screenshot includes the browser URL bar showing the map URL
- Try the Zoom Level Override in the sidebar to manually set the zoom
- Enter coordinates manually in the "Map Metadata" section

**No regions detected:**
- Lower the Signal Strength Threshold in the sidebar
- Make sure the coverage map has visible colored regions
- Try uploading a clearer/larger screenshot

**Tesseract not found:**
```python
# Add to ocr_extractor.py if on Windows:
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

---

## 📐 Coordinate Conversion

The tool uses the **Web Mercator (EPSG:3857)** projection to convert pixel
coordinates to geographic coordinates:

```
pixel_x → longitude:  lng = (px / scale) * 360 - 180
pixel_y → latitude:   lat = atan(sinh(π - 2π * py/scale)) in degrees
```

where `scale = 256 * 2^zoom`.

---

## 🔒 Privacy & Local Operation

- **No data leaves your machine** — all processing is local
- No API keys required
- No internet connection needed after installation
- Output files are saved in the working directory

---

## 📦 Dependencies

| Library         | Purpose                              |
|-----------------|--------------------------------------|
| streamlit       | Web-based desktop UI                 |
| opencv-python   | Image processing, contour detection  |
| numpy           | Array operations                     |
| Pillow          | Image loading/saving                 |
| pytesseract     | OCR text extraction                  |
| folium          | Interactive Leaflet.js maps          |
