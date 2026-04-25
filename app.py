"""
app.py  —  UAV Network Coverage Analyzer
Run with:  streamlit run app.py
"""

import io, json, math, tempfile, os
import urllib.request, urllib.parse
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from ocr_extractor import extract_metadata_from_image, parse_coordinates_from_text, TESSERACT_AVAILABLE
from cv_processor import process_and_fuse_images, build_strong_signal_mask, find_signal_contours, simplify_contour, STRONG_SIGNAL_THRESHOLD
from geo_mapper import pixels_to_geo_polygon, create_flight_map, export_to_csv, export_to_json, generate_grid_waypoints

st.set_page_config(
    page_title="UAV Coverage Analyzer",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem; padding-bottom: 2rem; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #E8EAED;
}

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #0A0E1A 0%, #0D1B2A 50%, #0A1628 100%);
    border: 1px solid #1E2A3A;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(0,191,255,0.06) 0%, transparent 60%),
                radial-gradient(circle at 70% 50%, rgba(0,255,136,0.04) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #00BFFF;
    margin: 0 0 6px;
    letter-spacing: -0.5px;
}
.hero-subtitle { color: #8A94A8; font-size: 0.95rem; margin: 0; }
.hero-badge {
    display: inline-block;
    background: rgba(0,191,255,0.12);
    border: 1px solid rgba(0,191,255,0.3);
    color: #00BFFF;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-family: 'Space Mono', monospace;
    margin-right: 8px;
    margin-top: 10px;
}

/* Step cards */
.step-card {
    background: #111827;
    border: 1px solid #1E2A3A;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    transition: border-color 0.2s;
}
.step-card:hover { border-color: #00BFFF; }
.step-number {
    display: inline-block;
    background: #00BFFF;
    color: #000;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 4px;
    margin-bottom: 8px;
}
.step-title {
    font-size: 1rem;
    font-weight: 600;
    color: #E8EAED;
    margin-bottom: 4px;
}

/* Metric cards */
.metric-row { display: flex; gap: 12px; flex-wrap: wrap; margin: 16px 0; }
.metric-card {
    background: #111827;
    border: 1px solid #1E2A3A;
    border-radius: 10px;
    padding: 14px 20px;
    flex: 1;
    min-width: 120px;
    text-align: center;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #00BFFF;
}
.metric-label { font-size: 0.75rem; color: #8A94A8; margin-top: 2px; }

/* Network pills */
.network-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    margin: 3px;
    font-family: 'Space Mono', monospace;
}
.pill-airtel { background: rgba(255,0,0,0.15);   color: #FF6666; border: 1px solid rgba(255,0,0,0.3); }
.pill-jio    { background: rgba(0,68,204,0.15);   color: #4488FF; border: 1px solid rgba(0,68,204,0.3); }
.pill-vi     { background: rgba(153,0,204,0.15);  color: #CC66FF; border: 1px solid rgba(153,0,204,0.3); }

/* Info / warning boxes */
.info-box {
    background: rgba(0,191,255,0.07);
    border-left: 3px solid #00BFFF;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 12px 0;
    font-size: 0.88rem;
    color: #8A94A8;
}
.warn-box {
    background: rgba(255,184,0,0.07);
    border-left: 3px solid #FFB800;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 12px 0;
    font-size: 0.88rem;
    color: #8A94A8;
}
.ok-box {
    background: rgba(0,255,136,0.07);
    border-left: 3px solid #00FF88;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 12px 0;
    font-size: 0.88rem;
    color: #8A94A8;
}

/* Coord display */
.coord-display {
    background: rgba(0,191,255,0.05);
    border: 1px solid #1E2A3A;
    border-radius: 10px;
    padding: 14px 20px;
    margin-bottom: 16px;
    font-family: 'Space Mono', monospace;
    font-size: 1.05rem;
    color: #00BFFF;
}
.coord-source { font-size: 0.7rem; color: #8A94A8; margin-top: 4px; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0066CC, #00BFFF) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(0,191,255,0.35) !important;
}
.stButton > button:disabled {
    background: #1E2A3A !important;
    color: #3A4A5A !important;
    transform: none !important;
    box-shadow: none !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111827 !important;
    border-right: 1px solid #1E2A3A;
}

/* File uploader */
[data-testid="stFileUploader"] {
    border: 1px dashed #1E2A3A;
    border-radius: 10px;
    background: rgba(255,255,255,0.02);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: #8A94A8 !important;
}
.stTabs [aria-selected="true"] { color: #E8EAED !important; }

/* Status */
.status-ok   { color: #00FF88; font-weight: 600; }
.status-warn { color: #FFB800; font-weight: 600; }
.status-err  { color: #FF4444; font-weight: 600; }

/* Upload ok badge */
.upload-ok { color: #00FF88; font-size: 0.8rem; margin-top: 4px; }

/* Sidebar howto box */
.howto-box {
    background: #0D1520;
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 0.78rem;
    color: #8A94A8;
    line-height: 1.7;
    margin-top: 8px;
}
.howto-box b { color: #00BFFF; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def pil_to_cv2(p):
    return cv2.cvtColor(np.array(p.convert('RGB')), cv2.COLOR_RGB2BGR)

def cv2_to_pil(img):
    if img.ndim == 2: return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def score_map_to_pil(sm):
    return cv2_to_pil(cv2.applyColorMap((sm*255).astype(np.uint8), cv2.COLORMAP_TURBO))

def render_map_html(fmap):
    with tempfile.NamedTemporaryFile(suffix='.html', delete=False, mode='w') as f:
        fmap.save(f.name)
        html = open(f.name, encoding='utf-8').read()
    os.unlink(f.name)
    return html

def geocode(name):
    try:
        q = urllib.parse.urlencode({'q': name, 'format': 'json', 'limit': 1})
        req = urllib.request.Request(
            f'https://nominatim.openstreetmap.org/search?{q}',
            headers={'User-Agent': 'UAVCoverage/1.0'})
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.loads(r.read())
        if d: return float(d[0]['lat']), float(d[0]['lon']), d[0]['display_name']
    except Exception: pass
    return None


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    'imgs': {}, 'fused': None, 'polygons': [], 'waypoints': [],
    'map_html': '', 'done': False, 'csv': '', 'geojson': '',
    'lat': 12.944097, 'lng': 75.787878, 'zoom': 16, 'src': 'default',
}.items():
    if k not in st.session_state: st.session_state[k] = v


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="font-family:'Space Mono',monospace;font-size:1.1rem;
                font-weight:700;color:#00BFFF;margin-bottom:4px;">
        🛸 UAV Coverage Tool
    </div>
    <div style="color:#8A94A8;font-size:0.8rem;margin-bottom:20px;">
        Version 1.2 · Local Mode
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Analysis Settings")

    threshold = st.slider("Signal Strength Threshold", 0.1, 1.0, 0.30, 0.05,
        help="0.3 catches orange + red + purple. Raise to 0.55 for purple-only zones.")
    min_area = st.slider("Min Region Area (px²)", 100, 5000, 500, 100,
        help="Remove regions smaller than this. 500px² ≈ 180m² at zoom 16.")

    st.markdown("---")
    st.markdown("### 🗺️ Waypoint Export")
    gen_wps = st.checkbox("Generate Flight Waypoints", value=True)
    spacing = 100
    if gen_wps:
        spacing = st.slider("Grid Spacing (meters)", 20, 500, 100, 20,
            help="Distance between scan lines in the lawn-mower grid.")
        st.markdown("""
        <div class="howto-box">
            <b>HOW WAYPOINTS WORK</b><br>
            Lawn-mower grid inside each signal polygon.<br>
            Row 1 → left to right<br>
            Row 2 → right to left … etc.<br><br>
            <b>50m</b> → ~2400 pts (dense)<br>
            <b>100m</b> → ~600 pts (standard)<br>
            <b>200m</b> → ~150 pts (quick)
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    if TESSERACT_AVAILABLE:
        st.markdown('<span class="status-ok">✅ Tesseract OCR ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-warn">⚠️ Tesseract not installed</span>', unsafe_allow_html=True)
        st.caption("github.com/UB-Mannheim/tesseract/wiki")


# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-title">🛸 UAV Network Coverage Analyzer</div>
    <div class="hero-subtitle">
        Upload cellular coverage screenshots · Auto-extract map metadata ·
        Detect strong signal regions · Generate UAV flight polygons
    </div>
    <div style="margin-top:10px;">
        <span class="hero-badge">LOCAL</span>
        <span class="hero-badge">NO CLOUD</span>
        <span class="hero-badge">OpenCV</span>
        <span class="hero-badge">GeoJSON Export</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════
# STEP 1 — Upload
# ═══════════════════════════════════════
st.markdown("""
<div class="step-card">
    <div class="step-number">STEP 01</div>
    <div class="step-title">Upload Coverage Map Screenshots</div>
    <div style="color:#8A94A8;font-size:0.85rem;">
        Upload screenshots from nPerf.com for Airtel, Jio, and Vi.
        All 3 should show the same area at the same zoom level.
        Uploading even one network will work.
    </div>
</div>
""", unsafe_allow_html=True)

net_cfgs = [
    ('airtel', 'Airtel', '🔴', 'pill-airtel'),
    ('jio',    'Jio',    '🔵', 'pill-jio'),
    ('vi',     'Vi',     '🟣', 'pill-vi'),
]

cols = st.columns(3)
for col, (key, name, emoji, pill) in zip(cols, net_cfgs):
    with col:
        st.markdown(f"""
        <div style="text-align:center;margin-bottom:8px;">
            <span class="network-pill {pill}">{emoji} {name}</span>
        </div>
        """, unsafe_allow_html=True)
        f = st.file_uploader(f"Upload {name}", type=['png','jpg','jpeg','webp'],
                             key=f"up_{key}", label_visibility="collapsed")
        if f:
            try:
                pil = Image.open(io.BytesIO(f.read()))
                st.session_state.imgs[key] = pil
            except Exception as e:
                st.error(str(e))
        if key in st.session_state.imgs:
            pil = st.session_state.imgs[key]
            st.image(pil, use_container_width=True)
            st.markdown(f'<p class="upload-ok">✓ {pil.width}×{pil.height}px</p>',
                        unsafe_allow_html=True)


# ═══════════════════════════════════════
# STEP 2 — Location
# ═══════════════════════════════════════
st.markdown("""
<div class="step-card">
    <div class="step-number">STEP 02</div>
    <div class="step-title">Set Map Location</div>
    <div style="color:#8A94A8;font-size:0.85rem;">
        The app needs the center coordinates and zoom from your nPerf screenshot
        to correctly place the flight polygon on the map.
    </div>
</div>
""", unsafe_allow_html=True)

# Current coord display
src_label = {
    'default': 'Using placeholder — update below',
    'ocr':     '✅ Set via OCR',
    'url_paste': '✅ Set via URL paste',
    'geocode': '✅ Set via place search',
    'manual':  '✅ Set manually',
}.get(st.session_state.src, st.session_state.src)

st.markdown(f"""
<div class="coord-display">
    {st.session_state.lat:.6f}°N &nbsp;&nbsp;&nbsp;
    {st.session_state.lng:.6f}°E &nbsp;&nbsp;&nbsp;
    zoom {st.session_state.zoom}
    <div class="coord-source">{src_label}</div>
</div>
""", unsafe_allow_html=True)

if st.session_state.src == 'default':
    st.markdown("""
    <div class="warn-box">
        ⚠️ <b>Placeholder coordinates active.</b>
        Set your actual location below before running analysis.
    </div>
    """, unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs([
    "🔗 Paste nPerf URL",
    "📍 Search Place",
    "🔍 OCR",
    "✏️ Manual Entry",
])

with t1:
    st.markdown("""
    <div class="info-box">
        <b>Easiest method.</b> Copy the full URL from your nPerf browser tab and paste here.
        Works without Tesseract.<br>
        Example: <code>...?ll=12.944&lg=75.787&zoom=16</code>
    </div>
    """, unsafe_allow_html=True)
    url_val = st.text_input(
        "nPerf URL",
        placeholder="https://www.nperf.com/en/map/IN/-/...?ll=12.944...&lg=75.787...&zoom=16",
        key="url_in",
    )
    if url_val:
        parsed = parse_coordinates_from_text(url_val)
        if parsed.get('latitude') and parsed.get('longitude'):
            st.session_state.lat  = parsed['latitude']
            st.session_state.lng  = parsed['longitude']
            st.session_state.zoom = parsed.get('zoom', st.session_state.zoom)
            st.session_state.src  = 'url_paste'
            st.success(f"✅ lat={parsed['latitude']},  lng={parsed['longitude']},  zoom={parsed.get('zoom','—')}")
        else:
            st.warning("Could not find ll= and lg= — copy the full URL including the ?ll=... part.")

with t2:
    st.markdown('<div class="info-box">Type a place name to look up coordinates. Requires internet.</div>',
                unsafe_allow_html=True)
    lc1, lc2 = st.columns([4,1], gap="small")
    place_val = lc1.text_input("Place name", placeholder="e.g. Hassan Karnataka", key="place_in")
    lc2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if lc2.button("Search", key="btn_geo"):
        if place_val:
            with st.spinner(f"Searching for '{place_val}'…"):
                r = geocode(place_val)
            if r:
                st.session_state.lat = r[0]; st.session_state.lng = r[1]
                st.session_state.src = 'geocode'
                st.success(f"✅ {r[2][:70]}  —  lat {r[0]:.5f}, lng {r[1]:.5f}")
            else:
                st.error("Place not found. Check spelling or internet connection.")

with t3:
    if not TESSERACT_AVAILABLE:
        st.markdown("""
        <div class="warn-box">
            ⚠️ <b>Tesseract not installed.</b>
            Download from github.com/UB-Mannheim/tesseract/wiki then restart the app.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">Reads the nPerf URL bar from your screenshot. Only works if the screenshot includes the browser address bar.</div>',
                    unsafe_allow_html=True)
        if st.button("Run OCR on uploads", key="btn_ocr"):
            if not st.session_state.imgs:
                st.warning("Upload at least one screenshot first.")
            else:
                with st.spinner("Scanning URL bar…"):
                    for k, pil in st.session_state.imgs.items():
                        m = extract_metadata_from_image(pil_to_cv2(pil))
                        if m.get('success'):
                            st.session_state.lat  = m['latitude']
                            st.session_state.lng  = m['longitude']
                            st.session_state.zoom = m.get('zoom', st.session_state.zoom)
                            st.session_state.src  = 'ocr'
                            st.success(f"✅ From {k.upper()}: lat={m['latitude']}, lng={m['longitude']}, zoom={m.get('zoom')}")
                        else:
                            st.warning(f"Could not read URL from {k.upper()}. Raw OCR: {m.get('ocr_text','')[:60]}")

with t4:
    st.markdown('<div class="info-box">Read the values from your nPerf URL bar and type them here.</div>',
                unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3, gap="medium")
    m_lat  = mc1.number_input("Latitude  (ll=)",  value=float(st.session_state.lat),  format="%.6f", key="m_lat")
    m_lng  = mc2.number_input("Longitude (lg=)",  value=float(st.session_state.lng),  format="%.6f", key="m_lng")
    m_zoom = mc3.number_input("Zoom (zoom=)", value=int(st.session_state.zoom), min_value=1, max_value=22, key="m_zoom")
    if st.button("Apply coordinates", key="btn_man"):
        st.session_state.lat = m_lat; st.session_state.lng = m_lng
        st.session_state.zoom = m_zoom; st.session_state.src = 'manual'
        st.success(f"✅ Set to lat={m_lat:.6f}, lng={m_lng:.6f}, zoom={m_zoom}")


# ═══════════════════════════════════════
# STEP 3 — Run
# ═══════════════════════════════════════
st.markdown("""
<div class="step-card">
    <div class="step-number">STEP 03</div>
    <div class="step-title">Run Coverage Analysis</div>
    <div style="color:#8A94A8;font-size:0.85rem;">
        Detects signal regions, fuses all networks, converts to GPS polygons,
        generates waypoint grid and interactive map.
    </div>
</div>
""", unsafe_allow_html=True)

if not st.session_state.imgs:
    st.markdown('<div class="warn-box">⚠️ Upload at least one screenshot in Step 1 first.</div>',
                unsafe_allow_html=True)
if st.session_state.src == 'default':
    st.markdown('<div class="warn-box">⚠️ Location is still the placeholder. Set it in Step 2 for correct polygon placement.</div>',
                unsafe_allow_html=True)

run = st.button("🚀 Analyze & Generate Flight Regions", use_container_width=True,
                disabled=not bool(st.session_state.imgs))

if run:
    clat = st.session_state.lat
    clng = st.session_state.lng
    czoom = st.session_state.zoom

    prog = st.progress(0, text="Loading images…")
    cv_imgs = {k: pil_to_cv2(v) for k,v in st.session_state.imgs.items()}

    prog.progress(15, text="Detecting signal colors…")
    try:
        fused = process_and_fuse_images(cv_imgs, threshold=threshold)
        st.session_state.fused = fused
    except Exception as e:
        st.error(f"Processing error: {e}"); st.stop()

    prog.progress(40, text="Building signal mask…")
    mask     = build_strong_signal_mask(fused.signal_score_map, threshold=threshold)
    contours = find_signal_contours(mask, min_area=min_area)
    fused.binary_mask = mask
    fused.contours    = contours

    prog.progress(55, text="Converting pixels → GPS…")
    ch, cw = (fused.map_crop.shape[:2] if fused.map_crop is not None
              else list(cv_imgs.values())[0].shape[:2])

    polygons = []
    for i, contour in enumerate(contours[:10]):
        simp = simplify_contour(contour, 0.01)
        geo  = pixels_to_geo_polygon(simp, clat, clng, czoom, cw, ch)
        if len(geo) >= 3:
            polygons.append({
                'coords': geo, 'label': f'Region {i+1}',
                'color': '#0066FF', 'fillColor': '#00BFFF',
                'pixel_area': float(cv2.contourArea(contour)),
            })
    st.session_state.polygons = polygons

    prog.progress(70, text="Generating waypoints…")
    wps = []
    if gen_wps and polygons:
        for poly in polygons[:5]:
            wps.extend(generate_grid_waypoints(poly['coords'], spacing_m=spacing))
        seen = set()
        wps = [wp for wp in wps if not (wp in seen or seen.add(wp))]
    st.session_state.waypoints = wps

    prog.progress(85, text="Building map…")
    try:
        fmap = create_flight_map(clat, clng, czoom, polygons, wps if gen_wps else None)
        html = render_map_html(fmap)
        st.session_state.map_html = html
        Path('flight_region_map.html').write_text(html, encoding='utf-8')
    except Exception as e:
        st.warning(f"Map error: {e}")

    prog.progress(95, text="Exporting data…")
    if polygons:
        st.session_state.csv     = export_to_csv(polygons)
        st.session_state.geojson = export_to_json(
            polygons, clat, clng, czoom,
            metadata={'networks': list(cv_imgs.keys()), 'threshold': threshold,
                      'generated_at': datetime.now().isoformat()})

    prog.progress(100, text="Done ✅")
    st.session_state.done = True

    if polygons:
        st.success(f"✅ Found **{len(polygons)} flight region(s)** with **{len(wps)} waypoints**. See results below ↓")
    else:
        st.warning(
            "No regions detected. Try:\n"
            "- Lower **Signal Threshold** to 0.20 in the sidebar\n"
            "- Reduce **Min Region Area** to 200\n"
            "- Check zoom level matches your nPerf URL\n"
            "- See CV Analysis tab to inspect detection"
        )


# ═══════════════════════════════════════
# STEP 4 — Results
# ═══════════════════════════════════════
if st.session_state.done and st.session_state.fused:

    st.markdown("""
    <div class="step-card">
        <div class="step-number">STEP 04</div>
        <div class="step-title">Results & Export</div>
    </div>
    """, unsafe_allow_html=True)

    fused    = st.session_state.fused
    polygons = st.session_state.polygons
    wps      = st.session_state.waypoints
    sm       = fused.signal_score_map
    pct      = round(100.0*np.sum(sm>=threshold)/sm.size, 1) if sm is not None else 0

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-value">{len(st.session_state.imgs)}</div>
            <div class="metric-label">Networks</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{len(polygons)}</div>
            <div class="metric-label">Flight Regions</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{pct}%</div>
            <div class="metric-label">Signal Coverage</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{len(wps)}</div>
            <div class="metric-label">Waypoints</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    tm, tcv, tex, tdb = st.tabs(["🗺️ Flight Map", "🔬 CV Analysis", "📦 Export", "🐛 Debug"])

    with tm:
        if st.session_state.map_html:
            st.components.v1.html(st.session_state.map_html, height=540)
            st.download_button("⬇️ Download flight_region_map.html",
                data=st.session_state.map_html.encode('utf-8'),
                file_name="flight_region_map.html", mime="text/html")
        else:
            st.info("Map not available.")

    with tcv:
        r1c1, r1c2 = st.columns(2, gap="medium")
        with r1c1:
            st.markdown("#### Original screenshot")
            st.image(list(st.session_state.imgs.values())[0], use_container_width=True)
        with r1c2:
            st.markdown("#### Fused signal score map")
            if fused.signal_score_map is not None:
                st.image(score_map_to_pil(fused.signal_score_map), use_container_width=True)
                st.caption("Dark = no signal  ·  Bright = strong signal")
        r2c1, r2c2 = st.columns(2, gap="medium")
        with r2c1:
            st.markdown("#### Binary mask")
            if fused.binary_mask is not None:
                st.image(cv2_to_pil(fused.binary_mask), use_container_width=True)
                st.caption(f"White = signal ≥ {threshold}")
        with r2c2:
            st.markdown("#### Detected contours")
            if fused.map_crop is not None and fused.contours:
                vis = fused.map_crop.copy()
                cv2.drawContours(vis, fused.contours, -1, (0,191,255), 3)
                for i,c in enumerate(fused.contours[:6]):
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        cv2.putText(vis, f"R{i+1}",
                            (int(M["m10"]/M["m00"])-14, int(M["m01"]/M["m00"])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)
                st.image(cv2_to_pil(vis), use_container_width=True)

    with tex:
        ec1, ec2 = st.columns(2, gap="large")
        with ec1:
            st.markdown("#### CSV — polygon vertices")
            if st.session_state.csv:
                lines = st.session_state.csv.splitlines()
                st.code('\n'.join(lines[:12]) + (f'\n… ({len(lines)} rows)' if len(lines)>12 else ''))
                st.download_button("⬇️ Download flight_regions.csv",
                    data=st.session_state.csv, file_name="flight_regions.csv",
                    mime="text/csv", use_container_width=True)
        with ec2:
            st.markdown("#### GeoJSON — flight regions")
            if st.session_state.geojson:
                st.json(json.loads(st.session_state.geojson), expanded=False)
                st.download_button("⬇️ Download flight_regions.geojson",
                    data=st.session_state.geojson, file_name="flight_regions.geojson",
                    mime="application/json", use_container_width=True)
        if wps:
            st.markdown(f"#### Waypoints — {len(wps)} points")
            wcsv = "id,latitude,longitude\n" + "\n".join(
                f"WP{i+1:04d},{la},{ln}" for i,(la,ln) in enumerate(wps))
            st.code('\n'.join(wcsv.splitlines()[:14]) + (f"\n… {len(wps)} total" if len(wps)>14 else ""))
            st.download_button(f"⬇️ Download waypoints.csv ({len(wps)} points)",
                data=wcsv, file_name="uav_waypoints.csv",
                mime="text/csv", use_container_width=True)

    with tdb:
        st.markdown("#### Pipeline parameters")
        st.json({
            "lat": st.session_state.lat, "lng": st.session_state.lng,
            "zoom": st.session_state.zoom, "source": st.session_state.src,
            "threshold": threshold, "min_area_px2": min_area,
            "spacing_m": spacing, "networks": list(st.session_state.imgs.keys()),
            "contours_found": len(fused.contours) if fused.contours else 0,
            "polygons": len(polygons), "waypoints": len(wps),
        })
        if sm is not None:
            st.markdown("#### Score map stats")
            st.json({
                "min": round(float(sm.min()),4), "max": round(float(sm.max()),4),
                "mean": round(float(sm.mean()),4),
                "pixels_above_threshold": int(np.sum(sm>=threshold)),
                "coverage_pct": round(float(np.sum(sm>=threshold)/sm.size*100),2),
            })

    st.markdown("---")
    if st.button("🔄 Reset & Start Over"):
        for k in list(st.session_state.keys()): del st.session_state[k]
        st.rerun()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:20px 0 8px;color:#3A4A5A;
            font-size:0.72rem;font-family:'Space Mono',monospace;
            border-top:1px solid #1E2A3A;margin-top:30px;">
    UAV Coverage Analyzer · Local · OpenCV + Folium · No data leaves your machine
</div>
""", unsafe_allow_html=True)
