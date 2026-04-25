"""
geo_mapper.py
-------------
Converts pixel coordinates → geographic coordinates using Web Mercator,
generates flight region polygons, creates Folium map visualizations,
and exports waypoints to CSV/JSON.
"""

import math
import json
import csv
import io
import numpy as np
from typing import Optional
import folium
from folium import plugins


# ── Web Mercator Conversion ─────────────────────────────────────────────────

TILE_SIZE = 256  # Standard Web Mercator tile size in pixels


def lat_lng_to_pixel(lat: float, lng: float, zoom: int) -> tuple[float, float]:
    """
    Convert geographic coordinates to pixel coordinates in Web Mercator
    at a given zoom level (origin = top-left of the world tile).
    """
    scale = TILE_SIZE * (2 ** zoom)

    # Longitude to x
    px = (lng + 180.0) / 360.0 * scale

    # Latitude to y (Mercator projection)
    sin_lat = math.sin(math.radians(lat))
    sin_lat = max(-0.9999, min(0.9999, sin_lat))  # Clamp to avoid ±∞
    py = (0.5 - math.log((1 + sin_lat) / (1 - sin_lat)) / (4 * math.pi)) * scale

    return px, py


def pixel_to_lat_lng(px: float, py: float, zoom: int) -> tuple[float, float]:
    """
    Convert pixel coordinates (Web Mercator) back to lat/lng.
    """
    scale = TILE_SIZE * (2 ** zoom)

    lng = px / scale * 360.0 - 180.0

    n = math.pi - 2 * math.pi * py / scale
    lat = math.degrees(math.atan(math.sinh(n)))

    return round(lat, 6), round(lng, 6)


def pixels_to_geo_polygon(contour_pixels: np.ndarray,
                            center_lat: float,
                            center_lng: float,
                            zoom: int,
                            image_width: int,
                            image_height: int) -> list[tuple[float, float]]:
    """
    Convert a contour (pixel coordinates relative to cropped image)
    to a list of (lat, lng) tuples.

    Parameters
    ----------
    contour_pixels  : Nx1x2 array of (x, y) pixel coords from cv2
    center_lat/lng  : geographic center of the map image
    zoom            : tile zoom level
    image_width/height : dimensions of the cropped map region
    """
    # Center pixel in Web Mercator space
    cx_world, cy_world = lat_lng_to_pixel(center_lat, center_lng, zoom)

    # Offset from world-pixel to image-pixel
    img_cx = image_width / 2.0
    img_cy = image_height / 2.0

    coords = []
    for point in contour_pixels:
        px_img, py_img = point[0]  # OpenCV format: [[x, y]]

        # Convert image pixel → world pixel
        px_world = cx_world + (px_img - img_cx)
        py_world = cy_world + (py_img - img_cy)

        lat, lng = pixel_to_lat_lng(px_world, py_world, zoom)
        coords.append((lat, lng))

    # Close the polygon
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])

    return coords


# ── Polygon simplification ───────────────────────────────────────────────────

def simplify_geo_polygon(coords: list[tuple[float, float]],
                          tolerance: float = 0.0001) -> list[tuple[float, float]]:
    """
    Ramer-Douglas-Peucker simplification on geographic coords.
    tolerance in degrees (~10m at mid-latitudes with 0.0001).
    """
    if len(coords) < 3:
        return coords

    def rdp(points, eps):
        if len(points) < 3:
            return points
        start, end = np.array(points[0]), np.array(points[-1])
        line_vec = end - start
        line_len = np.linalg.norm(line_vec)
        if line_len == 0:
            return [points[0], points[-1]]
        line_unit = line_vec / line_len
        pts = np.array(points[1:-1])
        vecs = pts - start
        dists = np.abs(np.cross(line_unit, vecs))
        max_idx = np.argmax(dists)
        if dists[max_idx] > eps:
            left = rdp(points[:max_idx + 2], eps)
            right = rdp(points[max_idx + 1:], eps)
            return left[:-1] + right
        return [points[0], points[-1]]

    simplified = rdp(coords, tolerance)
    return simplified


# ── Folium Map Visualization ─────────────────────────────────────────────────

# Color palette for different networks
NETWORK_COLORS = {
    'airtel': '#FF0000',   # Red
    'jio':    '#0044CC',   # Blue
    'vi':     '#9900CC',   # Violet
    'fused':  '#00AA44',   # Green
    'default': '#FF6600',  # Orange
}

FLIGHT_POLYGON_STYLE = {
    'fillColor': '#00BFFF',
    'color': '#0066FF',
    'weight': 3,
    'fillOpacity': 0.35,
    'opacity': 0.9,
}


def create_flight_map(center_lat: float,
                       center_lng: float,
                       zoom: int,
                       polygons: list[dict],
                       waypoints: Optional[list[tuple[float, float]]] = None) -> folium.Map:
    """
    Build an interactive Folium map with flight region polygons.

    Parameters
    ----------
    center_lat/lng : map center
    zoom           : initial zoom level
    polygons       : list of {'coords': [(lat,lng),...], 'label': str, 'color': str}
    waypoints      : optional list of (lat, lng) waypoints

    Returns
    -------
    folium.Map object
    """
    fmap = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=zoom,
        tiles='OpenStreetMap',
        width='100%',
        height='100%',
    )

    # Add satellite tile layer option
    folium.TileLayer(
        tiles='https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
        attr='Google Satellite',
        name='Satellite',
        overlay=False,
        control=True,
    ).add_to(fmap)

    folium.TileLayer('OpenStreetMap', name='Street Map').add_to(fmap)

    # ── Add center marker ────────────────────────────────────────────
    folium.Marker(
        location=[center_lat, center_lng],
        popup=folium.Popup(
            f"<b>Map Center</b><br>Lat: {center_lat:.6f}<br>Lng: {center_lng:.6f}",
            max_width=200
        ),
        tooltip="Map Center",
        icon=folium.Icon(color='red', icon='crosshairs', prefix='fa'),
    ).add_to(fmap)

    # ── Add flight region polygons ───────────────────────────────────
    polygon_group = folium.FeatureGroup(name='Flight Regions')

    for i, poly_data in enumerate(polygons):
        coords = poly_data.get('coords', [])
        label = poly_data.get('label', f'Region {i + 1}')
        color = poly_data.get('color', FLIGHT_POLYGON_STYLE['color'])

        if len(coords) < 3:
            continue

        # Area calculation (rough, in km²)
        area_km2 = _estimate_polygon_area_km2(coords)

        style = {
            'fillColor': poly_data.get('fillColor', FLIGHT_POLYGON_STYLE['fillColor']),
            'color': color,
            'weight': FLIGHT_POLYGON_STYLE['weight'],
            'fillOpacity': FLIGHT_POLYGON_STYLE['fillOpacity'],
            'opacity': FLIGHT_POLYGON_STYLE['opacity'],
        }

        popup_html = f"""
        <div style="font-family: Arial, sans-serif; min-width: 180px;">
            <h4 style="margin:0 0 6px; color:{color}">✈ {label}</h4>
            <table style="width:100%; font-size:12px;">
                <tr><td><b>Vertices</b></td><td>{len(coords)}</td></tr>
                <tr><td><b>Est. Area</b></td><td>{area_km2:.3f} km²</td></tr>
                <tr><td><b>Center</b></td>
                    <td>{np.mean([c[0] for c in coords]):.4f},
                        {np.mean([c[1] for c in coords]):.4f}</td></tr>
            </table>
        </div>
        """

        folium.Polygon(
            locations=coords,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"✈ {label} ({area_km2:.3f} km²)",
            **style,
        ).add_to(polygon_group)

        # Add region label at centroid
        centroid_lat = np.mean([c[0] for c in coords])
        centroid_lng = np.mean([c[1] for c in coords])
        folium.Marker(
            location=[centroid_lat, centroid_lng],
            icon=folium.DivIcon(
                html=f'<div style="font-size:11px; font-weight:bold; '
                     f'color:{color}; text-shadow: 1px 1px 2px white; '
                     f'white-space:nowrap;">✈ {label}</div>',
                icon_size=(120, 20),
                icon_anchor=(60, 10),
            )
        ).add_to(polygon_group)

    polygon_group.add_to(fmap)

    # ── Optional waypoints ──────────────────────────────────────────
    if waypoints:
        wp_group = folium.FeatureGroup(name='Waypoints')
        for idx, (wp_lat, wp_lng) in enumerate(waypoints):
            folium.CircleMarker(
                location=[wp_lat, wp_lng],
                radius=6,
                color='#FF6600',
                fill=True,
                fill_color='#FFaa00',
                fill_opacity=0.8,
                popup=f"WP {idx + 1}: {wp_lat:.6f}, {wp_lng:.6f}",
                tooltip=f"Waypoint {idx + 1}",
            ).add_to(wp_group)

        # Connect waypoints with a line
        if len(waypoints) > 1:
            folium.PolyLine(
                locations=waypoints,
                color='#FF6600',
                weight=2,
                dash_array='8 4',
                opacity=0.7,
                tooltip='UAV Flight Path',
            ).add_to(wp_group)

        wp_group.add_to(fmap)

    # ── Map info panel ──────────────────────────────────────────────
    info_html = f"""
    <div style="position: fixed; top: 10px; right: 10px; z-index: 1000;
                background: rgba(255,255,255,0.92); padding: 12px 16px;
                border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.2);
                font-family: Arial, sans-serif; font-size: 12px; min-width: 200px;">
        <b style="font-size:14px;">🛸 UAV Coverage Analysis</b><br>
        <hr style="margin:6px 0; border-color:#eee;">
        <b>Center:</b> {center_lat:.4f}°, {center_lng:.4f}°<br>
        <b>Zoom:</b> {zoom}<br>
        <b>Flight Regions:</b> {len(polygons)}<br>
        <small style="color:#888;">Generated by UAV Coverage Tool</small>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(info_html))

    # Layer control
    folium.LayerControl(collapsed=False).add_to(fmap)

    # Fit bounds to polygons if any
    if polygons:
        all_coords = []
        for p in polygons:
            all_coords.extend(p.get('coords', []))
        if all_coords:
            lats = [c[0] for c in all_coords]
            lngs = [c[1] for c in all_coords]
            fmap.fit_bounds([[min(lats), min(lngs)], [max(lats), max(lngs)]])

    return fmap


def _estimate_polygon_area_km2(coords: list[tuple[float, float]]) -> float:
    """Rough area estimation using the shoelace formula in degrees, converted to km²."""
    if len(coords) < 3:
        return 0.0
    lats = [c[0] for c in coords]
    lngs = [c[1] for c in coords]
    # Shoelace
    n = len(lats)
    area_deg2 = 0.0
    for i in range(n):
        j = (i + 1) % n
        area_deg2 += lats[i] * lngs[j]
        area_deg2 -= lats[j] * lngs[i]
    area_deg2 = abs(area_deg2) / 2.0
    # 1 degree lat ≈ 111 km, 1 degree lng ≈ 111 * cos(lat) km
    avg_lat = np.mean(lats)
    km2 = area_deg2 * 111.0 * 111.0 * math.cos(math.radians(avg_lat))
    return km2


# ── Export Functions ─────────────────────────────────────────────────────────

def export_to_csv(polygons: list[dict]) -> str:
    """Export polygon coordinates to CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['region_id', 'region_label', 'vertex_index', 'latitude', 'longitude'])
    for region_id, poly in enumerate(polygons):
        label = poly.get('label', f'Region {region_id + 1}')
        for vertex_idx, (lat, lng) in enumerate(poly.get('coords', [])):
            writer.writerow([region_id + 1, label, vertex_idx, lat, lng])
    return output.getvalue()


def export_to_json(polygons: list[dict],
                    center_lat: float,
                    center_lng: float,
                    zoom: int,
                    metadata: Optional[dict] = None) -> str:
    """Export polygon coordinates to GeoJSON-compatible JSON string."""
    features = []
    for i, poly in enumerate(polygons):
        coords = poly.get('coords', [])
        # GeoJSON requires [lng, lat] order and closed ring
        geo_coords = [[lng, lat] for lat, lng in coords]
        if geo_coords and geo_coords[0] != geo_coords[-1]:
            geo_coords.append(geo_coords[0])

        area_km2 = _estimate_polygon_area_km2(coords)
        features.append({
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [geo_coords],
            },
            'properties': {
                'id': i + 1,
                'label': poly.get('label', f'Region {i + 1}'),
                'area_km2': round(area_km2, 4),
                'vertex_count': len(coords),
            }
        })

    geojson = {
        'type': 'FeatureCollection',
        'metadata': {
            'center_lat': center_lat,
            'center_lng': center_lng,
            'zoom': zoom,
            'total_regions': len(polygons),
            **(metadata or {}),
        },
        'features': features,
    }
    return json.dumps(geojson, indent=2)


def generate_grid_waypoints(polygon_coords: list[tuple[float, float]],
                              spacing_m: float = 50.0) -> list[tuple[float, float]]:
    """
    Generate a lawn-mower grid of waypoints inside the polygon.
    spacing_m: distance between scan lines in meters.
    """
    if len(polygon_coords) < 3:
        return []

    lats = [c[0] for c in polygon_coords]
    lngs = [c[1] for c in polygon_coords]

    min_lat, max_lat = min(lats), max(lats)
    min_lng, max_lng = min(lngs), max(lngs)
    avg_lat = (min_lat + max_lat) / 2.0

    # Convert spacing to degrees
    lat_step = spacing_m / 111000.0
    lng_step = spacing_m / (111000.0 * math.cos(math.radians(avg_lat)))

    waypoints = []
    current_lat = min_lat
    row = 0
    MAX_ROWS = 5000  # safety limit

    while current_lat <= max_lat and row < MAX_ROWS:
        if row % 2 == 0:
            lng_range = np.arange(min_lng, max_lng + lng_step, lng_step)
        else:
            lng_range = np.arange(max_lng, min_lng - lng_step, -lng_step)

        for lng in lng_range:
            if _point_in_polygon(current_lat, float(lng), polygon_coords):
                waypoints.append((round(current_lat, 6), round(float(lng), 6)))

        current_lat += lat_step
        row += 1

    return waypoints


def _point_in_polygon(lat: float, lng: float,
                       polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][1], polygon[i][0]
        xj, yj = polygon[j][1], polygon[j][0]
        if ((yi > lat) != (yj > lat)) and (lng < (xj - xi) * (lat - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside
