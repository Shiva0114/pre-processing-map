"""
generate_demo.py
----------------
Generates synthetic coverage map screenshots for testing the UAV analyzer
without needing real nPerf screenshots.

Run: python generate_demo.py
This creates demo_airtel.png, demo_jio.png, demo_vi.png
"""

import cv2
import numpy as np
from pathlib import Path


def hsv_to_bgr(h, s, v):
    """Convert a single HSV value to BGR for OpenCV drawing."""
    hsv_pixel = np.array([[[h, s, v]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
    return tuple(int(x) for x in bgr)


def create_demo_map(
        filename: str,
        width: int = 800,
        height: int = 600,
        coverage_regions: list = None,
        network_name: str = "Demo"
) -> np.ndarray:
    """
    Create a synthetic coverage map image with colored signal regions,
    a simulated browser UI chrome strip, and a fake URL bar with coordinates.
    """
    # --- Background: light map-like grey ---
    img = np.full((height, width, 3), (230, 230, 225), dtype=np.uint8)

    # --- Draw fake street grid ---
    for x in range(0, width, 60):
        cv2.line(img, (x, 80), (x, height), (200, 200, 195), 1)
    for y in range(80, height, 50):
        cv2.line(img, (0, y), (width, y), (200, 200, 195), 1)

    # --- Draw signal coverage blobs ---
    if coverage_regions:
        overlay = img.copy()
        for region in coverage_regions:
            center = region['center']
            axes = region['axes']
            angle = region.get('angle', 0)
            h, s, v = region['hsv']
            color = hsv_to_bgr(h, s, v)
            cv2.ellipse(overlay, center, axes, angle, 0, 360, color, -1)
        # Blend with transparency
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    # --- Browser chrome strip at top ---
    cv2.rectangle(img, (0, 0), (width, 75), (245, 245, 245), -1)
    cv2.line(img, (0, 75), (width, 75), (210, 210, 210), 2)

    # Fake address bar
    cv2.rectangle(img, (80, 15), (width - 20, 55), (255, 255, 255), -1)
    cv2.rectangle(img, (80, 15), (width - 20, 55), (200, 200, 200), 1)

    # URL text with coordinates (this is what OCR will read)
    fake_url = "nperf.com/map/?ll=28.613939&lg=77.209023&zoom=13"
    cv2.putText(img, fake_url, (95, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)

    # Network label
    cv2.putText(img, f"{network_name} Coverage", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

    # --- Legend box ---
    legend_x, legend_y = width - 155, height - 120
    cv2.rectangle(img, (legend_x - 5, legend_y - 5),
                  (width - 5, height - 5), (255, 255, 255), -1)
    cv2.rectangle(img, (legend_x - 5, legend_y - 5),
                  (width - 5, height - 5), (180, 180, 180), 1)

    legend_items = [
        ("Strong", (140, 200, 200)),   # Purple-ish in HSV
        ("Good",   (100, 200, 200)),   # Blue
        ("Medium", (60,  200, 180)),   # Green
        ("Weak",   (15,  220, 200)),   # Orange
        ("Poor",   (0,   220, 180)),   # Red
    ]
    cv2.putText(img, "Signal:", (legend_x, legend_y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
    for i, (label, (lh, ls, lv)) in enumerate(legend_items):
        color = hsv_to_bgr(lh, ls, lv)
        y_pos = legend_y + 26 + i * 18
        cv2.rectangle(img, (legend_x, y_pos), (legend_x + 14, y_pos + 12), color, -1)
        cv2.putText(img, label, (legend_x + 18, y_pos + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1)

    cv2.imwrite(filename, img)
    print(f"✓ Saved {filename}")
    return img


def main():
    output_dir = Path(".")

    # ── Airtel Coverage Map (strong signal in center-right, orange elsewhere)
    airtel_regions = [
        {'center': (480, 320), 'axes': (120, 90), 'angle': 20,
         'hsv': (130, 180, 180)},   # Purple - strong
        {'center': (400, 280), 'axes': (80, 60),  'angle': 0,
         'hsv': (100, 160, 180)},   # Blue - good
        {'center': (300, 380), 'axes': (60, 45),  'angle': 30,
         'hsv': (60, 150, 170)},    # Green - medium
        {'center': (550, 420), 'axes': (90, 70),  'angle': -15,
         'hsv': (15, 180, 200)},    # Orange - weak
        {'center': (200, 250), 'axes': (50, 40),  'angle': 0,
         'hsv': (0, 200, 180)},     # Red - poor
    ]
    create_demo_map(
        str(output_dir / "demo_airtel.png"),
        coverage_regions=airtel_regions,
        network_name="Airtel"
    )

    # ── Jio Coverage Map (stronger in upper area)
    jio_regions = [
        {'center': (350, 250), 'axes': (140, 100), 'angle': -10,
         'hsv': (130, 190, 185)},   # Purple - strong
        {'center': (500, 200), 'axes': (100, 75),  'angle': 15,
         'hsv': (125, 170, 175)},   # Purple-ish - strong
        {'center': (250, 350), 'axes': (80, 60),   'angle': 0,
         'hsv': (60, 140, 165)},    # Green
        {'center': (600, 380), 'axes': (70, 55),   'angle': 25,
         'hsv': (20, 200, 190)},    # Orange
    ]
    create_demo_map(
        str(output_dir / "demo_jio.png"),
        coverage_regions=jio_regions,
        network_name="Jio"
    )

    # ── Vi (Vodafone-Idea) Coverage Map (stronger in left area)
    vi_regions = [
        {'center': (280, 300), 'axes': (130, 95), 'angle': 5,
         'hsv': (135, 185, 182)},   # Purple - strong
        {'center': (430, 350), 'axes': (90, 70),  'angle': -20,
         'hsv': (100, 155, 175)},   # Blue - good
        {'center': (180, 420), 'axes': (70, 55),  'angle': 10,
         'hsv': (60, 145, 168)},    # Green
        {'center': (580, 280), 'axes': (80, 60),  'angle': 0,
         'hsv': (10, 210, 195)},    # Orange - weak
    ]
    create_demo_map(
        str(output_dir / "demo_vi.png"),
        coverage_regions=vi_regions,
        network_name="Vi"
    )

    print("\n✅ Demo images created:")
    print("   demo_airtel.png  — Airtel coverage map")
    print("   demo_jio.png     — Jio coverage map")
    print("   demo_vi.png      — Vi coverage map")
    print("\nUpload these in the app to test the analyzer.")


if __name__ == '__main__':
    main()
