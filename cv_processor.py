"""
cv_processor.py  —  Calibrated for real nPerf screenshots
==========================================================

Works with TWO types of nPerf screenshots:
  Type A — Full browser with URL bar (Chrome desktop)
  Type B — Full-screen app view (no URL bar, map fills screen)

Signal colors detected:
  PURPLE  H=128-158, S>=120, V>=100  score=1.0  (strongest)
  RED     H=0-8 / 170-180, S>=80, V>=100  score=0.5  (medium)
  ORANGE  H=8-30, S>=100, V>=120  score=0.35  (weak)

Key technique: IMAGE DIFFERENCING
When 3 network images are given, pixels that DIFFER between images
are boosted — this separates signal overlays from the satellite background
(which is identical in all 3 screenshots).
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# Signal color ranges — measured from real nPerf screenshots
SIGNAL_COLOR_PROFILES = {
    'purple_strong': {
        'lower': np.array([128, 120, 100]),
        'upper': np.array([160, 255, 255]),
        'score': 1.0,
        'description': 'Strong signal — purple',
    },
    'red_medium': {
        'lower': np.array([0, 80, 100]),
        'upper': np.array([8, 255, 255]),
        'score': 0.5,
        'description': 'Medium signal — red',
    },
    'red_wrap': {
        'lower': np.array([170, 80, 100]),
        'upper': np.array([180, 255, 255]),
        'score': 0.5,
        'description': 'Medium signal — red wrap',
    },
    'orange_weak': {
        # High saturation (>=100) separates signal orange from satellite map brown
        'lower': np.array([8, 100, 120]),
        'upper': np.array([30, 255, 255]),
        'score': 0.35,
        'description': 'Weak signal — orange',
    },
    'yellow_poor': {
        'lower': np.array([25, 80, 100]),
        'upper': np.array([40, 255, 255]),
        'score': 0.2,
        'description': 'Poor signal — yellow',
    },
}

STRONG_SIGNAL_THRESHOLD = 0.3   # lowered: orange/red areas are valid UAV zones too
MIN_CONTOUR_AREA = 500


@dataclass
class ProcessingResult:
    original: np.ndarray = field(repr=False)
    map_crop: Optional[np.ndarray] = field(default=None, repr=False)
    signal_score_map: Optional[np.ndarray] = field(default=None, repr=False)
    binary_mask: Optional[np.ndarray] = field(default=None, repr=False)
    contours: list = field(default_factory=list)
    crop_offsets: tuple = field(default=(0, 0))
    crop_shape: tuple = field(default=(0, 0))
    debug_images: dict = field(default_factory=dict, repr=False)
    error: Optional[str] = None


def isolate_map_region(image: np.ndarray) -> tuple:
    """
    Remove browser chrome from screenshot.
    For full-screen nPerf app screenshots the map already fills the frame —
    variance detection handles both cases automatically.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    row_var = np.var(gray, axis=1)
    col_var = np.var(gray, axis=0)

    VAR_THRESH = 60
    irows = np.where(row_var > VAR_THRESH)[0]
    icols = np.where(col_var > VAR_THRESH)[0]

    if len(irows) > 50 and len(icols) > 50:
        y1, y2 = int(irows[0]), int(irows[-1]) + 1
        x1, x2 = int(icols[0]), int(icols[-1]) + 1
    else:
        y1, y2, x1, x2 = 0, h, 0, w

    y1, y2 = max(0, y1), min(h, y2)
    x1, x2 = max(0, x1), min(w, x2)

    if (y2 - y1) < 200 or (x2 - x1) < 200:
        y1, y2, x1, x2 = 0, h, 0, w

    return image[y1:y2, x1:x2], x1, y1


def detect_signal_colors(image_bgr: np.ndarray,
                          reference_images: list = None) -> np.ndarray:
    """
    Detect signal overlay colors using HSV ranges.

    When reference_images are provided (other network screenshots of same area),
    image differencing boosts confidence on pixels that actually changed —
    separating signal overlays from the satellite map background.

    This is critical for full-screen screenshots where the orange satellite
    terrain background overlaps with the orange weak-signal color range.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, w = image_bgr.shape[:2]
    score_map = np.zeros((h, w), dtype=np.float32)

    # Step 1: HSV color detection
    for name, profile in SIGNAL_COLOR_PROFILES.items():
        mask = cv2.inRange(hsv, profile['lower'], profile['upper'])
        score_map = np.where(mask > 0,
                             np.maximum(score_map, profile['score']),
                             score_map)

    # Step 2: Image differencing boost
    # Pixels that differ from other-network screenshots = definitely signal, not background
    if reference_images:
        ref_resized = []
        for ref in reference_images:
            if ref.shape != image_bgr.shape:
                ref = cv2.resize(ref, (w, h))
            ref_resized.append(ref)

        # Max difference across all reference images, across all channels
        diff_maps = [cv2.absdiff(image_bgr, r).max(axis=2).astype(float)
                     for r in ref_resized]
        diff_max = np.max(diff_maps, axis=0)

        # Pixels with large difference AND already detected as signal → boost score
        boost_mask = (diff_max > 20) & (score_map > 0)
        score_map = np.where(boost_mask,
                             np.minimum(1.0, score_map + 0.15),
                             score_map)

        # Pixels with large difference but NOT detected by HSV → likely signal we missed
        # (edge cases: semi-transparent overlays, mixed colors)
        missed_signal = (diff_max > 35) & (score_map == 0)
        score_map = np.where(missed_signal, 0.25, score_map)

    return score_map


def build_debug_color_vis(score_map: np.ndarray) -> np.ndarray:
    vis = np.zeros((*score_map.shape, 3), dtype=np.uint8)
    vis[score_map >= 0.9] = (220, 30, 220)
    vis[(score_map >= 0.5) & (score_map < 0.9)] = (30, 30, 220)
    vis[(score_map >= 0.3) & (score_map < 0.5)] = (20, 130, 255)
    vis[(score_map > 0.0) & (score_map < 0.3)] = (50, 200, 255)
    return vis


def fuse_networks(score_maps: list) -> np.ndarray:
    """Fuse multiple network score maps: fused[y,x] = max(all networks)"""
    if not score_maps:
        raise ValueError("No score maps to fuse.")
    ref = score_maps[0].shape
    aligned = [cv2.resize(s, (ref[1], ref[0])).astype(np.float32)
               if s.shape != ref else s.astype(np.float32)
               for s in score_maps]
    return np.max(np.stack(aligned, axis=0), axis=0)


def build_strong_signal_mask(score_map: np.ndarray,
                              threshold: float = STRONG_SIGNAL_THRESHOLD) -> np.ndarray:
    """Threshold score map → binary mask → morphological cleanup."""
    binary = (score_map >= threshold).astype(np.uint8) * 255
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    return binary


def find_signal_contours(binary_mask: np.ndarray,
                          min_area: int = MIN_CONTOUR_AREA) -> list:
    """Find contours of signal regions, filter by minimum area, sort largest first."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = [c for c in contours if cv2.contourArea(c) >= min_area]
    filtered.sort(key=cv2.contourArea, reverse=True)
    return filtered


def simplify_contour(contour: np.ndarray, epsilon_factor: float = 0.01) -> np.ndarray:
    perimeter = cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, epsilon_factor * perimeter, True)


def process_single_image(image_bgr: np.ndarray,
                          network_name: str = 'unknown',
                          reference_images: list = None) -> ProcessingResult:
    """Run full pipeline on one image: crop → detect → mask → contours."""
    result = ProcessingResult(original=image_bgr)

    cropped, x_off, y_off = isolate_map_region(image_bgr)
    result.map_crop = cropped
    result.crop_offsets = (x_off, y_off)
    result.crop_shape = cropped.shape[:2]

    # Resize references to match crop if needed
    refs_cropped = None
    if reference_images:
        refs_cropped = []
        for ref in reference_images:
            ref_crop, _, _ = isolate_map_region(ref)
            if ref_crop.shape != cropped.shape:
                ref_crop = cv2.resize(ref_crop, (cropped.shape[1], cropped.shape[0]))
            refs_cropped.append(ref_crop)

    score_map = detect_signal_colors(cropped, refs_cropped)
    result.signal_score_map = score_map
    result.debug_images['score_vis'] = build_debug_color_vis(score_map)

    mask = build_strong_signal_mask(score_map)
    result.binary_mask = mask
    result.contours = find_signal_contours(mask)

    return result


def process_and_fuse_images(images: dict,
                             threshold: float = STRONG_SIGNAL_THRESHOLD) -> ProcessingResult:
    """
    Process all network images and fuse into one result.

    Uses image differencing: each network's image is compared against
    the others to isolate signal overlays from satellite background.

    Parameters
    ----------
    images    : dict  {network_name: bgr_ndarray}
    threshold : float  score cutoff (default 0.3 works for orange/red/purple)
    """
    if not images:
        raise ValueError("No images provided.")

    image_list = list(images.values())
    name_list  = list(images.keys())
    per_network = {}
    score_maps  = []
    reference_image = image_list[0]

    for i, (name, img) in enumerate(images.items()):
        # Other networks = references for differencing
        other_imgs = [image_list[j] for j in range(len(image_list)) if j != i]
        res = process_single_image(img, network_name=name, reference_images=other_imgs)
        per_network[name] = res
        if res.signal_score_map is not None:
            score_maps.append(res.signal_score_map)

    if not score_maps:
        r = ProcessingResult(original=reference_image)
        r.error = "No signal score maps generated."
        return r

    fused_score = fuse_networks(score_maps)
    first = list(per_network.values())[0]

    result = ProcessingResult(original=reference_image)
    result.map_crop = first.map_crop
    result.crop_offsets = first.crop_offsets
    result.crop_shape = first.crop_shape
    result.signal_score_map = fused_score
    result.debug_images['score_vis'] = build_debug_color_vis(fused_score)
    result.debug_images['per_network'] = {
        n: r.debug_images.get('score_vis') for n, r in per_network.items()
    }

    mask = build_strong_signal_mask(fused_score, threshold=threshold)
    result.binary_mask = mask
    result.contours = find_signal_contours(mask)

    return result
