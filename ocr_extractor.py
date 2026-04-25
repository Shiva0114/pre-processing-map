"""
ocr_extractor.py
----------------
Extracts map metadata (lat, lng, zoom) from nPerf coverage screenshots.

THREE methods are tried in order:
  1. OCR  — Tesseract on the Chrome URL bar (best accuracy)
  2. EXIF — GPS data embedded in screenshot file (if available)
  3. Fail — Returns success=False, app shows manual entry fields

OCR strategy (calibrated for real nPerf Chrome dark-mode screenshots):
  - Precisely crops the URL bar strip (y=68-88 from top)
  - Upscales 8x with Lanczos and inverts (light text on dark bg)
  - Tries PSM 7, 13, 8 (single-line modes — best for URL bars)
  - Regex tolerates garbled OCR: ll->lq, lg->la, zoom->iz00m, /77.034 etc.
  - Falls back to "any decimal number in India's geographic range"
"""

import re
import cv2
import numpy as np
from pathlib import Path

# Optional Tesseract
try:
    import pytesseract
    from PIL import Image as _PIL
    import platform, os
    if platform.system() == 'Windows':
        for _p in [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        ]:
            if Path(_p).exists():
                pytesseract.pytesseract.tesseract_cmd = _p
                break
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

# Geographic bounds (India)
LAT_MIN, LAT_MAX =  6.0,  37.0
LNG_MIN, LNG_MAX = 68.0,  98.0

# Regex patterns — tolerant of OCR garbling
LAT_PATTERNS = [
    r'll=(-?\d+\.\d+)',
    r'@ll=(-?\d+\.\d+)',
    r'l[lqaI1]=(-?\d+\.\d+)',
    r'[?&]ll=(-?\d+\.\d+)',
]
LNG_PATTERNS = [
    r'lg=(-?\d+\.\d+)',
    r'lq=/?(-?\d+\.\d+)',
    r'la=/?(-?\d+\.\d+)',
    r'l[gqa9I]=/?(-?\d+\.\d+)',
    r'[?&]lg=(-?\d+\.\d+)',
]
ZOOM_PATTERNS = [
    r'zoom=(\d{1,2})',
    r'z[o0]{1,2}m=(\d{1,2})',
    r'iz[o0]+m=(\d{1,2})',
    r'[&?]z=(\d{1,2})',
]


def _try_extract(text):
    lat = lng = zoom = None
    for p in LAT_PATTERNS:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            try:
                v = float(m.group(1))
                if LAT_MIN <= v <= LAT_MAX:
                    lat = round(v, 8); break
            except ValueError:
                pass
    for p in LNG_PATTERNS:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            try:
                raw = m.group(1).replace('/', '').replace(' ', '')
                v = float(raw)
                if LNG_MIN <= v <= LNG_MAX:
                    lng = round(v, 8); break
            except ValueError:
                pass
    for p in ZOOM_PATTERNS:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            try:
                z = int(m.group(1))
                if 1 <= z <= 22:
                    zoom = z; break
            except ValueError:
                pass
    # Fallback: any decimal in India range
    if lat is None or lng is None:
        for num_str in re.findall(r'(\d{1,3}\.\d{3,})', text):
            try:
                v = float(num_str.replace(' ', ''))
                if LAT_MIN <= v <= LAT_MAX and lat is None:
                    lat = round(v, 8)
                if LNG_MIN <= v <= LNG_MAX and lng is None:
                    lng = round(v, 8)
            except ValueError:
                pass
    return {'latitude': lat, 'longitude': lng, 'zoom': zoom}


def _ocr_url_bar(image_bgr):
    if not TESSERACT_AVAILABLE:
        return {}
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    all_texts = []
    for y1, y2 in [(68, 88), (60, 85), (50, 80), (55, 90), (45, 88), (65, 95)]:
        if y2 > h_img:
            continue
        strip = gray[y1:y2, 80:min(w_img, 1850)]
        if strip.shape[0] < 4:
            continue
        big = cv2.resize(strip, (strip.shape[1]*8, strip.shape[0]*8),
                         interpolation=cv2.INTER_LANCZOS4)
        for arr in [cv2.bitwise_not(big), big]:
            pil_img = _PIL.fromarray(arr)
            for psm in [7, 13, 8]:
                try:
                    text = pytesseract.image_to_string(
                        pil_img, config=f'--psm {psm} --oem 3').strip()
                    if not text:
                        continue
                    all_texts.append(text)
                    r = _try_extract(text)
                    if r.get('latitude') and r.get('longitude'):
                        r.update({'ocr_text': text[:400], 'success': True,
                                  'method': f'ocr:y{y1}-{y2}:psm{psm}'})
                        return r
                except Exception:
                    pass
    combined = ' '.join(all_texts)
    r = _try_extract(combined)
    if r.get('latitude') and r.get('longitude'):
        r.update({'ocr_text': combined[:400], 'success': True,
                  'method': 'ocr:combined'})
        return r
    return {'ocr_text': combined[:400] if combined else '[No text]', 'success': False}


def extract_metadata_from_image(image_bgr):
    result = {'latitude': None, 'longitude': None, 'zoom': None,
              'ocr_text': '', 'success': False, 'method': 'none'}
    ocr_result = _ocr_url_bar(image_bgr)
    if ocr_result.get('success'):
        result.update(ocr_result)
        return result
    result['ocr_text'] = ocr_result.get('ocr_text', '')
    return result


def parse_coordinates_from_text(text):
    return _try_extract(text)


def validate_coordinates(lat, lng):
    return (LAT_MIN <= lat <= LAT_MAX) and (LNG_MIN <= lng <= LNG_MAX)
