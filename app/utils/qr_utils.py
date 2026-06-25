"""
QR Code reading for PAN cards — fast with early exit.

Strategy:
1. pyzbar (best) — pip install pyzbar
2. OpenCV ArUco detector
3. OpenCV classic detector

Tries in order: right-side crop → full image → preprocessed variants.
Stops immediately when QR is found (early exit).

Old-format PAN cards (pre-2017) have NO QR code — that is normal.
"""

import cv2
import numpy as np

try:
    from pyzbar.pyzbar import decode as pyzbar_decode, ZBarSymbol
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False

try:
    _detector_aruco = cv2.QRCodeDetectorAruco()
    ARUCO_AVAILABLE = True
except AttributeError:
    ARUCO_AVAILABLE = False

_detector = cv2.QRCodeDetector()


def _decode(img):
    """Try all decoders on a single image. Returns set of decoded strings."""
    results = set()

    # pyzbar
    if PYZBAR_AVAILABLE:
        try:
            src = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for d in pyzbar_decode(src, symbols=[ZBarSymbol.QRCODE]):
                text = d.data.decode("utf-8", errors="ignore").strip()
                if text:
                    results.add(text)
        except Exception:
            pass
        if results:
            return results

    # OpenCV ArUco
    if ARUCO_AVAILABLE:
        try:
            ok, info, _, _ = _detector_aruco.detectAndDecodeMulti(img)
            if ok and info:
                for d in info:
                    if d:
                        results.add(d)
        except Exception:
            pass
        if results:
            return results

    # OpenCV classic
    try:
        ok, info, _, _ = _detector.detectAndDecodeMulti(img)
        if ok and info:
            for d in info:
                if d:
                    results.add(d)
    except Exception:
        pass
    try:
        data, _, _ = _detector.detectAndDecode(img)
        if data:
            results.add(data)
    except Exception:
        pass

    return results


def _try_variants(img):
    """
    Try a limited set of preprocessing variants on one image.
    Returns decoded strings or empty set.
    Fast — only 5 variants max.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    # Variant 1: original
    found = _decode(img)
    if found:
        return found

    # Variant 2: 2x upscale (most important for small QR on PAN)
    up2 = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    found = _decode(up2)
    if found:
        return found

    # Variant 3: 3x upscale
    up3 = cv2.resize(img, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
    found = _decode(up3)
    if found:
        return found

    # Variant 4: sharpen then upscale
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)
    sharp_up = cv2.resize(sharp, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    found = _decode(sharp_up)
    if found:
        return found

    # Variant 5: adaptive threshold + upscale
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 5)
    thresh_up = cv2.resize(thresh, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    found = _decode(thresh_up)
    return found


def read_qr_codes(image_path):
    """
    Read QR codes from PAN card image.
    Returns list of decoded strings, empty if none found.
    """
    img = cv2.imread(image_path)
    if img is None:
        return []

    h, w = img.shape[:2]

    # ── Step 1: Right-side crop (QR is always on right side of PAN) ──────────
    # Try different right-side crop sizes
    crops = [
        img[0:h, w // 2:w],            # right half
        img[0:h, w * 2 // 3:w],        # right third
        img[h // 4:h * 3 // 4, w // 2:w],  # right middle
    ]
    for crop in crops:
        if crop.size == 0:
            continue
        found = _try_variants(crop)
        if found:
            return list(found)

    # ── Step 2: Full image ────────────────────────────────────────────────────
    found = _try_variants(img)
    if found:
        return list(found)

    # ── Step 3: Rotated (in case card was uploaded sideways) ──────────────────
    for angle_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        rotated = cv2.rotate(img, angle_code)
        rh, rw = rotated.shape[:2]
        crop = rotated[0:rh, rw // 2:rw]
        found = _try_variants(crop)
        if found:
            return list(found)

    return []