"""
Image Forensics for PAN Card Fraud Detection.

Detection approach based on REAL measured data:

REAL PAN cards (phone photos):
  - JPEG format, large size 800px-1600px
  - Noise CV: 0.46-0.97 (camera sensor = high variation)
  - HF ratio: 0.59-2.41
  - AI score: 0 (no signals fire)

AI/Template/Screenshot PAN cards:
  - PNG format OR small size <600px OR JPEG saved from web
  - HF ratio: 2.36-3.06 (perfect digital text = very high)
  - Edge density: 0.09-0.13
  - AI score: 75-90

NEW ChatGPT-generated cards saved as JPEG:
  - JPEG format but NO camera EXIF (DateTimeOriginal, Make, Model missing)
  - Very uniform gradient background (no camera noise patterns)
  - Pixel-perfect rendering artifacts
  - Detected by: EXIF camera fields missing + HF ratio + noise pattern
"""

import cv2
import numpy as np
from PIL import Image, ImageChops
import os


def get_file_format(image_path):
    try:
        img = Image.open(image_path)
        fmt = (img.format or "").lower()
        return "jpeg" if fmt in ("jpg", "jpeg") else fmt
    except Exception:
        ext = os.path.splitext(image_path)[1].lower()
        return "jpeg" if ext in (".jpg", ".jpeg") else ext.lstrip(".")


def get_exif_details(image_path):
    """
    Returns detailed EXIF info.
    Real phone photos have: Make, Model, DateTimeOriginal, GPS tags.
    WhatsApp-compressed real photos: lose GPS but keep Make/Model sometimes.
    AI-generated saved as JPEG: NO camera EXIF at all.
    Screenshots: NO EXIF at all.
    """
    result = {
        "has_exif": False,
        "has_camera_make": False,
        "has_datetime": False,
        "has_gps": False,
        "exif_tag_count": 0,
    }
    try:
        img = Image.open(image_path)
        exif = img._getexif()
        if not exif:
            return result
        result["has_exif"] = True
        result["exif_tag_count"] = len(exif)
        # Tag IDs: 271=Make, 272=Model, 36867=DateTimeOriginal, 34853=GPS
        result["has_camera_make"] = 271 in exif or 272 in exif
        result["has_datetime"] = 36867 in exif or 306 in exif
        result["has_gps"] = 34853 in exif
    except Exception:
        pass
    return result


def variance_of_laplacian(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def error_level_analysis(image_path, quality=90):
    """Only works on JPEG. PNG always returns 0."""
    if get_file_format(image_path) != "jpeg":
        return 0.0
    try:
        original = Image.open(image_path).convert("RGB")
        tmp = image_path + "_ela_tmp.jpg"
        original.save(tmp, "JPEG", quality=quality)
        resaved = Image.open(tmp)
        diff = np.array(ImageChops.difference(original, resaved)).astype(np.float32)
        os.remove(tmp)
        return float(min(100.0, diff.mean() * 5 + diff.max() / 255 * 35))
    except Exception:
        return 0.0


def sensor_noise_cv(gray):
    """Block-wise noise coefficient of variation. Real cameras: 0.45-0.97."""
    h, w = gray.shape
    block = 32
    noise_vals = []
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            patch = gray[y:y + block, x:x + block]
            noise_vals.append(float(np.std(patch)))
    if not noise_vals:
        return 1.0
    arr = np.array(noise_vals)
    return float(np.std(arr) / (np.mean(arr) + 1e-6))


def high_frequency_energy_ratio(gray):
    """Digital/AI images: 2.3-3.1. Real phone photos: 0.5-2.4."""
    try:
        f = np.fft.fft2(gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        mag = np.abs(fshift)
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        radius = min(h, w) // 6
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
        low_e = float(mag[dist <= radius].sum())
        high_e = float(mag[dist > radius].sum())
        return high_e / (low_e + 1e-6)
    except Exception:
        return 1.0


def jpeg_block_ratio(gray):
    try:
        h, w = gray.shape
        h2, w2 = h - (h % 8), w - (w % 8)
        img = gray[:h2, :w2].astype(np.float32)
        bd = [float(np.mean(np.abs(img[y, :] - img[y-1, :]))) for y in range(8, h2-8, 8)]
        wd = [float(np.mean(np.abs(img[y, :] - img[y-1, :]))) for y in range(4, h2-4, 8)]
        if not bd or not wd:
            return 1.0
        return float(np.mean(bd) / (np.mean(wd) + 1e-6))
    except Exception:
        return 1.0


def edge_density(gray):
    edges = cv2.Canny(gray, 50, 150)
    return float(edges.sum()) / (gray.shape[0] * gray.shape[1] * 255)


def background_uniformity(gray, img_h, img_w):
    """
    Sample background areas (away from text) for uniformity.
    AI-generated cards: extremely smooth gradients (low local std).
    Real photos: camera noise makes background textured (higher local std).
    Sample from corners + center strips.
    """
    patches = []
    patch_size = min(40, img_h // 8, img_w // 8)
    if patch_size < 8:
        return 0.0
    # 4 corner patches
    for py in [patch_size, img_h - patch_size * 2]:
        for px in [patch_size, img_w - patch_size * 2]:
            if py + patch_size < img_h and px + patch_size < img_w:
                patch = gray[py:py + patch_size, px:px + patch_size]
                patches.append(float(np.std(patch)))
    return float(np.mean(patches)) if patches else 0.0


def compute_fabrication_score(fmt, img_h, img_w, hf_ratio,
                               edge_dens, noise_cv, block_rat,
                               ela_score, exif_info, bg_uniformity):
    """
    Multi-signal composite score 0-100.
    Tuned to separate:
      - Real phone photos (JPEG, large, noisy, EXIF present)
      - AI PNG screenshots (PNG, small, crisp)
      - AI JPEG (saved from ChatGPT/web as JPEG, no camera EXIF)
    """
    score = 0.0
    signals = []

    is_small = max(img_h, img_w) < 600
    is_medium = 600 <= max(img_h, img_w) < 900

    # ── PNG = screenshot or web download ─────────────────────────────────
    if fmt == "png":
        score += 35
        signals.append("PNG format — not a camera photo (screenshot/web download)")

    # ── Small size = screenshot ───────────────────────────────────────────
    if is_small:
        score += 25
        signals.append(f"Tiny image ({img_w}x{img_h}px) — screenshot or web template")
    elif is_medium:
        score += 8

    # ── Very high HF ratio = perfect digital text edges ───────────────────
    # Real: 0.59-2.41 | AI digital: 2.36-3.06
    # For JPEG real cards: max was 2.41 (Dipanshu). Safe threshold: 2.5
    if hf_ratio > 2.5:
        score += 20
        signals.append(f"Abnormally crisp digital edges (HF={hf_ratio:.2f}) — pixel-perfect rendering")
    elif hf_ratio > 2.0 and (fmt == "png" or is_small):
        score += 10

    # ── High edge density = uniform crisp text on AI cards ───────────────
    # Only flag when combined with PNG or small size (avoids fabric bg FPs)
    if edge_dens > 0.085 and (fmt == "png" or is_small):
        score += 15
        signals.append(f"Unnaturally uniform sharp edges (density={edge_dens:.3f})")
    elif edge_dens > 0.10 and fmt == "jpeg" and not is_small:
        # Large JPEG with very high edge density — suspicious
        score += 8

    # ── No camera EXIF on large JPEG = not taken by a phone camera ────────
    # FIX: was `pass` before — now actually scores based on supporting signals.
    # WhatsApp strips EXIF too, so we use HF ratio + bg_uniformity to separate:
    #   ChatGPT JPEG:   no EXIF + HF > 2.0  → strong fraud signal
    #   ChatGPT JPEG:   no EXIF + bg < 6.0  → moderate fraud signal
    #   WhatsApp real:  no EXIF + HF < 2.0 + bg > 8 → only +4 (weak)
    if fmt == "jpeg" and not is_small and not exif_info["has_exif"]:
        if hf_ratio > 2.0:
            score += 22
            signals.append(
                f"No camera EXIF + high-frequency edges (HF={hf_ratio:.2f}) "
                "— AI-generated JPEG, not a phone photo"
            )
        elif bg_uniformity < 6.0:
            score += 15
            signals.append(
                f"No camera EXIF + smooth background (std={bg_uniformity:.1f}) "
                "— likely AI-generated or web-saved JPEG"
            )
        else:
            # Weak signal only — could be WhatsApp-stripped real photo
            score += 4

    # ── Very smooth background = AI-generated gradient ────────────────────
    # FIX: removed `fmt == "png" or is_small` gate — ChatGPT JPEGs also caught now.
    # Real camera photos: bg_uniformity > 8 (noise makes texture)
    # AI generated: smooth gradient — low std even in JPEG
    if bg_uniformity < 5.0:
        score += 10
        signals.append(
            f"Suspiciously smooth background (std={bg_uniformity:.1f}) — computer-generated"
        )

    # ── ELA for JPEG (detects resaved/edited images) ──────────────────────
    if fmt == "jpeg" and ela_score > 30:
        score += 15
        signals.append(f"High ELA tampering score ({ela_score:.1f}) — image was edited/resaved")
    elif fmt == "jpeg" and ela_score > 18:
        score += 7

    return float(min(100.0, score)), signals


def analyze_image_forensics(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return {
            "blur_score": 0, "is_blurry": True, "ela_score": 0,
            "noise_uniformity_cv": 0, "high_freq_energy_ratio": 0,
            "jpeg_block_artifact_ratio": 1, "ai_generation_score": 0,
            "ai_generated_suspect": False, "exif_missing": True,
            "file_format": "unknown", "image_size": "0x0",
            "is_screenshot": False, "detection_signals": [],
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    fmt         = get_file_format(image_path)
    exif_info   = get_exif_details(image_path)
    blur        = variance_of_laplacian(gray)
    ela         = error_level_analysis(image_path)
    noise_cv    = sensor_noise_cv(gray)
    hf_ratio    = high_frequency_energy_ratio(gray)
    block_rat   = jpeg_block_ratio(gray)
    edge_dens   = edge_density(gray)
    bg_uni      = background_uniformity(gray, h, w)
    is_ss       = max(h, w) < 600

    ai_score, signals = compute_fabrication_score(
        fmt, h, w, hf_ratio, edge_dens, noise_cv, block_rat, ela, exif_info, bg_uni
    )

    # Suspect threshold: 40+ (at least 2 signals must fire)
    ai_suspect = bool(ai_score >= 40)

    return {
        "blur_score": round(blur, 2),
        "is_blurry": blur < 80,
        "ela_score": round(ela, 2),
        "noise_uniformity_cv": round(noise_cv, 4),
        "high_freq_energy_ratio": round(hf_ratio, 4),
        "jpeg_block_artifact_ratio": round(block_rat, 4),
        "ai_generation_score": round(ai_score, 2),
        "ai_generated_suspect": ai_suspect,
        "exif_missing": not exif_info["has_exif"],
        "file_format": fmt,
        "image_size": f"{w}x{h}",
        "is_screenshot": is_ss,
        "detection_signals": signals,
    }