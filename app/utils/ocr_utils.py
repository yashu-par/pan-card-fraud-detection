"""
PAN Card OCR - Fast single-pass extraction with label-aware field parsing.

EasyOCR is called EXACTLY ONCE per image (CPU pe ek call = 20-40s).
No multiple variant loops — too slow on CPU.

Handles BOTH PAN card layouts:
  Layout A (old): PAN number at bottom, Name/Father above it
  Layout B (new): PAN number at top/middle, Name/Father BELOW it
"""

import re
import cv2
import numpy as np
import easyocr
import os

_reader = None


def get_reader():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


PAN_REGEX = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

# Flexible DOB — handles spaces like "16 / 07 / 1986", dots, dashes
DOB_REGEX = re.compile(
    r"\b(\d{1,2})\s*[/\-\.]\s*(\d{1,2})\s*[/\-\.]\s*(\d{4})\b"
)

# Words that are LABELS on PAN card — never treat these as name values
LABEL_WORDS = {
    "NAME", "FATHER", "FATHERS", "SIGNATURE", "DATE", "BIRTH", "PERMANENT",
    "ACCOUNT", "NUMBER", "CARD", "INCOME", "TAX", "DEPARTMENT", "GOVT",
    "GOVERNMENT", "INDIA", "OF", "DEPT", "PHOTO", "SIGN", "MALE", "FEMALE",
    "HOLDER", "INDIVIDUAL", "NCOME", "PERMANENT", "ACCOUNT",
}

# Hindi label keywords (Devanagari) — these lines are always labels
HINDI_LABEL_PATTERNS = [
    "नाम", "पिता", "जन्म", "हस्ताक्षर", "भारत", "सरकार",
    "आयकर", "विभाग", "स्थायी", "लेखा", "संख्या", "तारीख",
]

# English label patterns for name/father/dob detection
NAME_LABEL_PATTERNS    = ["/ name", "/name", "name /", "name", "naam"]
FATHER_LABEL_PATTERNS  = ["father's name", "father name", "/ father's name",
                           "father /", "father's", "father", "pita"]
DOB_LABEL_PATTERNS     = ["date of birth", "/ date of birth", "date of",
                           "birth", "dob", "janm", "जन्म"]


def _preprocess_single(image_path):
    """
    Preprocess image ONCE before OCR.
    - Upscale to ~2000px
    - CLAHE contrast
    - Unsharp mask (sharpens blurry text)
    - Light denoising
    """
    img = cv2.imread(image_path)
    if img is None:
        return image_path, None

    h, w = img.shape[:2]

    # Upscale for better OCR
    if max(h, w) < 2000:
        scale = 2000 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Unsharp mask
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(
        sharpened, h=10, templateWindowSize=7, searchWindowSize=21
    )

    img_final = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
    tmp_path = image_path + "_ocr_pre.jpg"
    cv2.imwrite(tmp_path, img_final, [cv2.IMWRITE_JPEG_QUALITY, 97])
    return tmp_path, img_final


def _has_hindi(text):
    return bool(re.search(r"[\u0900-\u097F]", text))


def _is_label_line(text):
    """Return True if this line is a label (not a value to extract)."""
    t = text.strip().upper()

    # Hindi text = always a label on PAN card
    if _has_hindi(t):
        return True

    # Pure label words
    words = set(re.findall(r"[A-Z]{2,}", t))
    overlap = words & LABEL_WORDS
    if overlap and len(overlap) >= max(1, len(words) * 0.5):
        return True

    # Too short
    alpha = re.sub(r"[^A-Za-z]", "", t)
    if len(alpha) < 2:
        return True

    return False


def _is_name_value(text):
    """
    Return True if this line looks like a person's name.
    Must NOT be a label, PAN number, DOB, or too short.
    """
    t = text.strip()
    if not t:
        return False
    if _is_label_line(t):
        return False
    if PAN_REGEX.search(t.upper().replace(" ", "")):
        return False
    if DOB_REGEX.search(t):
        return False

    # Must have alphabetic words
    words = re.findall(r"[A-Za-z]{2,}", t)
    if not words:
        return False

    # Relaxed alpha ratio — "D MANIKANDAN" has spaces/initials
    alpha_ratio = sum(c.isalpha() or c == " " for c in t) / max(len(t), 1)
    if alpha_ratio < 0.50:
        return False

    # Must not be ALL known label words
    upper_words = set(w.upper() for w in words)
    if upper_words and upper_words.issubset(LABEL_WORDS):
        return False

    return True


def _clean_name(text):
    if not text:
        return ""
    text = re.sub(r"^\d+\s*", "", text)
    text = re.sub(r"[\d\.\-\_\|]+$", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"^[^A-Za-z]+", "", text).strip()
    # Title case but preserve single-char initials
    parts = text.split()
    return " ".join(p.upper() if len(p) == 1 else p.capitalize() for p in parts)


def _normalize_dob(match):
    d, m, y = match.group(1), match.group(2), match.group(3)
    return f"{d.zfill(2)}/{m.zfill(2)}/{y}"


def _merge_rows(items):
    """Merge OCR bboxes into logical lines by Y-coordinate."""
    if not items:
        return []
    items = sorted(items, key=lambda i: i["y"])
    heights = [i["h"] for i in items if i["h"] > 0]
    median_h = sorted(heights)[len(heights) // 2] if heights else 20
    row_threshold = max(8, median_h * 0.70)

    rows, current_row, current_y = [], [], None
    for item in items:
        if current_y is None or abs(item["y"] - current_y) <= row_threshold:
            current_row.append(item)
            current_y = sum(i["y"] for i in current_row) / len(current_row)
        else:
            rows.append(current_row)
            current_row = [item]
            current_y = item["y"]
    if current_row:
        rows.append(current_row)

    merged = []
    for row in rows:
        row_sorted = sorted(row, key=lambda i: i["x"])
        text = " ".join(i["text"] for i in row_sorted)
        conf = sum(i["conf"] for i in row_sorted) / len(row_sorted)
        y    = sum(i["y"]    for i in row_sorted) / len(row_sorted)
        merged.append({"text": text.strip(), "conf": conf, "y": y})
    return merged


def _find_label_idx(lines, patterns):
    """Find first line index that contains any of the patterns."""
    for i, l in enumerate(lines):
        t = l["text"].lower().strip()
        for pat in patterns:
            if pat.lower() in t:
                return i
    return None


def _value_after_label(lines, label_idx, skip="", max_look=6):
    """Return first name-value line after the given label index."""
    if label_idx is None:
        return ""
    for j in range(label_idx + 1, min(label_idx + max_look, len(lines))):
        cand = lines[j]["text"].strip()
        if _is_name_value(cand) and cand.upper().strip() != skip.upper().strip():
            return cand
    return ""


def _find_dob(lines):
    """Multi-strategy DOB finder."""
    # Strategy 1: regex on each line individually
    for l in lines:
        m = DOB_REGEX.search(l["text"])
        if m:
            return _normalize_dob(m)

    # Strategy 2: look after DOB label
    dob_lbl = _find_label_idx(lines, DOB_LABEL_PATTERNS)
    if dob_lbl is not None:
        for j in range(dob_lbl + 1, min(dob_lbl + 5, len(lines))):
            m = DOB_REGEX.search(lines[j]["text"])
            if m:
                return _normalize_dob(m)

    # Strategy 3: joined text (catches split across boxes)
    joined = " ".join(l["text"] for l in lines)
    m = DOB_REGEX.search(joined)
    if m:
        return _normalize_dob(m)

    return ""


def _extract_name_father(lines, pan_idx):
    """
    Extract name and father's name using label-based approach.
    Works for BOTH card layouts:
      - Layout A: PAN at bottom, names ABOVE PAN
      - Layout B: PAN at top/middle, names BELOW PAN
    """
    name = ""
    father = ""

    # ── Strategy 1: label keyword search (entire lines list) ─────────────────
    # This works regardless of where PAN number sits
    name_lbl_idx   = _find_label_idx(lines, NAME_LABEL_PATTERNS)
    father_lbl_idx = _find_label_idx(lines, FATHER_LABEL_PATTERNS)

    # Disambiguate: "name" label appears in "father's name" too
    # So if name_lbl_idx and father_lbl_idx point to same line → name_lbl_idx is wrong
    if name_lbl_idx is not None and name_lbl_idx == father_lbl_idx:
        # Try to find a "name" label that comes BEFORE father label
        for i, l in enumerate(lines):
            t = l["text"].lower().strip()
            if i == father_lbl_idx:
                break
            for pat in NAME_LABEL_PATTERNS:
                if pat.lower() in t and "father" not in t:
                    name_lbl_idx = i
                    break

    if name_lbl_idx is not None:
        name = _value_after_label(lines, name_lbl_idx)

    if father_lbl_idx is not None:
        father = _value_after_label(lines, father_lbl_idx, skip=name)

    if name and father:
        return name, father

    # ── Strategy 2: scan ALL lines for consecutive value lines near labels ────
    # Walk through lines; when we see a label line followed by value → assign
    assigned = []
    i = 0
    while i < len(lines):
        t = lines[i]["text"].lower().strip()

        # Check if this line has a name label (not father)
        is_name_label = any(p in t for p in NAME_LABEL_PATTERNS) and "father" not in t
        is_father_label = any(p in t for p in FATHER_LABEL_PATTERNS)

        if is_name_label and not name:
            val = _value_after_label(lines, i)
            if val:
                name = val
                assigned.append("name")

        elif is_father_label and not father:
            val = _value_after_label(lines, i, skip=name)
            if val:
                father = val
                assigned.append("father")

        i += 1

    if name and father:
        return name, father

    # ── Strategy 3: positional — value lines around PAN number ───────────────
    if pan_idx is not None:
        total = len(lines)

        # Lines ABOVE PAN (Layout A — old cards)
        above_values = [
            l["text"] for l in lines[2:pan_idx]
            if _is_name_value(l["text"])
        ]

        # Lines BELOW PAN (Layout B — new cards with QR)
        below_values = [
            l["text"] for l in lines[pan_idx + 1: min(pan_idx + 10, total)]
            if _is_name_value(l["text"])
        ]

        # Decide which group to use
        # New layout: name label appears after PAN → use below_values
        if father_lbl_idx is not None and pan_idx is not None and father_lbl_idx > pan_idx:
            value_lines = below_values
        elif above_values:
            value_lines = above_values
        else:
            value_lines = below_values

        if not name and len(value_lines) >= 1:
            name = value_lines[0]
        if not father and len(value_lines) >= 2:
            cand = value_lines[1]
            if cand.upper().strip() != name.upper().strip():
                father = cand

    # ── Strategy 4: last resort — first two value lines anywhere ─────────────
    if not name or not father:
        all_vals = [l["text"] for l in lines if _is_name_value(l["text"])]
        if not name and all_vals:
            name = all_vals[0]
        if not father and len(all_vals) >= 2:
            for v in all_vals[1:]:
                if v.upper().strip() != name.upper().strip():
                    father = v
                    break

    return name, father


def extract_text_from_image(image_path):
    """
    Extract PAN card fields using EasyOCR.
    Called ONCE per image.
    """
    reader = get_reader()
    tmp_path, _ = _preprocess_single(image_path)

    try:
        raw_results = reader.readtext(tmp_path, detail=1, paragraph=False)
    except Exception as e:
        print(f"[OCR] EasyOCR error: {e}")
        raw_results = []
    finally:
        if tmp_path != image_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    # Build items list
    items = []
    for bbox, text, conf in raw_results:
        text = text.strip()
        if not text or conf < 0.08:
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        items.append({
            "text": text, "conf": conf,
            "x": min(xs),
            "y": (min(ys) + max(ys)) / 2,
            "h": max(ys) - min(ys),
        })

    lines = _merge_rows(items)
    lines = [l for l in lines if l["conf"] >= 0.15]

    raw_text  = "\n".join(l["text"] for l in lines)
    joined_up = " ".join(l["text"].upper() for l in lines)

    fields = {"name": "", "father_name": "", "dob": "", "pan_number": ""}

    # ── PAN Number ────────────────────────────────────────────────────────────
    pan_idx = None
    for i, l in enumerate(lines):
        m = PAN_REGEX.search(l["text"].upper().replace(" ", ""))
        if m:
            fields["pan_number"] = m.group(0)
            pan_idx = i
            break
    if not fields["pan_number"]:
        m = PAN_REGEX.search(joined_up.replace(" ", ""))
        if m:
            fields["pan_number"] = m.group(0)

    # ── DOB ───────────────────────────────────────────────────────────────────
    fields["dob"] = _find_dob(lines)

    # ── Name & Father ─────────────────────────────────────────────────────────
    name, father = _extract_name_father(lines, pan_idx)

    fields["name"]        = _clean_name(name)
    fields["father_name"] = _clean_name(father)

    # Deduplicate
    if (fields["name"] and fields["father_name"] and
            fields["name"].lower() == fields["father_name"].lower()):
        fields["father_name"] = ""

    # Debug log
    print(f"[OCR] Fields: {fields}", flush=True)
    print(f"[OCR] Lines detected: {len(lines)}", flush=True)
    if pan_idx is not None:
        print(f"[OCR] PAN found at line index: {pan_idx}", flush=True)

    return {
        "raw_text": raw_text,
        "fields": fields,
        "all_lines": [l["text"] for l in lines],
    }