"""
PAN Card Fraud Detection System
Flask + SQLite + OpenCV + EasyOCR + QR + DeepFace
"""
import os
import json
import sqlite3
import datetime
import base64

import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file, g

from utils.ocr_utils import extract_text_from_image
from utils.qr_utils import read_qr_codes
from utils.image_forensics import analyze_image_forensics
from utils.face_utils import compare_faces
from utils.validators import validate_pan_format, validate_dob, cross_check_qr_data
from utils.pdf_report import generate_pdf_report
from utils.db import get_db, init_db
from utils.ocr_utils import get_reader as get_ocr_reader

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_DIR"]         = UPLOAD_DIR
app.config["REPORT_DIR"]         = REPORT_DIR
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

with app.app_context():
    init_db()

print("[STARTUP] Loading EasyOCR models... (30-60s on first run, please wait)")
try:
    get_ocr_reader()
    print("[STARTUP] EasyOCR ready.")
except Exception as e:
    print(f"[STARTUP] EasyOCR warmup failed: {e}")


# ── Known dummy/test PAN numbers ──────────────────────────────────────────────
DUMMY_PAN_LIST = {
    "ABCDE1234F", "AAAAA1111A", "PQRST1234F", "ZZZZZ9999Z",
    "AAAAA0000A", "BBBBB1111B", "CCCCC2222C", "DDDDD3333D",
    "EEEEE4444E", "FFFFF5555F", "GGGGG6666G", "HHHHH7777H",
    "IIIII8888I", "JJJJJ9999J", "KKKKK0000K", "LLLLL1111L",
    "TEST00000T", "DUMMY0000D", "SAMPLE000S",
}


def is_dummy_pan(pan: str) -> bool:
    if not pan:
        return False
    pan = pan.upper().strip()
    if pan in DUMMY_PAN_LIST:
        return True
    # Repeated-character pattern like AAAAA1111A
    if len(pan) == 10:
        if pan[:5] == pan[0] * 5 and pan[5:9] == pan[5] * 4:
            return True
    return False


# ── Template / printed card detection ────────────────────────────────────────
def is_template_card(image_path: str) -> dict:
    """
    Detect plain white/gray template cards vs real blue PAN cards.
    Real PAN cards have blue/purple gradient background + hologram texture.
    """
    img = cv2.imread(image_path)
    if img is None:
        return {"is_template": False, "confidence": 0.0, "reason": "Could not read image"}

    img = cv2.resize(img, (600, 380))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    mean_saturation = float(np.mean(s))
    mean_hue        = float(np.mean(h))
    std_saturation  = float(np.std(s))
    std_value       = float(np.std(v))

    signals    = []
    confidence = 0.0

    if mean_saturation < 25:
        signals.append(f"Very low color saturation ({mean_saturation:.1f}) — plain white/gray card")
        confidence += 40

    if mean_saturation < 40 and not (90 <= mean_hue <= 140):
        signals.append(f"No blue/teal background detected (hue={mean_hue:.1f})")
        confidence += 25

    if std_value < 30:
        signals.append(f"Very low brightness variance ({std_value:.1f}) — missing hologram/texture")
        confidence += 20

    if std_saturation < 15:
        signals.append(f"Very uniform color ({std_saturation:.1f}) — printed template")
        confidence += 15

    confidence = min(confidence, 100.0)
    is_template = confidence >= 50

    return {
        "is_template": is_template,
        "confidence":  confidence,
        "reason":      "; ".join(signals) if signals else "Card background looks authentic",
    }


# ── Sample/watermark text keywords ───────────────────────────────────────────
SAMPLE_WATERMARKS = [
    "project gurukul", "gurukul", "sample", "specimen", "fake", "dummy",
    "test card", "demo", "example", "not valid", "watermark",
    "for training", "educational", "template", "specimen card",
    "invalid", "not real", "practice",
]


@app.teardown_appcontext
def close_db(exception):
    db = g.pop("db", None)
    if db is not None:
        db.close()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/history")
def history_page():
    return render_template("history.html")


@app.route("/api/analyze", methods=["POST"])
def analyze_pan():
    if "pan_image" not in request.files:
        return jsonify({"error": "No PAN image uploaded"}), 400

    pan_file       = request.files["pan_image"]
    webcam_data_url = request.form.get("webcam_image")

    timestamp    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pan_filename = f"pan_{timestamp}.jpg"
    pan_path     = os.path.join(UPLOAD_DIR, pan_filename)
    pan_file.save(pan_path)

    pan_img = cv2.imread(pan_path)
    if pan_img is None:
        return jsonify({"error": "Could not read uploaded image"}), 400

    reasons  = []   # Hard fraud signals
    warnings = []   # Weak / informational signals
    score    = 0.0

    def force_min_score(value):
        nonlocal score
        score = max(score, value)

    # ── 1. Image Forensics ────────────────────────────────────────────────────
    print(f'[ANALYZE] Step 1/5: Image forensics...', flush=True)
    forensics = analyze_image_forensics(pan_path)
    print(f'[ANALYZE] Forensics done. AI suspect={forensics["ai_generated_suspect"]}', flush=True)

    if forensics["is_blurry"]:
        warnings.append(
            f"Image is blurry (sharpness={forensics['blur_score']:.1f}) — "
            "QR/OCR results may be less accurate"
        )
        score += 5

    if forensics["ai_generated_suspect"]:
        signals     = forensics.get("detection_signals", [])
        signal_list = "; ".join(signals) if signals else "multiple forensic signals"
        reasons.append(
            f"⚠️ AI-GENERATED / DIGITAL FABRICATION: This is NOT a real photographed PAN card. "
            f"Fabrication score: {forensics['ai_generation_score']:.0f}/100. "
            f"Evidence: {signal_list}"
        )
        force_min_score(75)

    if forensics["exif_missing"]:
        warnings.append(
            "EXIF metadata missing — common after WhatsApp/social compression, "
            "weak signal on its own"
        )
        score += 2

    # ── 1b. Template / Printed Card Detection ─────────────────────────────────
    print(f'[ANALYZE] Step 1b/5: Template card check...', flush=True)
    template_check = is_template_card(pan_path)
    print(f'[ANALYZE] Template: is_template={template_check["is_template"]}, '
          f'confidence={template_check["confidence"]:.1f}', flush=True)

    if template_check["is_template"]:
        reasons.append(
            f"⚠️ TEMPLATE/PRINTED CARD DETECTED: This appears to be a plain printed template, "
            f"not a real government-issued PAN card. "
            f"Real PAN cards have blue gradient background and holographic elements. "
            f"Confidence: {template_check['confidence']:.0f}%. "
            f"Evidence: {template_check['reason']}"
        )
        force_min_score(65)

    # ── 2. OCR Field Extraction ───────────────────────────────────────────────
    print(f'[ANALYZE] Step 2/5: OCR extraction...', flush=True)
    ocr_data  = extract_text_from_image(pan_path)
    print(f'[ANALYZE] OCR done. Fields: {ocr_data["fields"]}', flush=True)
    extracted = ocr_data["fields"]
    raw_text  = ocr_data["raw_text"]

    pan_number = extracted.get("pan_number", "").upper().strip()

    # ── 2b. Watermark / Sample Text Detection ─────────────────────────────────
    raw_lower        = raw_text.lower()
    found_watermarks = [w for w in SAMPLE_WATERMARKS if w in raw_lower]

    if found_watermarks:
        reasons.append(
            f"⚠️ SAMPLE/WATERMARK TEXT DETECTED: Card contains text indicating it is NOT a real card: "
            f"'{', '.join(found_watermarks)}'. This is a training/demo/sample card."
        )
        force_min_score(85)

    # ── OCR field penalties ───────────────────────────────────────────────────
    if not pan_number:
        if not forensics["is_blurry"] and forensics["blur_score"] > 150:
            reasons.append(
                "PAN number could not be detected despite clear image — "
                "card may be invalid or a template"
            )
            force_min_score(50)
        else:
            warnings.append("PAN number could not be read — image quality may be too low for OCR")
            score += 15

    if not extracted.get("name"):
        warnings.append("Name field could not be read — image quality may be low")
        score += 8

    if not extracted.get("dob"):
        warnings.append("Date of Birth could not be read — image quality may be low")
        score += 8

    # ── 3. Field Validation ───────────────────────────────────────────────────
    # PAN format
    if pan_number and not validate_pan_format(pan_number):
        reasons.append(
            f"PAN format INVALID: '{pan_number}' does not match required pattern AAAAA9999A"
        )
        force_min_score(60)

    # Dummy PAN
    if pan_number and is_dummy_pan(pan_number):
        reasons.append(
            f"⚠️ DUMMY/TEST PAN DETECTED: '{pan_number}' is a known test/placeholder PAN number. "
            f"Real PANs are unique 10-character codes issued by Income Tax Dept."
        )
        force_min_score(80)

    # DOB
    dob = extracted.get("dob", "")
    if dob and not validate_dob(dob):
        reasons.append(f"Date of Birth value is invalid: '{dob}'")
        score += 10

    # ── 4. QR Code Scan ───────────────────────────────────────────────────────
    print(f'[ANALYZE] Step 3/5: QR scan...', flush=True)
    qr_results = read_qr_codes(pan_path)
    print(f'[ANALYZE] QR done. Found: {len(qr_results)} codes', flush=True)
    qr_match = None

    if qr_results:
        qr_match = cross_check_qr_data(qr_results, extracted)
        if qr_match["mismatch"]:
            reasons.append(
                "QR code data does NOT match printed details on card: "
                + qr_match["details"]
            )
            score += 25
        else:
            score = max(0.0, score - 10)  # QR match = trust boost
    else:
        warnings.append(
            "QR code could not be scanned. This is common with WhatsApp-shared images "
            "(compression destroys QR data)."
        )
        score += 2

    # ── 5. Face Verification ──────────────────────────────────────────────────
    print(f'[ANALYZE] Step 4/5: Face verification...', flush=True)
    face_result = {"performed": False}
    if webcam_data_url:
        try:
            header, encoded = webcam_data_url.split(",", 1)
            webcam_bytes = base64.b64decode(encoded)
            webcam_path  = os.path.join(UPLOAD_DIR, f"webcam_{timestamp}.jpg")
            with open(webcam_path, "wb") as f:
                f.write(webcam_bytes)

            face_result = compare_faces(pan_path, webcam_path)
            face_result["performed"] = True

            if not face_result.get("face_detected", False):
                warnings.append(
                    f"Face verification inconclusive: "
                    f"{face_result.get('note', 'face not detected in one or both images')}"
                )
                score += 5
            elif not face_result.get("match", False):
                sim = face_result.get("similarity", 0.0)
                reasons.append(
                    f"FACE MISMATCH: Person in webcam does not match PAN card photo "
                    f"(similarity={sim:.2f}, method={face_result.get('method')})"
                )
                if sim < 0.2:
                    score += 40
                elif sim < 0.35:
                    score += 30
                else:
                    score += 20
            else:
                score = max(0.0, score - 5)

        except Exception as e:
            warnings.append(f"Face verification error: {str(e)}")
            score += 3

    # ── 6. Final Verdict ──────────────────────────────────────────────────────
    print(f'[ANALYZE] Step 5/5: Final verdict...', flush=True)
    score = min(score, 100.0)

    hard_fraud = (
        forensics["ai_generated_suspect"]
        or template_check["is_template"]
        or (pan_number and not validate_pan_format(pan_number))
        or is_dummy_pan(pan_number)
        or bool(found_watermarks)
    )

    # FRAUD if score >= 35 OR any hard fraud signal
    verdict = "FRAUD" if (score >= 35 or hard_fraud) else "REAL"

    all_reasons = reasons.copy()
    if warnings:
        all_reasons.extend(warnings)
    if not all_reasons:
        all_reasons.append("No issues detected. All checks passed.")

    # ── 7. Save to DB ─────────────────────────────────────────────────────────
    db  = get_db()
    cur = db.execute(
        """INSERT INTO scans
           (filename, pan_number, name, father_name, dob, fraud_score, verdict,
            reasons, raw_ocr_text, qr_data, blur_score, ai_suspect, face_match,
            face_similarity, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            pan_filename,
            pan_number,
            extracted.get("name", ""),
            extracted.get("father_name", ""),
            dob,
            score,
            verdict,
            json.dumps(all_reasons),
            raw_text,
            json.dumps(qr_results),
            forensics["blur_score"],
            int(forensics["ai_generated_suspect"]),
            int(face_result.get("match", False)) if face_result.get("performed") else None,
            face_result.get("similarity"),
            datetime.datetime.now().isoformat(),
        ),
    )
    db.commit()
    scan_id = cur.lastrowid

    print(f'[ANALYZE] Done. Verdict={verdict}, Score={score:.1f}, ScanID={scan_id}', flush=True)

    return jsonify({
        "scan_id":          scan_id,
        "filename":         pan_filename,
        "extracted_fields": extracted,
        "forensics":        forensics,
        "template_check":   template_check,
        "qr_results":       qr_results,
        "qr_match":         qr_match,
        "face_result":      face_result,
        "fraud_score":      round(score, 2),
        "verdict":          verdict,
        "reasons":          all_reasons,
    })


@app.route("/api/history", methods=["GET"])
def get_history():
    search = request.args.get("q", "").strip()
    db     = get_db()
    if search:
        rows = db.execute(
            """SELECT * FROM scans WHERE pan_number LIKE ? OR name LIKE ?
               ORDER BY id DESC LIMIT 200""",
            (f"%{search}%", f"%{search}%"),
        ).fetchall()
    else:
        rows = db.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT 200"
        ).fetchall()

    results = []
    for r in rows:
        d = dict(r)
        d["reasons"] = json.loads(d["reasons"]) if d["reasons"] else []
        results.append(d)
    return jsonify(results)


@app.route("/api/scan/<int:scan_id>", methods=["GET"])
def get_scan(scan_id):
    db  = get_db()
    row = db.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
    if not row:
        return jsonify({"error": "Not found"}), 404
    d = dict(row)
    d["reasons"]  = json.loads(d["reasons"])  if d["reasons"]  else []
    d["qr_data"]  = json.loads(d["qr_data"])  if d["qr_data"]  else []
    return jsonify(d)


@app.route("/api/scan/<int:scan_id>/report", methods=["GET"])
def download_report(scan_id):
    db  = get_db()
    row = db.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
    if not row:
        return jsonify({"error": "Not found"}), 404
    d = dict(row)
    d["reasons"] = json.loads(d["reasons"]) if d["reasons"] else []

    pdf_path = os.path.join(REPORT_DIR, f"report_{scan_id}.pdf")
    generate_pdf_report(d, pdf_path, UPLOAD_DIR)
    return send_file(
        pdf_path,
        as_attachment=True,
        download_name=f"PAN_Fraud_Report_{scan_id}.pdf"
    )


@app.route("/api/stats", methods=["GET"])
def get_stats():
    db    = get_db()
    total = db.execute("SELECT COUNT(*) c FROM scans").fetchone()["c"]
    fraud = db.execute("SELECT COUNT(*) c FROM scans WHERE verdict='FRAUD'").fetchone()["c"]
    real  = db.execute("SELECT COUNT(*) c FROM scans WHERE verdict='REAL'").fetchone()["c"]
    return jsonify({"total": total, "fraud": fraud, "real": real})


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_file(os.path.join(UPLOAD_DIR, filename))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)