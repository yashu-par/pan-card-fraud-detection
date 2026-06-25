# PAN Card Fraud Detection System

An AI-powered web application that analyzes PAN card images to detect fraudulent,
AI-generated, or tampered cards. Uses OCR, QR decoding, image forensics, and
optional live face verification, then produces a 0–100% fraud score with
explainable reasons, a searchable history, and downloadable PDF reports.

---

## 1. Project Structure

```
pan_fraud_detector/
├── app/
│   ├── app.py                 # Flask application & API routes
│   ├── utils/
│   │   ├── db.py               # SQLite connection + schema
│   │   ├── ocr_utils.py        # EasyOCR text + field extraction
│   │   ├── qr_utils.py         # QR code decoding (pyzbar)
│   │   ├── image_forensics.py  # Blur, ELA, noise, EXIF, AI-gen heuristics
│   │   ├── face_utils.py       # Face match (face_recognition / OpenCV fallback)
│   │   ├── validators.py       # PAN regex, DOB validation, QR cross-check
│   │   └── pdf_report.py       # ReportLab PDF report generator
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html          # Upload & Analyze dashboard
│   │   └── history.html        # Search / history dashboard
│   ├── static/
│   │   ├── css/style.css       # Government-style theme
│   │   └── js/{main,analyze,history}.js
│   ├── uploads/                # Saved PAN/webcam images (runtime)
│   └── reports/                # Generated PDF reports (runtime)
├── database/
│   └── pan_fraud.db            # SQLite DB (auto-created on first run)
├── requirements.txt
└── README.md
```

---

## 2. Database Schema (SQLite — `scans` table)

| Column           | Type    | Description                                   |
|------------------|---------|------------------------------------------------|
| id               | INTEGER | Primary key, autoincrement                     |
| filename         | TEXT    | Saved PAN image filename                        |
| pan_number       | TEXT    | OCR-extracted PAN number                        |
| name             | TEXT    | OCR-extracted name                              |
| father_name      | TEXT    | OCR-extracted father's name                     |
| dob              | TEXT    | OCR-extracted date of birth                     |
| fraud_score      | INTEGER | 0–100 computed fraud score                      |
| verdict          | TEXT    | GENUINE / SUSPICIOUS / FRAUD                    |
| reasons          | TEXT    | JSON array of fraud reason strings              |
| raw_ocr_text     | TEXT    | Full raw OCR output                             |
| qr_data          | TEXT    | JSON array of decoded QR payloads               |
| blur_score       | REAL    | Laplacian variance (sharpness)                  |
| ai_suspect       | INTEGER | 1 if AI-generation/tamper heuristics triggered  |
| face_match       | INTEGER | 1 match / 0 mismatch / NULL if not performed    |
| face_similarity  | REAL    | Face similarity score (0–1)                     |
| created_at       | TEXT    | ISO timestamp                                    |

Indexes on `pan_number` and `verdict` speed up search/history queries.

---

## 3. Fraud Scoring Logic

Each check adds points to a cumulative fraud score (capped at 100):

| Check                              | Points | Reason text example                          |
|-------------------------------------|--------|-----------------------------------------------|
| Blurry image                        | +15    | "Image is blurry"                              |
| AI-generated / tampered (ELA+noise) | +30    | "Signs of AI-generation/editing"               |
| EXIF metadata missing               | +5     | "EXIF metadata missing"                        |
| PAN number not detected             | +20    | "PAN number could not be detected"             |
| Name missing                        | +10    | "Name field missing or unreadable"             |
| DOB missing                         | +10    | "DOB missing or unreadable"                    |
| PAN format invalid                  | +25    | "PAN format invalid"                           |
| DOB invalid                         | +10    | "DOB format/value invalid"                     |
| QR/OCR mismatch                     | +20    | "QR code data does not match printed details"  |
| No QR code found                    | +5     | "No QR code detected"                          |
| Face mismatch (webcam vs PAN photo) | +25    | "Face mismatch"                                |

**Verdict thresholds:** `< 25` → GENUINE, `25–49` → SUSPICIOUS, `≥ 50` → FRAUD.
Thresholds and weights are easily tunable in `app.py`.

---

## 4. Setup Instructions

### Prerequisites
- Python 3.10 or 3.11 (EasyOCR/dlib compatibility)
- pip, virtualenv
- A webcam (for face-match feature; optional)
- System packages for `pyzbar`: `zbar` library
  - Ubuntu/Debian: `sudo apt-get install libzbar0`
  - macOS: `brew install zbar`
  - Windows: bundled DLLs ship with the `pyzbar` wheel

### Step-by-step

```bash
# 1. Clone / extract the project
cd pan_fraud_detector

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# Note: face_recognition/dlib can be slow/tricky to build on Windows.
# If installation fails, simply remove `face_recognition` and `dlib`
# from requirements.txt — the app automatically falls back to an
# OpenCV Haar-cascade based face comparison method.

# 4. Run the app
cd app
python app.py

# 5. Open in browser
# http://localhost:5000
```

The SQLite database (`database/pan_fraud.db`) and schema are created
automatically on first run — no manual migration needed.

### First-time EasyOCR note
EasyOCR downloads its English detection/recognition model weights (~100MB)
on first use and caches them in `~/.EasyOCR`. Ensure internet access on
first run.

---

## 5. API Endpoints

| Method | Endpoint                     | Description                              |
|--------|-------------------------------|-------------------------------------------|
| GET    | `/`                            | Upload & analyze dashboard                |
| GET    | `/history`                     | History & search dashboard                |
| POST   | `/api/analyze`                 | Upload PAN (+ optional webcam) → analysis |
| GET    | `/api/history?q=`              | List/search past scans                    |
| GET    | `/api/scan/<id>`               | Get single scan detail                    |
| GET    | `/api/scan/<id>/report`        | Download PDF report                       |
| GET    | `/api/stats`                   | Dashboard summary counts                  |

---

## 6. Notes & Limitations

- OCR field-extraction heuristics (name/father's name ordering) are tuned for
  standard Indian PAN card layouts; unusual layouts may need regex tuning in
  `ocr_utils.py`.
- AI-generation detection uses Error Level Analysis + local noise-uniformity
  heuristics — effective against many synthetic/edited images but is not a
  substitute for forensic-grade tooling.
- QR codes are only present on PAN cards issued after the QR-code rollout;
  older cards will correctly show "No QR code detected" as a soft signal.
- This is a demonstration/educational system and not an officially
  government-certified verification tool.
