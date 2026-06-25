import os
import sqlite3
from flask import g

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "database", "pan_fraud.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    pan_number TEXT,
    name TEXT,
    father_name TEXT,
    dob TEXT,
    fraud_score REAL,
    verdict TEXT,
    reasons TEXT,
    raw_ocr_text TEXT,
    qr_data TEXT,
    blur_score REAL,
    ai_suspect INTEGER,
    face_match INTEGER,
    face_similarity REAL,
    created_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_pan_number ON scans(pan_number);
CREATE INDEX IF NOT EXISTS idx_verdict ON scans(verdict);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()