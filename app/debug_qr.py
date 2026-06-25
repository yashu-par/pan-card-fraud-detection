import os
import cv2
import json
import glob
import time
import numpy as np
from datetime import datetime

try:
    from pyzbar import pyzbar
    has_pyzbar = True
except Exception:
    has_pyzbar = False


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def detect_with_opencv(img):
    det = cv2.QRCodeDetector()
    data, points, straight_qrcode = det.detectAndDecode(img)
    return data or None


def detect_with_pyzbar(img):
    if not has_pyzbar:
        return None
    decoded = pyzbar.decode(img)
    if not decoded:
        return None
    texts = [d.data.decode('utf-8', errors='ignore') for d in decoded]
    return texts[0] if texts else None


def save(img, path):
    cv2.imwrite(path, img)


def crop_candidates(img, out_dir):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    crops = []
    i = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 800 or area > img.shape[0] * img.shape[1] * 0.6:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 8 or h < 8:
            continue
        pad = int(max(4, min(w, h) * 0.12))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
        crop = img[y0:y1, x0:x1]
        fname = os.path.join(out_dir, f"candidate_{i:03d}.jpg")
        save(crop, fname)
        crops.append((fname, (x0, y0, x1, y1)))
        i += 1
    return crops


def run_debug_on_image(path):
    img = cv2.imread(path)
    if img is None:
        print("Could not read image:", path)
        return None

    t = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(os.path.dirname(path), f'qr_debug_{t}')
    ensure_dir(out_dir)

    report = {"image": os.path.basename(path), "attempts": []}

    # Full-image attempts
    scales = [1, 2, 3, 4]
    rots = [0, 90, 180, 270]
    attempt_id = 0
    for rot in rots:
        for scale in scales:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), rot, 1.0)
            rot_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
            if scale != 1:
                interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_LINEAR
                img_scaled = cv2.resize(rot_img, (w * scale, h * scale), interpolation=interp)
            else:
                img_scaled = rot_img

            fname = os.path.join(out_dir, f'full_rot{rot}_s{scale}.jpg')
            save(img_scaled, fname)

            data_cv = detect_with_opencv(img_scaled)
            data_pyz = detect_with_pyzbar(img_scaled)

            report['attempts'].append({
                'id': attempt_id,
                'type': 'full',
                'rot': rot,
                'scale': scale,
                'file': fname,
                'opencv': data_cv,
                'pyzbar': data_pyz,
            })
            attempt_id += 1

    # Candidate crops
    crops = crop_candidates(img, out_dir)
    for (fname, bbox) in crops:
        try:
            crop_img = cv2.imread(fname)
            data_cv = detect_with_opencv(crop_img)
            data_pyz = detect_with_pyzbar(crop_img)
            report['attempts'].append({
                'id': attempt_id,
                'type': 'crop',
                'file': fname,
                'bbox': bbox,
                'opencv': data_cv,
                'pyzbar': data_pyz,
            })
            attempt_id += 1
        except Exception as e:
            report['attempts'].append({'id': attempt_id, 'type': 'crop', 'file': fname, 'error': str(e)})
            attempt_id += 1

    # Save report
    report_path = os.path.join(out_dir, 'report.json')
    with open(report_path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)

    print('Debug saved to', out_dir)
    return out_dir


def main():
    base = os.path.join(os.path.dirname(__file__), 'uploads')
    if not os.path.isdir(base):
        print('No uploads directory found at', base)
        return
    files = glob.glob(os.path.join(base, '*'))
    if not files:
        print('No files found in uploads')
        return
    latest = max(files, key=os.path.getmtime)
    print('Running QR debug on', latest)
    out = run_debug_on_image(latest)
    if out:
        print('Report available at', out)


if __name__ == '__main__':
    main()
