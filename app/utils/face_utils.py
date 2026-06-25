"""
Face verification for PAN card fraud detection.

Compares the face on the PAN card with a live webcam capture.

Strategy:
1. Detect & crop faces from both images (Haar cascade → DNN → full image fallback)
2. Use DeepFace with VGG-Face model + cosine distance
   - VGG-Face is most reliable for printed document photos
3. Cosine similarity threshold: 0.40 (distance < 0.40 = match)
   DeepFace VGG-Face cosine threshold = 0.40 (per official docs)
4. Fallback: face_recognition library if DeepFace fails
"""

import cv2
import numpy as np
import os

# ── DeepFace ─────────────────────────────────────────────────────────────────
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False

# ── face_recognition fallback ────────────────────────────────────────────────
try:
    import face_recognition
    FACE_REC_AVAILABLE = True
except ImportError:
    FACE_REC_AVAILABLE = False

# ── OpenCV Haar Cascade ───────────────────────────────────────────────────────
_haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(_haar_path)

# ── OpenCV DNN face detector ─────────────────────────────────────────────────
_DNN_PROTO = None
_DNN_MODEL = None


def _get_dnn_detector():
    global _DNN_PROTO, _DNN_MODEL
    # Only load if files exist (optional)
    proto = "deploy.prototxt"
    model = "res10_300x300_ssd_iter_140000.caffemodel"
    if _DNN_MODEL is None and os.path.exists(proto) and os.path.exists(model):
        _DNN_PROTO = proto
        _DNN_MODEL = cv2.dnn.readNetFromCaffe(proto, model)
    return _DNN_MODEL


# ── Face Detection ────────────────────────────────────────────────────────────

def _detect_and_crop_face(image_path):
    """
    Detect face in image and return cropped face region.
    Returns (face_img, found: bool)
    Falls back to full image if no face detected (for document photos).
    """
    img = cv2.imread(image_path)
    if img is None:
        return None, False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]

    # ── Method 1: Haar Cascade ───────────────────────────────────────────────
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=3,
        minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE
    )
    if len(faces) > 0:
        # Pick largest face
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        # Add padding
        pad = int(max(fw, fh) * 0.15)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + fw + pad)
        y2 = min(h, y + fh + pad)
        return img[y1:y2, x1:x2], True

    # ── Method 2: Try on upscaled image ─────────────────────────────────────
    if max(h, w) < 500:
        scale = 3
        big = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        big_gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        faces = _face_cascade.detectMultiScale(
            big_gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30)
        )
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            pad = int(max(fw, fh) * 0.15)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w * scale, x + fw + pad)
            y2 = min(h * scale, y + fh + pad)
            cropped = big[y1:y2, x1:x2]
            return cropped, True

    # ── Method 3: DNN detector (if available) ────────────────────────────────
    dnn = _get_dnn_detector()
    if dnn is not None:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )
        dnn.setInput(blob)
        detections = dnn.forward()
        best_conf, best_box = 0, None
        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf > 0.5 and conf > best_conf:
                best_conf = conf
                best_box = detections[0, 0, i, 3:7]
        if best_box is not None:
            box = (best_box * [w, h, w, h]).astype(int)
            x1, y1, x2, y2 = box
            return img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)], True

    # ── Fallback: return full image (DeepFace will handle detection) ─────────
    return img, False


def _preprocess_face(img, size=224):
    """Resize and normalize face image for comparison."""
    if img is None or img.size == 0:
        return None
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return resized


def _save_temp(img, path):
    cv2.imwrite(path, img)


# ── DeepFace Comparison ───────────────────────────────────────────────────────

def _compare_deepface(pan_path, webcam_path):
    """
    Use DeepFace to compare faces.
    Returns (similarity_0_to_1, match: bool, method: str, note: str)
    """
    # Models to try in order of reliability for document photos
    models = ["VGG-Face", "Facenet512", "Facenet"]
    backends = ["opencv", "skip"]  # skip = use full image

    for model_name in models:
        for backend in backends:
            try:
                result = DeepFace.verify(
                    img1_path=pan_path,
                    img2_path=webcam_path,
                    model_name=model_name,
                    detector_backend=backend,
                    distance_metric="cosine",
                    enforce_detection=(backend != "skip"),
                )
                distance = float(result.get("distance", 1.0))
                threshold = float(result.get("threshold", 0.40))
                # Convert distance to similarity (0–1, higher = more similar)
                similarity = max(0.0, 1.0 - (distance / max(threshold * 2, 0.01)))
                similarity = min(1.0, similarity)
                match = bool(result.get("verified", False))
                return similarity, match, f"deepface_{model_name.lower().replace('-','')}", ""
            except Exception as e:
                err = str(e)
                if "Face could not be detected" in err or "No face" in err:
                    continue  # Try next backend
                continue

    return None, None, "deepface_failed", "Face could not be detected in one or both images"


# ── face_recognition Fallback ────────────────────────────────────────────────

def _compare_face_recognition(pan_path, webcam_path):
    try:
        pan_img = face_recognition.load_image_file(pan_path)
        web_img = face_recognition.load_image_file(webcam_path)

        pan_encs = face_recognition.face_encodings(pan_img)
        web_encs = face_recognition.face_encodings(web_img)

        if not pan_encs or not web_encs:
            return None, None, "face_recognition", "Face not detected"

        dist = face_recognition.face_distance([pan_encs[0]], web_encs[0])[0]
        similarity = float(max(0.0, 1.0 - dist))
        match = bool(dist < 0.5)
        return similarity, match, "face_recognition", ""
    except Exception as e:
        return None, None, "face_recognition", str(e)


# ── Main Entry ───────────────────────────────────────────────────────────────

def compare_faces(pan_path, webcam_path):
    """
    Compare face on PAN card with live webcam image.

    Returns dict:
      - match (bool): True if same person
      - similarity (float): 0.0–1.0, higher = more similar
      - face_detected (bool): whether faces were found
      - method (str): which method was used
      - note (str): any warning/info message
    """
    result = {
        "match": False,
        "similarity": 0.0,
        "face_detected": False,
        "method": "none",
        "note": "",
    }

    if not os.path.exists(pan_path) or not os.path.exists(webcam_path):
        result["note"] = "Image file not found"
        return result

    # ── Step 1: Detect & crop faces for preprocessing ────────────────────────
    pan_face, pan_found = _detect_and_crop_face(pan_path)
    web_face, web_found = _detect_and_crop_face(webcam_path)

    result["face_detected"] = pan_found and web_found

    # Save preprocessed faces to temp files
    pan_tmp = pan_path + "_face_tmp.jpg"
    web_tmp = webcam_path + "_face_tmp.jpg"

    try:
        pan_processed = _preprocess_face(pan_face)
        web_processed = _preprocess_face(web_face)

        if pan_processed is None or web_processed is None:
            result["note"] = "Could not preprocess face images"
            return result

        _save_temp(pan_processed, pan_tmp)
        _save_temp(web_processed, web_tmp)

        # ── Step 2: DeepFace comparison ──────────────────────────────────────
        if DEEPFACE_AVAILABLE:
            similarity, match, method, note = _compare_deepface(pan_tmp, web_tmp)
            if similarity is not None:
                result.update({
                    "match": match,
                    "similarity": round(similarity, 4),
                    "face_detected": True,
                    "method": method,
                    "note": note,
                })
                return result

        # ── Step 3: face_recognition fallback ────────────────────────────────
        if FACE_REC_AVAILABLE:
            similarity, match, method, note = _compare_face_recognition(pan_tmp, web_tmp)
            if similarity is not None:
                result.update({
                    "match": match,
                    "similarity": round(similarity, 4),
                    "face_detected": True,
                    "method": method,
                    "note": note,
                })
                return result

        result["note"] = "No face comparison library available. Install deepface or face_recognition."
        return result

    finally:
        # Clean up temp files
        for tmp in (pan_tmp, web_tmp):
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass