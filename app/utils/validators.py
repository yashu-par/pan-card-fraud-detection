import re
import datetime

PAN_PATTERN = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")


def validate_pan_format(pan_number: str) -> bool:
    if not pan_number:
        return False
    return bool(PAN_PATTERN.match(pan_number.strip().upper()))


def validate_dob(dob_str: str) -> bool:
    if not dob_str:
        return False
    for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
        try:
            d = datetime.datetime.strptime(dob_str, fmt)
            if d.year < 1900 or d > datetime.datetime.now():
                return False
            return True
        except ValueError:
            continue
    return False


def cross_check_qr_data(qr_results, ocr_fields):
    combined_qr_text = " ".join(qr_results).upper()
    mismatches = []

    pan_number = ocr_fields.get("pan_number", "")
    if pan_number and pan_number.upper() not in combined_qr_text.replace(" ", ""):
        mismatches.append("PAN number not found in QR data")

    dob = ocr_fields.get("dob", "")
    if dob:
        variants = [dob, dob.replace("/", "-"), dob.replace("-", "/")]
        if not any(v in combined_qr_text for v in variants):
            mismatches.append("DOB not found in QR data")

    name = ocr_fields.get("name", "")
    if name and name.upper() not in combined_qr_text:
        mismatches.append("Name not found in QR data")

    return {
        "mismatch": len(mismatches) > 0,
        "details": "; ".join(mismatches) if mismatches else "QR data consistent with OCR fields",
    }