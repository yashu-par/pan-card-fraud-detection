import os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def generate_pdf_report(scan, output_path, upload_dir):
    doc = SimpleDocTemplate(output_path, pagesize=A4, topMargin=20 * mm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Title"], textColor=colors.HexColor("#0B3D91")
    )
    elements = []

    elements.append(Paragraph("PAN Card Fraud Detection Report", title_style))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(f"Scan ID: {scan['id']}", styles["Normal"]))
    elements.append(Paragraph(f"Date: {scan['created_at']}", styles["Normal"]))
    elements.append(Spacer(1, 12))

    img_path = os.path.join(upload_dir, scan["filename"])
    if os.path.exists(img_path):
        try:
            elements.append(RLImage(img_path, width=120 * mm, height=75 * mm))
            elements.append(Spacer(1, 12))
        except Exception:
            pass

    verdict_color = {
        "FRAUD": colors.HexColor("#D32F2F"),
        "REAL": colors.HexColor("#2E7D32"),
    }.get(scan["verdict"], colors.black)

    verdict_style = ParagraphStyle("Verdict", parent=styles["Heading1"], textColor=verdict_color)
    elements.append(Paragraph(f"Verdict: {scan['verdict']}  |  Fraud Score: {scan['fraud_score']:.1f}%", verdict_style))
    elements.append(Spacer(1, 10))

    data = [
        ["Field", "Extracted Value"],
        ["PAN Number", scan.get("pan_number") or "Not Detected"],
        ["Name", scan.get("name") or "Not Detected"],
        ["Father's Name", scan.get("father_name") or "Not Detected"],
        ["Date of Birth", scan.get("dob") or "Not Detected"],
        ["Blur Score", str(scan.get("blur_score"))],
        ["AI-Generation Suspect", "Yes" if scan.get("ai_suspect") else "No"],
        ["Face Match", "N/A" if scan.get("face_match") is None else ("Yes" if scan.get("face_match") else "No")],
    ]
    table = Table(data, colWidths=[60 * mm, 100 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3D91")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 14))

    elements.append(Paragraph("Fraud Reasons / Findings:", styles["Heading2"]))
    for reason in scan.get("reasons", []):
        elements.append(Paragraph(f"- {reason}", styles["Normal"]))

    elements.append(Spacer(1, 20))
    elements.append(Paragraph(
        "This report is system-generated based on automated OCR, QR, image forensics "
        "and face verification checks. It should be used as a supporting tool and not "
        "as the sole basis for legal or financial decisions.",
        styles["Italic"]
    ))

    doc.build(elements)
    return output_path