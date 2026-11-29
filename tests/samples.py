"""Generators for sample documents with known content (used by validation tests)."""

from __future__ import annotations

import io

APOLLO_FACTS = {
    "name": "Apollo", "budget": "750000", "manager": "Ravi", "deadline": "15 December 2026",
}
APOLLO_TEXT = (
    "Project Charter\n\n"
    "Project Name: Apollo\n"
    "Project Budget: 750000\n"
    "Project Manager: Ravi\n"
    "Project Deadline: 15 December 2026\n\n"
    "Summary\n\nProject Apollo will migrate the customer billing system to a new "
    "cloud platform. The work is split into three phases: discovery, migration, "
    "and stabilisation."
)
ZEPHYR_TEXT = (
    "Project Charter\n\n"
    "Project Name: Zephyr\n"
    "Project Budget: 120000\n"
    "Project Manager: Meena\n"
    "Project Deadline: 3 March 2027\n\n"
    "Summary\n\nProject Zephyr builds a wind-farm monitoring dashboard for the "
    "operations team in Chennai."
)


def pdf(text: str) -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 545, 790), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def docx() -> bytes:
    from docx import Document

    d = Document()
    d.add_heading("Quarterly Review", level=1)
    d.add_paragraph("The warehouse in Pune shipped 4812 orders in the third quarter.")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Metric", "Value"
    table.cell(1, 0).text, table.cell(1, 1).text = "Return rate", "2.7 percent"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def pptx() -> bytes:
    from pptx import Presentation

    p = Presentation()
    slide = p.slides.add_slide(p.slide_layouts[1])
    slide.shapes.title.text = "Launch Plan"
    slide.placeholders[1].text = "The beta launch is scheduled for week 37."
    slide.notes_slide.notes_text_frame.text = "Speaker note: mention the Lisbon pilot."
    buf = io.BytesIO()
    p.save(buf)
    return buf.getvalue()


def xlsx() -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Name", "Region", "Revenue"])
    for row in (["Alice", "East", 120], ["Bob", "West", 80], ["Carol", "East", 200]):
        ws.append(row)
    ws2 = wb.create_sheet("Targets")
    ws2.append(["Region", "Target"])
    ws2.append(["East", 300])
    ws2.append(["West", 150])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


CSV = b"Name,Region,Revenue\nAlice,East,120\nBob,West,80\nCarol,East,200\n"
HTML = (b"<html><head><title>t</title><script>var hidden='SCRIPTSECRET';</script></head>"
        b"<body><h1>Maintenance Notice</h1><p>The Oslo data centre closes on 9 May.</p></body></html>")
TXT = b"Memo: the cafeteria on floor 6 reopens on Monday with a new vendor called Saffron Table."


def png_with_text(text: str = "INVOICE 90210") -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 160), "white")
    ImageDraw.Draw(img).text((20, 60), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def large_text(paragraphs: int = 1200) -> bytes:
    """~250 KB of filler with one needle fact in the middle."""
    filler = ("Section {i}. The logistics team reviewed routine shipment schedules, "
              "warehouse capacity and carrier performance for the period. No exceptional "
              "events were recorded and all service levels were met.\n\n")
    parts = [filler.format(i=i) for i in range(paragraphs)]
    parts[paragraphs // 2] = ("Section special. The emergency override passphrase for the "
                              "Rotterdam depot is CRIMSON-OTTER-58.\n\n")
    return "".join(parts).encode()
