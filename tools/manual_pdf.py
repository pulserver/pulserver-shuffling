"""Render the release manual from its Markdown source."""

import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table,
    TableStyle, Preformatted,
)


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2" color="#1a6470">\1</a>', text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def render(source, destination, version):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Prose", fontName="Helvetica", fontSize=9.5,
                              leading=13, spaceAfter=6, alignment=TA_JUSTIFY))
    styles.add(ParagraphStyle("Cell", fontSize=8, leading=11))
    styles.add(ParagraphStyle("CodeBlock", fontName="Courier", fontSize=7.5,
                              leading=11, backColor=colors.HexColor("#f1f5f6"),
                              borderPadding=8, spaceBefore=5, spaceAfter=12))
    for level in (1, 2, 3):
        styles[f"Heading{level}"].textColor = colors.HexColor("#174d58")
        styles[f"Heading{level}"].keepWithNext = True
    story = []
    lines = source.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                # Commands retain explicit continuation lines in the source.
                code.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(code), styles["CodeBlock"], maxLineLength=96))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[: -]+", x) for x in cells):
                    rows.append([Paragraph(inline(x), styles["Cell"]) for x in cells])
                i += 1
            table = Table(rows, colWidths=[(A4[0] - 100) / len(rows[0])] * len(rows[0]), repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f1f3")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#82a4aa")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.extend([table, Spacer(1, 10)])
            continue
        elif line.startswith("#"):
            level = min(3, len(line) - len(line.lstrip("#")))
            story.append(Paragraph(inline(line.lstrip("# ")), styles[f"Heading{level}"]))
            if level == 1:
                story.append(Paragraph(f"Release {html.escape(version)}", styles["Prose"]))
                story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#82a4aa")))
        elif line.startswith("- "):
            story.append(Paragraph(inline(line[2:]), styles["Prose"], bulletText="-"))
        else:
            paragraph = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith(("#", "|", "```", "- ")):
                i += 1
                paragraph.append(lines[i])
            story.append(Paragraph(inline(" ".join(paragraph)), styles["Prose"]))
        i += 1
    destination.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#53666b"))
        canvas.drawString(50, 30, "Pulserver plugin manual")
        canvas.drawRightString(A4[0] - 50, 30, str(document.page))

    document = SimpleDocTemplate(str(destination), pagesize=A4, rightMargin=50,
                                leftMargin=50, topMargin=42, bottomMargin=48,
                                title=source.read_text().splitlines()[0].lstrip("# "))
    document.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    render(args.source, args.destination, args.version.removeprefix("v"))
