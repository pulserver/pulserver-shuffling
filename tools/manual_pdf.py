"""Render the release manual from its Markdown source."""

import argparse
import html
import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table,
    TableStyle, Preformatted, KeepTogether,
)


def inline(text):
    """Return PDF paragraph markup for inline Markdown."""
    text = html.escape(text)
    text = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2" color="#1a6470">\1</a>', text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def render(source, destination, version, package=None):
    """Write a release PDF with resolved filenames and version fields.

    Parameters
    ----------
    source : pathlib.Path
        Markdown manual source.
    destination : pathlib.Path
        PDF output path.
    version : str
        Package version, optionally prefixed by ``v``.
    package : str or None
        Distribution name; None reads the plugin configuration.
    """
    version = version.removeprefix("v")
    config = source.parent.parent / "plugin-release.json"
    package = package or (json.loads(config.read_text(encoding="utf-8"))["name"] if config.is_file() else source.stem)
    text = source.read_text(encoding="utf-8")
    for token, value in {"version": version, "package": package,
                         "archive": f"{package}-{version}.run"}.items():
        text = text.replace("{{" + token + "}}", value)
    if re.search(r"\{\{[^}]+\}\}", text):
        raise ValueError("unresolved release field in manual")
    title = text.splitlines()[0].lstrip("# ")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Prose", fontName="Helvetica", fontSize=10,
                              leading=14, spaceAfter=6, alignment=TA_JUSTIFY,
                              allowWidows=0, allowOrphans=0))
    styles.add(ParagraphStyle("Cell", fontName="Helvetica", fontSize=9, leading=12))
    styles.add(ParagraphStyle("Meta", fontName="Helvetica", fontSize=9, leading=13,
                              textColor=colors.HexColor("#57606a"), spaceAfter=12))
    styles.add(ParagraphStyle("CodeBlock", fontName="Courier", fontSize=8.3,
                              leading=11.5, backColor=colors.HexColor("#f6f8fa"),
                              borderPadding=8, leftIndent=8, rightIndent=8,
                              spaceBefore=3, spaceAfter=12))
    for level in (1, 2, 3):
        styles[f"Heading{level}"].textColor = colors.HexColor("#24292f")
        styles[f"Heading{level}"].fontName = "Helvetica-Bold"
        styles[f"Heading{level}"].keepWithNext = True
    styles["Heading1"].fontSize, styles["Heading1"].leading = 21, 26
    styles["Heading2"].fontSize, styles["Heading2"].leading = 12, 16
    styles["Heading2"].spaceBefore, styles["Heading2"].spaceAfter = 12, 6
    styles["Heading3"].fontSize, styles["Heading3"].leading = 10, 14
    story = []
    lines = text.splitlines()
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
                if stringWidth(lines[i], "Courier", 8.3) > A4[0] - 116:
                    raise ValueError(f"manual command is too wide: {lines[i]}")
                code.append(lines[i])
                i += 1
            if i == len(lines):
                raise ValueError("unclosed code block in manual")
            story.append(KeepTogether([Preformatted("\n".join(code), styles["CodeBlock"])]))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[: -]+", x) for x in cells):
                    rows.append([Paragraph(inline(f"**{x}**" if not rows else x), styles["Cell"]) for x in cells])
                i += 1
            count = len(rows[0])
            fractions = (0.46, 0.54) if count == 2 else ((0.39, 0.36, 0.25) if count == 3 else [1 / count] * count)
            table = Table(rows, colWidths=[(A4[0] - 100) * f for f in fractions], repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f6f8fa")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#d8dee4")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#d8dee4")),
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
                story.append(Paragraph(f"Plugin manual | Release {html.escape(version)}", styles["Meta"]))
                story.extend([HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#356a57")), Spacer(1, 12)])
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
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#57606a"))
        if document.page > 1:
            canvas.drawString(50, A4[1] - 29, title)
            canvas.drawRightString(A4[0] - 50, A4[1] - 29, f"Release {version}")
        canvas.setStrokeColor(colors.HexColor("#d8dee4"))
        canvas.setLineWidth(0.5)
        canvas.line(50, 39, A4[0] - 50, 39)
        canvas.drawString(50, 26, "Pulserver | " + package + " | MIT")
        canvas.drawRightString(A4[0] - 50, 26, str(document.page))
        canvas.restoreState()

    document = SimpleDocTemplate(str(destination), pagesize=A4, rightMargin=50,
                                leftMargin=50, topMargin=49, bottomMargin=53,
                                title=title, author="Pulserver contributors",
                                subject=f"{package} {version}: installation and use")
    document.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--package")
    args = parser.parse_args()
    render(args.source, args.destination, args.version.removeprefix("v"), args.package)
