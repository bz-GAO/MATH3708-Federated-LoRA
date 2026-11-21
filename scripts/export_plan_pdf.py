"""Export the execution plan Markdown to a Chinese PDF.

Optional dependency: reportlab. Uses a system CJK TrueType font; no network/GPU.
"""
import argparse
from html import escape
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image,
    Preformatted,
)


ROOT = Path(__file__).resolve().parents[1]


def font_runs(text):
    # Droid's fallback font has CJK glyphs but no ordinary Latin alphabet/digits.
    cjk = pdfmetrics.getFont("PlanCJK").face.charToGlyph
    latin = pdfmetrics.getFont("PlanLatin").face.charToGlyph
    runs = []
    for char in text:
        font = "PlanLatin" if ord(char) < 128 or ord(char) not in cjk else "PlanCJK"
        if ord(char) >= 32 and ord(char) not in (latin if font == "PlanLatin" else cjk):
            raise ValueError(f"Missing PDF glyph: {char!r}")
        if runs and runs[-1][0] == font:
            runs[-1][1] += char
        else:
            runs.append([font, char])
    return "".join(f'<font name="{font}">{escape(run)}</font>' for font, run in runs)


def inline(text):
    parts = re.split(r"(\[[^\]]+\]\(https?://[^)]+\)|\*\*.+?\*\*|`[^`]+`)", text)
    out = []
    for part in parts:
        link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", part)
        if link:
            out.append(f'<link href="{escape(link[2], quote=True)}" color="#176b87">{font_runs(link[1])}</link>')
        elif part.startswith("**") and part.endswith("**"):
            out.append(f"<b>{font_runs(part[2:-2])}</b>")
        elif part.startswith("`") and part.endswith("`"):
            out.append(f'<font color="#176b87">{font_runs(part[1:-1])}</font>')
        else:
            out.append(font_runs(part))
    return "".join(out)


def build(source, output, font_path, *, proposal=False):
    pdfmetrics.registerFont(TTFont("PlanCJK", str(font_path)))
    pdfmetrics.registerFontFamily("PlanCJK", normal="PlanCJK", bold="PlanCJK")
    pdfmetrics.registerFont(TTFont("PlanLatin", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("PlanLatinBold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
    pdfmetrics.registerFontFamily("PlanLatin", normal="PlanLatin", bold="PlanLatinBold")
    styles = {
        "body": ParagraphStyle("body", fontName="PlanCJK", fontSize=9.4,
                               leading=14.4, spaceAfter=7, wordWrap="CJK"),
        "title": ParagraphStyle("title", fontName="PlanCJK", fontSize=24,
                                leading=32, spaceAfter=14, textColor=colors.HexColor("#12344a")),
        "h2": ParagraphStyle("h2", fontName="PlanCJK", fontSize=18,
                             leading=25, spaceBefore=3, spaceAfter=13,
                             textColor=colors.HexColor("#12344a"), keepWithNext=True),
        "h3": ParagraphStyle("h3", fontName="PlanCJK", fontSize=11.5,
                             leading=17, spaceBefore=9, spaceAfter=7,
                             textColor=colors.HexColor("#176b87"), keepWithNext=True),
        "cell": ParagraphStyle("cell", fontName="PlanCJK", fontSize=8.6,
                               leading=12.5, wordWrap="CJK"),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8, leading=11),
    }
    width, height = A4
    margin = 46
    content_width = width - 2 * margin
    story = []
    lines = source.read_text(encoding="utf-8").splitlines()
    date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", "\n".join(lines[:5]))
    document_date = date_match.group(0) if date_match else ""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "<!-- pagebreak -->":
            story.append(PageBreak())
            i += 1
            continue
        if line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            story.extend([Preformatted("\n".join(code), styles["code"]), Spacer(1, 8)])
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append([Paragraph(inline(c), styles["cell"]) for c in cells])
                i += 1
            n = len(rows[0])
            ratios = {2: [.27, .73], 3: [.24, .38, .38]}.get(n, [1 / n] * n)
            table = Table(rows, colWidths=[content_width * r for r in ratios],
                          repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfeef3")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f5f8fa"), colors.white]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, 0), (-1, 0), .6, colors.HexColor("#9bbdc9")),
            ]))
            story.extend([table, Spacer(1, 9)])
            continue
        match = re.fullmatch(r"!\[[^\]]*\]\(([^)]+)\)", line)
        if match:
            image_path = source.parent / match.group(1)
            iw, ih = ImageReader(str(image_path)).getSize()
            story.extend([Image(str(image_path), width=content_width,
                                height=content_width * ih / iw), Spacer(1, 8)])
            i += 1
            continue
        for prefix, style in (("### ", "h3"), ("## ", "h2"), ("# ", "title")):
            if line.startswith(prefix):
                story.append(Paragraph(inline(line[len(prefix):]), styles[style]))
                break
        else:
            if line.startswith("- "):
                body = ParagraphStyle("bullet", parent=styles["body"], leftIndent=11,
                                      firstLineIndent=0, bulletIndent=0)
                story.append(Paragraph(inline(line[2:]), body, bulletText="•"))
            else:
                story.append(Paragraph(inline(line), styles["body"]))
        i += 1

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont("PlanLatin", 7.5)
        canvas.setFillColor(colors.HexColor("#6c8090"))
        header = "MATH 3708 / TOPIC 20 / RESEARCH PROPOSAL" if proposal else "MATH3708 / FEDERATED LoRA / EXECUTION PLAN v1"
        canvas.drawString(margin, height - 27, header)
        canvas.drawRightString(width - margin, height - 27, document_date)
        canvas.setStrokeColor(colors.HexColor("#d7e3e8"))
        canvas.line(margin, height - 37, width - margin, height - 37)
        canvas.line(margin, 34, width - margin, 34)
        canvas.setFont("PlanCJK", 7.5)
        canvas.drawString(margin, 21, "课程开题报告" if proposal else "执行前规划 · 未实测项目以正文标注为准")
        canvas.setFont("PlanLatin", 7.5)
        canvas.drawRightString(width - margin, 21, str(doc.page))
        canvas.restoreState()

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=margin,
                            rightMargin=margin, topMargin=52, bottomMargin=47,
                            title="异质客户端上的联邦 LoRA · 开题报告" if proposal else "联邦 LoRA 实验执行计划 v1",
                            author="MATH3708 project")
    doc.build(story, onFirstPage=page, onLaterPages=page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "docs/plan_v1.md")
    parser.add_argument("--output", type=Path, default=ROOT / "plan_v1.pdf")
    parser.add_argument("--proposal", action="store_true", help="Use the course proposal header and PDF metadata")
    parser.add_argument("--font", type=Path,
                        default=Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"))
    args = parser.parse_args()
    build(args.source, args.output, args.font, proposal=args.proposal)
    print(args.output)


if __name__ == "__main__":
    main()
