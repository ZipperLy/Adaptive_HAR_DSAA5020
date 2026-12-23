"""Prepend an AdaptiveHAR Project Overview slide onto the user's 4-slide deck."""

from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PPTX = Path(os.environ.get("ADAPTIVEHAR_SOURCE_PPTX", PROJECT_ROOT / "AdaptiveHAR_Slides_4pages.pptx"))
OUT_PPTX = PROJECT_ROOT / "AdaptiveHAR_Slides_5pages.pptx"
PREVIEW_PNG = PROJECT_ROOT / "tmp" / "slide1_preview.png"

# Color palette matching the existing 4 slides
NAVY = RGBColor(0x0F, 0x17, 0x2A)       # Title dark slate/navy
HEADER_NAVY = RGBColor(0x1E, 0x3A, 0x5F)
BLUE = RGBColor(0x00, 0x70, 0xC0)       # Section & subtitle accent blue
GREEN = RGBColor(0x33, 0x99, 0x66)      # Section accent green
SLATE_TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED_GRAY = RGBColor(0x64, 0x74, 0x8B)
CARD_BLUE_BG = RGBColor(0xCC, 0xEC, 0xFF)
CARD_GREEN_BG = RGBColor(0xDF, 0xF3, 0xEA)
FLOW_BG_1 = RGBColor(0xE6, 0xF2, 0xFA)
FLOW_BD_1 = RGBColor(0x4C, 0x72, 0xB0)
FLOW_BG_2 = RGBColor(0xE6, 0xF5, 0xEC)
FLOW_BD_2 = RGBColor(0x33, 0x99, 0x66)
FLOW_BG_3 = RGBColor(0xFD, 0xF0, 0xE6)
FLOW_BD_3 = RGBColor(0xDD, 0x84, 0x52)
FLOW_BG_4 = RGBColor(0xED, 0xF2, 0xF7)
FLOW_BD_4 = RGBColor(0x1E, 0x3A, 0x5F)
TBL_BODY_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _assert_adaptivehar_env() -> None:
    if "adaptivehar" not in sys.executable.lower():
        raise RuntimeError(
            f"Expected execution inside 'adaptivehar' conda environment, got '{sys.executable}'."
        )


def _set_cell_border(cell, border_color: str = "CBD5E1", border_width_emu: str = "6350") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        existing = tcPr.find(qn(f"a:{edge}"))
        if existing is not None:
            tcPr.remove(existing)
        ln = tcPr.makeelement(qn(f"a:{edge}"), {"w": border_width_emu, "cap": "flat", "cmpd": "sng", "algn": "ctr"})
        solid = ln.makeelement(qn("a:solidFill"))
        solid.append(solid.makeelement(qn("a:srgbClr"), {"val": border_color}))
        ln.append(solid)
        tcPr.append(ln)


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_name: str,
    font_size: float,
    color: RGBColor,
    bold: bool = False,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.0)
    tf.margin_bottom = Inches(0.0)
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    bg_color: RGBColor,
    lead: str,
    body: str,
    lead_color: RGBColor = NAVY,
) -> None:
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shp.adjustments[0] = 0.14
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg_color
    shp.line.color.rgb = bg_color
    shp.line.width = Pt(0.75)

    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)

    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r1 = p.add_run()
    r1.text = lead + " "
    r1.font.name = "Arial"
    r1.font.size = Pt(11.5)
    r1.font.bold = True
    r1.font.color.rgb = lead_color

    r2 = p.add_run()
    r2.text = body
    r2.font.name = "Arial"
    r2.font.size = Pt(11.2)
    r2.font.bold = False
    r2.font.color.rgb = SLATE_TEXT


def _add_flow_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    bg_color: RGBColor,
    border_color: RGBColor,
    title: str,
    lines: List[str],
) -> None:
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shp.adjustments[0] = 0.14
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg_color
    shp.line.color.rgb = border_color
    shp.line.width = Pt(1.5)

    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.10)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)

    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.LEFT
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = "Arial"
    r0.font.size = Pt(11.5)
    r0.font.bold = True
    r0.font.color.rgb = border_color

    for ln in lines:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(1.5)
        r = p.add_run()
        r.text = f"• {ln}"
        r.font.name = "Arial"
        r.font.size = Pt(9.8)
        r.font.color.rgb = SLATE_TEXT


def _add_right_arrow(slide, left: float, top: float, width: float, height: float) -> None:
    arr = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    arr.fill.solid()
    arr.fill.fore_color.rgb = MUTED_GRAY
    arr.line.fill.background()


def build_overview_slide(prs: Presentation) -> None:
    """Create the Project Overview slide on BLANK layout and move it to index 0."""
    blank_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(blank_layout)

    # Title & Subtitle (matches existing slides' left=0.67", top=0.77" & Inter 28.5 pt)
    _add_textbox(
        slide,
        left=0.67,
        top=0.77,
        width=12.00,
        height=0.55,
        text="AdaptiveHAR: Project Overview",
        font_name="Inter",
        font_size=28.5,
        color=NAVY,
        bold=True,
    )
    _add_textbox(
        slide,
        left=0.67,
        top=1.34,
        width=12.00,
        height=0.34,
        text="Robust & Quality-Aware Adaptive Inference for Wearable Human Activity Recognition",
        font_name="Inter",
        font_size=14.5,
        color=BLUE,
        bold=False,
    )

    # Section Headers
    _add_textbox(
        slide,
        left=0.67,
        top=1.78,
        width=5.75,
        height=0.30,
        text="Motivation & Research Gap",
        font_name="Arial",
        font_size=15.5,
        color=BLUE,
        bold=True,
    )
    _add_textbox(
        slide,
        left=6.72,
        top=1.78,
        width=5.95,
        height=0.30,
        text="Core Objectives & Contributions",
        font_name="Arial",
        font_size=15.5,
        color=GREEN,
        bold=True,
    )

    # Left Column Cards (#CCECFF)
    left_cards = [
        (
            "Real-World Fragility:",
            "Wearable IMU streams suffer from Gaussian noise, missing bursts, complete sensor failure, and cross-subject shift.",
        ),
        (
            "Backbone (EfficientHAR-Lite):",
            "Lightweight 3-block residual 1D-CNN with multi-exit classifiers—strong baseline, yet vulnerable to corrupted sensors.",
        ),
        (
            "Two Core Gaps:",
            "Lacks signal-quality monitoring & failure training; current early-exit executes all blocks before selecting an exit.",
        ),
    ]
    for idx, (lead, body) in enumerate(left_cards):
        _add_card(
            slide,
            left=0.67,
            top=2.14 + idx * 0.78,
            width=5.75,
            height=0.68,
            bg_color=CARD_BLUE_BG,
            lead=lead,
            body=body,
        )

    # Right Column Cards (#DFF3EA)
    right_cards = [
        (
            "1. Leakage-Free Data & Augmentation (Next Slides →):",
            "Audited 6/1/2 PAMAP2 split, pre-imputation mask, plus physics & 1D-diffusion training expansion.",
        ),
        (
            "2. Sensor-Group Dropout Training:",
            "Randomly mask 1 full IMU group (Wrist / Chest / Ankle) during training to survive single-sensor failure.",
        ),
        (
            "3. Quality-Aware Staged Inference:",
            "Lightweight rule / decision-tree controller (zero LLM latency) enabling true block-by-block compute skipping.",
        ),
    ]
    for idx, (lead, body) in enumerate(right_cards):
        _add_card(
            slide,
            left=6.72,
            top=2.14 + idx * 0.78,
            width=5.95,
            height=0.68,
            bg_color=CARD_GREEN_BG,
            lead=lead,
            body=body,
        )

    # 4-Stage End-to-End Pipeline Flow
    _add_textbox(
        slide,
        left=0.67,
        top=4.50,
        width=12.00,
        height=0.25,
        text="End-to-End AdaptiveHAR Pipeline",
        font_name="Arial",
        font_size=13.0,
        color=NAVY,
        bold=True,
    )

    flow_specs = [
        (
            "1. Quality Monitor",
            ["Pre-imputation missing_mask", "Flatline & HF noise checks"],
            FLOW_BG_1,
            FLOW_BD_1,
        ),
        (
            "2. Robust 1D-CNN",
            ["3-block ResNet-1D backbone", "IMU-group dropout training"],
            FLOW_BG_2,
            FLOW_BD_2,
        ),
        (
            "3. Policy Controller",
            ["Signal quality + exit conf.", "Rule-based → Decision Tree"],
            FLOW_BG_3,
            FLOW_BD_3,
        ),
        (
            "4. Staged Harness",
            ["True block-by-block skip", "Max-depth guard & cost log"],
            FLOW_BG_4,
            FLOW_BD_4,
        ),
    ]
    box_w = 2.76
    gap = 0.32
    box_top = 4.79
    box_h = 0.88
    for i, (ftitle, flines, fbg, fbd) in enumerate(flow_specs):
        bx = 0.67 + i * (box_w + gap)
        _add_flow_box(slide, bx, box_top, box_w, box_h, fbg, fbd, ftitle, flines)
        if i < len(flow_specs) - 1:
            _add_right_arrow(slide, bx + box_w + 0.05, box_top + 0.31, 0.22, 0.26)

    # Bottom Compact Summary Table
    tbl_shape = slide.shapes.add_table(2, 4, Inches(0.67), Inches(5.82), Inches(12.00), Inches(0.98))
    tbl = tbl_shape.table
    col_widths = [3.10, 3.05, 3.05, 2.80]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    tbl.rows[0].height = Inches(0.34)
    tbl.rows[1].height = Inches(0.64)

    headers = [
        "Benchmark & Task",
        "Primary Metrics",
        "Evaluation Protocol",
        "Team Division (3 Members)",
    ]
    bodies = [
        "UCI PAMAP2 (12 Protocol classes, 18 IMU ch, 50 Hz, 128-step)",
        "Macro-F1, Robustness Drop (ΔF1), Latency (Avg/P95) & Exit Ratio",
        "Clean + 3 Corruptions × 3 Levels; Val-only tuning, Locked Test",
        "Data & Corruption · Model Training · Controller & Evaluation",
    ]

    for ci in range(4):
        c_hdr = tbl.cell(0, ci)
        c_hdr.fill.solid()
        c_hdr.fill.fore_color.rgb = HEADER_NAVY
        c_hdr.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_border(c_hdr, "FFFFFF", "6350")
        p_h = c_hdr.text_frame.paragraphs[0]
        p_h.alignment = PP_ALIGN.LEFT
        r_h = p_h.add_run()
        r_h.text = headers[ci]
        r_h.font.name = "Arial"
        r_h.font.size = Pt(10.5)
        r_h.font.bold = True
        r_h.font.color.rgb = WHITE

        c_bdy = tbl.cell(1, ci)
        c_bdy.fill.solid()
        c_bdy.fill.fore_color.rgb = TBL_BODY_BG
        c_bdy.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_border(c_bdy, "CBD5E1", "6350")
        p_b = c_bdy.text_frame.paragraphs[0]
        p_b.alignment = PP_ALIGN.LEFT
        r_b = p_b.add_run()
        r_b.text = bodies[ci]
        r_b.font.name = "Arial"
        r_b.font.size = Pt(9.8)
        r_b.font.color.rgb = SLATE_TEXT

    # Move newly added slide from last index to index 0
    sldIdLst = prs.slides._sldIdLst
    new_sld_id = sldIdLst[-1]
    sldIdLst.remove(new_sld_id)
    sldIdLst.insert(0, new_sld_id)


def verify_output_pptx(out_path: Path) -> List[str]:
    """Verify 5-slide structure, slide order, and overlap-free geometry on Slide 1."""
    prs = Presentation(str(out_path))
    assert len(prs.slides) == 5, f"Expected 5 slides, got {len(prs.slides)}"

    slide_titles: List[str] = []
    for idx, s in enumerate(prs.slides, start=1):
        texts = []
        for shp in s.shapes:
            if shp.has_text_frame:
                t = shp.text_frame.text.strip().replace("\n", " ")
                if t:
                    texts.append(t)
        slide_titles.append(texts[0] if texts else "(no text)")

    # Verify Slide 1 bounding boxes do not overlap and stay inside safe margins
    s1 = prs.slides[0]
    boxes: List[Tuple[str, float, float, float, float]] = []
    for shp in s1.shapes:
        l = shp.left / 914400.0
        t = shp.top / 914400.0
        r = (shp.left + shp.width) / 914400.0
        b = (shp.top + shp.height) / 914400.0
        assert 0.5 <= l and r <= 12.85, f"Shape out of horizontal bounds: {(l, r)}"
        assert 0.65 <= t and b <= 6.95, f"Shape out of vertical bounds: {(t, b)}"
        boxes.append((shp.name, l, t, r, b))

    for i in range(len(boxes)):
        n1, l1, t1, r1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            n2, l2, t2, r2, b2 = boxes[j]
            ox = min(r1, r2) - max(l1, l2)
            oy = min(b1, b2) - max(t1, t2)
            assert not (ox > 0.01 and oy > 0.01), (
                f"Overlap between {n1} {boxes[i][1:]} and {n2} {boxes[j][1:]}"
            )

    return slide_titles


def render_slide1_preview(out_path: Path, preview_png: Path) -> None:
    """Render an accurate geometric preview of Slide 1 shapes and text boxes."""
    prs = Presentation(str(out_path))
    s1 = prs.slides[0]
    w_in = prs.slide_width / 914400.0
    h_in = prs.slide_height / 914400.0

    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=150, facecolor="white")
    ax.set_xlim(0, w_in)
    ax.set_ylim(h_in, 0)
    ax.axis("off")
    ax.set_facecolor("white")

    for shp in s1.shapes:
        x = shp.left / 914400.0
        y = shp.top / 914400.0
        w = shp.width / 914400.0
        h = shp.height / 914400.0

        if shp.has_table:
            tbl = shp.table
            col_ws = [c.width / 914400.0 for c in tbl.columns]
            row_hs = [r.height / 914400.0 for r in tbl.rows]
            cy = y
            for ri, rh in enumerate(row_hs):
                cx = x
                for ci, cw in enumerate(col_ws):
                    cell = tbl.cell(ri, ci)
                    fc = "#1E3A5F" if ri == 0 else "#F8FAFC"
                    tc = "white" if ri == 0 else "#1E293B"
                    ec = "#FFFFFF" if ri == 0 else "#CBD5E1"
                    rect = patches.Rectangle((cx, cy), cw, rh, facecolor=fc, edgecolor=ec, linewidth=0.8)
                    ax.add_patch(rect)
                    wrapped_cell = textwrap.fill(cell.text_frame.text, width=max(16, int(cw * 14.5)))
                    ax.text(
                        cx + 0.08,
                        cy + rh / 2.0,
                        wrapped_cell,
                        fontsize=8.6 if ri == 0 else 8.0,
                        fontweight="bold" if ri == 0 else "normal",
                        color=tc,
                        va="center",
                        ha="left",
                    )
                    cx += cw
                cy += rh
            continue

        # Filled shapes
        try:
            fill_rgb = shp.fill.fore_color.rgb
            fc = f"#{fill_rgb}"
        except Exception:
            fc = "none"

        try:
            line_rgb = shp.line.color.rgb
            ec = f"#{line_rgb}"
        except Exception:
            ec = "none"

        if shp.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE and shp.auto_shape_type == MSO_SHAPE.RIGHT_ARROW:
            ax.annotate(
                "",
                xy=(x + w, y + h / 2.0),
                xytext=(x, y + h / 2.0),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.2, color="#64748B"),
            )
            continue

        if fc != "none":
            box = patches.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=fc,
                edgecolor=ec if ec != "none" else fc,
                linewidth=1.2,
            )
            ax.add_patch(box)

        if shp.has_text_frame and shp.text_frame.text.strip():
            txt = shp.text_frame.text
            p0 = shp.text_frame.paragraphs[0]
            r0 = p0.runs[0] if p0.runs else None
            fs = (r0.font.size.pt if (r0 and r0.font.size) else 11) * 0.85
            bold = bool(r0 and r0.font.bold)
            try:
                col = f"#{r0.font.color.rgb}"
            except Exception:
                col = "#0F172A"
            if fc == "none":
                ax.text(x, y + h / 2.0, txt, fontsize=fs, fontweight="bold" if bold else "normal", color=col, va="center", ha="left")
            else:
                wrap_chars = max(20, int((w - 0.24) * 12.8))
                wrapped_lines = [textwrap.fill(line, width=wrap_chars) for line in txt.splitlines()]
                ax.text(
                    x + 0.12,
                    y + h / 2.0,
                    "\n".join(wrapped_lines),
                    fontsize=fs * 0.92,
                    color="#1E293B",
                    va="center",
                    ha="left",
                )

    preview_png.parent.mkdir(parents=True, exist_ok=True)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(preview_png, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    _assert_adaptivehar_env()
    if not SRC_PPTX.exists():
        raise FileNotFoundError(f"Source PPTX not found: {SRC_PPTX}")

    prs = Presentation(str(SRC_PPTX))
    build_overview_slide(prs)
    prs.save(str(OUT_PPTX))

    titles = verify_output_pptx(OUT_PPTX)
    render_slide1_preview(OUT_PPTX, PREVIEW_PNG)

    print(f"Saved 5-page deck: {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")
    for idx, t in enumerate(titles, start=1):
        print(f"  Slide {idx}: {t[:85]}")
    print(f"Preview rendered: {PREVIEW_PNG}")


if __name__ == "__main__":
    main()
