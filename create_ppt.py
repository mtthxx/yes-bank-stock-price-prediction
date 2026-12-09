"""
create_ppt.py
-------------
Builds a clean, minimalistic, formal 12-slide Insights presentation
(Yes_Bank_Stock_Price_Insights.pptx) using the generated EDA & ML charts
and verified model comparison results.

Usage:
  python create_ppt.py
"""

from pathlib import Path
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


# ---------------------------------------------------------------------------
# Design Tokens (Minimalistic Formal Corporate Theme)
# ---------------------------------------------------------------------------
FONT_FAMILY = "Arial"

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG_CARD = RGBColor(0xF8, 0xFA, 0xFC)
BG_HIGHLIGHT = RGBColor(0xEC, 0xFD, 0xF5)
BORDER_LIGHT = RGBColor(0xE2, 0xE8, 0xF0)

NAVY = RGBColor(0x0B, 0x3D, 0x91)
TEAL = RGBColor(0x1F, 0x7A, 0x6F)
CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)
AMBER = RGBColor(0xB4, 0x53, 0x09)

TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)
TEXT_BODY = RGBColor(0x33, 0x41, 0x55)
TEXT_MUTED = RGBColor(0x64, 0x74, 0x8B)
TEXT_FOOTER = RGBColor(0x94, 0xA3, 0xB8)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN_X = Inches(0.60)
CONTENT_W = Inches(12.133)
TOTAL_SLIDES = 12


# ---------------------------------------------------------------------------
# Reusable Minimal Layout Primitives
# ---------------------------------------------------------------------------
def new_blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = WHITE
    return slide


def add_header(slide, kicker: str, title: str, slide_num: int):
    # Uppercase section kicker
    tb_k = slide.shapes.add_textbox(MARGIN_X, Inches(0.28), CONTENT_W, Inches(0.26))
    tf_k = tb_k.text_frame
    tf_k.word_wrap = True
    tf_k.margin_left = tf_k.margin_top = tf_k.margin_right = tf_k.margin_bottom = 0
    p_k = tf_k.paragraphs[0]
    r_k = p_k.add_run()
    r_k.text = kicker.upper()
    r_k.font.name = FONT_FAMILY
    r_k.font.size = Pt(9.5)
    r_k.font.bold = True
    r_k.font.color.rgb = TEXT_MUTED

    # Slide title
    tb_t = slide.shapes.add_textbox(MARGIN_X, Inches(0.50), CONTENT_W, Inches(0.48))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = title
    r_t.font.name = FONT_FAMILY
    r_t.font.size = Pt(21)
    r_t.font.bold = True
    r_t.font.color.rgb = NAVY

    # Hairline rule + short navy accent
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN_X, Inches(1.04), CONTENT_W, Inches(0.015))
    rule.fill.solid()
    rule.fill.fore_color.rgb = BORDER_LIGHT
    rule.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN_X, Inches(1.03), Inches(1.15), Inches(0.035))
    accent.fill.solid()
    accent.fill.fore_color.rgb = NAVY
    accent.line.fill.background()

    # Subtle footer
    tb_fl = slide.shapes.add_textbox(MARGIN_X, Inches(7.06), Inches(9.0), Inches(0.28))
    tf_fl = tb_fl.text_frame
    tf_fl.margin_left = tf_fl.margin_top = tf_fl.margin_right = tf_fl.margin_bottom = 0
    p_fl = tf_fl.paragraphs[0]
    r_fl = p_fl.add_run()
    r_fl.text = "Yes Bank Stock Closing Price Prediction  |  Machine Learning Capstone Insights"
    r_fl.font.name = FONT_FAMILY
    r_fl.font.size = Pt(8.5)
    r_fl.font.color.rgb = TEXT_FOOTER

    tb_fr = slide.shapes.add_textbox(Inches(11.333), Inches(7.06), Inches(1.40), Inches(0.28))
    tf_fr = tb_fr.text_frame
    tf_fr.margin_left = tf_fr.margin_top = tf_fr.margin_right = tf_fr.margin_bottom = 0
    p_fr = tf_fr.paragraphs[0]
    p_fr.alignment = PP_ALIGN.RIGHT
    r_fr = p_fr.add_run()
    r_fr.text = f"{slide_num:02d} / {TOTAL_SLIDES:02d}"
    r_fr.font.name = FONT_FAMILY
    r_fr.font.size = Pt(8.5)
    r_fr.font.bold = True
    r_fr.font.color.rgb = TEXT_MUTED


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = BG_CARD,
    border_color: RGBColor = BORDER_LIGHT,
    top_accent: RGBColor | None = None,
):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = border_color
    card.line.width = Pt(0.75)

    if top_accent is not None:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left + 0.02), Inches(top), Inches(width - 0.04), Inches(0.055)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = top_accent
        bar.line.fill.background()
    return card


def add_text_block(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str | None = None,
    bullets: list[str] | None = None,
    body: str | None = None,
    heading_color: RGBColor = NAVY,
    heading_size: float = 13.0,
    body_size: float = 11.5,
    space_after: float = 5.0,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    first = True
    if heading:
        p = tf.paragraphs[0]
        first = False
        p.space_after = Pt(5)
        r = p.add_run()
        r.text = heading
        r.font.name = FONT_FAMILY
        r.font.size = Pt(heading_size)
        r.font.bold = True
        r.font.color.rgb = heading_color

    if body:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = body
        r.font.name = FONT_FAMILY
        r.font.size = Pt(body_size)
        r.font.color.rgb = TEXT_BODY

    if bullets:
        for item in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(space_after)
            # Optional "Bold Lead: rest" formatting
            if "::" in item:
                lead, rest = item.split("::", 1)
                r0 = p.add_run()
                r0.text = "•  " + lead.strip() + ": "
                r0.font.name = FONT_FAMILY
                r0.font.size = Pt(body_size)
                r0.font.bold = True
                r0.font.color.rgb = TEXT_DARK

                r1 = p.add_run()
                r1.text = rest.strip()
                r1.font.name = FONT_FAMILY
                r1.font.size = Pt(body_size)
                r1.font.color.rgb = TEXT_BODY
            else:
                r = p.add_run()
                r.text = "•  " + item
                r.font.name = FONT_FAMILY
                r.font.size = Pt(body_size)
                r.font.color.rgb = TEXT_BODY
    return tb


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    sublabel: str = "",
    accent: RGBColor = NAVY,
):
    add_card(slide, left, top, width, height, fill_color=BG_CARD, border_color=BORDER_LIGHT, top_accent=accent)
    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.14), Inches(width - 0.32), Inches(height - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.space_after = Pt(2)
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT_FAMILY
    r1.font.size = Pt(20)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.space_after = Pt(1)
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(10.5)
    r2.font.bold = True
    r2.font.color.rgb = TEXT_DARK

    if sublabel:
        p3 = tf.add_paragraph()
        r3 = p3.add_run()
        r3.text = sublabel
        r3.font.name = FONT_FAMILY
        r3.font.size = Pt(9.0)
        r3.font.color.rgb = TEXT_MUTED


def add_fitted_picture(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_width: float,
    max_height: float,
    with_frame: bool = True,
):
    """Place an image centered inside (left, top, max_width, max_height) preserving exact aspect ratio."""
    if not img_path.exists():
        raise FileNotFoundError(f"Missing chart image: {img_path}")

    if with_frame:
        frame = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(max_width), Inches(max_height)
        )
        frame.adjustments[0] = 0.02
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER_LIGHT
        frame.line.width = Pt(0.75)

    pad = 0.08 if with_frame else 0.0
    avail_w = max_width - 2 * pad
    avail_h = max_height - 2 * pad

    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / px_h

    if avail_w / avail_h > ratio:
        pic_h = avail_h
        pic_w = pic_h * ratio
    else:
        pic_w = avail_w
        pic_h = pic_w / ratio

    pic_left = left + (max_width - pic_w) / 2.0
    pic_top = top + (max_height - pic_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(pic_left), Inches(pic_top), Inches(pic_w), Inches(pic_h))


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 10.0,
    highlight_row_idx: int | None = None,
    align_cols: list[PP_ALIGN] | None = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table

    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    # Header row
    for c_idx, text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = align_cols[c_idx] if align_cols else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = text
        r.font.name = FONT_FAMILY
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        is_hi = highlight_row_idx is not None and r_idx == highlight_row_idx
        row_bg = BG_HIGHLIGHT if is_hi else (WHITE if r_idx % 2 == 0 else BG_CARD)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            p = cell.text_frame.paragraphs[0]
            p.alignment = align_cols[c_idx] if align_cols else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_FAMILY
            r.font.size = Pt(font_size)
            r.font.bold = is_hi or (c_idx == 0)
            r.font.color.rgb = TEAL if (is_hi and c_idx == 0) else TEXT_DARK
    return table_shape


# ---------------------------------------------------------------------------
# Slide Builders (1 - 12)
# ---------------------------------------------------------------------------
def build_presentation(output_path: str = "Yes_Bank_Stock_Price_Insights.pptx"):
    charts_dir = Path("outputs/charts")
    results_csv = Path("outputs/model_comparison_results.csv")
    if not results_csv.exists():
        raise FileNotFoundError("Run 'python main.py' first to generate outputs/model_comparison_results.csv and charts.")

    results_df = pd.read_csv(results_csv)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # =========================================================================
    # SLIDE 1: MINIMAL FORMAL COVER
    # =========================================================================
    s1 = new_blank_slide(prs)

    # Clean left vertical navy stripe
    left_stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), SLIDE_H)
    left_stripe.fill.solid()
    left_stripe.fill.fore_color.rgb = NAVY
    left_stripe.line.fill.background()

    # Subtle top-right accent tag
    add_text_block(
        s1, 1.05, 1.45, 11.2, 0.35,
        body="MACHINE LEARNING CAPSTONE  |  REGRESSION & EDA INSIGHTS",
        body_size=11,
    )
    # Recolor kicker
    s1.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
    s1.shapes[-1].text_frame.paragraphs[0].runs[0].font.color.rgb = TEAL

    # Main Title
    tb_title = s1.shapes.add_textbox(Inches(1.05), Inches(1.92), Inches(11.2), Inches(1.45))
    tf_title = tb_title.text_frame
    tf_title.word_wrap = True
    tf_title.margin_left = tf_title.margin_top = 0
    p_t = tf_title.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = "Yes Bank Stock Closing\nPrice Prediction"
    r_t.font.name = FONT_FAMILY
    r_t.font.size = Pt(40)
    r_t.font.bold = True
    r_t.font.color.rgb = NAVY

    # Short horizontal divider
    div1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.05), Inches(3.62), Inches(1.60), Inches(0.055))
    div1.fill.solid()
    div1.fill.fore_color.rgb = TEAL
    div1.line.fill.background()

    # Subtitle
    tb_sub = s1.shapes.add_textbox(Inches(1.05), Inches(3.86), Inches(10.5), Inches(0.85))
    tf_sub = tb_sub.text_frame
    tf_sub.word_wrap = True
    tf_sub.margin_left = tf_sub.margin_top = 0
    p_s = tf_sub.paragraphs[0]
    r_s = p_s.add_run()
    r_s.text = (
        "Analyzing 15 years of monthly OHLC price behavior across pre-crisis growth and the "
        "post-2018 governance shock, and forecasting closing prices with regularized regression."
    )
    r_s.font.name = FONT_FAMILY
    r_s.font.size = Pt(15)
    r_s.font.color.rgb = TEXT_BODY

    # Bottom 4 minimal summary cards on cover
    cover_kpis = [
        ("185 Months", "Jul 2005 – Nov 2020", "Complete IPO-to-crisis history", NAVY),
        ("Rs. 404 -> Rs. 5.55", "-98.6% Peak-to-Trough", "Sep 2018 Rana Kapoor shock", CRIMSON),
        ("VIF < 1.85", "Multicollinearity Solved", "Down from raw OHLC VIF 81.9", TEAL),
        ("R² = 0.9875", "Tuned ElasticNet Winner", "Unseen test RMSE: Rs. 14.35", NAVY),
    ]
    for idx, (val, lbl, sub, col) in enumerate(cover_kpis):
        add_kpi_card(s1, 1.05 + idx * 2.95, 5.25, 2.75, 1.30, val, lbl, sub, accent=col)

    # =========================================================================
    # SLIDE 2: BUSINESS CONTEXT & PROJECT ARCHITECTURE
    # =========================================================================
    s2 = new_blank_slide(prs)
    add_header(s2, "01  |  Executive Overview", "Business Context & Project Architecture", 2)

    # Left Card: Business Context & Objective
    add_card(s2, 0.60, 1.28, 6.25, 3.60, top_accent=NAVY)
    add_text_block(
        s2, 0.82, 1.48, 5.80, 3.25,
        heading="Business Problem & Objective",
        bullets=[
            "Context:: Since September 2018, Yes Bank faced a major corporate governance crisis involving former CEO Rana Kapoor, NPA under-reporting, and an RBI moratorium in March 2020.",
            "Core Objective:: Predict the monthly Closing Price (Close) using historical monthly OHLC prices (Open, High, Low, Close) from July 2005 to November 2020.",
            "Stress-Test Question:: Evaluate whether quantitative ML regression models can remain accurate and reliable during an unprecedented structural stock collapse.",
            "Key Libraries:: Pandas, NumPy, Matplotlib, Seaborn, SciPy, Statsmodels, and Scikit-Learn.",
        ],
        body_size=11.5,
        space_after=8.0,
    )

    # Right 2x2 KPI Cards
    add_kpi_card(s2, 7.10, 1.28, 2.70, 1.68, "185 x 5", "Clean Dataset", "0 missing values, 0 duplicates", NAVY)
    add_kpi_card(s2, 10.03, 1.28, 2.70, 1.68, "Rs. 367.90", "All-Time Peak Close", "Reached Jul-18 (High Rs. 404)", TEAL)
    add_kpi_card(s2, 7.10, 3.20, 2.70, 1.68, "-96% Crash", "Post-2018 Drawdown", "Closed Rs. 11.95–14.67 in 2020", CRIMSON)
    add_kpi_card(s2, 10.03, 3.20, 2.70, 1.68, "5 Models", "Chronological Test", "Nov-17 to Nov-20 unseen split", NAVY)

    # Bottom Strip: 6-Step Project Architecture Flow
    add_text_block(s2, 0.60, 5.10, 12.13, 0.30, heading="End-to-End Project Architecture", heading_size=12.5)
    steps = [
        ("1. EDA", "15 UBM charts,\ncandlesticks & MAs"),
        ("2. Clean-Up", "Date parsing, nulls\n& outlier audit"),
        ("3. Feature Eng.", "Orthogonal log ratios\n(VIF 81.9 -> <1.85)"),
        ("4. Pre-Process", "Log target transform\n& StandardScaler"),
        ("5. Modeling", "Chronological split,\n5 models & CV tuning"),
        ("6. Explainability", "Permutation & coef\nimportance + joblib"),
    ]
    step_w = 1.88
    gap = 0.17
    for idx, (st_title, st_desc) in enumerate(steps):
        sx = 0.60 + idx * (step_w + gap)
        add_card(s2, sx, 5.45, step_w, 1.32, fill_color=BG_CARD, border_color=BORDER_LIGHT, top_accent=NAVY if idx < 5 else TEAL)
        add_text_block(s2, sx + 0.12, 5.58, step_w - 0.24, 1.12, heading=st_title, body=st_desc, heading_size=11.0, body_size=9.5, space_after=2)

    # =========================================================================
    # SLIDE 3: DATASET OVERVIEW & TARGET CONDITIONING
    # =========================================================================
    s3 = new_blank_slide(prs)
    add_header(s3, "02  |  Data Understanding", "Dataset Overview, Outlier Audit & Log Conditioning", 3)

    # Top Left: Data Dictionary Table
    add_styled_table(
        s3, 0.60, 1.28, 6.20, 2.15,
        headers=["Field", "Type", "Range / Summary", "Role"],
        rows=[
            ["Date", "Datetime", "Jul-05 to Nov-20 (185 mos)", "Time Index"],
            ["Open", "Float (INR)", "Rs. 10.00 – 369.95 (Mean 105.5)", "Predictor"],
            ["High", "Float (INR)", "Rs. 11.24 – 404.00 (Mean 116.1)", "Predictor"],
            ["Low", "Float (INR)", "Rs. 5.55 – 345.50 (Mean 95.0)", "Predictor"],
            ["Close", "Float (INR)", "Rs. 9.98 – 367.90 (Mean 105.2)", "Target (Y)"],
        ],
        col_widths=[0.95, 1.25, 2.70, 1.30],
        font_size=9.8,
        highlight_row_idx=4,
    )

    # Top Right: Outlier & Transformation Justification Card
    add_card(s3, 7.05, 1.28, 5.68, 2.15, top_accent=TEAL)
    add_text_block(
        s3, 7.25, 1.44, 5.28, 1.90,
        heading="Why Log Transform Instead of Dropping Outliers?",
        bullets=[
            "Skewness:: Raw prices are strongly right-skewed (skew 1.23–1.30); mean Close (Rs. 105.2) is 68% higher than median (Rs. 62.5).",
            "Legitimate Peaks:: 5–9 IQR upper-tail points (>Rs. 333) are real 2017–2018 bull-run prices — deleting them would harm high-price prediction.",
            "Log Conditioning:: Natural log (np.log) drops Close skewness from 1.265 to -0.027 and eliminates all IQR outliers cleanly.",
        ],
        body_size=10.2,
        space_after=4.5,
    )

    # Bottom: Chart 03 (Raw vs Log Close)
    add_fitted_picture(s3, charts_dir / "03_log_transform_close.png", 1.75, 3.60, 9.83, 3.28, with_frame=True)

    # =========================================================================
    # SLIDE 4: 15-YEAR PRICE TRAJECTORY & MILESTONES
    # =========================================================================
    s4 = new_blank_slide(prs)
    add_header(s4, "03  |  Exploratory Data Analysis", "15-Year Stock Price Trajectory & Key Market Regimes", 4)

    add_fitted_picture(s4, charts_dir / "06_closing_price_timeline.png", 0.60, 1.26, 12.13, 4.18, with_frame=True)

    phases = [
        (
            "Phase 1: IPO & 2008 GFC (2005–2009)",
            "Opened at Rs. 13.00 (Jul-05), climbed to Rs. 50.54 (Jan-08), then fell 80% during the Global Financial Crisis to its lowest close of Rs. 9.98 (Mar-09).",
            NAVY,
        ),
        (
            "Phase 2: 9-Year Bull Run (2009–Aug 2018)",
            "Sustained expansion lifted Yes Bank 36x from its 2009 trough to an all-time closing peak of Rs. 367.90 (Jul-18) and intraday high of Rs. 404.00 (Aug-18).",
            TEAL,
        ),
        (
            "Phase 3: Governance Crisis (Sep 2018–2020)",
            "RBI's refusal of Rana Kapoor's extension triggered a -47% single-month drop (Sep-18) and a 98.6% peak-to-trough fall to Rs. 5.55 during the Mar-20 moratorium.",
            CRIMSON,
        ),
    ]
    for idx, (p_head, p_body, p_col) in enumerate(phases):
        px = 0.60 + idx * 4.14
        add_card(s4, px, 5.58, 3.85, 1.32, top_accent=p_col)
        add_text_block(s4, px + 0.14, 5.70, 3.57, 1.12, heading=p_head, body=p_body, heading_color=p_col, heading_size=10.5, body_size=9.5)

    # =========================================================================
    # SLIDE 5: OHLC CANDLESTICK & MOVING AVERAGES
    # =========================================================================
    s5 = new_blank_slide(prs)
    add_header(s5, "03  |  Exploratory Data Analysis", "OHLC Price Action & Moving Average Trend Signals", 5)

    add_fitted_picture(s5, charts_dir / "07_candlestick_ohlc.png", 0.60, 1.28, 5.95, 3.15, with_frame=True)
    add_fitted_picture(s5, charts_dir / "08_moving_averages.png", 6.78, 1.28, 5.95, 3.15, with_frame=True)

    add_card(s5, 0.60, 4.62, 5.95, 2.25, top_accent=NAVY)
    add_text_block(
        s5, 0.80, 4.78, 5.55, 1.98,
        heading="Candlestick Insights (Full OHLC Behavior)",
        bullets=[
            "Win Rate vs Magnitude:: 100 of 185 months (54.1%) closed bullish, yet extreme bearish bodies post-2018 wiped out 13 years of compounding.",
            "Panic Wicks:: Elongated wicks in Sep-18, Apr-19, and Mar-20 reveal sudden institutional liquidation and failed relief rallies.",
            "Modeling Link:: Directly motivated our scale-free body and wick features (Log_Open_Geom_Ratio and Log_High_Low_Ratio).",
        ],
        body_size=10.5,
        space_after=5.0,
    )

    add_card(s5, 6.78, 4.62, 5.95, 2.25, top_accent=AMBER)
    add_text_block(
        s5, 6.98, 4.78, 5.55, 1.98,
        heading="Moving Average Signals (6-Month & 12-Month)",
        bullets=[
            "Secular Uptrend:: Throughout 2014–2018, monthly Close stayed consistently above both 6M and 12M moving averages.",
            "Bearish Death Cross:: Right after Sep-18, MA_6M crossed sharply below MA_12M and Close remained trapped below both lines for 2+ years.",
            "Risk Protection:: A simple MA crossover exit rule in late 2018 (~Rs. 170–180) would have avoided the subsequent 90%+ collapse.",
        ],
        body_size=10.5,
        space_after=5.0,
    )

    # =========================================================================
    # SLIDE 6: STRUCTURAL IMPACT OF THE SEP 2018 CRISIS
    # =========================================================================
    s6 = new_blank_slide(prs)
    add_header(s6, "03  |  Exploratory Data Analysis", "Structural Impact of the Sep 2018 Governance Crisis", 6)

    add_fitted_picture(s6, charts_dir / "10_pre_vs_post_crisis.png", 0.60, 1.28, 5.95, 3.25, with_frame=True)
    add_fitted_picture(s6, charts_dir / "13_price_and_volatility_regime.png", 6.78, 1.28, 5.95, 3.25, with_frame=True)

    add_kpi_card(s6, 0.60, 4.76, 3.85, 2.10, "17.5% -> 35.2%", "Median Volatility Doubled", "Monthly High–Low spread (% of Open) jumped from 20.9% mean (pre-crisis) to 44.6% mean (post-crisis).", CRIMSON)
    add_kpi_card(s6, 4.74, 4.76, 3.85, 2.10, "+2.27% -> -8.04%", "Median Monthly Return Flipped", "Positive pre-crisis drift turned into sustained monthly capital erosion across the 27 post-crisis months.", NAVY)
    add_kpi_card(s6, 8.88, 4.76, 3.85, 2.10, "234% Range", "Extreme Tail Risk (Mar 2020)", "During the RBI moratorium, Yes Bank swung from Rs. 87.95 high to Rs. 5.55 low in a single month.", AMBER)

    # =========================================================================
    # SLIDE 7: STATISTICAL HYPOTHESIS TESTING
    # =========================================================================
    s7 = new_blank_slide(prs)
    add_header(s7, "04  |  Statistical Validation", "Hypothesis Testing Results (Significance Level alpha = 0.05)", 7)

    # Left: Formal Hypothesis Testing Table
    add_styled_table(
        s7, 0.60, 1.28, 7.55, 3.45,
        headers=["Hypothesis Statement", "Statistical Test", "Result & P-Value", "Decision"],
        rows=[
            [
                "H1: Previous month Close(t-1) correlates with current month Open(t)",
                "Pearson Correlation",
                "r = 0.99995\np < 1e-300",
                "Reject H0",
            ],
            [
                "H2: Post-Sep-2018 crisis increased monthly volatility (High-Low %)",
                "Mann-Whitney U\n(Non-parametric)",
                "U = 3483.0\np = 1.54e-07",
                "Reject H0",
            ],
            [
                "H3: Opening position in High-Low range correlates with Monthly Return",
                "Pearson Correlation",
                "r = -0.7281\np = 7.73e-32",
                "Reject H0",
            ],
        ],
        col_widths=[3.15, 1.55, 1.65, 1.20],
        font_size=10.0,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    # Left bottom card: Business & Modeling Implications
    add_card(s7, 0.60, 4.94, 7.55, 1.92, top_accent=TEAL)
    add_text_block(
        s7, 0.80, 5.10, 7.15, 1.68,
        heading="Key Statistical Takeaways for Modeling",
        bullets=[
            "H1:: Near-perfect continuity (mean gap Rs. 0.66) means raw Open and Prev_Close are redundant; we use Open_Gap_Pct instead.",
            "H2:: Volatility regime shift is statistically real — justifying scale-free volatility (Log_High_Low_Ratio) and chronological crisis testing.",
            "H3:: Opening near monthly High strongly precedes bearish closes — validating Log_Open_Geom_Ratio as a key predictor.",
        ],
        body_size=9.8,
        space_after=4.0,
    )

    # Right: Chart 11 (Prev Close vs Next Open)
    add_fitted_picture(s7, charts_dir / "11_prev_close_vs_next_open.png", 8.38, 1.28, 4.35, 3.45, with_frame=True)
    add_card(s7, 8.38, 4.94, 4.35, 1.92, top_accent=NAVY)
    add_text_block(
        s7, 8.56, 5.10, 4.00, 1.68,
        heading="H1 Visual Verification",
        body=(
            "Points lie tightly along the 45-degree line across both Rs. 10 and Rs. 360 regimes "
            "(r = 0.99995), answering the architecture prompt on period-to-period price linkage."
        ),
        body_size=10.2,
    )

    # =========================================================================
    # SLIDE 8: FEATURE ENGINEERING & MULTICOLLINEARITY (VIF)
    # =========================================================================
    s8 = new_blank_slide(prs)
    add_header(s8, "05  |  Feature Engineering & Pre-Processing", "Eliminating Severe Multicollinearity via Orthogonal Log Features", 8)

    # Top Hero: Side-by-side Correlation Heatmap
    add_fitted_picture(s8, charts_dir / "14_correlation_heatmap.png", 0.60, 1.25, 12.13, 3.45, with_frame=True)

    # Bottom Left: VIF Before vs After Table
    add_styled_table(
        s8, 0.60, 4.86, 5.85, 2.02,
        headers=["Raw Feature", "Raw VIF", "Engineered Feature", "New VIF"],
        rows=[
            ["Open", "81.93", "Log_Geom_Mid", "1.09"],
            ["High", "79.20", "Log_High_Low_Ratio", "1.50"],
            ["Low", "34.56", "Log_Open_Geom_Ratio", "1.72"],
            ["(Multicollinear)", ">> 10", "Open_Gap_Pct", "1.07"],
            ["(Unstable Coefs)", "Severe", "Log_Prev_Trend", "1.81"],
        ],
        col_widths=[1.45, 0.95, 2.40, 1.05],
        font_size=9.5,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
    )

    # Bottom Right: Clean Plain-English Feature Summary
    add_card(s8, 6.68, 4.86, 6.05, 2.02, top_accent=TEAL)
    add_text_block(
        s8, 6.88, 4.98, 5.65, 1.82,
        heading="Zero-Leakage Orthogonal Feature Design",
        bullets=[
            "Log_Geom_Mid:: 0.5*(log High + log Low) — multiplicative center of monthly range.",
            "Log_Open_Geom_Ratio:: log(Open) - Log_Geom_Mid — intra-month directional bias.",
            "Log_High_Low_Ratio:: log(High / Low) — scale-free monthly volatility.",
            "Open_Gap_Pct & Log_Prev_Trend:: Strictly lagged (shift >= 1) momentum signals; StandardScaler fitted only on training folds.",
        ],
        body_size=9.8,
        space_after=3.5,
    )

    # =========================================================================
    # SLIDE 9: CHRONOLOGICAL VALIDATION & 5-MODEL COMPARISON
    # =========================================================================
    s9 = new_blank_slide(prs)
    add_header(s9, "06  |  Model Implementation & Evaluation", "Chronological Validation & 5-Model Benchmark (Unseen Test Set)", 9)

    add_fitted_picture(s9, charts_dir / "16_model_comparison_metrics.png", 0.60, 1.25, 12.13, 3.05, with_frame=True)

    # Build table rows directly from outputs/model_comparison_results.csv
    table_rows = []
    for _, row in results_df.iterrows():
        table_rows.append([
            row["Model"],
            f"Rs. {row['Base_Test_RMSE']:.2f}",
            f"Rs. {row['Tuned_Test_RMSE']:.2f}",
            f"Rs. {row['Tuned_Test_MAE']:.2f}",
            f"{row['Tuned_Test_R2']:.4f}",
            f"{row['Tuned_Test_Adj_R2']:.4f}",
            f"{row['Tuned_Test_MAPE_%']:.2f}%",
        ])

    add_styled_table(
        s9, 0.60, 4.46, 12.13, 1.92,
        headers=["Model", "Base RMSE", "Tuned RMSE", "Tuned MAE", "Test R²", "Adj. R²", "MAPE (%)"],
        rows=table_rows,
        col_widths=[2.73, 1.55, 1.65, 1.55, 1.55, 1.55, 1.55],
        font_size=10.0,
        highlight_row_idx=0,
        align_cols=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 6,
    )

    # Clean validation footnote banner
    add_card(s9, 0.60, 6.46, 12.13, 0.46, fill_color=BG_CARD, border_color=BORDER_LIGHT)
    add_text_block(
        s9, 0.78, 6.55, 11.80, 0.34,
        body=(
            "Validation Design: Chronological 80/20 Split (Train: Jul-05 to Oct-17 [148 mos]  |  "
            "Test: Nov-17 to Nov-20 [37 crisis mos])  |  5-Fold TimeSeriesSplit GridSearchCV (INR via exp())."
        ),
        body_size=9.0,
    )

    # =========================================================================
    # SLIDE 10: HYPERPARAMETER TUNING & CRISIS STRESS-TEST
    # =========================================================================
    s10 = new_blank_slide(prs)
    add_header(s10, "06  |  Optimization & Stress-Testing", "Hyperparameter Tuning Impact & Actual vs Predicted Trajectory", 10)

    add_fitted_picture(s10, charts_dir / "17_baseline_vs_tuned_improvement.png", 0.60, 1.28, 5.85, 3.25, with_frame=True)
    add_fitted_picture(s10, charts_dir / "18_actual_vs_predicted_test.png", 6.68, 1.28, 6.05, 3.25, with_frame=True)

    add_card(s10, 0.60, 4.72, 5.85, 2.15, top_accent=TEAL)
    add_text_block(
        s10, 0.80, 4.86, 5.45, 1.92,
        heading="Tuning Gains via TimeSeriesSplit GridSearchCV",
        bullets=[
            "ElasticNet:: Tuning alpha=0.005, l1_ratio=0.5 cut Test RMSE by 85.1% (Rs. 96.34 -> Rs. 14.35) and raised R² to 0.9875.",
            "Ridge:: Tuning alpha from 10.0 to 1.0 cut RMSE by 32.0% (Rs. 21.41 -> Rs. 14.56) with lowest MAPE (8.06%).",
            "Gradient Boosting:: Shallower trees (max_depth=2, 200 trees) reduced overfitting, lowering RMSE from Rs. 18.46 to Rs. 16.19.",
        ],
        body_size=10.2,
        space_after=4.5,
    )

    add_card(s10, 6.68, 4.72, 6.05, 2.15, top_accent=NAVY)
    add_text_block(
        s10, 6.88, 4.86, 5.65, 1.92,
        heading="Why Regularized Log-Linear Beat Tree Ensembles",
        bullets=[
            "Smooth Extrapolation:: ElasticNet tracks the entire crash from Rs. 367.90 down to Rs. 11.95 seamlessly without plateauing.",
            "Multiplicative Physics:: Stock prices follow log-normal percentage scaling, matching linear regression in log space.",
            "Tree Limitation:: Random Forest (Rs. 20.67) and GBR (Rs. 16.19) rely on step-function splits that struggle under unseen extreme volatility.",
        ],
        body_size=10.2,
        space_after=4.5,
    )

    # =========================================================================
    # SLIDE 11: MODEL EXPLAINABILITY & RESIDUAL DIAGNOSTICS
    # =========================================================================
    s11 = new_blank_slide(prs)
    add_header(s11, "07  |  Model Explainability", "Feature Importance & Residual Error Diagnostics (ElasticNet)", 11)

    add_fitted_picture(s11, charts_dir / "20_feature_importance_explainability.png", 0.60, 1.28, 6.25, 3.10, with_frame=True)
    add_fitted_picture(s11, charts_dir / "19_residual_diagnostics.png", 7.05, 1.28, 5.68, 3.10, with_frame=True)

    explain_cards = [
        (
            "1. Primary Anchor: Log_Geom_Mid",
            "Standardized coef +0.9020 (Permutation R² drop: 1.93). The geometric midpoint sqrt(High * Low) sets the price scale cleanly across Rs. 10 and Rs. 360 regimes.",
            NAVY,
        ),
        (
            "2. Reversal Signal: Log_Open_Geom_Ratio",
            "Second strongest driver (coef -0.0296). Negative sign confirms H3: opening above the monthly midpoint predicts a downward selloff toward Close.",
            TEAL,
        ),
        (
            "3. Crisis Residual Proof (News Effect)",
            "All 5 largest error months (Oct-18, Apr-19, Sep-18, Aug-18, Feb-19) occurred during breaking Rana Kapoor / RBI news shocks that OHLC technicals alone cannot foresee.",
            CRIMSON,
        ),
    ]
    for idx, (e_head, e_body, e_col) in enumerate(explain_cards):
        ex = 0.60 + idx * 4.14
        add_card(s11, ex, 4.62, 3.85, 2.24, top_accent=e_col)
        add_text_block(s11, ex + 0.16, 4.78, 3.53, 1.96, heading=e_head, body=e_body, heading_color=e_col, heading_size=11.0, body_size=10.2)

    # =========================================================================
    # SLIDE 12: BUSINESS RECOMMENDATIONS, DEPLOYMENT & CONCLUSION
    # =========================================================================
    s12 = new_blank_slide(prs)
    add_header(s12, "08  |  Conclusion & Next Steps", "Actionable Recommendations, Deployment Readiness & Future Scope", 12)

    final_cards = [
        (
            "Deployment-Ready Model",
            NAVY,
            [
                "Final Selection:: Tuned ElasticNet (alpha=0.005, l1_ratio=0.5) delivers R² = 0.9875, RMSE = Rs. 14.35, MAE = Rs. 9.33, and MAPE = 8.18% on unseen crisis data.",
                "Artifact Verified:: Saved via joblib (outputs/best_yes_bank_model.joblib), reloaded cleanly, and verified on unseen post-dataset inputs (predicted Rs. 18.68).",
                "Auditability:: Lightweight, instantaneous inference with transparent coefficients suitable for banking compliance.",
            ],
        ),
        (
            "Risk & Investment Takeaways",
            TEAL,
            [
                "Volatility Circuit-Breaker:: When monthly High–Low spread crosses 35% (double pre-crisis norm), cut position size by >=50% to cap downside.",
                "Trend Guardrail:: Respect 6M/12M moving-average Death Cross exits — post-Sep-18 rallies were brief dead-cat bounces.",
                "Governance Monitoring:: Pair technical models with real-time regulatory, credit-rating, and leadership-change alerts.",
            ],
        ),
        (
            "Future Work & Enhancements",
            AMBER,
            [
                "External News NLP:: Add financial news & RBI press-release sentiment scores to capture governance shocks before month-end.",
                "Fundamental Signals:: Integrate quarterly NPA ratios, Capital Adequacy (CAR), and CASA deposit trends.",
                "Higher Granularity:: Extend pipeline to daily/weekly OHLC + trading volume + Bank Nifty index for shorter-horizon risk desks.",
            ],
        ),
    ]
    for idx, (f_head, f_col, f_bullets) in enumerate(final_cards):
        fx = 0.60 + idx * 4.14
        add_card(s12, fx, 1.32, 3.85, 4.30, top_accent=f_col)
        add_text_block(
            s12, fx + 0.16, 1.50, 3.53, 3.98,
            heading=f_head,
            bullets=f_bullets,
            heading_color=f_col,
            heading_size=12.5,
            body_size=10.3,
            space_after=7.0,
        )

    # Bottom Executive Closing Strip
    add_card(s12, 0.60, 5.84, 12.13, 1.00, fill_color=NAVY, border_color=NAVY)
    tb_end = s12.shapes.add_textbox(Inches(0.88), Inches(5.98), Inches(11.57), Inches(0.74))
    tf_end = tb_end.text_frame
    tf_end.word_wrap = True
    tf_end.margin_left = tf_end.margin_top = 0
    p_e = tf_end.paragraphs[0]
    r_e1 = p_e.add_run()
    r_e1.text = "Executive Conclusion:  "
    r_e1.font.name = FONT_FAMILY
    r_e1.font.size = Pt(12.5)
    r_e1.font.bold = True
    r_e1.font.color.rgb = RGBColor(0x99, 0xF6, 0xE4)

    r_e2 = p_e.add_run()
    r_e2.text = (
        "Clean log-space feature engineering and ElasticNet regularization explain 98.75% of Yes Bank's unseen closing price variance "
        "even through a historic 96% collapse — while residual analysis proves why pairing quantitative models with governance news monitoring is essential."
    )
    r_e2.font.name = FONT_FAMILY
    r_e2.font.size = Pt(11.5)
    r_e2.font.color.rgb = WHITE

    out = Path(output_path)
    prs.save(str(out))
    print(f"Presentation saved successfully to: {out.resolve()} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
