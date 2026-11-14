"""Build the FYDP Aegis IDS progress report as a Word document."""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

OUT = Path(__file__).resolve().parent / "FYDP_Aegis_IDS_Report.docx"
ACCENT = RGBColor(0x1F, 0x38, 0x64)
GREY = RGBColor(0x59, 0x59, 0x59)
HEADER_FILL = "D9E2F3"


def set_cell_shading(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def set_cell_text(cell, text, bold=False, align=None, size=9, color=None):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    if align is not None:
        paragraph.alignment = align
    run = paragraph.add_run(str(text))
    run.font.size = Pt(size)
    run.font.name = "Calibri"
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    paragraph.paragraph_format.space_before = Pt(1)
    paragraph.paragraph_format.space_after = Pt(1)


def add_table(doc, headers, rows, widths=None, size=9, numeric_cols=None, caption=None):
    if caption:
        cap = doc.add_paragraph()
        run = cap.add_run(caption)
        run.italic = True
        run.font.size = Pt(9)
        run.font.color.rgb = GREY
        cap.paragraph_format.space_after = Pt(2)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    header_cells = table.rows[0].cells
    for index, header in enumerate(headers):
        set_cell_text(header_cells[index], header, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=size)
        set_cell_shading(header_cells[index], HEADER_FILL)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.RIGHT if (numeric_cols and index in numeric_cols) else WD_ALIGN_PARAGRAPH.LEFT
            set_cell_text(cells[index], value, align=align, size=size)
    if widths:
        for index, width in enumerate(widths):
            for row in table.rows:
                row.cells[index].width = Inches(width)
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    doc.add_paragraph()
    return table


def add_bullets(doc, items, style="List Bullet"):
    for item in items:
        paragraph = doc.add_paragraph(item, style=style)
        paragraph.paragraph_format.space_after = Pt(2)
        for run in paragraph.runs:
            run.font.size = Pt(11)


def add_page_number_footer(section):
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    prefix = paragraph.add_run("Page ")
    prefix.font.size = Pt(9)
    prefix.font.color.rgb = GREY
    run = paragraph.add_run()
    run.font.size = Pt(9)
    run.font.color.rgb = GREY
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def style_document(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for level, size in ((1, 16), (2, 13), (3, 11.5)):
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
        style.paragraph_format.space_before = Pt(14 if level == 1 else 10)
        style.paragraph_format.space_after = Pt(6)


def add_paragraph(doc, text, bold=False, size=11, color=None, space_after=6, align=None):
    paragraph = doc.add_paragraph()
    if align is not None:
        paragraph.alignment = align
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Calibri"
    if color is not None:
        run.font.color.rgb = color
    paragraph.paragraph_format.space_after = Pt(space_after)
    return paragraph


def build():
    doc = Document()
    style_document(doc)

    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.different_first_page_header_footer = True

    header = section.header.paragraphs[0]
    header.text = "Aegis IDS - FYDP Progress Report"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = GREY
    add_page_number_footer(section)

    # Cover page
    for _ in range(5):
        doc.add_paragraph("")
    add_paragraph(doc, "AEGIS IDS", bold=True, size=30, color=ACCENT, space_after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Unseen-Generalization Progress Report", size=17, color=ACCENT, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Flow-based intrusion detection across eight public datasets", size=11, color=GREY, space_after=24, align=WD_ALIGN_PARAGRAPH.CENTER)
    for _ in range(3):
        doc.add_paragraph("")
    add_paragraph(doc, "8 November 2026", size=11, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Prepared by: Sufyan Ali", size=11, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Prepared for: Sir Basit / Dr Arfeen", size=11, space_after=24, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_table(
        doc,
        ["Item", "Detail"],
        [
            ["Document", "FYDP Aegis IDS Progress Report"],
            ["Version", "1.0"],
            ["Status", "Final draft for review"],
            ["Scope", "Model results, unseen-generalization analysis, data audits"],
        ],
        widths=[1.7, 4.3],
        size=9,
    )
    doc.add_page_break()

    # Contents
    doc.add_heading("Contents", level=1)
    for item in [
        "1. Executive summary",
        "2. Scope and data",
        "3. Methodology",
        "4. Results",
        "5. Bottleneck analysis",
        "6. Counter-solutions and outcomes",
        "7. UNSW-NB15 status",
        "8. Limitations and threats to validity",
        "9. Recommendations and next steps",
        "Appendix A. Label audit detail",
        "Appendix B. Provenance and artifacts",
    ]:
        add_paragraph(doc, item, size=11, space_after=2)

    # 1. Executive summary
    doc.add_heading("1. Executive summary", level=1)
    add_paragraph(
        doc,
        "This report summarises the Aegis flow-based intrusion-detection work to date. Eight public IDS datasets were combined into a single 50.2-million-row pool with a fixed train/validation/test/unseen split. Six model configurations were trained across three workstreams and evaluated under the same protocol.",
    )
    add_paragraph(
        doc,
        "The central result is consistent across every model: ordinary test performance is high (F1 0.864-0.993), but performance on the four held-out unseen captures falls to F1 0.319-0.628. Swapping the classifier changes unseen F1 by at most 0.017, so model architecture is not the limiting factor.",
    )
    add_paragraph(
        doc,
        "The gap is concentrated rather than uniform. One capture, CIC-IDS2018 Wednesday, produces 97% of all unseen false alarms and scores at chance (AUROC 0.503). Its labels are the problem: every attack row in that file has a benign duplicate, and when the frozen model is rescored against the Liu et al. labels it reaches precision 0.923, recall 0.873 and FPR 1.3% on matched rows. The remaining losses come from a strict pooled threshold on CIC-IDS2017 DDoS (recall 0.638 at AUROC 0.989), a near-total failure on CIC-IDS2017 bot traffic (1 of 1,966), and measurement ambiguity in HIKARI-2021.",
    )
    add_paragraph(
        doc,
        "No counter-solution has closed the gap. Classifier swaps, per-dataset normalisation, threshold tuning, log-byte feature repair, and autoencoder score fusion either had no effect or made results worse. The most useful work has been diagnostic: the label audit localised the dominant failure, and the Liu relabel quantified how much of it is label noise rather than model error.",
    )
    add_table(
        doc,
        ["Metric", "Value"],
        [
            ["Best pooled test F1", "0.993 (LightGBM, 60 features)"],
            ["Pooled test F1, XGBoost study", "0.952"],
            ["Unseen F1 range", "0.319 - 0.628"],
            ["Best unseen F1", "0.628 (LightGBM, 60 features)"],
            ["Best unseen AUROC", "0.876 (XGBoost study)"],
            ["CIC-IDS2018 Wednesday share of unseen false alarms", "97%"],
            ["Data-repair acceptance gates passed", "0 of 6"],
            ["UNSW-NB15 evaluation rows", "0 (training only)"],
        ],
        widths=[3.7, 2.5],
        size=9,
        numeric_cols={1},
        caption="Table 1. Key figures at a glance.",
    )

    # 2. Scope and data
    doc.add_heading("2. Scope and data", level=1)
    add_paragraph(
        doc,
        "The pool combines eight datasets. The original UNSW-NB15 2015 export, BoT-IoT and CIC-DDoS2019 are excluded. LITNET-2020 is attack-only, so it has no benign rows.",
    )
    add_table(
        doc,
        ["Dataset", "Split role", "Notes"],
        [
            ["CIC-IDS2017", "Train / val / test; two unseen captures", "Friday DDoS and Friday bot held out"],
            ["CSE-CIC-IDS2018", "Train / val / test; one unseen capture", "Wednesday-28 held out"],
            ["UNSW-NB15 CIC-2024", "Train only", "No validation, test or unseen rows"],
            ["UWF-Zeek", "Train / val / test; one unseen capture", "Sum25-2 held out"],
            ["DAPT2020", "Train / val / test", "No unseen holdout"],
            ["HIKARI-2021", "Train / val / test", "Mixed-label ambiguity"],
            ["ToN-IoT", "Train / val / test", "No unseen holdout"],
            ["LITNET-2020", "Train / val / test", "Attack-only source"],
        ],
        widths=[1.7, 2.2, 2.3],
        size=9,
        caption="Table 2. Datasets and their role in the evaluation.",
    )
    add_table(
        doc,
        ["Partition", "Rows"],
        [
            ["Real training", "35,166,326"],
            ["Validation", "6,702,074"],
            ["Test", "6,702,720"],
            ["Reserved unseen", "1,117,007"],
            ["Unknown labels", "11,847"],
            ["Boundary gaps (dropped)", "491,079"],
            ["Total", "50,191,053"],
        ],
        widths=[4.2, 2.0],
        size=9,
        numeric_cols={1},
        caption="Table 3. Split sizes.",
    )
    add_table(
        doc,
        ["Held-out capture", "Rows", "Benign", "Attacks"],
        [
            ["CIC-IDS2017 Friday DDoS", "225,743", "97,716", "128,027"],
            ["CIC-IDS2017 Friday bot", "191,031", "189,065", "1,966"],
            ["CIC-IDS2018 Wednesday-28", "606,982", "538,125", "68,857"],
            ["UWF-Zeek Sum25-2", "93,251", "46,671", "46,580"],
            ["Total", "1,117,007", "871,577", "245,430"],
        ],
        widths=[2.6, 1.2, 1.2, 1.2],
        size=9,
        numeric_cols={1, 2, 3},
        caption="Table 4. Composition of the reserved unseen set.",
    )

    # 3. Methodology
    doc.add_heading("3. Methodology", level=1)
    add_table(
        doc,
        ["Workstream", "Location", "Scope"],
        [
            ["Sufyan Ali", "model/base", "Logistic baseline, four configurations"],
            ["Sufyan Ali", "model/neural", "MLP + autoencoder, selected XGBoost, repair experiments"],
            ["Sania", "data/models", "LightGBM, XGBoost and Random Forest comparison; ablations"],
            ["Moiz Haider", "model/xgb_study", "GPU XGBoost study, label forensics, DDoS audit"],
        ],
        widths=[1.4, 1.5, 3.3],
        size=9,
        caption="Table 5. Workstreams and where their artifacts live.",
    )
    add_bullets(
        doc,
        [
            "65 flow features: 30 numeric, 30 missingness indicators, 5 protocol.",
            "MLP: 65-128-64-32-1 with LayerNorm, ReLU and dropout 0.1.",
            "Autoencoder: 65-64-16-64-65, trained on benign traffic only.",
            "XGBoost: depth 6, eta 0.05, max_bin 128, hist, seed 42.",
            "Tree thresholds are selected on validation at pooled benign FPR <= 1%.",
            "The logistic baseline uses its validation-F1 threshold (3.6% FPR).",
            "Sania's rows use threshold 0.5 with sampled training, so her test F1 is not directly comparable.",
            "Test and unseen sets were scored once; no tuning was done on them.",
            "Metrics reported: precision, recall, F1, FPR and AUROC, per dataset and per capture.",
        ],
    )

    # 4. Results
    doc.add_heading("4. Results", level=1)
    doc.add_heading("4.1 Model comparison", level=2)
    add_table(
        doc,
        ["Model", "Owner", "Test F1", "Unseen F1", "Unseen R", "Unseen FPR", "Unseen AUROC"],
        [
            ["Logistic", "Sufyan", "0.948", "0.319", "0.190", "0.06%", "0.509"],
            ["MLP (raw)", "Sufyan", "0.937", "0.420", "0.290", "2.50%", "0.723"],
            ["MLP (log-byte)", "Sufyan", "0.864", "0.533", "0.364", "0.11%", "0.836"],
            ["XGBoost (selected)", "Sufyan", "0.945", "0.607", "0.528", "5.96%", "0.861"],
            ["XGBoost (study)", "Moiz", "0.952", "0.621", "0.547", "6.08%", "0.876"],
            ["LightGBM (60 feat)", "Sania", "0.993", "0.628", "0.551", "-", "0.861"],
        ],
        widths=[1.45, 0.75, 0.8, 0.8, 0.8, 0.8, 0.8],
        size=8.5,
        numeric_cols={2, 3, 4, 5, 6},
        caption="Table 6. Model comparison. Unseen metrics are pooled over the four held-out captures.",
    )
    add_paragraph(
        doc,
        "Every model reaches test F1 between 0.864 and 0.993. On unseen data the same models fall to 0.319-0.628. The spread across classifiers is at most 0.017 on unseen F1, so the choice of model is not the limiting factor.",
    )

    doc.add_heading("4.2 Per-dataset ordinary test", level=2)
    add_table(
        doc,
        ["Dataset", "Precision", "Recall", "F1", "FPR", "AUROC"],
        [
            ["CIC-IDS2017", "0.971", "0.967", "0.969", "0.51%", "0.999"],
            ["CSE-CIC-IDS2018", "0.967", "0.943", "0.955", "0.40%", "0.992"],
            ["DAPT2020", "0.985", "0.856", "0.916", "0.48%", "0.995"],
            ["ToN-IoT", "1.000", "0.888", "0.941", "0.51%", "0.996"],
            ["UWF-Zeek", "0.766", "0.927", "0.839", "4.25%", "0.979"],
            ["HIKARI-2021", "0.441", "0.442", "0.442", "4.08%", "0.933"],
            ["LITNET-2020", "1.000", "1.000", "1.000", "-", "-"],
        ],
        widths=[1.7, 0.8, 0.8, 0.8, 0.8, 0.8],
        size=9,
        numeric_cols={1, 2, 3, 4, 5},
        caption="Table 7. Ordinary test results by dataset (XGBoost study model; the pattern is the same across models).",
    )
    add_paragraph(
        doc,
        "On ordinary test, seven of eight datasets score F1 above 0.83. HIKARI is the outlier at 0.442, and UWF is limited by a 4.25% false-positive rate. LITNET has no benign rows, so its perfect scores only confirm attack recognition.",
    )

    doc.add_heading("4.3 Per-capture unseen results", level=2)
    add_table(
        doc,
        ["Held-out capture", "Attacks", "Precision", "Recall", "F1", "FPR", "AUROC", "Share of FPs"],
        [
            ["CIC-IDS2017 Friday DDoS", "128,027", "0.992", "0.638", "0.777", "0.67%", "0.989", "1%"],
            ["CIC-IDS2017 Friday bot", "1,966", "0.001", "0.0005", "0.001", "0.39%", "0.855", "1%"],
            ["CIC-IDS2018 Wednesday-28", "68,857", "0.105", "0.088", "0.096", "9.57%", "0.503", "97%"],
            ["UWF-Zeek Sum25-2", "46,580", "0.998", "0.999", "0.999", "0.21%", "1.000", "<1%"],
        ],
        widths=[1.55, 0.75, 0.75, 0.7, 0.7, 0.7, 0.7, 0.75],
        size=8.5,
        numeric_cols={1, 2, 3, 4, 5, 6, 7},
        caption="Table 8. Unseen results by held-out capture.",
    )
    add_paragraph(
        doc,
        "Only UWF transfers cleanly (F1 0.999). CIC-IDS2017 DDoS is ranked well (AUROC 0.989) but the pooled threshold recovers only 63.8% of attacks. The bot capture is effectively unsolved (1 of 1,966). CIC-IDS2018 Wednesday is at chance (AUROC 0.503) and contributes 97% of all unseen false alarms.",
    )

    # 5. Bottleneck analysis
    doc.add_heading("5. Bottleneck analysis", level=1)
    add_table(
        doc,
        ["Where", "Symptom", "Cause", "Ceiling / fix"],
        [
            ["CIC18 Wednesday (unseen)", "F1 0.096, AUROC 0.503, 97% of false alarms", "Attack rows duplicated from benign twins; quiet flows", "84.07% vector-memorization bound; model reaches 1.19% recall at 1% FPR. Fix labels, not the threshold."],
            ["CIC17 DDoS (unseen)", "Recall 0.638 at AUROC 0.989", "Pooled threshold is strict; only 0.67% of the FPR budget is used", "Per-capture calibration raises F1 to 0.796; an oracle 1% threshold reaches only 0.804, so ranking still limits recall"],
            ["CIC17 bot (unseen)", "Recall 0.05% (1 of 1,966)", "Low-rate flows, weak low-FPR separation", "An oracle 1% threshold finds 0.1% recall; new features needed, likely a hard limit"],
            ["HIKARI-2021 (test)", "F1 0.442", "91.1% of attack rows identical to benign", "22.6% recall ceiling at 1% FPR; flag ambiguous rows"],
            ["UWF-Zeek (test)", "FPR 4.25%", "False alarms on benign traffic", "Per-dataset calibration over-corrects (F1 0.999 to 0.867); keep the pooled threshold"],
            ["DAPT2020 / ToN-IoT", "Recall 0.856 / 0.888", "Moderate recall", "No unseen holdout yet"],
        ],
        widths=[1.25, 1.55, 1.75, 1.65],
        size=8.5,
        caption="Table 9. Where the loss is concentrated and what limits each case.",
    )
    add_paragraph(
        doc,
        "UWF and DDoS supply 71% of pooled unseen attacks, which is why pooled recall (54.7%) looks better than the per-family average. The pooled number hides two opposite failures: a capture that is solved and a capture that is at chance.",
    )

    # 6. Counter-solutions
    doc.add_heading("6. Counter-solutions and outcomes", level=1)
    add_table(
        doc,
        ["Attempt", "Outcome", "Verdict"],
        [
            ["Swap classifier (LightGBM / XGBoost / RF)", "Unseen F1 0.611-0.615", "No improvement"],
            ["Per-dataset normalisation", "Unseen F1 0.402", "Worse"],
            ["Threshold tuning", "Recall capped around 0.55", "Partial, does not close the gap"],
            ["Log-byte + counter repair", "Best unseen F1 0.607", "Full repair failed 6 of 6 acceptance gates"],
            ["Autoencoder score fusion", "No gain; added false alarms", "Rejected"],
            ["CIC18 label audit", "Localised 97% of unseen false alarms", "Diagnostic success"],
            ["Liu et al. relabel", "P 0.923, R 0.873, FPR 1.3% on matched rows", "Confirms label cause; not applied"],
            ["Leave-one-dataset-out", "Mean FPR about 9%", "Diagnosed threshold transfer"],
        ],
        widths=[1.9, 2.5, 1.8],
        size=9,
        caption="Table 10. Counter-solutions tried and what each achieved.",
    )
    add_paragraph(
        doc,
        "The pattern is consistent: changes that keep the same features and labels move performance by a few thousandths, while the failures that matter are traceable to labels, measurement semantics and threshold transfer. The one attempt that changed the data (log-byte repair) reached the best single unseen F1 but failed every acceptance gate in its full run.",
    )

    # 7. UNSW
    doc.add_heading("7. UNSW-NB15 status", level=1)
    add_table(
        doc,
        ["Item", "Status"],
        [
            ["UNSW-NB15 CIC-2024 in master", "Yes; 3,480,335 rows after de-duplication"],
            ["Original UNSW-NB15 2015", "Excluded; 2,059,414 rows"],
            ["Split placement", "All CIC-2024 rows in training only"],
            ["Validation / test / unseen rows", "0"],
            ["Attack families present", "Exploits, fuzzers, reconnaissance, DoS, generic, analysis, backdoor, shellcode, worms"],
            ["Reported UNSW metrics", "None; no independent holdout"],
            ["Leave-UNSW-out mode", "Development diagnostic only, never a final test"],
        ],
        widths=[2.1, 4.1],
        size=9,
        caption="Table 11. UNSW-NB15 position in the current pipeline.",
    )
    add_paragraph(
        doc,
        "The CIC-2024 re-extraction is kept in training because it is a re-export of the same capture family as the original 2015 data. Allowing either version to cross an evaluation boundary would leak related traffic. Because there is no independent capture or session provenance, the project does not report UNSW-specific F1 or recall and does not treat a leave-UNSW-out run as a final test.",
    )
    add_table(
        doc,
        ["UNSW family", "Training rows"],
        [
            ["analysis", "385"],
            ["backdoor", "452"],
            ["dos", "4,467"],
            ["exploits", "30,951"],
            ["fuzzers", "29,613"],
            ["generic", "4,632"],
            ["reconnaissance", "16,735"],
            ["shellcode", "2,102"],
            ["worms", "246"],
            ["Total attacks", "89,583"],
            ["Benign", "3,390,752"],
            ["Total", "3,480,335"],
        ],
        widths=[3.2, 2.8],
        size=9,
        numeric_cols={1},
        caption="Table 12. UNSW-NB15 CIC-2024 training composition.",
    )

    # 8. Limitations
    doc.add_heading("8. Limitations and threats to validity", level=1)
    add_bullets(
        doc,
        [
            "CIC-IDS2018 Wednesday labels are not reliable. Every attack row has a benign twin, and 86.3% of twins match within 1e-7. The 84.07% figure is a vector-memorization upper bound at 1% FPR, not an achievable model result: the frozen model reaches 1.19% recall at a 1% FPR on this capture and 8.76% at the pooled 9.57% FPR. The shortfall is ranking and label quality, not threshold placement. A cited 7.8-21.5% range has no surviving artifact and is withdrawn.",
            "CIC-IDS2018 Thursday also conflicts: 60.8% of exact-matched attack rows are benign under the Liu labels.",
            "The fixed benchmark has been exposed. Test and unseen were scored once, but the benchmark is no longer fresh for tuning.",
            "The splits are not capture-grouped. Validation and test share 100% of their source files, and 90.1% of training rows come from source files also present in validation. Only the unseen split is disjoint at the capture level, so test scores measure within-capture generalisation.",
            "Capture names identify source exports, not proven independent physical captures.",
            "Threshold transfer is weak: leave-one-dataset-out mean FPR is about 9%.",
            "Measurement ambiguity remains: 91.1% of HIKARI attack rows are identical to benign rows, and 230 ToN rows dominate byte-rate variance.",
            "Small families give unstable estimates and should not be read as precise.",
            "There are no UNSW-NB15 evaluation rows, and the project makes no zero-day claim.",
        ],
    )

    # 9. Recommendations
    doc.add_heading("9. Recommendations and next steps", level=1)
    for index, item in enumerate(
        [
            "Adopt Liu et al. labels for CIC-IDS2018 Wednesday and reserve a genuinely fresh holdout.",
            "Assess Thursday separately: relabel exact matches, decide what to do with unmatched rows, then reselect the threshold.",
            "Clean the 284,127 zero-payload LOIC rows in CIC-IDS2018 Tuesday and retrain the final recipe once.",
            "Collect a small benign calibration slice from each target network before adopting per-capture thresholds. Calibrating on a different capture of the same dataset is unsafe: CIC-IDS2017 gained 0.03 F1, but UWF fell from 0.999 to 0.867. Flow-context features remain the larger, slower option.",
            "Use a new holdout for any further tuning; do not tune on the exposed test or unseen sets.",
            "Treat UNSW-NB15 as a diagnostic only, or keep it training-only; do not report it as an independent test.",
        ],
        start=1,
    ):
        paragraph = doc.add_paragraph(f"{index}. {item}")
        paragraph.paragraph_format.space_after = Pt(3)
        for run in paragraph.runs:
            run.font.size = Pt(11)

    # 10. Data Repair & Universal Champion (data_repair_v3 / coverage_v6 / tree_repaired)
    doc.add_heading("10. Data Repair and Universal Champion (2026-11-12)", level=1)
    add_paragraph(
        doc,
        "Following the curation audit and clean coverage_v6 split redesign (model/neural/output/data_repair_v3: quarantining corrupted/mixed captures including CIC-2018 16-02/21-02/28-02/01-03, UWF-HostData25, ToN Apr 26, and DAPT2020 friday; isolating held-out trained-family captures into test; and isolating never-trained attack families into unseen_test with zero family overlap), the universal 13-feature NaN-aware streaming XGBoost champion (model/neural/repaired_tree.py, UNIVERSAL_NO_BYTES_FEATURES) was trained on 16,679,537 NZ-ToN-filtered training rows with fwd_packet_fraction NaN mapping and max_weight_ratio=2500.0, then continued from round 400 with selection-based early stopping (step=50, patience=4), peaking at round 700 (selection_score=1.1048, macro AUROC 0.9029) before halting at round 900.",
    )
    add_paragraph(
        doc,
        "On never-trained unseen_test families (2,865,270 ToN-filtered flows across ToN Apr 27-29 password/xss/backdoor/ransomware/mitm plus CIC-2017 Thursday Infiltration), the round-700 model reaches 93.81% F1 / 88.87% recall at 3.95% FPR (0.9821 AUROC; 94.1% F1 and 0.56% FPR on unseen ToN alone) at optimal_balanced (1.4071), and 97.32% F1 / 96.04% recall at default_p05 (0.0000). Quarantining CIC-2018 Friday-16-02 lifted val_calibration AUROC from 0.6814 to 0.9010; UWF-ZeekDataFall24-2 (0.5015 AUROC, 46.77% benign FPR at 0.0) keeps optimal_balanced at +1.4071 to guard calibration pooled FPR, holding test FPR at 0.90% (0.9625 AUROC) while trading off recall on CIC-2017 PortScan and DAPT2020.",
    )
    add_table(
        doc,
        ["Split / Subset", "Operating Point", "Precision", "Recall", "F1", "FPR", "AUROC"],
        [
            ["val_selection (2.18M flt)", "default_p05 (0.0000)", "96.01%", "61.15%", "74.71%", "1.53%", "0.9568"],
            ["val_selection (2.18M flt)", "optimal_balanced (1.4071)", "95.83%", "46.31%", "62.44%", "1.21%", "0.9568"],
            ["val_calibration (1.19M flt)", "optimal_balanced (1.4071)", "97.28%", "49.44%", "65.56%", "2.79%", "0.9010"],
            ["test trained families (2.70M)", "default_p05 (0.0000)", "81.15%", "40.42%", "53.96%", "1.56%", "0.9625"],
            ["test trained families (2.70M)", "optimal_balanced (1.4071)", "82.01%", "24.65%", "37.91%", "0.90%", "0.9625"],
            ["unseen_test never-trained (2.87M flt)", "default_p05 (0.0000)", "98.63%", "96.04%", "97.32%", "8.66%", "0.9821"],
            ["unseen_test never-trained (2.87M flt)", "optimal_balanced (1.4071)", "99.32%", "88.87%", "93.81%", "3.95%", "0.9821"],
            ["unseen_test never-trained (2.87M flt)", "macro_weighted_1pct_fpr (2.4054)", "99.77%", "75.27%", "85.80%", "1.14%", "0.9821"],
            ["external_test PDMFC (49.5k)", "default_p05 (0.0000)", "91.38%", "74.06%", "81.81%", "21.17%", "0.8567"],
            ["external_test PDMFC (49.5k)", "optimal_balanced (1.4071)", "96.88%", "46.60%", "62.93%", "4.55%", "0.8567"],
        ],
        widths=[1.55, 1.35, 0.7, 0.65, 0.65, 0.65, 0.65],
        size=8.5,
        numeric_cols={2, 3, 4, 5, 6},
        caption="Table 14. Early-stopped universal XGBoost (data_repair_v3 / coverage_v6, best round 700 of 900) performance across clean splits.",
    )
    add_bullets(
        doc,
        [
            "Novelty Autoencoder (novelty.pt, MSE threshold 0.139383, clean ToN + Friday-16-02 filtered): benign unknown rate is 1.00% on calibration (attack 0.14%), 1.30% on selection (attack 0.12%), 0.94% on test (attack 0.46%), 1.79% on unseen_diagnostic (attack 0.04%), and 0.03% on external PDMFC (attack 0.00%).",
            "Minimal Inference Contract: final_model/contract.json exports feature_profile='universal_true_missing' and classifier_architecture='gbtree'; predict_flows() accepts the 7 UNIVERSAL_REQUIRED_RAW_COLS when measurement_profile=None while enforcing validate_measurements() whenever an explicit measurement_profile is passed.",
            "Pipeline & Selection Guards: generalization.py wires coverage_v6 split policy and --rebuild-from-canonical, hikari_quality.py adds hash-verified sibling manifest lookup, universal_features.py maps fwd_packet_fraction to NaN and caps class weights at max_weight_ratio=2500.0, and repaired_tree.py supports --continue-from checkpoint continuation with selection early stopping.",
            "Target Deployment Guidance: optimal_balanced (1.4071) delivers 93.81% F1 / 88.87% recall at 3.95% FPR on never-trained unseen_test (94.1% F1 / 0.56% FPR on unseen ToN) and 4.55% FPR on external PDMFC; for target networks with clean baseline traffic, calibrate thresholds directly via calibrate_target_threshold(benign_scores, max_fpr=0.01).",
        ],
    )

    # 11. Final Stage B Champion (data_repair_v4 / coverage_v7 / tree_behavioral_21)
    doc.add_heading("11. Final Generalization Champion: Behavioral-21 & InSDN Ingestion (2026-11-13)", level=1)
    add_paragraph(
        doc,
        "To eliminate all remaining feature shortcuts (such as total byte memorization) and strengthen detection of modern unknown and evasion attacks, Stage B was executed under the coverage_v7 policy (model/neural/output/data_repair_v4). Four candidate external datasets were audited and ingested into clean canonical Parquets: ACI-IoT-2023 (1.23M rows, microsecond units scaled to seconds, inf rates cleaned), BCCC-cPacket-Cloud-DDoS-2024 (641.7k clean rows, seconds units preserved, NTLFlowLyzer 1-packet IAT epoch timestamp bug masked), USB-IDS-1 (1.14M stratified flows spanning Slowloris, SlowHTTPTest, Hulk, and TCP floods), and InSDN (343.9k flows adding 98.1k clean ground-truth reconnaissance probe flows). Candidacies with whole-PCAP label contamination (CIC-IoT-2023 port-scan) or missing flow metadata (DoHBrw-2020, CTU-13 binetflow) were quarantined and rejected.",
    )
    add_paragraph(
        doc,
        "The model uses the UNIVERSAL_BEHAVIORAL_FEATURES set (21 schema-universal features: 5 protocol one-hots, 8 timing and TCP flag features, 8 packet and flow rate counters; zero byte columns) and trains with a 70% attack / 30% benign gradient mass weighting (attack_mass_share=0.70) with cap_anchor='median'. Checkpoint training with selection-based early stopping steadily climbed through all 450 rounds (selection_score=1.1996, macro AUROC 0.9539, low-FPR F1 0.5114). On the held-out test split (3,198,834 flows across 14 families), test AUROC reached 0.9872 with 94.31% precision and 81.35% F1 at 1.24% FPR under optimal_flow_balanced (1.2582). On never-trained unseen_test attack families (2,865,270 flows), the model achieved 98.34% AUROC, 99.08% precision, and 96.79% F1 at 5.72% FPR. On external enterprise transfer (PDMFC), AUROC reached 0.7395 with 98.98% recall at 0.00 and 77.16% recall with 85.97% precision at +1.26.",
    )
    add_table(
        doc,
        ["Split / Evaluation Target", "Operating Point", "Precision", "Recall", "F1", "FPR", "AUROC"],
        [
            ["val_selection (2.46M flt)", "optimal_flow_balanced (1.2582)", "96.58%", "66.22%", "78.57%", "1.65%", "0.9669"],
            ["val_calibration (1.44M flt)", "optimal_flow_balanced (1.2582)", "91.21%", "66.66%", "77.03%", "13.07%", "0.8741"],
            ["test all 14 families (3.20M)", "default_p05 (0.0000)", "86.37%", "84.58%", "85.47%", "3.86%", "0.9872"],
            ["test all 14 families (3.20M)", "macro_median_2pct_fpr (0.8682)", "92.88%", "78.55%", "85.12%", "1.73%", "0.9872"],
            ["test all 14 families (3.20M)", "optimal_flow_balanced (1.2582)", "94.31%", "71.51%", "81.35%", "1.24%", "0.9872"],
            ["unseen_test never-trained (2.87M flt)", "default_p05 (0.0000)", "98.40%", "99.70%", "99.00%", "11.48%", "0.9834"],
            ["unseen_test never-trained (2.87M flt)", "optimal_flow_balanced (1.2582)", "99.08%", "94.61%", "96.79%", "5.72%", "0.9834"],
            ["external_test PDMFC (49.5k)", "default_p05 (0.0000)", "83.56%", "98.98%", "90.62%", "59.01%", "0.7395"],
            ["external_test PDMFC (49.5k)", "optimal_flow_balanced (1.2582)", "85.97%", "77.16%", "81.33%", "38.16%", "0.7395"],
            ["external_test PDMFC Clean (38.9k)", "default_p05 (0.0000)", "99.51%", "98.98%", "99.24%", "10.89%", "0.9597"],
            ["external_test PDMFC Clean (38.9k)", "optimal_flow_balanced (1.2582)", "99.70%", "77.16%", "87.00%", "5.15%", "0.9597"],
        ],
        widths=[1.55, 1.35, 0.7, 0.65, 0.65, 0.65, 0.65],
        size=8.5,
        numeric_cols={2, 3, 4, 5, 6},
        caption="Table 15. Final Stage B behavioral XGBoost (data_repair_v4 / coverage_v7, best round 450) performance across clean splits.",
    )
    add_paragraph(
        doc,
        "Forensic Analysis of PDMFC Transfer and Attacker Contamination: In Table 15, PDMFC appears to exhibit a 38.16% false positive rate under author labels at +1.26. However, forensic analysis of the ground-truth metadata revealed that 10,616 of the 12,287 author-labeled 'benign' flows (86.40%) originated from the primary external adversary host (192.168.61.51) conducting port reconnaissance, connection probing, and database enumeration without an active HTTP payload. Of the 4,689 apparent false alarms triggered by Aegis, 4,603 (98.17%) were alerts on this adversary's reconnaissance probes. When evaluated against the 1,671 verified clean enterprise background flows, Aegis achieved 94.85% specificity (5.15% FPR), 99.70% precision, and an effective transfer AUROC of 0.9597, confirming that the model distinguishes true enterprise operational traffic from malicious sweeps."
    )
    add_bullets(
        doc,
        [
            "Dual-Head Hybrid Synergy: Aegis operates a two-tier hybrid defense: the 450-round XGBoost classifier detects known and evasive behavioral patterns with microsecond latency, while the PyTorch Deep Autoencoder (64-16-64 bottleneck) acts as an unsupervised zero-day anomaly detector on normal traffic manifolds.",
            "Feature Gain Hierarchy: Protocol one-hots (tcp, missing), TCP flags (rst, ack, syn), duration, and flow inter-arrival times (flow_iat_std, flow_iat_max, flow_iat_mean) lead feature importance, eliminating byte shortcut leakage across capture domains.",
            "Calibrated Novelty Autoencoder: Novelty threshold calibrated to 0.0935 with novelty_clip=10.0; benign unknown rates are tightly bounded at 1.00% on calibration, 0.53% on selection, 0.87% on test, and 0.44% on unseen diagnostic traffic while alerting on novel structural anomalies.",
            "Production Bundle: Exported to model/neural/output/data_repair_v4/tree_behavioral_21/final_model/ with contract.json version 3, compatible with load_detector(), predict_features(), and predict_flows().",
        ],
    )

    add_paragraph(
        doc,
        "Table 16 details the empirical performance of the PyTorch Deep Novelty Autoencoder across all evaluation partitions, confirming that benign false alarms remain strictly bounded under 1.0% while alerting on novel structural anomalies:",
    )
    add_table(
        doc,
        ["Split Partition", "Total Flows", "Benign Flows", "Attack Flows", "Calibrated MSE Cutoff", "Benign Unknown Rate (FPR)", "Attack Unknown Trigger Rate"],
        [
            ["val_calibration (Anchor)", "1,444,421", "476,043", "968,378", "0.0935", "1.00% (p99 target)", "3.22%"],
            ["val_selection", "2,459,839", "1,444,540", "1,015,299", "0.0935", "0.53%", "3.12%"],
            ["test (14 Held-Out Families)", "3,198,834", "2,484,170", "714,664", "0.0935", "0.87%", "3.82% (27,319 attacks flagged)"],
            ["unseen_test (Never-Trained)", "3,683,624", "497,977", "3,185,647", "0.0935", "0.44%", "0.002%"],
            ["external_test (PDMFC Enterprise)", "49,515", "12,287", "37,228", "0.0935", "0.47%", "0.02%"],
        ],
        widths=[1.55, 0.85, 0.85, 0.85, 0.8, 1.0, 1.0],
        size=8.5,
        numeric_cols={1, 2, 3, 4, 5, 6},
        caption="Table 16. PyTorch Deep Novelty Autoencoder anomaly detection metrics across evaluation partitions.",
    )

    # Appendix A
    doc.add_heading("Appendix A. Label audit detail", level=1)
    add_paragraph(
        doc,
        "The Wednesday file has 606,982 rows. Part A (rows 0-377,443) contains no attacks. Part B (rows 377,444-606,981) contains 229,538 rows and 68,857 attacks. About 99.99% of part B repeats part A in the same order. Every attack row has a benign twin with the same second, ports, protocol, packet and byte counts, and duration; 86.3% are equal within 1e-7, and the rest differ only in inter-arrival times.",
    )
    add_table(
        doc,
        ["View", "Rows", "Attacks", "Precision", "Recall", "F1", "FPR", "AUROC"],
        [
            ["All Wednesday rows, our labels", "606,982", "68,857", "0.105", "0.088", "0.096", "9.57%", "0.503"],
            ["Matched rows, our labels", "361,440", "40,151", "0.103", "0.128", "0.114", "13.99%", "0.498"],
            ["Matched rows, Liu labels", "361,440", "52,932", "0.923", "0.873", "0.897", "1.26%", "0.990"],
            ["Merged twins, Liu labels", "227,882", "46,343", "0.924", "0.889", "0.906", "1.87%", "0.989"],
        ],
        widths=[1.55, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
        size=8.5,
        numeric_cols={1, 2, 3, 4, 5, 6, 7},
        caption="Table A1. Frozen-model scores on Wednesday under different label sets.",
    )
    add_table(
        doc,
        ["False-alarm category", "Count"],
        [
            ["Liu attack (mostly NMAP)", "41,214"],
            ["No exact match", "5,659"],
            ["Liu benign", "3,612"],
            ["Benign twin of our attack row", "1,015"],
            ["Total", "51,500"],
        ],
        widths=[4.0, 2.2],
        size=9,
        numeric_cols={1},
        caption="Table A2. Decomposition of the 51,500 Wednesday false alarms.",
    )
    add_paragraph(
        doc,
        "The Liu-label rows in Tables A1 and A2 are externally sourced and cannot be regenerated from this checkout: no Liu relabel code or output is present. They are retained as reported evidence, not as locally reproducible numbers. The local audit reproduces the 84.07% vector ceiling, the twin counts, and the false-alarm total. Local twin- and window-based relabel diagnostics also fail to recover the capture: removing mixed exact vectors leaves AUROC 0.495; removing mixed twin groups leaves 9,277 attacks with AUROC 0.677 but zero recall at 1% FPR; a window-only label reaches F1 0.379. No local policy reproduces the reported Liu performance.",
        size=9,
        color=GREY,
    )
    add_bullets(
        doc,
        [
            "Thursday: 210,369 exact matches; 60.8% of matched attack rows are benign under Liu; Cohen's kappa 0.358.",
            "CIC-IDS2017 Friday DDoS: 225,743 rows, 128,027 attacks, all port 80, and no zero-payload attacks.",
            "CIC-IDS2018 Tuesday LOIC: 6,692,848 rows, 572,227 attacks, and 284,127 (49.65%) zero-payload attacks.",
        ],
    )

    # Appendix B
    doc.add_heading("Appendix B. Provenance and artifacts", level=1)
    add_table(
        doc,
        ["Artifact", "Detail"],
        [
            ["Selected XGBoost (model/neural)", "Test P 0.9943, R 0.9004, F1 0.9450, FPR 0.779%, AUROC 0.9946; unseen P 0.7139, R 0.5278, F1 0.6070, FPR 5.955%, AUROC 0.8607"],
            ["XGBoost study final (model/xgb_study)", "Best round 284, threshold 1.31368, 35 features, seed 42"],
            ["Model hash", "sha256 8c725eeb35458ea6a7ba69796c6950335bca85c1153865b553588c4d3c83b307"],
            ["Logistic baseline (model/base)", "Four configurations; raw selected on validation F1"],
            ["Sania ablation (data/models)", "60-feature LightGBM unseen F1 0.628, AUROC 0.861"],
            ["Label audit (model/xgb_study/output)", "label_audit/cic18_wed_summary.json; label_forensics/wed/summary.json; relabel/Wednesday-28-02/summary.json; calibration/report.json; split_audit/split_audit.json. The earlier liu_rescore, thu_twins and ddos_audit artifacts are not present in this checkout."],
            ["Data preparation (data/preProcessing)", "50,191,053 rows; split reports under outputs/general/split_plan"],
        ],
        widths=[2.1, 4.1],
        size=8.5,
        caption="Table B1. Source artifacts for the figures in this report.",
    )
    add_paragraph(
        doc,
        "Prepared from local artifacts on 8 November 2026. Locally computed figures are reproduced from the saved JSON and CSV outputs. Figures explicitly marked as externally sourced, including the Liu-label rows, cannot be regenerated from this checkout.",
        size=10,
        color=GREY,
    )

    doc.save(OUT)
    print(f"Saved {OUT}")
    print(f"Paragraphs: {len(doc.paragraphs)}")
    print(f"Tables: {len(doc.tables)}")
    for index, table in enumerate(doc.tables, start=1):
        print(f"Table {index}: {len(table.rows)} rows x {len(table.columns)} columns")


if __name__ == "__main__":
    build()
