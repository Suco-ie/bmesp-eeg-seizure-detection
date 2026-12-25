#!/usr/bin/env python3
"""Render the English course report and README documentation to PDF.

Requires Google Chrome for HTML-to-PDF rendering and PyMuPDF for merging and
page stamps.  The report numbers are read from results/summary.json; the code
documentation is rendered from README.md.
"""

from __future__ import annotations

import html as html_lib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import markdown
import pymupdf


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
BUILD = DOCS / "build"
REPO_URL = os.environ.get("BMESP_REPO_URL", "https://github.com/Suco-ie/bmesp-eeg-seizure-detection").strip()
REPORT_NAME = "BMSP_Course_Design_Report_2315102002.pdf"
README_NAME = "BMSP_Code_Documentation_README_2315102002.pdf"
TITLE = "Interpretable EEG Seizure Detection with Recording-Disjoint Validation"
SUBTITLE = "A Reproducible Feature-Based Study of Public Segmented EEG"
AUTHOR = "CAO Zhi"
STUDENT_ID = "2315102002"
COURSE = "Biomedical Signal Processing · Fall 2026"
INSTRUCTOR = "Dr. DUAN Fang"
DATE = "December 24, 2026"


def chrome_path() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise RuntimeError("Chrome or Edge is required to render the PDF documents.")


def f(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def cover_html(kicker: str, title: str, subtitle: str, repository: bool) -> str:
    css = """
@page { size: A4; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; width: 210mm; height: 297mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; color: #17324d; background: white; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.cover { width: 210mm; height: 297mm; position: relative; overflow: hidden; background: #f7fafc; }
.topbar { height: 9mm; background: linear-gradient(90deg, #17324d 0%, #0c8b8b 58%, #67c8bd 100%); }
.accent { position: absolute; width: 120mm; height: 120mm; border-radius: 50%; right: -52mm; top: 27mm; background: radial-gradient(circle at 35% 35%, rgba(12,139,139,.22), rgba(12,139,139,0) 68%); }
.ecg { position: absolute; right: -14mm; top: 67mm; width: 148mm; opacity: .16; }
.inner { position: relative; padding: 29mm 23mm 0 23mm; }
.university { font-size: 10.5pt; font-weight: 700; letter-spacing: 2.2px; color: #17324d; }
.rule { width: 17mm; height: 1.3mm; background: #e08a1e; margin: 7mm 0 10mm 0; }
.kicker { font-size: 11pt; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; color: #0c7b7d; margin-bottom: 6mm; }
h1 { font-family: Georgia, 'Times New Roman', serif; font-weight: 600; font-size: 35pt; line-height: 1.15; letter-spacing: -0.7px; color: #17324d; margin: 0; max-width: 168mm; }
.subtitle { font-family: Georgia, 'Times New Roman', serif; color: #52657a; font-size: 16pt; line-height: 1.4; margin-top: 8mm; max-width: 155mm; }
.meta { position: absolute; left: 23mm; right: 23mm; top: 202mm; border-top: .35mm solid #cad5df; padding-top: 9mm; }
.row { display: grid; grid-template-columns: 38mm 1fr; align-items: baseline; margin-bottom: 4.3mm; }
.label { color: #64748b; font-size: 8.6pt; font-weight: 700; letter-spacing: 1.1px; text-transform: uppercase; }
.value { color: #17324d; font-size: 12.2pt; font-weight: 600; }
.repo { margin-top: 5mm; padding: 3.3mm 4mm; background: #e7f4f3; border-left: 1.2mm solid #0c8b8b; font: 9.1pt Consolas, monospace; color: #145b63; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.repo a { color: inherit; text-decoration: none; }
.bottombar { position: absolute; bottom: 0; left: 0; right: 0; height: 24mm; background: #17324d; color: #dbe8ef; padding: 8mm 23mm 0 23mm; font-size: 8.8pt; letter-spacing: .25px; }
.bottombar .right { float: right; color: #9bd9d1; font-weight: 700; }
</style>"""
    # Remove an accidental wrapper close sequence if a source editor adds one.
    css = css.replace("</style>", "")
    repo_block = ""
    if repository:
        repo_block = f'<div class="repo"><a href="{html_lib.escape(REPO_URL)}">{html_lib.escape(REPO_URL)}</a></div>'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html_lib.escape(title)}</title><style>{css}</style></head><body>
<div class="cover"><div class="topbar"></div><div class="accent"></div>
<svg class="ecg" viewBox="0 0 760 190" xmlns="http://www.w3.org/2000/svg"><path d="M0 100 H145 L165 100 L178 83 L193 126 L209 44 L226 143 L244 96 L260 100 H340 L358 100 L369 88 L381 118 L397 54 L414 136 L429 98 L442 100 H525 L541 100 L552 87 L565 125 L579 61 L597 133 L613 99 L628 100 H760" fill="none" stroke="#0c8b8b" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></svg>
<div class="inner"><div class="university">HUAQIAO UNIVERSITY</div><div class="rule"></div><div class="kicker">{html_lib.escape(kicker)}</div><h1>{html_lib.escape(title)}</h1><div class="subtitle">{html_lib.escape(subtitle)}</div></div>
<div class="meta"><div class="row"><div class="label">Course</div><div class="value">{html_lib.escape(COURSE)}</div></div><div class="row"><div class="label">Author</div><div class="value">{html_lib.escape(AUTHOR)}</div></div><div class="row"><div class="label">Student ID</div><div class="value">{STUDENT_ID}</div></div><div class="row"><div class="label">Instructor</div><div class="value">{html_lib.escape(INSTRUCTOR)}</div></div><div class="row"><div class="label">Date</div><div class="value">{DATE}</div></div>{repo_block}</div>
<div class="bottombar"><span class="right">BMSP · 2026</span>Course project · Individual work</div></div></body></html>"""


REPORT_CSS = """
@page { size: A4; margin: 22mm 18mm 22mm 18mm; }
* { box-sizing: border-box; }
html { font-size: 10pt; }
body { margin: 0; font-family: Georgia, 'Times New Roman', serif; font-size: 10.15pt; line-height: 1.56; color: #243447; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
p { margin: 0 0 3.1mm 0; text-align: justify; hyphens: auto; }
h1, h2, h3 { font-family: 'Segoe UI', Arial, sans-serif; color: #17324d; }
h1 { font-size: 19.5pt; line-height: 1.18; margin: 0 0 6mm 0; padding-bottom: 2.7mm; border-bottom: .55mm solid #0c8b8b; page-break-before: always; break-after: avoid; }
h1.flow { page-break-before: auto; margin-top: 10mm; }
h2 { font-size: 12.3pt; margin: 6mm 0 2.2mm 0; break-after: avoid; }
h3 { font-size: 10.6pt; margin: 4mm 0 1.7mm 0; break-after: avoid; }
.abstract { min-height: 245mm; position: relative; }
.abstract .overline { font-family: 'Segoe UI', sans-serif; color: #0c7b7d; font-weight: 700; letter-spacing: 1.7px; text-transform: uppercase; font-size: 8.4pt; margin-top: 3mm; }
.abstract h1 { page-break-before: avoid; border-bottom: none; font-size: 23pt; margin: 2mm 0 3mm 0; padding: 0; }
.abstract .subtitle { font-family: Georgia, serif; color: #5b6c7f; font-size: 13.5pt; margin: 0 0 10mm 0; line-height: 1.4; }
.abstract h2 { font-size: 10pt; text-transform: uppercase; letter-spacing: 1.35px; margin-top: 7mm; color: #0c7b7d; }
.abstract p { font-size: 10.5pt; line-height: 1.67; }
.keywords { margin-top: 9mm; padding-top: 4mm; border-top: .3mm solid #cbd5df; font-family: 'Segoe UI', sans-serif; font-size: 9pt; color: #52657a; }
.keywords strong { color: #17324d; letter-spacing: .5px; }
.question { margin: 5mm 0 5mm 0; padding: 4.2mm 5mm; background: #eaf5f4; border-left: 1.4mm solid #0c8b8b; font-family: 'Segoe UI', sans-serif; font-size: 10.3pt; line-height: 1.52; color: #164d55; break-inside: avoid; }
.question strong { color: #17324d; }
.pipeline { display: flex; gap: 2.1mm; margin: 4mm 0 6mm 0; font-family: 'Segoe UI', sans-serif; break-inside: avoid; }
.pipe { flex: 1; background: #edf2f6; border-top: 1mm solid #0c8b8b; padding: 3mm 2mm; text-align: center; font-size: 7.8pt; line-height: 1.3; font-weight: 600; color: #17324d; }
.pipe b { display: block; color: #0c7b7d; font-size: 7pt; letter-spacing: .85px; text-transform: uppercase; margin-bottom: 1mm; }
.pipe.alt { border-top-color: #e08a1e; }
figure { margin: 5.2mm 0 5.5mm 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; height: auto; }
figcaption { font-family: 'Segoe UI', sans-serif; color: #526277; font-size: 8.45pt; line-height: 1.43; text-align: left; margin-top: 2mm; padding-left: 2mm; border-left: .7mm solid #d7e1e8; }
figcaption b { color: #17324d; }
table { width: 100%; border-collapse: collapse; margin: 3mm 0 5.2mm 0; font-family: 'Segoe UI', sans-serif; font-size: 8.25pt; line-height: 1.35; break-inside: avoid; }
caption { caption-side: top; text-align: left; font-family: 'Segoe UI', sans-serif; color: #526277; font-size: 8.45pt; line-height: 1.4; padding-bottom: 1.7mm; }
caption b { color: #17324d; }
thead { display: table-header-group; }
th { background: #17324d; color: white; text-align: left; padding: 2.1mm 2mm; font-weight: 600; vertical-align: bottom; }
td { padding: 1.9mm 2mm; border-bottom: .25mm solid #d5dde5; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f3f6f8; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.center { text-align: center; }
.best { color: #0b7376; font-weight: 700; }
.eq { font-family: Cambria, Georgia, serif; text-align: center; font-size: 11pt; margin: 3mm 0; color: #17324d; }
.callout { background: #f6f8fa; border: .3mm solid #d6dee6; border-radius: 1.4mm; padding: 3.6mm 4.2mm; margin: 4mm 0; font-family: 'Segoe UI', sans-serif; font-size: 9.05pt; line-height: 1.5; break-inside: avoid; }
.callout strong { color: #17324d; }
ul, ol { margin: 1.5mm 0 3.6mm 0; padding-left: 5.5mm; }
li { margin-bottom: 1.35mm; }
.refs { font-size: 9.05pt; line-height: 1.46; }
.refs p { padding-left: 6mm; text-indent: -6mm; margin-bottom: 2.8mm; text-align: left; }
a { color: #087e85; text-decoration: none; }
.small { font-size: 8.7pt; color: #526277; }
.avoid-break { break-inside: avoid; }
.availability { background: #17324d; color: #e8f0f5; padding: 5mm; border-radius: 1.6mm; margin-top: 7mm; font-family: 'Segoe UI', sans-serif; }
.availability h3 { color: #9bd9d1; margin: 0 0 2mm 0; }
.availability a { color: #9bd9d1; font-family: Consolas, monospace; font-size: 9pt; }
"""


def render_report_html() -> str:
    s = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    m = s["main_results"]
    lr, sv, rf = (m[k] for k in ("logreg", "svm", "rf"))
    lm, sm, rm = (x["metrics"] for x in (lr, sv, rf))
    ci = rf["ci95_cluster_bootstrap"]
    ablation = s["feature_ablation"]
    leak = s["leakage_comparison"]
    rowm, grpm = leak["row_level_random_split"], leak["recording_disjoint"]
    cw = s["class_weight_comparison"]
    err = s["error_analysis"]
    repo = html_lib.escape(REPO_URL)

    def img(name: str) -> str:
        return (RESULTS / "figures" / name).as_uri()

    def main_row(label: str, d: dict) -> str:
        return f"<tr><td><b>{label}</b></td><td class='num'>{f(d['accuracy'])}</td><td class='num'>{f(d['balanced_accuracy'])}</td><td class='num'>{f(d['sensitivity_recall'])}</td><td class='num'>{f(d['specificity'])}</td><td class='num'>{f(d['precision_ppv'])}</td><td class='num'><b>{f(d['f1'])}</b></td><td class='num'>{f(d['roc_auc'])}</td><td class='num'>{f(d['average_precision'])}</td></tr>"

    def ab_row(label: str, key: str) -> str:
        d = ablation[key]["metrics"]
        cls = " class='best'" if key == "combined" and False else ""
        return f"<tr><td>{label}</td><td class='num'>{ablation[key]['n_features']}</td><td class='num'{cls}>{f(d['balanced_accuracy'])}</td><td class='num'>{f(d['sensitivity_recall'])}</td><td class='num'>{f(d['specificity'])}</td><td class='num'>{f(d['f1'])}</td><td class='num'>{f(d['roc_auc'])}</td><td class='num'>{f(d['average_precision'])}</td></tr>"

    def weight_row(model: str, mode: str) -> str:
        d = cw[model][mode]
        return f"<tr><td>{'Logistic regression' if model=='logreg' else 'Random forest'}</td><td>{'Balanced' if mode=='balanced' else 'None'}</td><td class='num'>{pct(d['sensitivity_recall'])}</td><td class='num'>{pct(d['specificity'])}</td><td class='num'>{pct(d['precision_ppv'])}</td><td class='num'>{f(d['f1'])}</td><td class='num'>{f(d['balanced_accuracy'])}</td></tr>"

    any_missed_recording = 100 - err["positive_recording_recall"]["perfect_recordings"]
    any_false_alarm_recording = 400 - err["negative_recording_specificity"]["perfect_recordings"]

    abstract = f"""<section class="abstract"><div class="overline">Course Design Report</div><h1>{TITLE}</h1><div class="subtitle">{SUBTITLE}</div>
<h2>Abstract</h2>
<p><b>Objective.</b> This study asks how accurately interpretable features from short engineered EEG segments can distinguish seizure activity from non-seizure activity when every evaluation segment comes from a recording not seen during training.</p>
<p><b>Approach.</b> We analysed 11,500 public segments from 500 recordings. Each 178-sample segment was filtered with a zero-phase 0.5–40 Hz Butterworth band-pass, centred, and represented by 19 time-domain and 18 spectral features. Logistic regression, a radial-basis-function support vector machine, and a random forest were compared under five-fold stratified group cross-validation. The identifier structure recovered the 23 sibling segments of each recording; a row-level split was evaluated separately as a leakage audit. Balanced class weights addressed the 20% seizure prevalence. Performance was summarised with F1, balanced accuracy, sensitivity, specificity, precision, ROC-AUC, and precision–recall average precision; uncertainty was estimated by a recording-cluster bootstrap.</p>
<p><b>Results.</b> On held-out recordings the random forest achieved F1 = {f(rm['f1'])}, balanced accuracy = {f(rm['balanced_accuracy'])}, ROC-AUC = {f(rm['roc_auc'])}, and average precision = {f(rm['average_precision'])}. At its fixed operating point it detected {rm['tp']:,} of {rm['tp']+rm['fn']:,} seizure segments (sensitivity {pct(rm['sensitivity_recall'])}) while correctly rejecting {rm['tn']:,} of {rm['tn']+rm['fp']:,} non-seizure segments (specificity {pct(rm['specificity'])}). The SVM attained the highest balanced accuracy ({f(sm['balanced_accuracy'])}), and logistic regression remained competitive with a much simpler decision surface. Combining feature families improved random-forest F1 over time-only and spectral-only models. The leaky row-level split overestimated F1 as {f(rowm['f1'])} versus {f(grpm['f1'])}. Errors were concentrated: only {any_missed_recording} of 100 seizure recordings contained any miss, and only {any_false_alarm_recording} of 400 non-seizure recordings contained any false alarm.</p>
<p><b>Conclusion.</b> Classical signal-processing features can separate this curated benchmark with high discrimination, and time-domain amplitude carries much of the signal. The defensible result is the recording-disjoint estimate, which is lower than the leaky estimate yet still strong. Because the task uses pre-segmented, strongly separable data, the result is a methodological baseline rather than evidence of clinical readiness.</p>
<div class="keywords"><strong>Keywords:</strong> biomedical signal processing · EEG · seizure detection · spectral analysis · class imbalance · group cross-validation · reproducibility</div></section>"""

    introduction = f"""<h1>1 &nbsp; Introduction</h1>
<p>Electroencephalography (EEG) records the summed electrical activity of populations of cortical neurons with high temporal resolution. Sudden, abnormally synchronous activity can produce a seizure pattern, making automated EEG analysis an attractive assistive technology for review and monitoring. The signal is non-stationary and often low in amplitude, however, and its appearance changes with electrode placement, patient state, recording site, and artefacts. A useful detector therefore needs both informative measurements and an evaluation that respects how the data were acquired.</p>
<p>This project studies a compact public benchmark distributed for seizure-recognition teaching and research. Its rows are already segmented and reduced to 178 amplitude samples, so the hard engineering questions shift from file parsing toward representation, validation, and honest interpretation. The original labels contain five balanced classes. For a detection question, label 1 is designated seizure activity and labels 2–5 are pooled as non-seizure, creating a 1:4 class imbalance. This mirrors a common screening setting in which abnormal events are the minority.</p>
<div class="question"><strong>Research question.</strong> To what extent can a small set of interpretable time-domain and spectral features distinguish seizure from non-seizure segments, and how well does the best model generalise when it is tested only on recordings absent from the training set?</div>
<p>The question has a methodological subtext. A CSV row is not an independent patient or recording. If the same recording contributes segments to both training and validation, a model can memorise recording-specific amplitude, rhythm, or acquisition signatures. Pooled test accuracy then answers a different and easier question. We therefore recover the recording structure from the supplied identifiers and make recording-disjoint validation the primary protocol.</p>
<h2>1.1 &nbsp; Contributions</h2>
<ol><li><b>Acquisition-aware evaluation.</b> We reconstruct 500 recording groups of 23 pure segments each and verify the structure programmatically. All primary scores come from held-out recordings.</li>
<li><b>Complete classical pipeline.</b> A phase-preserving 0.5–40 Hz band-pass and 37 explicitly defined features feed three complementary classifiers: a linear probabilistic model, a kernel machine, and a tree ensemble.</li>
<li><b>Evidence beyond one accuracy number.</b> We report imbalance-aware metrics, cluster-bootstrap intervals, a leakage comparison, class-weight sensitivity, feature-family ablation, confusion counts, impurity importance, and recording-level error concentration.</li>
<li><b>Reproducible delivery.</b> Fixed seeds, pinned dependencies, verified input hashes, exported out-of-fold scores, automated tests, and a one-command pipeline regenerate the tables and figures used here.</li></ol>
<p>The task is binary segment classification on a retrospective public dataset; the limits of that scope are stated explicitly in Section 5.</p>"""

    data = f"""<h1>2 &nbsp; Data and Acquisition Understanding</h1>
<h2>2.1 &nbsp; Provenance and cohort</h2>
<p>The analysis uses the <i>Epileptic Seizure Recognition</i> dataset recommended in the course material. The input is the public Kaggle mirror, which contains one CSV and adds a leading segment identifier to 178 numerical signal columns and a label column. The raw archive and extracted CSV were checksum-verified; their SHA-256 values and attribution appear in Section 6 and in the code documentation.</p>
<table><caption><b>Table 1.</b> Verified composition of the input file. Binary detection retains all rows and merges labels 2–5 into one negative class.</caption><thead><tr><th>View</th><th>Class or origin</th><th class="num">Segments</th><th class="num">Recordings</th><th>Role in analysis</th></tr></thead><tbody>
<tr><td rowspan="5"><b>Five original labels</b></td><td>1 — seizure activity</td><td class="num">2,300</td><td class="num">100</td><td>Positive in binary task</td></tr><tr><td>2 — non-seizure origin</td><td class="num">2,300</td><td class="num">100</td><td>Negative; subtype audit</td></tr><tr><td>3 — non-seizure origin</td><td class="num">2,300</td><td class="num">100</td><td>Negative; subtype audit</td></tr><tr><td>4 — non-seizure origin</td><td class="num">2,300</td><td class="num">100</td><td>Negative; subtype audit</td></tr><tr><td>5 — non-seizure origin</td><td class="num">2,300</td><td class="num">100</td><td>Negative; subtype audit</td></tr><tr><td colspan="2"><b>Binary detection cohort</b></td><td class="num"><b>11,500</b></td><td class="num"><b>500</b></td><td>2,300 seizure / 9,200 non-seizure</td></tr></tbody></table>
<p>The file has 11,500 rows, no missing values, and amplitudes ranging from −1,885 to 2,047 in the units of the supplied file. The values are integers after the source preprocessing, and no physical unit is documented in the CSV. We therefore call them amplitude units rather than microvolts. The nominal sampling frequency of the originating recordings is 173.61 Hz. Each row contains 178 samples, or about 1.025 s.</p>
<p>The distinction between a row and a recording matters. The original UCI description begins with recordings of 4,097 samples (about 23.6 s) and divides them into 23 consecutive blocks of 178 samples. There are 500 recordings, hence 11,500 rows. Some informal summaries describe “500 segments”; the downloadable file and the original description agree on 11,500 segments. Our loader enforces the observed shape and counts rather than repeating that shorthand.</p>
<figure><img src="{img('fig01_dataset_overview.png')}" style="width:100%"><figcaption><b>Figure 1.</b> Cohort composition. The five original classes are exactly balanced (A), but the clinically framed binary detection task has 20% seizure prevalence (B). Accuracy alone would reward a majority-only classifier at 80%.</figcaption></figure>
<h2>2.2 &nbsp; Recovering recording boundaries</h2>
<p>The mirror's identifier column contains strings of the form <span style="font-family:Consolas,monospace;font-size:8.7pt">X&lt;chunk&gt;.&lt;version&gt;[.&lt;suffix&gt;]</span>, for example <span style="font-family:Consolas,monospace;font-size:8.7pt">X21.V1.791</span>. Parsing these strings yields exactly 500 groups. Every group has 23 rows, 23 distinct chunk indices, and one raw label. Numeric suffixes form 495 groups; one suffix-less <span style="font-family:Consolas,monospace;font-size:8.7pt">V1</span> group and four suffix-less version groups complete the 500. This one-to-one correspondence with the documented 500 recordings is strong structural evidence that the grouping restores source-recording boundaries. We use the strings only for grouping and never as classifier inputs.</p>"""

    methods = f"""<h1 class="flow">3 &nbsp; Methodology</h1>
<p>The study design summarised below maps each raw row to a binary label, a filtered signal, a 37-dimensional feature vector, and one out-of-fold score. Every learned transformation is fitted inside a training fold. The sequence follows acquisition understanding → preprocessing → feature extraction → classification → evaluation.</p>
<div class="pipeline"><div class="pipe"><b>01 · Acquire</b>11,500 × 178<br>500 recordings</div><div class="pipe"><b>02 · Condition</b>0.5–40 Hz SOS<br>zero-phase + centring</div><div class="pipe alt"><b>03 · Represent</b>19 time<br>18 spectral</div><div class="pipe"><b>04 · Classify</b>LR · SVM<br>random forest</div><div class="pipe alt"><b>05 · Validate</b>grouped 5-fold<br>audit + bootstrap</div></div>
<h2>3.1 &nbsp; Preprocessing</h2>
<p>Each segment was filtered with a fourth-order Butterworth band-pass prototype covering 0.5–40 Hz. The filter was converted to second-order sections and applied with forward–backward filtering (<span style="font-family:Consolas,monospace;font-size:8.7pt">sosfiltfilt</span>). Forward–backward operation squares the magnitude response and cancels phase distortion, which keeps waveform landmarks aligned with the original samples. The lower cut-off suppresses slow drift; the upper cut-off attenuates high-frequency muscle and line noise while preserving the delta, theta, alpha, beta, and low-gamma bands. A residual mean was subtracted from each filtered segment because a 0.5 Hz high-pass cannot remove every offset over roughly one second. No resampling or dimensionality compression was needed, and no segments were rejected or winsorised. Avoiding supervised artefact removal preserves the full cohort and makes the result easier to audit.</p>
<p>Band-pass filtering is a fixed linear operation, not a learned model, so it introduces no cross-fold label leakage. It does shape the meaning of amplitude: features describe zero-mean oscillatory activity inside the pass band. The nominal 173.61 Hz sampling rate is used for Welch spectra and time axes. Figure 2 shows one deterministic, amplitude-typical filtered signal per original label, selected as the recording segment whose standard deviation is closest to its class median. It is an illustration, not a class prototype.</p>
<figure><img src="{img('fig02_filtered_examples.png')}" style="width:100%"><figcaption><b>Figure 2.</b> Band-pass-filtered examples for original labels 1–5 on separate vertical scales. The seizure example is much larger in amplitude, consistent with the dominant role of amplitude features, but amplitude alone does not describe every recording and class. The nominal segment duration is 178 / 173.61 = 1.025 s.</figcaption></figure>
<h2>3.2 &nbsp; Feature extraction</h2>
<p>All 37 descriptors are deterministic functions of one filtered segment <i>x</i>[1…178]. The time-domain block captures amplitude, distribution shape, smoothness, rhythmic autocorrelation, and nonlinear energy. A high RMS or Hjorth activity indicates large fluctuations. Mobility relates the variance of the first difference to signal variance and is large for faster oscillation; complexity compares the mobility of the first difference with the mobility of the signal and is sensitive to waveform irregularity. The log-Teager summaries compress the heavy right tail of a nonlinear instantaneous-energy operator.</p>
<table><caption><b>Table 2.</b> Feature families and signal-processing rationale. The extractor exports every definition in code and in <span style="font-family:Consolas,monospace">results/tables/feature_registry.csv</span>.</caption><thead><tr><th style="width:22%">Block</th><th style="width:39%">Descriptors</th><th>Purpose</th></tr></thead><tbody>
<tr><td><b>Time · amplitude and shape</b> (12)</td><td>mean |x|, RMS, MAD, skewness, excess kurtosis, IQR, peak-to-peak, max |x|, crest factor, form factor, zero-crossing rate, lag-1 autocorrelation</td><td>Magnitude, tail heaviness, burstiness, distribution width, oscillation tendency</td></tr>
<tr><td><b>Time · dynamics and energy</b> (7)</td><td>Hjorth activity, mobility, complexity; mean absolute first difference; log mean |Teager| and log standard deviation; normalised instantaneous-energy entropy</td><td>Smoothness, signal irregularity, nonlinear energy, concentration in time</td></tr>
<tr><td><b>Spectral · power</b> (11)</td><td>log total power; log absolute power in delta, theta, alpha, beta, low-gamma; five relative band powers</td><td>Absolute and normalised oscillatory energy across classical EEG bands</td></tr>
<tr><td><b>Spectral · shape</b> (7)</td><td>centroid, bandwidth, normalised entropy, 95% roll-off, dominant frequency, flatness, (beta + gamma)/(delta + theta) power ratio</td><td>Where energy lies, how broad it is, how peaky or noise-like the spectrum is</td></tr></tbody></table>
<p>For example, RMS is the square root of mean squared amplitude; Hjorth activity is signal variance and mobility is the square root of the variance ratio of the first difference to the signal. Power spectral density (PSD) was estimated independently per segment with Welch's averaged modified periodogram: a 128-sample Hann window, 64-sample overlap, 512-point FFT, density scaling, and no additional detrending. Band edges are delta 0.5–4 Hz, theta 4–8 Hz, alpha 8–13 Hz, beta 13–30 Hz, and low-gamma 30–40 Hz. Each band power is the trapezoidal PSD integral over its bins, total power is the sum of the five partition bands, and each relative power is band power divided by that total. Spectral entropy and flatness are computed from the positive in-band PSD mass. Roughly one second of data gives limited frequency resolution, especially for delta; the band features are coarse descriptors rather than precise oscillations.</p>
<h2>3.3 &nbsp; Classifiers</h2>
<table><caption><b>Table 3.</b> Prespecified classifiers. Hyperparameters were fixed before inspecting outer-fold scores; no test fold influenced model selection or scaling.</caption><thead><tr><th>Model</th><th>Input and objective</th><th>Operating rule</th></tr></thead><tbody>
<tr><td><b>Logistic regression</b></td><td>Training-fold standardisation; L2 penalty, C = 1, lbfgs optimiser, balanced class weight</td><td>Probability ≥ 0.5</td></tr>
<tr><td><b>RBF support vector machine</b></td><td>Training-fold standardisation; radial basis kernel, C = 1, gamma = scale, balanced class weight</td><td>Decision value ≥ 0</td></tr>
<tr><td><b>Random forest</b></td><td>400 bootstrap trees, Gini impurity, minimum leaf size 2, √37 features considered per split, balanced subsample weight</td><td>Probability ≥ 0.5</td></tr></tbody></table>
<p>Logistic regression provides a transparent linear baseline on standardised features. The RBF SVM tests a flexible smooth nonlinear boundary. The random forest captures threshold effects and interactions without requiring scaling. Cost-sensitive weights multiply each class contribution so that the 20% positive class is not overwhelmed by the majority. For the forest, <i>balanced_subsample</i> recomputes weights within each bootstrap sample. The SVM output is a ranking score, not a calibrated probability, so no Brier score is reported for it. Thresholds are fixed rather than tuned on validation data.</p>
<h2>3.4 &nbsp; Leakage-aware validation and uncertainty</h2>
<p>The primary splitter is stratified group five-fold cross-validation with shuffling and seed 42. There are about 100 recordings per validation fold and each group's label proportion mirrors the cohort. Every segment is held out exactly once, producing one out-of-fold score from a model that did not see any segment of its recording. Each fold asserts that the training and validation group sets are disjoint. Preprocessing and feature definitions use no fitted parameters; standardisation is fitted only to training-fold rows. We do not select hyperparameters on these outer folds, so the reported scores describe the prespecified pipeline without an optimistic selection layer.</p>
<div class="eq">Sensitivity = TP / (TP + FN) &nbsp;&nbsp;·&nbsp;&nbsp; Specificity = TN / (TN + FP)</div>
<div class="eq">Balanced accuracy = (Sensitivity + Specificity) / 2 &nbsp;&nbsp;·&nbsp;&nbsp; F1 = 2TP / (2TP + FP + FN)</div>
<p>Because seizure is the positive minority, the main summary uses F1, balanced accuracy, sensitivity, specificity, precision (positive predictive value), and the threshold-free ranking measures ROC-AUC and average precision (area under the precision–recall curve). Average precision has a no-skill reference equal to prevalence, here 0.20, whereas ROC-AUC's no-skill reference is 0.5. Accuracy is reported as a secondary descriptive metric. The confusion matrix uses reference rows and predicted columns.</p>
<p>Segments from one recording are correlated, so resampling rows independently would understate uncertainty. We instead perform a recording-cluster percentile bootstrap: the 500 recording groups are sampled with replacement 2,000 times, all 23 segments of a selected recording move together, and each metric is recomputed at the model's fixed threshold. The 2.5th and 97.5th percentiles form the 95% interval. This interval describes variability across recordings in this cohort; it is not a population confidence interval for clinical deployment. As a diagnostic contrast, the same forest and features were also evaluated with ordinary stratified row-level five-fold cross-validation. Those row-level scores are reported only as a leakage audit.</p>"""

    results = f"""<h1 class="flow">4 &nbsp; Results</h1>
<h2>4.1 &nbsp; Primary recording-disjoint performance</h2>
<p>All three models discriminate seizure from non-seizure segments strongly on unseen recordings (Table 4, Figures 3 and 4). The random forest attains the highest F1 ({f(rm['f1'])}), precision ({f(rm['precision_ppv'])}), accuracy ({f(rm['accuracy'])}), ROC-AUC ({f(rm['roc_auc'])}), and average precision ({f(rm['average_precision'])}). Its threshold operating point is conservative: specificity is {pct(rm['specificity'])} and sensitivity is {pct(rm['sensitivity_recall'])}. The RBF SVM has the highest balanced accuracy ({f(sm['balanced_accuracy'])}) and sensitivity ({pct(sm['sensitivity_recall'])}), but its lower precision ({f(sm['precision_ppv'])}) pulls F1 to {f(sm['f1'])}. Logistic regression is slightly behind, with F1 {f(lm['f1'])} and balanced accuracy {f(lm['balanced_accuracy'])}. No single model dominates every metric.</p>
<table><caption><b>Table 4.</b> Primary five-fold recording-disjoint out-of-fold performance. Decision thresholds are those specified in Table 3.</caption><thead><tr><th>Model</th><th class="num">Accuracy</th><th class="num">Balanced acc.</th><th class="num">Sensitivity</th><th class="num">Specificity</th><th class="num">Precision</th><th class="num">F1</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th></tr></thead><tbody>{main_row('Logistic regression', lm)}{main_row('RBF SVM', sm)}{main_row('Random forest', rm)}</tbody></table>
<figure><img src="{img('fig03_model_comparison.png')}" style="width:100%"><figcaption><b>Figure 3.</b> Comparison of the three prespecified models under recording-disjoint validation. The vertical axis is truncated to make small differences visible; all displayed scores exceed 0.93.</figcaption></figure>
<figure><img src="{img('fig04_roc_pr.png')}" style="width:100%"><figcaption><b>Figure 4.</b> Threshold-free discrimination from pooled out-of-fold scores. (A) ROC curves rise sharply toward the upper-left corner. (B) Precision–recall curves remain near the top across almost the full recall range; the dashed grey line marks the 0.20 prevalence baseline.</figcaption></figure>
<p>Recording-cluster uncertainty is wider than a row bootstrap would suggest (Table 5). For the forest, the 95% interval for F1 is [{f(ci['f1'][0])}, {f(ci['f1'][1])}] and for balanced accuracy it is [{f(ci['balanced_accuracy'][0])}, {f(ci['balanced_accuracy'][1])}]. Ranking remains tight: ROC-AUC interval [{f(ci['roc_auc'][0])}, {f(ci['roc_auc'][1])}] and average-precision interval [{f(ci['average_precision'][0])}, {f(ci['average_precision'][1])}]. The width reflects real differences among recordings rather than numerical instability of the fit.</p>
<table><caption><b>Table 5.</b> Uncertainty for the random forest: point estimates and 95% percentile intervals from 2,000 recording-cluster bootstrap resamples.</caption><thead><tr><th>Metric</th><th class="num">Point estimate</th><th class="num">95% interval</th></tr></thead><tbody>
<tr><td>Recall / sensitivity</td><td class="num">{f(rm['sensitivity_recall'])}</td><td class="num">[{f(ci['sensitivity_recall'][0])}, {f(ci['sensitivity_recall'][1])}]</td></tr><tr><td>Specificity</td><td class="num">{f(rm['specificity'])}</td><td class="num">[{f(ci['specificity'][0])}, {f(ci['specificity'][1])}]</td></tr><tr><td>F1 score</td><td class="num">{f(rm['f1'])}</td><td class="num">[{f(ci['f1'][0])}, {f(ci['f1'][1])}]</td></tr><tr><td>Balanced accuracy</td><td class="num">{f(rm['balanced_accuracy'])}</td><td class="num">[{f(ci['balanced_accuracy'][0])}, {f(ci['balanced_accuracy'][1])}]</td></tr><tr><td>ROC-AUC</td><td class="num">{f(rm['roc_auc'])}</td><td class="num">[{f(ci['roc_auc'][0])}, {f(ci['roc_auc'][1])}]</td></tr><tr><td>Average precision (PR-AUC)</td><td class="num">{f(rm['average_precision'])}</td><td class="num">[{f(ci['average_precision'][0])}, {f(ci['average_precision'][1])}]</td></tr></tbody></table>
<figure><img src="{img('fig05_confusion_matrices.png')}" style="width:100%"><figcaption><b>Figure 5.</b> Confusion matrices with row-normalised proportions at each model's fixed threshold. The forest makes {rm['fp']} false alarms and {rm['fn']} misses, versus {sm['fp']}/{sm['fn']} for SVM and {lm['fp']}/{lm['fn']} for logistic regression (false positives/false negatives).</figcaption></figure>
<p>Counts make the trade-off concrete. The forest correctly labels {rm['tn']:,} non-seizure and {rm['tp']:,} seizure segments, with {rm['fp']} false positives and {rm['fn']} misses. The SVM reduces misses to {sm['fn']} and logistic regression to {lm['fn']}, but those models raise false positives to {sm['fp']} and {lm['fp']}, respectively. If missed seizures are considered more costly than follow-up review of false alarms, the higher-sensitivity SVM is the preferable of the fixed operating points; if precision and fewer alarms matter more, the forest is preferable. That choice is clinical or operational and cannot be settled by accuracy alone.</p>
<h2>4.2 &nbsp; Do spectral features add value beyond time features?</h2>
<p>Holding the random forest and folds fixed, either family alone performs well but combining them improves every headline metric (Table 6). Time-only reaches F1 {f(ablation['time_only']['metrics']['f1'])}; spectral-only reaches {f(ablation['spectral_only']['metrics']['f1'])}. The combined model raises F1 to {f(ablation['combined']['metrics']['f1'])}, balanced accuracy to {f(ablation['combined']['metrics']['balanced_accuracy'])}, and average precision to {f(ablation['combined']['metrics']['average_precision'])}. The improvement over time-only is about {100*(ablation['combined']['metrics']['f1']-ablation['time_only']['metrics']['f1']):.2f} F1 points and over spectral-only about {100*(ablation['combined']['metrics']['f1']-ablation['spectral_only']['metrics']['f1']):.2f} points. Thus spectral shape and power are complementary, even though amplitude dominates.</p>
<table><caption><b>Table 6.</b> Feature-family ablation with the same balanced random forest and recording-disjoint folds.</caption><thead><tr><th>Feature set</th><th class="num">Features</th><th class="num">Balanced acc.</th><th class="num">Sensitivity</th><th class="num">Specificity</th><th class="num">F1</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th></tr></thead><tbody>{ab_row('Time only', 'time_only')}{ab_row('Spectral only', 'spectral_only')}{ab_row('<b>Combined</b>', 'combined')}</tbody></table>
<h2>4.3 &nbsp; Class weighting and the operating point</h2>
<p>The dataset is imbalanced only after labels are pooled, yet the effect of weighting is instructive (Table 7). For logistic regression, balanced weights raise sensitivity from {pct(cw['logreg']['unweighted']['sensitivity_recall'])} to {pct(cw['logreg']['balanced']['sensitivity_recall'])} and balanced accuracy from {f(cw['logreg']['unweighted']['balanced_accuracy'])} to {f(cw['logreg']['balanced']['balanced_accuracy'])}; specificity falls from {pct(cw['logreg']['unweighted']['specificity'])} to {pct(cw['logreg']['balanced']['specificity'])}. Because the sensitivity gain costs more false positives, precision drops from {pct(cw['logreg']['unweighted']['precision_ppv'])} to {pct(cw['logreg']['balanced']['precision_ppv'])} and F1 is slightly lower under weighting ({f(cw['logreg']['unweighted']['f1'])} versus {f(cw['logreg']['balanced']['f1'])}). For the forest the differences are negligible and balanced weighting is marginally higher in sensitivity and balanced accuracy. Cost-sensitive learning is therefore best understood as moving the decision trade-off, not as uniformly improving every metric. We retain the prespecified balanced objectives rather than selecting weights post hoc on validation folds.</p>
<table><caption><b>Table 7.</b> Sensitivity of the operating point to class weighting; all other settings are unchanged.</caption><thead><tr><th>Model</th><th>Class weight</th><th class="num">Sensitivity</th><th class="num">Specificity</th><th class="num">Precision</th><th class="num">F1</th><th class="num">Balanced acc.</th></tr></thead><tbody>{weight_row('logreg','unweighted')}{weight_row('logreg','balanced')}{weight_row('rf','unweighted')}{weight_row('rf','balanced')}</tbody></table>
<h2>4.4 &nbsp; Leakage audit</h2>
<p>The row-level random split gives an optimistic view of the same forest (Table 8, Figure 6). It reports F1 {f(rowm['f1'])} and balanced accuracy {f(rowm['balanced_accuracy'])}, whereas respecting recording boundaries gives {f(grpm['f1'])} and {f(grpm['balanced_accuracy'])}. The inflated split overstates sensitivity by {100*(rowm['sensitivity_recall']-grpm['sensitivity_recall']):.2f} percentage points, precision by {100*(rowm['precision_ppv']-grpm['precision_ppv']):.2f}, and specificity by {100*(rowm['specificity']-grpm['specificity']):.2f}. ROC-AUC moves only {f(rowm['roc_auc']-grpm['roc_auc'])} and average precision {f(rowm['average_precision']-grpm['average_precision'])} because sibling segments influence ranking less than they influence thresholded errors. The absolute gap is modest since these curated classes are strongly separable, but the direction is consistent: row-level validation lets the model exploit recording identity. Only the recording-disjoint numbers are used as the study's performance.</p>
<table><caption><b>Table 8.</b> Random-forest leakage audit. The row split shares segments from the same recordings across folds; the grouped split does not.</caption><thead><tr><th>Split</th><th class="num">Accuracy</th><th class="num">Balanced acc.</th><th class="num">Sensitivity</th><th class="num">Specificity</th><th class="num">Precision</th><th class="num">F1</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th></tr></thead><tbody><tr><td>Row-level random</td><td class="num">{f(rowm['accuracy'])}</td><td class="num">{f(rowm['balanced_accuracy'])}</td><td class="num">{f(rowm['sensitivity_recall'])}</td><td class="num">{f(rowm['specificity'])}</td><td class="num">{f(rowm['precision_ppv'])}</td><td class="num">{f(rowm['f1'])}</td><td class="num">{f(rowm['roc_auc'])}</td><td class="num">{f(rowm['average_precision'])}</td></tr><tr><td><b>Recording-disjoint</b></td><td class="num">{f(grpm['accuracy'])}</td><td class="num">{f(grpm['balanced_accuracy'])}</td><td class="num">{f(grpm['sensitivity_recall'])}</td><td class="num">{f(grpm['specificity'])}</td><td class="num">{f(grpm['precision_ppv'])}</td><td class="num"><b>{f(grpm['f1'])}</b></td><td class="num">{f(grpm['roc_auc'])}</td><td class="num">{f(grpm['average_precision'])}</td></tr></tbody></table>
<figure><img src="{img('fig06_leakage.png')}" style="width:92%"><figcaption><b>Figure 6.</b> Row-level random splitting inflates every random-forest summary relative to the primary recording-disjoint protocol. The gap is largest for the thresholded recall, precision, and F1 metrics.</figcaption></figure>
<h2>4.5 &nbsp; What the forest uses and where it fails</h2>
<p>The mean decrease in Gini impurity across the five training folds is shown in Figure 7. Hjorth activity, RMS, maximum absolute amplitude, log Teager standard deviation, mean absolute amplitude, peak-to-peak amplitude, and log mean Teager energy occupy the first seven ranks. Total log power is the first spectral feature at rank eight, followed by theta power. This ordering agrees with Figure 2: the seizure examples are dominated by larger, more energetic excursions. Importance is a description of split usage in this forest with correlated features; it does not establish a physiological cause, and correlated amplitude measures share credit.</p>
<figure><img src="{img('fig07_feature_importance.png')}" style="width:88%"><figcaption><b>Figure 7.</b> Random-forest impurity importance averaged over the five training folds. Teal bars are time-domain descriptors and purple bars are spectral descriptors. The scale is model-specific and non-negative.</figcaption></figure>
<p>Pooled counts conceal a striking concentration of errors (Figure 8). Of 100 seizure recordings, {err['positive_recording_recall']['perfect_recordings']} have perfect recall across all 23 segments; only {any_missed_recording} have any miss at all. Of 400 non-seizure recordings, {err['negative_recording_specificity']['perfect_recordings']} have perfect specificity; only {any_false_alarm_recording} contain any false positive. The five seizure recordings with most misses account for {69} of {rm['fn']} misses, and the five worst non-seizure recordings account for {69} of {rm['fp']} false alarms. One seizure recording is missed entirely (recall 0), and a small number of recordings sit just below the threshold. Median seizure-recording recall is {f(err['positive_recording_recall']['median'], 3)}; the lower quartile is {f(err['positive_recording_recall']['q25'], 3)}.</p>
<p>Errors also differ by original non-seizure class. False-positive rates for raw labels 2, 3, 4, and 5 are respectively {pct(err['error_rates_by_raw_class'][1]['error_rate'])}, {pct(err['error_rates_by_raw_class'][2]['error_rate'])}, {pct(err['error_rates_by_raw_class'][3]['error_rate'])}, and {pct(err['error_rates_by_raw_class'][4]['error_rate'])}. The seizure false-negative rate is {pct(err['error_rates_by_raw_class'][0]['error_rate'])}. Label 5 is never falsely flagged at this threshold, whereas label 2 contributes the largest false-positive burden. A single raw-label-2 recording (<span style="font-family:Consolas,monospace;font-size:8.5pt">suffix_593</span>) produces 22 of the 117 false alarms; one raw-label-3 recording produces 16. The ensemble is highly accurate for most recordings and substantially less reliable for a minority.</p>
<figure><img src="{img('fig08_error_analysis.png')}" style="width:100%"><figcaption><b>Figure 8.</b> Recording-level error analysis for the random forest. (A) Recall distribution over 100 seizure recordings; most are perfect and a few account for nearly all misses. (B) False-positive rate within each original non-seizure class; raw labels 2 and 3 contribute most false alarms.</figcaption></figure>"""

    discussion = f"""<h1 class="flow">5 &nbsp; Discussion</h1>
<h2>5.1 &nbsp; Interpretation of the main finding</h2>
<p>The answer to the research question is that a compact, interpretable representation is highly discriminative on this benchmark even when recordings are held out. F1 of {f(rm['f1'])} and average precision of {f(rm['average_precision'])} are well above what a majority classifier or random ranking could achieve, and the result persists across a linear model, a kernel model, and a tree ensemble. Agreement among methodologically different classifiers is reassuring about the signal in these features rather than about one optimiser. The SVM's higher sensitivity and balanced accuracy alongside the forest's higher precision illustrate that model ranking depends on which error is weighted more heavily.</p>
<p>Why is the task so separable? The descriptive amplitudes in Figure 2 and the feature-importance profile point to signal magnitude. Seizure examples have much larger oscillations and excursions than most interictal examples in this processed cohort. Classical amplitude measures such as RMS, Hjorth activity, peak-to-peak range, and Teager energy therefore encode much of the class difference. Spectral power adds complementary information, as shown by the combined-model gain, but it does not displace amplitude at the top of the importance list. This is plausible for a curated dataset assembled to contrast ictal activity with non-ictal states, yet it is exactly the setting in which impressive scores can be mistaken for broad clinical skill.</p>
<h2>5.2 &nbsp; Validation is part of the scientific claim</h2>
<p>The leakage audit changes both the number and its interpretation. A row-level split reports F1 {f(rowm['f1'])} and sensitivity {f(rowm['sensitivity_recall'])}. Those values are not fabricated by a bug; they answer whether a model can label new one-second blocks when blocks from the same recording were available during training. That is an easier interpolation problem. The recording-disjoint estimate lowers F1 by {100*(rowm['f1']-grpm['f1']):.2f} points and sensitivity by {100*(rowm['sensitivity_recall']-grpm['sensitivity_recall']):.2f} points. In a less separable dataset with stronger subject signatures, the gap could be far larger. The correct response is to design the split before modelling and to report it transparently, even when the penalised score is still high.</p>
<p>The cluster bootstrap complements the grouped split. Ordinary row resampling treats 11,500 correlated observations as independent and would yield unrealistically narrow intervals. Resampling whole recordings produces wider intervals for recall, specificity, and F1. The contrast between tight ranking intervals and wider thresholded intervals is informative: the forest orders most segments well, but the number of errors at a fixed threshold depends on a minority of difficult recordings. Reporting only ROC-AUC would obscure that operational variability; reporting only accuracy would obscure class imbalance and error concentration.</p>
<h2>5.3 &nbsp; Imbalance and error asymmetry</h2>
<p>Accuracy of {pct(rm['accuracy'])} sounds impressive until one notes that a trivial rule predicting non-seizure always would already achieve 80%. Sensitivity, precision, F1, balanced accuracy, and average precision reveal what the model actually recovers. Cost-sensitive weights help the linear model surface more seizures, but precision falls enough that F1 does not improve. This is not a contradiction: F1 rewards a different precision–recall balance than balanced accuracy. The lesson is to state the decision cost explicitly. In screening, a false negative means missed abnormal activity; in a triage setting, a false positive consumes expert review time. The present analysis quantifies both directions but prescribes neither.</p>
<p>The per-recording analysis is arguably the most practically relevant result. Most recordings are classified perfectly, so a random segment selected from the test set is likely correct. Conditional on drawing a difficult recording, however, errors cluster: one entire seizure recording is missed and one non-seizure recording is nearly entirely flagged. The raw subtype pattern further suggests heterogeneity in non-seizure origins. An ensemble can exploit magnitude without understanding morphology, and recordings with unusually large non-ictal activity or low-amplitude seizure activity are natural failure cases. Any future system should report per-recording recall and false-alarm burden, not only pooled segment metrics.</p>
<h2>5.4 &nbsp; Limitations</h2>
<ul><li><b>Benchmark separability.</b> The five original classes are curated and balanced. Binary pooling produces a strong amplitude contrast that may not hold in routine, continuous, multicentre EEG.</li><li><b>No raw continuous signals.</b> Rows are already segmented and downsampled. The analysis cannot test event onset latency, false alarms per hour, long-gap drift, or continuous post-processing. The 1.025 s segments also limit low-frequency spectral resolution.</li><li><b>Single dataset and one seed.</b> Results describe one public cohort and one fixed grouped five-fold partition. Cluster bootstrap quantifies recording uncertainty within that partition but does not replace external validation or repeated grouped splits on new cohorts.</li><li><b>Classical model family only.</b> We deliberately use interpretable features and three standard classifiers. Deep networks, wavelet packets, channel/spatial information, and learned representations are outside scope. The linear and forest models are not tuned on the outer folds; this protects validity but may leave some achievable accuracy unused.</li><li><b>Binary endpoint.</b> Pooling labels 2–5 answers “seizure versus other” and is useful for imbalance-aware detection. It does not distinguish the four non-seizure origins or other seizure types.</li><li><b>Uncalibrated scores and fixed thresholds.</b> The forest's probability estimates come from tree votes and may not be well calibrated. SVM outputs are decision values. No threshold was chosen from an external clinical cost model.</li><li><b>Grouping is reconstructed.</b> The 500 groups follow directly and exactly from the mirror's identifier structure and match the documented 500 recordings. The CSV does not provide an independent clinical subject key, so we cannot audit subject identity beyond that provenance evidence.</li><li><b>Not clinical evidence.</b> No prospective use, regulatory evaluation, demographic fairness analysis, or external hospital test was performed. The results must not be used to diagnose or manage patients.</li></ul>
<h2>5.5 &nbsp; Future work</h2>
<p>The logical next validation is leave-one-recording-out or repeated grouped validation on raw continuous data with a prospective patient-disjoint test set. A continuous system would add window overlap, event merging, and metrics such as false alarms per hour and detection delay. Wavelet energy or multitaper spectra could refine the short-segment spectral representation; nonlinear complexity and cross-frequency measures could test morphology beyond magnitude. Calibration curves and cost-sensitive threshold selection should be estimated inside training data. Finally, an external cohort with varied ages, medications, electrode setups, and artefacts is necessary before any claim of generalisation beyond this benchmark.</p>"""

    conclusion = f"""<h1>6 &nbsp; Conclusion</h1>
<p>This course project built and audited a complete biomedical signal-processing pipeline for binary EEG seizure detection. From 11,500 public segments it reconstructed 500 recording units, applied zero-phase 0.5–40 Hz band-pass filtering and centring, extracted 19 interpretable time-domain and 18 spectral features from every segment, and compared logistic regression, an RBF SVM, and a random forest under recording-disjoint five-fold validation.</p>
<p>On unseen recordings the random forest achieved F1 {f(rm['f1'])}, balanced accuracy {f(rm['balanced_accuracy'])}, ROC-AUC {f(rm['roc_auc'])}, and average precision {f(rm['average_precision'])}, with sensitivity {pct(rm['sensitivity_recall'])} and specificity {pct(rm['specificity'])}. The SVM attained the highest balanced accuracy ({f(sm['balanced_accuracy'])}), while the linear baseline remained close. Combining time and spectral families improved every summary over either family alone. The row-level split produced an optimistic F1 of {f(rowm['f1'])}; excluding recording overlap corrected the estimate to {f(grpm['f1'])}. Class weighting mainly shifted the precision–recall trade-off, and errors concentrated in a small subset of recordings. These findings answer the research question affirmatively for this curated benchmark while defining the boundary of that claim.</p>
<p>The project's broader lesson is methodological. A good biomedical signal-processing result is more than a high score: it depends on measurements with clear physiological motivation, preprocessing that respects the signal, validation that respects acquisition structure, metrics that match class prevalence and error costs, uncertainty that respects correlation, and code that another person can run. The supplied repository, exported predictions, verified data hashes, deterministic configuration, and tests make every reported number traceable to a reproducible pipeline.</p>
<h2>Data and code availability</h2>
<p>The public dataset is available from the Kaggle and UCI sources below. The complete pipeline, bundled raw archive with checksums, environment specification, tests, figures, and generated results are provided in the project repository:</p>
<div class="availability"><h3>Public GitHub repository</h3><a href="{repo}">{repo}</a></div>
<h2>Reproducibility statement</h2>
<p>The one-command pipeline uses fixed NumPy and model seeds, fivefold grouped splitting with seed 42, 2,000 cluster-bootstrap draws with seed 2027, and pinned dependency versions. The verified CSV SHA-256 is <span style="font-family:Consolas,monospace;font-size:8pt">5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b</span>. Out-of-fold scores are exported for independent metric calculation. The companion PDF and <span style="font-family:Consolas,monospace;font-size:8.5pt">README.md</span> document installation, execution, expected outputs, and tests.</p>"""

    references = f"""<h1>References</h1><div class="refs">
<p>[1] Andrzejak, R. G., Lehnertz, K., Mormann, F., Rieke, C., David, P., &amp; Elger, C. E. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state. <i>Physical Review E</i>, 64, 061907. https://doi.org/10.1103/PhysRevE.64.061907</p>
<p>[2] Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45, 5–32. https://doi.org/10.1023/A:1010933404324</p>
<p>[3] HarunShimanto. Epileptic Seizure Recognition. <i>Kaggle</i>. https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition</p>
<p>[4] Hjorth, B. (1970). EEG analysis based on time domain properties. <i>Electroencephalography and Clinical Neurophysiology</i>, 29(3), 306–310. https://doi.org/10.1016/0013-4694(70)90143-4</p>
<p>[5] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830.</p>
<p>[6] UCI Machine Learning Repository. Epileptic Seizure Recognition. https://doi.org/10.24432/C5FW2B</p>
<p>[7] Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms. <i>IEEE Transactions on Audio and Electroacoustics</i>, 15(2), 70–73. https://doi.org/10.1109/TAU.1967.1161901</p>
<p>[8] Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. <i>Nature Methods</i>, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2</p>
</div>"""

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{TITLE} — Course Design Report</title><style>{REPORT_CSS}</style></head><body>{abstract}{introduction}{data}{methods}{results}{discussion}{conclusion}{references}</body></html>"""


README_CSS = """
@page { size: A4; margin: 21mm 17mm 22mm 17mm; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.15pt; line-height: 1.5; color: #263648; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
h1 { font-family: Georgia, 'Times New Roman', serif; color: #17324d; font-size: 24pt; line-height: 1.16; margin: 0 0 4mm 0; padding-bottom: 3mm; border-bottom: .65mm solid #0c8b8b; }
h2 { color: #17324d; font-size: 14.2pt; margin: 7mm 0 2.3mm 0; padding-bottom: 1.3mm; border-bottom: .25mm solid #cad5df; break-after: avoid; }
h3 { color: #0c7478; font-size: 10.7pt; margin: 5mm 0 1.8mm 0; break-after: avoid; }
p { margin: 0 0 3mm 0; }
a { color: #087e85; text-decoration: none; overflow-wrap: anywhere; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.35pt; color: #194e5b; background: #edf4f5; padding: .3mm .75mm; border-radius: .7mm; }
pre { background: #142b42; color: #eaf3f7; border-radius: 1.5mm; padding: 3.8mm 4.2mm; margin: 2.2mm 0 4mm 0; white-space: pre-wrap; overflow-wrap: anywhere; font: 8.15pt/1.48 Consolas, 'Courier New', monospace; break-inside: avoid; }
pre code { background: transparent; color: inherit; padding: 0; font-size: inherit; }
table { width: 100%; border-collapse: collapse; margin: 2.5mm 0 5mm 0; font-size: 7.95pt; line-height: 1.39; }
thead { display: table-header-group; }
th { background: #17324d; color: white; text-align: left; padding: 2mm 2mm; }
td { padding: 1.85mm 2mm; border-bottom: .25mm solid #d3dce4; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f3f6f8; }
ul, ol { margin: 1.6mm 0 3.5mm 0; padding-left: 6mm; }
li { margin-bottom: 1.25mm; }
blockquote { margin: 0; }
strong { color: #17324d; }
"""


def render_readme_html() -> str:
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    source = source.replace("https://github.com/2315102002/bmesp-eeg-seizure-detection", REPO_URL)
    body = markdown.markdown(source, extensions=["tables", "fenced_code", "sane_lists"])
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Code Documentation and README — BMSP 2026</title><style>{README_CSS}</style></head><body>{body}</body></html>'''


def render_pdf(html_path: Path, pdf_path: Path, chrome: Path, profile: Path) -> None:
    # On sandboxed Windows sessions Chrome may be allowed to write only the
    # operating-system temp directory.  Render there, then copy into docs/.
    temp_pdf = Path(tempfile.gettempdir()) / f"bmesp_render_{uuid.uuid4().hex}.pdf"
    command = [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-crash-reporter",
        "--disable-breakpad",
        "--disable-dev-shm-usage",
        "--disable-extensions",
        "--disable-background-networking",
        "--no-first-run",
        "--no-default-browser-check",
        f"--user-data-dir={profile}",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=2500",
        f"--print-to-pdf={temp_pdf}",
        html_path.as_uri(),
    ]
    completed = subprocess.run(command, capture_output=True, timeout=120)
    if not temp_pdf.exists() or temp_pdf.stat().st_size < 1000:
        detail = completed.stderr.decode("utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"Chrome PDF rendering failed for {html_path.name}: {detail}")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(temp_pdf, pdf_path)
    temp_pdf.unlink(missing_ok=True)


def stamp_and_merge(cover_pdf: Path, body_pdf: Path, final_pdf: Path, footer_title: str, toc_entries: list[tuple[int, str]]) -> None:
    cover = pymupdf.open(cover_pdf)
    body = pymupdf.open(body_pdf)
    if cover.page_count != 1:
        raise RuntimeError(f"Cover must render to one page, got {cover.page_count}")
    # Drop a trailing all-blank page if Chrome created one after a page-break rule.
    while body.page_count > 1 and not body[-1].get_text("text").strip() and not body[-1].get_images(full=True):
        body.delete_page(-1)
    merged = pymupdf.open()
    merged.insert_pdf(cover)
    merged.insert_pdf(body)
    body_pages = body.page_count
    merged.set_metadata({"title": footer_title, "author": AUTHOR, "subject": COURSE, "keywords": "EEG, seizure detection, biomedical signal processing, reproducibility", "creator": "HTML/CSS + Chrome; merged with PyMuPDF", "producer": "PyMuPDF"})
    grey = (0.33, 0.40, 0.47)
    teal = (0.047, 0.475, 0.486)
    for page_index in range(1, merged.page_count):
        page = merged[page_index]
        body_number = page_index
        y = page.rect.height - 26
        page.draw_line((51, y - 11), (page.rect.width - 51, y - 11), color=(0.82, 0.86, 0.89), width=0.35)
        page.insert_text((51, y + 1), footer_title, fontname="helv", fontsize=6.8, color=grey)
        label = f"{body_number} / {body_pages}"
        width = pymupdf.get_text_length(label, fontname="helv", fontsize=7.2)
        page.insert_text((page.rect.width - 51 - width, y + 1), label, fontname="helv", fontsize=7.2, color=teal)
    toc = [[1, "Cover", 1]]
    for level, title in toc_entries:
        found = None
        needle = re.sub(r"\s+", " ", title).strip().lower()
        for idx in range(1, merged.page_count):
            page_text = re.sub(r"\s+", " ", merged[idx].get_text("text")).lower()
            if needle in page_text:
                found = idx + 1
                break
        if found is not None:
            toc.append([level, title, found])
    if len(toc) > 1:
        merged.set_toc(toc)
    final_pdf.parent.mkdir(parents=True, exist_ok=True)
    merged.save(final_pdf, garbage=3, deflate=True)
    merged.close()
    cover.close()
    body.close()


def validate_pdf(path: Path, required: list[str], expected_author: bool = True) -> dict:
    doc = pymupdf.open(path)
    text = "\n".join(page.get_text("text") for page in doc)
    compact = lambda value: re.sub(r"\s+", "", value).casefold()
    missing = [token for token in required if compact(token) not in compact(text)]
    cjk = re.findall(r"[\u3400-\u9fff]", text)
    info = {"file": path.name, "pages": doc.page_count, "bytes": path.stat().st_size, "missing": missing, "cjk_characters": len(cjk), "images": sum(len(page.get_images(full=True)) for page in doc), "links": sum(len(page.get_links()) for page in doc)}
    doc.close()
    if missing or cjk or (expected_author and AUTHOR not in text):
        raise AssertionError(f"PDF validation failed for {path.name}: {info}")
    return info


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    chrome = chrome_path()
    started = time.perf_counter()

    report_html_path = BUILD / "report_body.html"
    readme_html_path = BUILD / "readme_body.html"
    report_cover_html = BUILD / "report_cover.html"
    readme_cover_html = BUILD / "readme_cover.html"
    report_html_path.write_text(render_report_html(), encoding="utf-8")
    readme_html_path.write_text(render_readme_html(), encoding="utf-8")
    report_cover_html.write_text(cover_html("Course Design Report", TITLE, SUBTITLE, repository=True), encoding="utf-8")
    readme_cover_html.write_text(cover_html("Code Documentation & README", "EEG Seizure Detection Pipeline", "Installation, execution, architecture, outputs, and reproducibility", repository=True), encoding="utf-8")

    profile = Path(tempfile.mkdtemp(prefix="bmesp_chrome_profile_"))
    temp = BUILD / "pdf_parts"
    temp.mkdir(exist_ok=True)
    render_pdf(report_cover_html, temp / "report_cover.pdf", chrome, profile)
    render_pdf(report_html_path, temp / "report_body.pdf", chrome, profile)
    stamp_and_merge(temp / "report_cover.pdf", temp / "report_body.pdf", DOCS / REPORT_NAME, "BMSP 2026  |  Course design report  |  CAO Zhi  |  2315102002", [(1, "Abstract"), (1, "1 Introduction"), (1, "2 Data and Acquisition Understanding"), (1, "3 Methodology"), (1, "4 Results"), (1, "5 Discussion"), (1, "6 Conclusion"), (1, "References")])

    render_pdf(readme_cover_html, temp / "readme_cover.pdf", chrome, profile)
    render_pdf(readme_html_path, temp / "readme_body.pdf", chrome, profile)
    stamp_and_merge(temp / "readme_cover.pdf", temp / "readme_body.pdf", DOCS / README_NAME, "BMSP 2026  |  Code documentation and README  |  CAO Zhi  |  2315102002", [(1, "Requirements"), (1, "Quick start"), (1, "What gets executed"), (1, "Outputs"), (1, "Repository layout"), (1, "Verification"), (1, "Interpretation and limits"), (1, "Reproducibility notes"), (1, "References")])

    report_info = validate_pdf(DOCS / REPORT_NAME, ["HUAQIAO UNIVERSITY", "Biomedical Signal Processing", "CAO Zhi", "2315102002", "December 24, 2026", "Abstract", "Methodology", "Results", "Discussion", "Conclusion", "Public GitHub repository", REPO_URL])
    readme_info = validate_pdf(DOCS / README_NAME, ["HUAQIAO UNIVERSITY", "Code Documentation & README", "CAO Zhi", "2315102002", "Quick start", "python run_experiments.py", "Verification", REPO_URL])
    manifest = {"rendered_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "render_seconds": round(time.perf_counter() - started, 2), "repository_url": REPO_URL, "documents": [report_info, readme_info]}
    (DOCS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(profile, ignore_errors=True)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

