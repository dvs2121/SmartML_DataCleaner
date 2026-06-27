"""Generate PDF and HTML reports."""
import os
from datetime import datetime
from fpdf import FPDF


class ReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 10, "Smart ML Data Cleaning Report", ln=True, align="C")
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def generate_pdf_report(report: dict, path: str = "report.pdf"):
    pdf = ReportPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"Generated: {datetime.now():%Y-%m-%d %H:%M}", ln=True)
    pdf.ln(4)

    sections = [
        ("Original Dataset Size", str(report.get("original_size", ""))),
        ("Final Dataset Size", str(report.get("final_size", ""))),
        ("Rows Removed", str(report.get("rows_removed", 0))),
        ("Missing Values Handled", str(report.get("missing_handled", 0))),
        ("Outliers Removed", str(report.get("outliers_removed", 0))),
        ("Encoding Method", str(report.get("encoding", ""))),
        ("Selected Features", ", ".join(report.get("selected_features", [])) or "N/A"),
    ]
    for title, value in sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(80, 8, title + ":", ln=0)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 8, value)

    if report.get("numerical_filled"):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Numerical columns filled with mean:", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, ", ".join(report["numerical_filled"]))

    if report.get("categorical_filled"):
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Categorical columns filled with mode:", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, ", ".join(report["categorical_filled"]))

    pdf.output(path)
    return path


def generate_html_report(report: dict, path: str = "report.html") -> str:
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Cleaning Report</title>
<style>
body{{font-family:Arial,sans-serif;margin:30px;background:#f7f7f7}}
.card{{background:#fff;padding:20px;border-radius:8px;box-shadow:0 2px 6px rgba(0,0,0,0.1);max-width:700px}}
h1{{color:#2c3e50}}h2{{color:#34495e;border-bottom:1px solid #ccc;padding-bottom:4px}}
table{{width:100%;border-collapse:collapse;margin-top:10px}}
td,th{{padding:8px;border:1px solid #ddd;text-align:left}}
th{{background:#ecf0f1}}
</style></head><body>
<div class="card">
<h1>Smart ML Data Cleaning Report</h1>
<p><em>Generated: {datetime.now():%Y-%m-%d %H:%M}</em></p>
<h2>Summary</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>Original Dataset Size</td><td>{report.get('original_size','')}</td></tr>
<tr><td>Final Dataset Size</td><td>{report.get('final_size','')}</td></tr>
<tr><td>Rows Removed</td><td>{report.get('rows_removed',0)}</td></tr>
<tr><td>Missing Values Handled</td><td>{report.get('missing_handled',0)}</td></tr>
<tr><td>Outliers Removed</td><td>{report.get('outliers_removed',0)}</td></tr>
<tr><td>Encoding Method</td><td>{report.get('encoding','')}</td></tr>
</table>
<h2>Selected Features</h2>
<p>{', '.join(report.get('selected_features',[])) or 'N/A'}</p>
<h2>Columns Filled (Mean)</h2>
<p>{', '.join(report.get('numerical_filled',[])) or 'None'}</p>
<h2>Columns Filled (Mode)</h2>
<p>{', '.join(report.get('categorical_filled',[])) or 'None'}</p>
</div></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path