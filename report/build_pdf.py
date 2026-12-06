"""Build a PDF from a report written in Markdown, without LaTeX: Markdown -> HTML -> PDF with headless Chrome.

Needs `pip install markdown` and Google Chrome. Image widths written as ![](path){width=55%} are kept.
Usage: python report/build_pdf.py report/progress_report_scoped.md      (writes the .html and .pdf next to it)
"""
import re
import subprocess
import sys
from pathlib import Path

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: Letter; margin: 0.7in 0.75in; }
body { font-family: "Charter", "Georgia", serif; font-size: 10pt; line-height: 1.34; color: #1a1a1a; }
h1 { font-size: 15pt; margin: 0 0 4pt; line-height: 1.2; }
h2 { font-size: 11.5pt; margin: 10pt 0 4pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 10.2pt; margin: 8pt 0 3pt; }
p, li { margin: 3pt 0; }
table { border-collapse: collapse; margin: 6pt 0 8pt; font-size: 8.6pt; width: 100%; page-break-inside: avoid; }
th, td { border-bottom: 1px solid #ddd; padding: 1.5pt 4pt; vertical-align: top; }
th { border-bottom: 1.5px solid #555; text-align: left; }
td[style*="right"], th[style*="right"] { font-variant-numeric: tabular-nums; }
img { display: inline-block; margin: 4pt 0 0; vertical-align: top; }
p:has(> img) { text-align: center; }
p:has(> img) { page-break-inside: avoid; margin: 0; }
p:has(> em:only-child) { font-size: 8.2pt; color: #444; text-align: center; margin-top: 0; }
code { font-size: 8.8pt; }
"""


def main(src):
    src = Path(src).resolve()
    text = src.read_text()
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)\{width=(\d+)%\}", r'<img alt="\1" src="\2" style="width:\3%">', text)
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    html = src.with_suffix(".html")
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>")
    pdf = src.with_suffix(".pdf")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    html.as_uri()], check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    main(sys.argv[1])
