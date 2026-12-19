#!/usr/bin/env python3
"""Render the final-report Markdown draft as a six-to-eight-page PDF."""

from pathlib import Path

import markdown
from weasyprint import CSS, HTML


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "FINAL_REPORT.md"
OUTPUT = ROOT / "docs" / "FINAL_REPORT.pdf"

STYLE = """
@page {
  size: A4;
  margin: 17mm;
  @bottom-center { content: counter(page); font: 9pt sans-serif; }
}
body {
  font-family: serif;
  font-size: 10.5pt;
  line-height: 1.21;
  column-count: 2;
  column-gap: 6mm;
}
h1 { column-span: all; text-align: center; font-size: 16pt; line-height: 1.1; margin: 0 0 6pt; }
h2 { font-size: 11.5pt; margin: 9pt 0 3pt; break-after: avoid; }
h3 { font-size: 10.5pt; margin: 7pt 0 2pt; break-after: avoid; }
p { margin: 3pt 0 5pt; orphans: 2; widows: 2; }
ul, ol { padding-left: 15pt; margin: 3pt 0; }
li { margin-bottom: 2pt; }
table {
  font-size: 8pt;
  border-collapse: collapse;
  width: 100%;
  table-layout: fixed;
  break-inside: avoid;
  margin: 4pt 0;
}
th, td { border: 0.4pt solid #666; padding: 2pt; overflow-wrap: anywhere; }
pre { font-size: 8pt; white-space: pre-wrap; overflow-wrap: anywhere; }
code { font-size: 0.9em; overflow-wrap: anywhere; }
"""


def main():
    source = SOURCE.read_text(encoding="utf-8")
    content = markdown.markdown(source, extensions=["tables", "fenced_code"])
    document = HTML(string=content, base_url=str(ROOT)).render(
        stylesheets=[CSS(string=STYLE)]
    )
    pages = len(document.pages)
    if not 6 <= pages <= 8:
        raise ValueError(f"report has {pages} pages; expected 6-8")
    document.write_pdf(OUTPUT)
    print(f"Rendered {OUTPUT} ({pages} pages)")


if __name__ == "__main__":
    main()
