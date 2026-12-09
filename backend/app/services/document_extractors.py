"""Extract text from supported non-PDF formats into ordered source units.

For non-PDF files a unit is a logical section or row group, not a physical page.
The existing PDF parser remains responsible for PDF page boundaries.
"""
import csv
from pathlib import Path
from zipfile import ZipFile

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

SUPPORTED_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".csv": "text/csv",
}
CSV_ROWS_PER_UNIT = 50
MAX_DOCX_EXPANDED_BYTES = 50 * 1024 * 1024


def extract_docx(path: Path) -> list[str]:
    # Bound expanded archive size before passing it to the XML parser.
    with ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > MAX_DOCX_EXPANDED_BYTES:
            raise ValueError("DOCX expanded size exceeds the limit")

    document = WordDocument(str(path))
    sections: list[str] = []
    blocks: list[str] = []
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = item.style.name if item.style else ""
            if style.startswith("Heading") or style == "Title":
                if blocks:
                    sections.append("\n\n".join(blocks))
                blocks = [text]
            else:
                blocks.append(text)
        elif isinstance(item, Table):
            rows = [
                " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
                for row in item.rows
            ]
            if rows:
                blocks.append("\n".join(rows))
    if blocks:
        sections.append("\n\n".join(blocks))
    return sections


def extract_csv(path: Path) -> list[str]:
    units: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if not header:
            return []
        rows: list[str] = []
        for number, row in enumerate(reader, start=2):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV record {number} has an unexpected number of fields")
            rows.append(" | ".join(f"{name}: {value}" for name, value in zip(header, row)))
            if len(rows) == CSV_ROWS_PER_UNIT:
                units.append("\n".join(rows))
                rows = []
        if rows:
            units.append("\n".join(rows))
        if not units:
            units.append("Columns: " + " | ".join(header))
    return units


def extract_non_pdf(path: Path) -> tuple[list[str], int]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        units = extract_docx(path)
    elif suffix == ".csv":
        units = extract_csv(path)
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8-sig").strip()
        units = [text] if text else []
    else:
        raise ValueError("Unsupported document format")
    if not units:
        raise ValueError("No readable text found")
    return units, len(units)
