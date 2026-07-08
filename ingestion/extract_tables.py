"""
Table Extraction
===========================
Balance Sheet, P&L, Cash Flow actual rows/columns show
(plain text chunks, where number row/column context is available).
"""

import json
import uuid
from pathlib import Path
from datetime import datetime, timezone
import pdfplumber

TARGET_TABLES = [
    ("Statement of Financial Position (Unconsolidated)", 136),
    ("Statement of Profit or Loss (Unconsolidated)", 137),
    ("Statement of Comprehensive Income (Unconsolidated)", 138),
    ("Statement of Changes in Equity (Unconsolidated)", 139),
    ("Statement of Cash Flows (Unconsolidated)", 140),
    ("Consolidated Statement of Financial Position", 198),
    ("Consolidated Statement of Profit or Loss", 199),
    ("Consolidated Statement of Comprehensive Income", 200),
    ("Consolidated Statement of Changes in Equity", 201),
    ("Consolidated Statement of Cash Flows", 202),
]


def extract_tables_from_page(pdf, printed_page_num: int) -> list[list[list]]:
    """
Financial statements often lack visible grid lines, relying strictly on 
whitespace-aligned columns instead. The default 'lines' strategy only 
detects rows that have explicit ruling lines. Therefore, we attempt the 
'text' strategy—which infers columns and rows based on text positioning 
and spacing—and ultimately proceed with whichever strategy extracts a 
higher number of rows.
"""
    page = pdf.pages[printed_page_num - 1]

    # Attempt 1: default (line-based) detection
    default_tables = page.extract_tables()
    default_row_count = sum(len(t) for t in default_tables) if default_tables else 0

    # Attempt 2: text-position-based detection (whitespace-aligned tables)
    text_settings = {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "snap_tolerance": 5,
        "join_tolerance": 5,
        "intersection_tolerance": 5,
    }
    text_tables = page.extract_tables(text_settings)
    text_row_count = sum(len(t) for t in text_tables) if text_tables else 0

    if text_row_count > default_row_count:
        return text_tables
    return default_tables


def table_to_records(raw_table: list[list], section_title: str, company: str, ticker: str, fiscal_year: str) -> list[dict]:
    """
Decides based on content-type rather than position: any cell that looks like 
a number is classified as 'data', while textual cells are classified as 'label'. 
All label fragments are consolidated into the 'line_item', and all numbers 
are mapped sequentially onto the right-hand header columns (Note, 2025, 2024) 
— regardless of their original absolute positions.
"""
    records = []
    if not raw_table or len(raw_table) < 2:
        return records

    header = raw_table[0]
    data_headers = [h.strip() if h else "" for h in header[1:]]  # e.g. ['', 'Note', '2025', '2024']

    def looks_numeric(cell) -> bool:
        if cell is None:
            return False
        cleaned = cell.strip().replace(",", "").replace("(", "-").replace(")", "").strip()
        if cleaned in ("", "-"):
            return False
        cleaned = cleaned.lstrip("-")
        return cleaned.replace(".", "", 1).isdigit()

    JUNK_LABELS = {"rupees", "rupees rupees", "(restated)", "note"}

    for row in raw_table[1:]:
        if not row or all(cell is None or str(cell).strip() == "" for cell in row):
            continue

        text_parts = []
        numeric_values = []
        for cell in row:
            if cell is None or cell.strip() == "":
                continue
            if looks_numeric(cell):
                numeric_values.append(cell.strip())
            else:
                text_parts.append(cell.strip())

        line_item = " ".join(text_parts).strip()
        # Common word-wrap splits fix("equip ment" -> "equipment")
        line_item = re.sub(r"(\w+) (ment|ing|tion|ies|ance|ent)\b", r"\1\2", line_item)

        if line_item.lower() in JUNK_LABELS:
            continue  

        if not line_item and not numeric_values:
            continue

        record = {
            "record_id": str(uuid.uuid4()),
            "company": company,
            "ticker": ticker,
            "fiscal_year": fiscal_year,
            "statement": section_title,
            "line_item": line_item,
        }

        target_headers = data_headers[-len(numeric_values):] if numeric_values else []
        for i, (name, val) in enumerate(zip(target_headers, numeric_values)):
            col_name = name if name else f"value_{i+1}"
            record[col_name] = val

        records.append(record)

    return records


def run_table_extraction(file_path: str, company: str, ticker: str, fiscal_year: str):
    all_records = []

    with pdfplumber.open(file_path) as pdf:
        for section_title, page_num in TARGET_TABLES:
            print(f"Extracting: {section_title} (page {page_num})...")
            raw_tables = extract_tables_from_page(pdf, page_num)

            if not raw_tables:
                print(f"   -> No table found on this page (might need adjacent page too)")
                continue

            for raw_table in raw_tables:
                records = table_to_records(raw_table, section_title, company, ticker, fiscal_year)
                all_records.extend(records)
                print(f"   -> {len(records)} rows extracted")

    out_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ticker.lower()}_{fiscal_year}_tables.json"
    out_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"\nSaved {len(all_records)} total rows to {out_path}")


if __name__ == "__main__":
    run_table_extraction(
        file_path="data/raw/systems_limited_annual_report_2025.pdf",
        company="Systems Limited",
        ticker="SYS",
        fiscal_year="2025",
    )