"""
Phase 1: Document Ingestion Pipeline (v2 — TOC Page-Map Based)
=================================================================
AI Due Diligence Copilot — Systems Limited Annual Report 2025

Approach badal diya hai: pehle hum keyword-matching se section headings
dhoondh rahe the, lekin is report mein headings graphic/stylized hain
(text extraction mein ghayab ho jati hain). Ab hum seedha Table of
Contents se exact page-number ranges use kar rahe hain — jo zyada
reliable hai kyunke ye keyword-guessing pe depend nahi karta.
"""

import argparse
import json
import re
import uuid
from pathlib import Path
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# STEP 1: PDF Loading
# ---------------------------------------------------------------------------

def load_document(file_path: str) -> str:
    """
    Har page ko [PAGE N] marker ke saath text mein convert karta hai,
    jahan N printed/physical page number hai (humne confirm kiya hai ke
    ye is report mein 1:1 match karta hai, koi offset nahi).
    """
    import pdfplumber

    path = Path(file_path)
    text_parts = []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            text_parts.append(f"\n[PAGE {page_num}]\n{page_text}")

    return "\n".join(text_parts)


def parse_pages(raw_text: str) -> list[tuple[int, str]]:
    """
    raw_text ko [PAGE N] markers ke through individual pages mein todta hai.
    """
    page_pattern = re.compile(r"\[PAGE (\d+)\]\n?")
    parts = page_pattern.split(raw_text)

    pages = []
    for i in range(1, len(parts), 2):
        page_num = int(parts[i])
        content = parts[i + 1] if i + 1 < len(parts) else ""
        pages.append((page_num, content))

    return pages


# ---------------------------------------------------------------------------
# STEP 2: TOC-Based Section Map
# ---------------------------------------------------------------------------
# Ye Systems Limited Annual Report 2025 ke Table of Contents (Page 2-3) se
# seedha nikaala gaya hai. Har entry: (section_title, start_page, end_page)

SECTION_PAGE_MAP = [
    ("Cover / Front Matter", 1, 3),
    ("Company Information", 4, 5),
    ("Board Of Directors", 6, 8),
    ("Our Leadership", 9, 12),
    ("Chairman's Message", 13, 13),
    ("CEO's Message", 14, 14),
    ("Directors' Report", 15, 37),
    ("Directors' Report (Urdu)", 38, 38),
    ("Vision Mission", 39, 39),
    ("About Us", 40, 40),
    ("Transforming Industries With AI-Driven Innovation", 41, 41),
    ("Our Success Stories", 42, 42),
    ("Our Partner Ecosystem", 43, 43),
    ("Global Recognition And Awards Secured", 44, 44),
    ("Our Offerings", 45, 45),
    ("A Tale of Courage & Success", 46, 47),
    ("Our Global Industries", 48, 49),
    ("Case Studies", 50, 51),
    ("Global Footprint", 52, 59),
    ("Human Capital Strategic Pillars", 60, 60),
    ("Talent Acquisition & Development", 61, 62),
    ("Employee Engagement & Branding", 63, 64),
    ("Industrial & Academia Linkages", 65, 67),
    ("Corporate Social Responsibility", 68, 68),
    ("Group Financials at a Glance", 69, 70),
    ("Key Financial Highlights", 71, 71),
    ("Key Ratios", 72, 72),
    ("Financial Analysis", 73, 75),
    ("Sustainability Overview", 76, 78),
    ("Sustainability Governance", 79, 82),
    ("Stakeholder Engagement & Materiality", 83, 86),
    ("Risk & Strategic Landscape", 87, 91),
    ("People At The Core Of Innovation", 92, 96),
    ("Commitment To Planet", 97, 101),
    ("Equity and Shareholding Information", 102, 102),
    ("Pattern of Shareholding", 103, 111),
    ("Notice of AGM", 112, 121),
    ("Shareholders' Information", 122, 124),
    ("Corporate Governance Structure", 125, 127),
    ("Review Report to Members on Statement of Compliance", 128, 128),
    ("Statement of Compliance with Code of Corporate Governance", 129, 132),
    ("Independent Auditor's Report (Unconsolidated)", 133, 135),
    ("Statement of Financial Position (Unconsolidated)", 136, 136),
    ("Statement of Profit or Loss (Unconsolidated)", 137, 137),
    ("Statement of Comprehensive Income (Unconsolidated)", 138, 138),
    ("Statement of Changes in Equity (Unconsolidated)", 139, 139),
    ("Statement of Cash Flows (Unconsolidated)", 140, 141),
    ("Notes to the Financial Statements (Unconsolidated)", 142, 193),
    ("Independent Auditor's Report (Consolidated)", 194, 197),
    ("Consolidated Statement of Financial Position", 198, 198),
    ("Consolidated Statement of Profit or Loss", 199, 199),
    ("Consolidated Statement of Comprehensive Income", 200, 200),
    ("Consolidated Statement of Changes in Equity", 201, 201),
    ("Consolidated Statement of Cash Flows", 202, 202),
    ("Notes to the Consolidated Financial Statements", 203, 271),
    ("Annexures / Back Matter", 272, 276),
]


def split_into_sections(pages: list[tuple[int, str]]) -> list[dict]:
    """
    Har page ko uske printed page number ke hisaab se SECTION_PAGE_MAP
    mein dhoondh kar sahi section mein daal deta hai. Agar koi page kisi
    range mein fit na ho (jaise report ki total length map se zyada nikle),
    use "Unmapped" section mein daal deta hai — taake data loss na ho.
    """
    section_texts = {title: [] for title, _, _ in SECTION_PAGE_MAP}
    unmapped = []

    for page_num, content in pages:
        matched = False
        for title, start, end in SECTION_PAGE_MAP:
            if start <= page_num <= end:
                section_texts[title].append(content)
                matched = True
                break
        if not matched:
            unmapped.append(content)

    sections = []
    for title, _, _ in SECTION_PAGE_MAP:
        text = "\n".join(section_texts[title]).strip()
        if text:
            sections.append({"section_title": title, "text": text})

    if unmapped:
        sections.append({"section_title": "Unmapped", "text": "\n".join(unmapped).strip()})

    return sections


# ---------------------------------------------------------------------------
# STEP 3: Chunking (word-based, with overlap)
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 40) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap

    return chunks


# ---------------------------------------------------------------------------
# STEP 4: Metadata Attachment
# ---------------------------------------------------------------------------

def build_chunk_records(sections, company, ticker, doc_type, fiscal_year, source_file):
    records = []
    ingested_at = datetime.now(timezone.utc).isoformat()

    for section in sections:
        chunks = chunk_text(section["text"])
        for i, chunk in enumerate(chunks):
            records.append({
                "chunk_id": str(uuid.uuid4()),
                "company": company,
                "ticker": ticker,
                "doc_type": doc_type,
                "fiscal_year": fiscal_year,
                "section": section["section_title"],
                "chunk_index_in_section": i,
                "text": chunk,
                "source_file": source_file,
                "ingested_at": ingested_at,
            })

    return records


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def run_pipeline(file_path, company, ticker, doc_type, fiscal_year):
    print(f"[1/4] Loading PDF: {file_path}")
    raw_text = load_document(file_path)
    print(f"      -> {len(raw_text):,} characters extracted")

    print("[2/4] Splitting into sections (TOC page-map based)...")
    pages = parse_pages(raw_text)
    print(f"      -> {len(pages)} physical pages parsed")
    sections = split_into_sections(pages)
    print(f"      -> {len(sections)} sections found:")
    for s in sections:
        print(f"         - {s['section_title']}  ({len(s['text'])} chars)")

    print("[3/4] Chunking + attaching metadata...")
    records = build_chunk_records(sections, company, ticker, doc_type, fiscal_year, file_path)
    print(f"      -> {len(records)} chunks created")

    print("[4/4] Saving output...")
    out_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ticker.lower()}_{doc_type.lower()}_{fiscal_year}_chunks.json"
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"      -> Saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: Document Ingestion Pipeline")
    parser.add_argument("--file", required=True)
    parser.add_argument("--company", required=True)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--doc_type", required=True)
    parser.add_argument("--fiscal_year", required=True)
    args = parser.parse_args()

    run_pipeline(args.file, args.company, args.ticker, args.doc_type, args.fiscal_year)