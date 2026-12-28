import json
import re
from pathlib import Path

import pymupdf

PDF_PATH = Path("data/aicte_aiml_curriculum.pdf")
OUTPUT_PATH = Path("data/chunks.jsonl")

CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180


def clean_text(text):
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks(text):
    """Split text into overlapping chunks without crossing PDF pages."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            # Prefer ending at a newline or space near the target boundary.
            boundary = max(
                text.rfind("\n", start + 750, end),
                text.rfind(" ", start + 750, end)
            )

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(start + 1, end - CHUNK_OVERLAP)

    return chunks


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    doc = pymupdf.open(PDF_PATH)

    records = []
    empty_pages = []

    for pdf_page_number, page in enumerate(doc, start=1):
        text = clean_text(page.get_text("text"))

        if not text:
            empty_pages.append(pdf_page_number)
            continue

        page_chunks = split_into_chunks(text)

        for chunk_number, chunk in enumerate(page_chunks, start=1):
            records.append({
                "chunk_id": f"page_{pdf_page_number}_chunk_{chunk_number}",
                "source_file": PDF_PATH.name,
                "pdf_page": pdf_page_number,
                "chunk_number": chunk_number,
                "text": chunk,
                "character_count": len(chunk)
            })

    doc.close()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nCURRICULUMTRACE INGESTION REPORT")
    print("=" * 40)
    print("Source PDF:", PDF_PATH.name)
    print("Total chunks:", len(records))
    print("Empty pages:", empty_pages)
    print("Output:", OUTPUT_PATH)

    if records:
        lengths = [r["character_count"] for r in records]
        print("Smallest chunk:", min(lengths), "characters")
        print("Largest chunk:", max(lengths), "characters")
        print("Average chunk:", round(sum(lengths) / len(lengths), 1))

        print("\nSAMPLE CHUNK")
        print("=" * 40)
        print("ID:", records[0]["chunk_id"])
        print("PDF page:", records[0]["pdf_page"])
        print(records[0]["text"][:700])


if __name__ == "__main__":
    main()
