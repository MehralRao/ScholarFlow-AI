
import re
import requests
import pymupdf

from pathlib import Path
from config import PDF_DIR, REQUEST_TIMEOUT


def download_pdf(paper):

    url = paper.get("pdf_url")

    if not url:
        raise ValueError("No available PDF link.")

    match = re.fullmatch(
        r"https://arxiv\.org/pdf/(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?",
        url
    )

    if not match:
        raise ValueError(
            "Automatic downloads currently support arXiv PDFs only."
        )

    paper_id = match.group(1)
    file_path = PDF_DIR / f"{paper_id}.pdf"

    if file_path.exists():
        print("Using cached PDF.")
        return file_path

    max_size = 20 * 1024 * 1024
    temporary_path = file_path.with_suffix(".part")

    try:

        with requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=False
        ) as response:

            response.raise_for_status()

            if response.status_code != 200:
                raise ValueError("PDF download unavailable.")

            total_size = 0

            with open(temporary_path, "wb") as file:

                for block in response.iter_content(8192):

                    total_size += len(block)

                    if total_size > max_size:
                        raise ValueError("PDF exceeds 20 MB.")

                    file.write(block)

        with open(temporary_path, "rb") as file:

            if not file.read(5) == b"%PDF-":
                raise ValueError("Downloaded file is not a PDF.")

        temporary_path.replace(file_path)

    finally:

        temporary_path.unlink(missing_ok=True)

    return file_path



def read_page_in_order(page):

    data = page.get_text(
        "dict",
        flags=(
            pymupdf.TEXTFLAGS_DICT
            & ~pymupdf.TEXT_PRESERVE_IMAGES
        ),
        sort=False
    )

    lines = []

    for block in data["blocks"]:

        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            text = "".join(
                span["text"]
                for span in line["spans"]
            ).strip()

            if text:

                lines.append({
                    "bbox": line["bbox"],
                    "text": text
                })

    midpoint = (
        page.rect.x0 + page.rect.x1
    ) / 2

    left = []
    right = []
    full_width = []

    for line in lines:

        x0, y0, x1, y1 = line["bbox"]

        if x1 <= midpoint + 3 and x0 < midpoint - 10:

            left.append(line)

        elif x0 >= midpoint - 3 and x1 > midpoint + 10:

            right.append(line)

        else:

            full_width.append(line)

    def substantial_lines(items):

        return [
            item for item in items
            if item["bbox"][2] - item["bbox"][0]
            > page.rect.width * 0.22
        ]

    left_body = substantial_lines(left)
    right_body = substantial_lines(right)

    two_columns = False

    if len(left_body) >= 4 and len(right_body) >= 4:

        overlap = min(
            max(item["bbox"][3] for item in left_body),
            max(item["bbox"][3] for item in right_body)
        ) - max(
            min(item["bbox"][1] for item in left_body),
            min(item["bbox"][1] for item in right_body)
        )

        two_columns = overlap > 40

    def position(item):

        return (
            item["bbox"][1],
            item["bbox"][0]
        )

    if not two_columns:

        ordered = sorted(lines, key=position)

    else:

        ordered = []
        left = sorted(left, key=position)
        right = sorted(right, key=position)

        for separator in sorted(full_width, key=position):

            y = separator["bbox"][1]

            ordered.extend([
                item for item in left
                if item["bbox"][1] < y
            ])

            ordered.extend([
                item for item in right
                if item["bbox"][1] < y
            ])

            left = [
                item for item in left
                if item["bbox"][1] >= y
            ]

            right = [
                item for item in right
                if item["bbox"][1] >= y
            ]

            ordered.append(separator)

        ordered.extend(left)
        ordered.extend(right)

    return "\n".join(
        item["text"] for item in ordered
    ), two_columns


def extract_pages(pdf_path):

    pages = []
    references_started = False

    reference_heading = re.compile(
        r"^\s*(?:[IVXLCDM]+\.|\d+\.?)?\s*"
        r"(?:references|bibliography|works cited)"
        r"\s*:?\s*$",
        re.IGNORECASE
    )

    with pymupdf.open(pdf_path) as document:

        if document.needs_pass:
            raise ValueError("PDF is password protected.")

        for page_number, page in enumerate(document, 1):

            raw_text, two_columns = read_page_in_order(page)

            body_lines = []
            excluded_words = 0

            for line in raw_text.splitlines():

                if reference_heading.fullmatch(line):

                    references_started = True

                if references_started:

                    excluded_words += len(line.split())

                else:

                    body_lines.append(line)

            text = " ".join(
                " ".join(body_lines).split()
            )

            pages.append({
                "page_number": page_number,
                "text": text,
                "word_count": len(text.split()),
                "layout": (
                    "two-column"
                    if two_columns
                    else "single-column"
                ),
                "excluded_words": excluded_words
            })

    return pages


def create_chunks(
    pages,
    paper,
    chunk_size=100,
    overlap=20
):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap.")

    chunks = []

    step = chunk_size - overlap

    for page in pages:

        words = page["text"].split()

        for start in range(0, len(words), step):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            if not chunk_text:
                continue

            chunks.append({
                "paper_id": paper["id"],
                "title": paper["title"],
                "year": paper["year"],
                "page_number": page["page_number"],
                "chunk_number": len(chunks) + 1,
                "text": chunk_text,
                "doi": paper.get("doi"),
                "source_url": paper.get("landing_url"),
                "pdf_url": paper.get("pdf_url")
            })

            if end >= len(words):
                break

    return chunks
