
import json
import time

from config import DATA_DIR
from tools.pdf_reader import (
    download_pdf,
    extract_pages,
    create_chunks
)


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - DOCUMENT INTELLIGENCE")
    print("=" * 60)

    input_path = DATA_DIR / "ranked_papers.json"

    with open(input_path, "r", encoding="utf-8") as file:
        result = json.load(file)

    selected_papers = result["papers"][:2]

    all_chunks = []
    processed_papers = []

    for paper in selected_papers:

        print("\n" + "=" * 60)
        print("Title:", paper["title"])
        print("=" * 60)

        try:

            print("Downloading PDF...")

            pdf_path = download_pdf(paper)

            print("PDF saved:", pdf_path.name)

            print("Extracting text...")

            pages = extract_pages(pdf_path)

            total_words = sum(
                page["word_count"] for page in pages
            )

            print("Total pages:", len(pages))
            print("Total words:", total_words)

            print("Creating document chunks...")

            chunks = create_chunks(pages, paper)

            if not chunks:
                raise ValueError("No extractable text found.")

            print("Total chunks:", len(chunks))

            empty_pages = sum(
                not page["text"] for page in pages
            )

            print("Pages without text:", empty_pages)

            print("\nSample chunk:")
            print("Page:", chunks[0]["page_number"])
            print(chunks[0]["text"][:500])

            all_chunks.extend(chunks)

            processed_papers.append({
                "title": paper["title"],
                "pdf_file": pdf_path.name,
                "pages": len(pages),
                "words": total_words,
                "chunks": len(chunks)
            })

        except Exception as e:

            print("Processing failed:", type(e).__name__)
            print("Reason:", str(e))

        time.sleep(3)

    output_path = DATA_DIR / "document_chunks.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            {
                "research_objective": result["research_objective"],
                "documents": processed_papers,
                "chunks": all_chunks
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("DOCUMENT PROCESSING SUMMARY")
    print("=" * 60)

    print("Documents processed:", len(processed_papers))
    print("Total chunks generated:", len(all_chunks))
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
