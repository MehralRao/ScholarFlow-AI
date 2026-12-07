
from core.discovery import discover_papers
from config import DATA_DIR

import json


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - MULTI-SOURCE DISCOVERY")
    print("=" * 60)

    query = input(
        "\nEnter your research topic: "
    ).strip()

    if not query:
        print("Please enter a research topic.")
        return

    print("\nSearching OpenAlex and arXiv...\n")

    result = discover_papers(
        query=query,
        limit=5,
        from_year=2020
    )

    for i, paper in enumerate(result["papers"], 1):

        print("=" * 60)
        print(f"PAPER {i}")
        print("=" * 60)

        print("Title:", paper["title"])
        print("Year:", paper["year"])
        print("Authors:", ", ".join(paper["authors"]))
        print("Sources:", ", ".join(paper["sources"]))
        print("Citations:", paper["citations"])
        print("DOI:", paper["doi"])
        print("PDF:", paper["pdf_url"])

        print()

    print("=" * 60)
    print("DISCOVERY SUMMARY")
    print("=" * 60)

    print("Source counts:", result["source_counts"])
    print("Total retrieved:", result["total_retrieved"])
    print("Duplicates removed:", result["duplicates_removed"])
    print("Unique papers:", result["unique_count"])
    print("Errors:", result["errors"])

    output_path = DATA_DIR / "discovered_papers.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
