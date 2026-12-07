
import json

from config import DATA_DIR
from core.relevance import rank_papers


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - SEMANTIC RANKING")
    print("=" * 60)

    input_path = DATA_DIR / "discovered_papers.json"

    if not input_path.exists():
        print("Run main.py to discover papers first.")
        return

    with open(input_path, "r", encoding="utf-8") as file:
        result = json.load(file)

    papers = result["papers"]

    query = input(
        "\nEnter your detailed research objective: "
    ).strip()

    if not query:
        print("Please enter a research objective.")
        return

    print("\nLoading embedding model...")
    print("Calculating semantic relevance...\n")

    ranked = rank_papers(query, papers)

    for i, paper in enumerate(ranked, 1):

        print("=" * 60)
        print(f"RANK {i}")
        print("=" * 60)

        print("Title:", paper["title"])
        print("Year:", paper["year"])
        print("Title similarity:", paper["title_similarity"])
        print("Abstract similarity:", paper["abstract_similarity"])
        print("Relevance score:", paper["relevance_score"])
        print("PDF:", paper["pdf_url"])
        print()

    print("=" * 60)
    print("TOP 5 MOST RELEVANT PAPERS")
    print("=" * 60)

    for i, paper in enumerate(ranked[:5], 1):

        print(
            f"{i}. {paper['title']}"
            f" | Score: {paper['relevance_score']:.4f}"
        )

    output_path = DATA_DIR / "ranked_papers.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            {
                "research_objective": query,
                "papers": ranked
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nRanked results saved to:", output_path)


if __name__ == "__main__":
    main()
