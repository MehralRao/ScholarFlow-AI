
import arxiv
import re

client = arxiv.Client(
    page_size=20,
    delay_seconds=3,
    num_retries=1
)


def search_arxiv(query, limit=5, from_year=2020):

    stop_words = {
        "for", "the", "of", "in", "and",
        "a", "an", "to", "with", "on"
    }

    words = re.findall(r"\w+", query.lower())

    keywords = [
        word for word in words
        if word not in stop_words
    ][:8]

    if not keywords:
        return []

    search_query = " AND ".join(
        f"all:{word}" for word in keywords
    )

    if from_year:
        search_query += (
            f" AND submittedDate:"
            f"[{from_year}01010000 TO 209912312359]"
        )

    search = arxiv.Search(
        query=search_query,
        max_results=limit,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []

    for result in client.results(search):

        paper = {
            "id": result.entry_id,
            "title": " ".join(result.title.split()),
            "authors": [
                author.name for author in result.authors
            ],
            "year": result.published.year,
            "citations": None,
            "doi": result.doi,
            "journal": "arXiv",
            "abstract": " ".join(result.summary.split()),
            "open_access": True,
            "pdf_url": result.pdf_url,
            "landing_url": result.entry_id,
            "sources": ["arXiv"]
        }

        papers.append(paper)

    return papers
