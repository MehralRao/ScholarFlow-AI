
import re

from tools.research_search import search_papers
from tools.arxiv_search import search_arxiv


def normalize_title(title):

    return re.sub(
        r"[\W_]+", "", (title or "").lower()
    )


def normalize_doi(doi):

    doi = (doi or "").strip().lower()

    for prefix in [
        "https://doi.org/",
        "http://doi.org/",
        "http://dx.doi.org/"
    ]:
        if doi.startswith(prefix):
            doi = doi[len(prefix):]

    return doi


def remove_duplicates(papers):

    unique_papers = []

    for paper in papers:

        title = normalize_title(paper["title"])
        doi = normalize_doi(paper.get("doi"))

        duplicate = None

        for existing in unique_papers:

            same_title = (
                bool(title)
                and title == normalize_title(
                    existing["title"]
                )
            )

            same_doi = (
                bool(doi)
                and doi == normalize_doi(
                    existing.get("doi")
                )
            )

            if same_title or same_doi:
                duplicate = existing
                break

        if duplicate is None:

            unique_papers.append(paper)

        else:

            for source in paper["sources"]:

                if source not in duplicate["sources"]:
                    duplicate["sources"].append(source)

            for field in [
                "abstract", "pdf_url", "doi",
                "landing_url", "citations"
            ]:

                if duplicate.get(field) is None:
                    duplicate[field] = paper.get(field)

            if paper.get("open_access"):
                duplicate["open_access"] = True

    return unique_papers


def discover_papers(query, limit=5, from_year=2020):

    all_papers = []
    source_counts = {}
    errors = {}

    try:

        openalex_papers = search_papers(
            query=query,
            limit=limit,
            from_year=from_year
        )

        for paper in openalex_papers:
            paper["sources"] = ["OpenAlex"]

        all_papers.extend(openalex_papers)

        source_counts["OpenAlex"] = len(openalex_papers)

    except Exception as e:

        errors["OpenAlex"] = type(e).__name__

    try:

        arxiv_papers = search_arxiv(
            query=query,
            limit=limit,
            from_year=from_year
        )

        all_papers.extend(arxiv_papers)

        source_counts["arXiv"] = len(arxiv_papers)

    except Exception as e:

        errors["arXiv"] = type(e).__name__

    unique_papers = remove_duplicates(all_papers)

    return {
        "query": query,
        "source_counts": source_counts,
        "total_retrieved": len(all_papers),
        "duplicates_removed": (
            len(all_papers) - len(unique_papers)
        ),
        "unique_count": len(unique_papers),
        "papers": unique_papers,
        "errors": errors
    }
