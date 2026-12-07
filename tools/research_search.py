
import requests

from config import OPENALEX_API_KEY, REQUEST_TIMEOUT


def reconstruct_abstract(inverted_index):

    if not inverted_index:
        return None

    positions = {}

    for word, indexes in inverted_index.items():
        for index in indexes:
            positions[index] = word

    return " ".join(
        positions[index] for index in sorted(positions)
    )


def search_papers(query, limit=5, from_year=None,
                  open_access_only=False):

    url = "https://api.openalex.org/works"

    params = {
        "search": query,
        "per_page": max(1, min(int(limit), 20))
    }

    headers = {}

    if OPENALEX_API_KEY:
        headers["Authorization"] = (
            "Bearer " + OPENALEX_API_KEY.strip()
        )

    filters = []

    if from_year:
        filters.append(
            f"from_publication_date:{from_year}-01-01"
        )

    if open_access_only:
        filters.append("is_oa:true")

    if filters:
        params["filter"] = ",".join(filters)

    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    results = response.json().get("results", [])

    papers = []

    for work in results:

        authors = [
            author.get("author", {}).get(
                "display_name", "Unknown"
            )
            for author in work.get("authorships", [])
        ]

        primary_location = work.get("primary_location") or {}
        source = primary_location.get("source") or {}

        oa_location = work.get("best_oa_location") or {}
        open_access = work.get("open_access") or {}

        paper = {
            "id": work.get("id"),
            "title": work.get("display_name"),
            "authors": authors,
            "year": work.get("publication_year"),
            "citations": work.get("cited_by_count", 0),
            "doi": work.get("doi"),
            "journal": source.get("display_name"),
            "abstract": reconstruct_abstract(
                work.get("abstract_inverted_index")
            ),
            "open_access": open_access.get("is_oa", False),
            "pdf_url": oa_location.get("pdf_url"),
            "landing_url": (
                oa_location.get("landing_page_url")
                or primary_location.get("landing_page_url")
                or work.get("doi")
                or work.get("id")
            )
        }

        papers.append(paper)

    return papers
