
from functools import lru_cache
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():

    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


def rank_papers(query, papers):

    if not papers:
        return []

    model = get_embedding_model()

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    titles = [
        paper.get("title") or ""
        for paper in papers
    ]

    abstracts = [
        paper.get("abstract") or ""
        for paper in papers
    ]

    title_embeddings = model.encode(
        titles,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    abstract_embeddings = model.encode(
        abstracts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    ranked_papers = []

    for i, paper in enumerate(papers):

        title_score = float(
            title_embeddings[i] @ query_embedding
        )

        if abstracts[i].strip():

            abstract_score = float(
                abstract_embeddings[i] @ query_embedding
            )

            final_score = (
                0.35 * title_score
                + 0.65 * abstract_score
            )

        else:

            abstract_score = None
            final_score = title_score

        ranked_paper = dict(paper)

        ranked_paper["title_similarity"] = round(
            title_score, 4
        )

        ranked_paper["abstract_similarity"] = (
            round(abstract_score, 4)
            if abstract_score is not None
            else None
        )

        ranked_paper["relevance_score"] = round(
            final_score, 4
        )

        ranked_papers.append(ranked_paper)

    ranked_papers.sort(
        key=lambda paper: paper["relevance_score"],
        reverse=True
    )

    return ranked_papers
