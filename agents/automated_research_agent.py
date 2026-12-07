
import time

from langgraph.graph import StateGraph, START, END

from core.llm import generate_json
from core.discovery import discover_papers
from core.relevance import rank_papers
from core.vector_store import index_documents

from tools.pdf_reader import (
    download_pdf,
    extract_pages,
    create_chunks
)

from agents.research_agent import (
    retrieval_node,
    synthesis_node,
    citation_check_node
)

from agents.verified_research_agent import (
    VerifiedResearchState,
    semantic_verification_node,
    repair_retrieval_node,
    decide_after_verification,
    verified_finalize_node
)


class AutomatedResearchState(
    VerifiedResearchState,
    total=False
):

    discovery_query: str
    discovery: dict
    ranked_papers: list[dict]
    selected_papers: list[dict]
    document_chunks: list[dict]
    processing_errors: list[dict]
    index_info: dict


def automated_planning_node(state):

    print("\n[AUTOMATED RESEARCH PLANNING]")

    prompt = f"""
You are an academic research planner.

Research objective:
{state["question"]}

Create:
1. One concise academic database search query
   containing three or four important keywords.
2. Two focused questions for retrieving evidence
   from research papers.

Avoid unnecessary search keywords.

Return only JSON:

{{
    "discovery_query": "academic search keywords",
    "queries": [
        "focused research question 1",
        "focused research question 2"
    ]
}}
"""

    result = generate_json(prompt)

    discovery_query = result.get(
        "discovery_query", ""
    )

    if not isinstance(discovery_query, str):
        discovery_query = ""

    discovery_query = discovery_query.strip()

    if not discovery_query:
        discovery_query = state["question"]

    queries = [state["question"]]

    generated = result.get("queries", [])

    if isinstance(generated, list):

        for query in generated[:2]:

            if isinstance(query, str):

                query = query.strip()[:500]

                if query and query not in queries:
                    queries.append(query)

    print("Discovery query:", discovery_query)

    for i, query in enumerate(queries, 1):

        print(f"Research question {i}: {query}")

    return {
        "discovery_query": discovery_query,
        "search_queries": queries,
        "attempts": 0,
        "issues": [],
        "verification_history": [],
        "repair_queries": []
    }


def discovery_node(state):

    print("\n[ACADEMIC DISCOVERY NODE]")

    result = discover_papers(
        query=state["discovery_query"],
        limit=8,
        from_year=2020
    )

    print("Source counts:", result["source_counts"])

    print(
        "Total retrieved:",
        result["total_retrieved"]
    )

    print(
        "Duplicates removed:",
        result["duplicates_removed"]
    )

    print("Unique papers:", result["unique_count"])

    print("Discovery errors:", result["errors"])

    return {
        "discovery": result
    }


def ranking_node(state):

    print("\n[SEMANTIC RANKING NODE]")

    papers = state["discovery"]["papers"]

    ranked = rank_papers(
        state["question"],
        papers
    )

    for i, paper in enumerate(ranked, 1):

        print(
            f"{i}. {paper['title']}"
            f" | Score: {paper['relevance_score']}"
        )

    return {
        "ranked_papers": ranked
    }


def document_processing_node(state):

    print("\n[DOCUMENT PROCESSING NODE]")

    selected = []
    all_chunks = []
    errors = []

    max_documents = 2
    download_attempts = 0

    for paper in state["ranked_papers"]:

        if len(selected) >= max_documents:
            break

        pdf_url = paper.get("pdf_url") or ""

        if not pdf_url.startswith(
            "https://arxiv.org/pdf/"
        ):
            continue

        if download_attempts >= 5:
            break

        if download_attempts:
            time.sleep(3)

        download_attempts += 1

        print("\nProcessing:", paper["title"])

        try:

            pdf_path = download_pdf(paper)

            pages = extract_pages(pdf_path)

            chunks = create_chunks(pages, paper)

            if not chunks:

                raise ValueError(
                    "No extractable document text."
                )

            all_chunks.extend(chunks)

            selected.append({
                "paper_id": paper["id"],
                "title": paper["title"],
                "year": paper["year"],
                "relevance_score": paper[
                    "relevance_score"
                ],
                "pdf_file": pdf_path.name,
                "pdf_url": paper.get("pdf_url"),
                "pages": len(pages),
                "chunks": len(chunks),
                "words": sum(
                    page["word_count"]
                    for page in pages
                )
            })

            print("Pages:", len(pages))
            print("Chunks:", len(chunks))

        except Exception as error:

            errors.append({
                "title": paper["title"],
                "error": type(error).__name__
            })

            print(
                "Processing failed:",
                type(error).__name__
            )

    print("\nDocuments processed:", len(selected))
    print("Total chunks:", len(all_chunks))

    return {
        "selected_papers": selected,
        "document_chunks": all_chunks,
        "processing_errors": errors,
        "paper_ids": [
            paper["paper_id"]
            for paper in selected
        ]
    }


def decide_document_status(state):

    if state.get("document_chunks"):

        return "index"

    return "finish"


def indexing_node(state):

    print("\n[VECTOR INDEXING NODE]")

    info = index_documents(
        state["document_chunks"]
    )

    print("Collection:", info["collection"])

    print(
        "Indexed chunks:",
        info["indexed_chunks"]
    )

    print(
        "Embedding dimension:",
        info["dimension"]
    )

    return {
        "index_info": info
    }


def automated_finalize_node(state):

    if not state.get("document_chunks"):

        return {
            "final_answer": (
                "No eligible research PDFs could be "
                "processed for this research objective."
            ),
            "status": "insufficient_documents",
            "covered_papers": 0,
            "valid_findings": []
        }

    result = verified_finalize_node(state)

    notes = []

    if len(state.get("selected_papers", [])) < 2:

        notes.append(
            "Only one research paper was processed. "
            "A complete two-paper comparison "
            "could not be performed."
        )

    if state["discovery"].get("errors"):

        notes.append(
            "One or more academic discovery "
            "sources encountered an error."
        )

    if notes:

        result["final_answer"] += (
            "\n\n" + "\n".join(notes)
        )

        if result["status"] == "needs_human_review":

            result["status"] = "partial"

    return result


def build_automated_graph(checkpointer):

    graph = StateGraph(AutomatedResearchState)

    graph.add_node(
        "planner",
        automated_planning_node
    )

    graph.add_node(
        "discovery",
        discovery_node
    )

    graph.add_node(
        "ranking",
        ranking_node
    )

    graph.add_node(
        "document_processing",
        document_processing_node
    )

    graph.add_node(
        "indexing",
        indexing_node
    )

    graph.add_node(
        "retriever",
        retrieval_node
    )

    graph.add_node(
        "synthesizer",
        synthesis_node
    )

    graph.add_node(
        "citation_checker",
        citation_check_node
    )

    graph.add_node(
        "semantic_verifier",
        semantic_verification_node
    )

    graph.add_node(
        "repair_retriever",
        repair_retrieval_node
    )

    graph.add_node(
        "finalizer",
        automated_finalize_node
    )

    graph.add_edge(START, "planner")

    graph.add_edge("planner", "discovery")

    graph.add_edge("discovery", "ranking")

    graph.add_edge(
        "ranking",
        "document_processing"
    )

    graph.add_conditional_edges(
        "document_processing",
        decide_document_status,
        {
            "index": "indexing",
            "finish": "finalizer"
        }
    )

    graph.add_edge("indexing", "retriever")

    graph.add_edge("retriever", "synthesizer")

    graph.add_edge(
        "synthesizer",
        "citation_checker"
    )

    graph.add_edge(
        "citation_checker",
        "semantic_verifier"
    )

    graph.add_conditional_edges(
        "semantic_verifier",
        decide_after_verification,
        {
            "repair": "repair_retriever",
            "finish": "finalizer"
        }
    )

    graph.add_edge(
        "repair_retriever",
        "synthesizer"
    )

    graph.add_edge("finalizer", END)

    return graph.compile(
        checkpointer=checkpointer
    )
