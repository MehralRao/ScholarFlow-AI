
import json

from config import DATA_DIR
from core.vector_store import (
    index_documents,
    retrieve_evidence
)


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - VECTOR DATABASE")
    print("=" * 60)

    input_path = DATA_DIR / "document_chunks.json"

    with open(input_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    chunks = data["chunks"]

    print("\nOriginal chunks:", len(chunks))

    print("\nCreating Qdrant index...")

    index_info = index_documents(chunks)

    print("\nINDEXING SUMMARY")

    print("Collection:", index_info["collection"])
    print("Embedding dimension:", index_info["dimension"])
    print("Indexed chunks:", index_info["indexed_chunks"])
    print("Model token limit:", index_info["max_sequence_length"])

    query = input(
        "\nEnter a research question: "
    ).strip()

    if not query:
        return

    print("\nRetrieving relevant evidence...\n")

    results = retrieve_evidence(
        query=query,
        limit=5
    )

    for i, result in enumerate(results, 1):

        print("=" * 60)
        print(f"EVIDENCE {i}")
        print("=" * 60)

        print("Evidence ID:", result["evidence_id"])
        print("Paper:", result["title"])
        print("Page:", result["page_number"])
        print("Chunk:", result["chunk_number"])
        print("Similarity:", result["similarity_score"])

        print("\nRetrieved passage:")
        print(result["text"])

        print("\nSource:", result["source_url"])
        print()

    print("=" * 60)
    print("DOCUMENT-SPECIFIC RETRIEVAL TEST")
    print("=" * 60)

    paper_ids = list(dict.fromkeys(
        chunk["paper_id"] for chunk in chunks
    ))

    for paper_id in paper_ids:

        filtered = retrieve_evidence(
            query=query,
            limit=2,
            paper_id=paper_id
        )

        print("\nPaper ID:", paper_id)
        print("Results retrieved:", len(filtered))

        correct = bool(filtered) and all(
            result["paper_id"] == paper_id
            for result in filtered
        )

        print("Metadata filter passed:", correct)

        for result in filtered:

            print(
                result["evidence_id"],
                "| Page:", result["page_number"],
                "| Score:", result["similarity_score"]
            )

    output_path = DATA_DIR / "retrieved_evidence.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            {
                "query": query,
                "index_info": index_info,
                "evidence": results
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEvidence saved to:", output_path)


if __name__ == "__main__":
    main()
