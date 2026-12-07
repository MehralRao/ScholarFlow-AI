
import json
import time

from config import DATA_DIR
from agents.verified_research_agent import verified_graph


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - SELF-CORRECTING RESEARCH")
    print("=" * 60)

    input_path = DATA_DIR / "document_chunks.json"

    if not input_path.exists():

        print("Process and index documents first.")
        return

    with open(input_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    paper_ids = list(dict.fromkeys(
        chunk["paper_id"]
        for chunk in data["chunks"]
    ))

    if not paper_ids:

        print("No research papers available.")
        return

    print("Available papers:", len(paper_ids))

    question = input(
        "\nEnter your research question: "
    ).strip()

    if not question:

        print("Research question cannot be empty.")
        return

    start_time = time.perf_counter()

    try:

        result = verified_graph.invoke(
            {
                "question": question,
                "paper_ids": paper_ids,
                "verification_history": [],
                "repair_queries": []
            },
            config={
                "recursion_limit": 30
            }
        )

    except Exception as error:

        print("Workflow failed:", type(error).__name__)

        print(
            "HTTP status:",
            getattr(error, "status_code", "Unavailable")
        )

        return

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("FINAL RESEARCH ANSWER")
    print("=" * 60)

    print(result["final_answer"])

    print("\n" + "=" * 60)
    print("VERIFICATION HISTORY")
    print("=" * 60)

    for attempt in result["verification_history"]:

        print("\nAttempt:", attempt["attempt"])

        print(
            "Citation-checked findings:",
            attempt["citation_checked_findings"]
        )

        print(
            "Supported findings:",
            attempt["supported"]
        )

        print(
            "Rejected findings:",
            attempt["rejected"]
        )

        total = (
            attempt["supported"]
            + attempt["rejected"]
        )

        support_rate = (
            attempt["supported"] / total * 100
            if total else 0
        )

        print(
            "Full support rate:",
            round(support_rate, 2),
            "%"
        )

    print("\n" + "=" * 60)
    print("WORKFLOW SUMMARY")
    print("=" * 60)

    print("Status:", result["status"])

    print(
        "Original search queries:",
        len(result["search_queries"])
    )

    print(
        "Targeted repair queries:",
        len(result.get("repair_queries", []))
    )

    print(
        "Evidence passages:",
        len(result["evidence"])
    )

    print(
        "Final supported findings:",
        len(result["valid_findings"])
    )

    print(
        "Papers covered:",
        result["covered_papers"],
        "/",
        len(paper_ids)
    )

    print(
        "Generation attempts:",
        result["attempts"]
    )

    print(
        "Remaining issues:",
        len(result["issues"])
    )

    print(
        "Execution time:",
        round(elapsed, 2),
        "seconds"
    )

    result["execution_time"] = round(elapsed, 2)

    output_path = DATA_DIR / "verified_agent_result.json"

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
