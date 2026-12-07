
import json
import time

from config import DATA_DIR
from agents.research_agent import research_graph


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - AGENTIC RESEARCH")
    print("=" * 60)

    input_path = DATA_DIR / "document_chunks.json"

    with open(input_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    paper_ids = list(dict.fromkeys(
        chunk["paper_id"]
        for chunk in data["chunks"]
    ))

    print("Indexed research papers:", len(paper_ids))

    question = input(
        "\nEnter your research question: "
    ).strip()

    if not question:

        print("Research question cannot be empty.")
        return

    if not paper_ids:

        print("No indexed documents available.")
        return

    start_time = time.perf_counter()

    try:

        result = research_graph.invoke(
            {
                "question": question,
                "paper_ids": paper_ids
            },
            config={
                "recursion_limit": 20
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
    print("WORKFLOW SUMMARY")
    print("=" * 60)

    print("Status:", result["status"])

    print(
        "Search queries:",
        len(result["search_queries"])
    )

    print(
        "Evidence passages:",
        len(result["evidence"])
    )

    print(
        "Valid findings:",
        len(result["valid_findings"])
    )

    print(
        "Generation attempts:",
        result["attempts"]
    )

    print(
        "Remaining validation issues:",
        len(result["issues"])
    )

    print("Execution time:", round(elapsed, 2), "seconds")

    result["execution_time"] = round(elapsed, 2)

    output_path = DATA_DIR / "agent_result.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nAgent results saved to:", output_path)


if __name__ == "__main__":
    main()
