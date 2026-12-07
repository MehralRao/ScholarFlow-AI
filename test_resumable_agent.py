
import json
import time
import sys

from uuid import uuid4
from groq import RateLimitError
from langgraph.checkpoint.sqlite import SqliteSaver

from config import DATA_DIR

from core.llm import get_retry_delay

from agents.resumable_research_agent import (
    build_resumable_graph
)


CHECKPOINT_PATH = DATA_DIR / "research_checkpoints.sqlite"
SESSION_PATH = DATA_DIR / "active_research_session.txt"


def get_session_id():

    new_session = "--new" in sys.argv

    if SESSION_PATH.exists() and not new_session:

        session_id = SESSION_PATH.read_text(
            encoding="utf-8"
        ).strip()

        if session_id:
            return session_id

    session_id = str(uuid4())

    SESSION_PATH.write_text(
        session_id,
        encoding="utf-8"
    )

    return session_id


def load_paper_ids():

    input_path = DATA_DIR / "document_chunks.json"

    with open(input_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    return list(dict.fromkeys(
        chunk["paper_id"]
        for chunk in data["chunks"]
    ))


def save_result(result):

    output_path = DATA_DIR / "verified_agent_result.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResults saved to:", output_path)


def show_results(result):

    print("\n" + "=" * 60)
    print("FINAL RESEARCH ANSWER")
    print("=" * 60)

    print(result["final_answer"])

    print("\n" + "=" * 60)
    print("WORKFLOW SUMMARY")
    print("=" * 60)

    print("Status:", result["status"])

    print(
        "Original search queries:",
        len(result.get("search_queries", []))
    )

    print(
        "Repair queries:",
        len(result.get("repair_queries", []))
    )

    print(
        "Evidence passages:",
        len(result.get("evidence", []))
    )

    print(
        "Supported findings:",
        len(result.get("valid_findings", []))
    )

    print(
        "Generation attempts:",
        result.get("attempts", 0)
    )

    print(
        "Papers covered:",
        result.get("covered_papers", 0),
        "/",
        len(result.get("paper_ids", []))
    )

    print(
        "Remaining issues:",
        len(result.get("issues", []))
    )

    print("\nVERIFICATION HISTORY")

    for attempt in result.get("verification_history", []):

        print("\nAttempt:", attempt["attempt"])

        print("Supported:", attempt["supported"])

        print("Rejected:", attempt["rejected"])


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - RESUMABLE RESEARCH AGENT")
    print("=" * 60)

    session_id = get_session_id()

    config = {
        "configurable": {
            "thread_id": session_id
        },
        "recursion_limit": 30
    }

    print("\nSession ID:", session_id)

    print("Checkpoint database:", CHECKPOINT_PATH)

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_PATH)
    ) as checkpointer:

        graph = build_resumable_graph(checkpointer)

        snapshot = graph.get_state(config)

        if snapshot.values and snapshot.next:

            print("\n[RECOVERY MODE]")

            print("Previous workflow detected.")

            print(
                "Pending nodes:",
                ", ".join(snapshot.next)
            )

            print(
                "Research question:",
                snapshot.values.get("question")
            )

            graph_input = None

        elif snapshot.values.get("final_answer"):

            print("\n[COMPLETED SESSION FOUND]")

            show_results(snapshot.values)

            save_result(dict(snapshot.values))

            print(
                "\nUse --new to start "
                "a different research session."
            )

            return

        else:

            print("\n[NEW RESEARCH SESSION]")

            paper_ids = load_paper_ids()

            if not paper_ids:

                print("No processed research papers.")
                return

            print("Available papers:", len(paper_ids))

            question = input(
                "\nEnter your research question: "
            ).strip()

            if not question:

                print("Research question cannot be empty.")
                return

            graph_input = {
                "question": question,
                "paper_ids": paper_ids,
                "verification_history": [],
                "repair_queries": []
            }

        start_time = time.perf_counter()

        try:

            result = graph.invoke(
                graph_input,
                config=config,
                durability="sync"
            )

        except RateLimitError as error:

            saved = graph.get_state(config)

            print("\n" + "=" * 60)
            print("WORKFLOW PAUSED - API RATE LIMIT")
            print("=" * 60)

            print("Saved session:", session_id)

            print(
                "Pending nodes:",
                ", ".join(saved.next)
            )

            print(
                "Saved evidence:",
                len(saved.values.get("evidence", []))
            )

            print(
                "Completed generation attempts:",
                saved.values.get("attempts", 0)
            )

            history = saved.values.get(
                "verification_history", []
            )

            if history:

                print(
                    "Last supported findings:",
                    history[-1]["supported"]
                )

            delay = get_retry_delay(error)

            if delay is not None:

                print(
                    "Provider retry delay:",
                    round(delay, 2),
                    "seconds"
                )

            print("\nCompleted workflow steps are saved.")

            print(
                "Run this same program after "
                "the API limit resets."
            )

            print(
                "Do not use --new when resuming."
            )

            return

        except Exception as error:

            print(
                "\nWorkflow interrupted:",
                type(error).__name__
            )

            print(
                "HTTP status:",
                getattr(error, "status_code", "Unavailable")
            )

            saved = graph.get_state(config)

            print(
                "Pending nodes:",
                ", ".join(saved.next)
            )

            return

        elapsed = time.perf_counter() - start_time

        result["session_id"] = session_id

        result["last_execution_time"] = round(
            elapsed, 2
        )

        show_results(result)

        print(
            "\nCurrent execution time:",
            round(elapsed, 2),
            "seconds"
        )

        save_result(result)


if __name__ == "__main__":
    main()
