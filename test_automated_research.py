
import json
import sys
import time

from uuid import uuid4

from groq import RateLimitError
from langgraph.checkpoint.sqlite import SqliteSaver

from config import DATA_DIR
from core import vector_store
from core.llm import get_retry_delay

from agents.automated_research_agent import (
    build_automated_graph
)


RUN_DIR = DATA_DIR / "automated_runs"

RUN_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_PATH = (
    DATA_DIR / "automated_checkpoints.sqlite"
)

SESSION_PATH = (
    DATA_DIR / "active_automated_session.txt"
)


def get_config(session_id):

    return {
        "configurable": {
            "thread_id": session_id
        },
        "recursion_limit": 40
    }


def show_results(result):

    print("\n" + "=" * 60)
    print("AUTOMATED RESEARCH RESULTS")
    print("=" * 60)

    print(result["final_answer"])

    print("\n" + "=" * 60)
    print("RESEARCH PIPELINE SUMMARY")
    print("=" * 60)

    discovery = result.get("discovery", {})

    print("Status:", result["status"])

    print(
        "Discovery query:",
        result.get("discovery_query")
    )

    print(
        "Academic sources:",
        discovery.get("source_counts", {})
    )

    print(
        "Total retrieved:",
        discovery.get("total_retrieved", 0)
    )

    print(
        "Duplicates removed:",
        discovery.get("duplicates_removed", 0)
    )

    print(
        "Unique papers:",
        discovery.get("unique_count", 0)
    )

    print(
        "Documents processed:",
        len(result.get("selected_papers", []))
    )

    print(
        "Indexed chunks:",
        result.get("index_info", {}).get(
            "indexed_chunks", 0
        )
    )

    print(
        "Retrieved evidence:",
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
        "Remaining issues:",
        len(result.get("issues", []))
    )

    print(
        "Papers covered:",
        result.get("covered_papers", 0),
        "/",
        len(result.get("paper_ids", []))
    )

    print("\nSELECTED RESEARCH PAPERS")

    for i, paper in enumerate(
        result.get("selected_papers", []), 1
    ):

        print(f"\n{i}. {paper['title']}")

        print(
            "Relevance:",
            paper["relevance_score"]
        )

        print("Pages:", paper["pages"])
        print("Chunks:", paper["chunks"])

    print("\nVERIFICATION HISTORY")

    for attempt in result.get(
        "verification_history", []
    ):

        print(
            "Attempt:", attempt["attempt"],
            "| Supported:", attempt["supported"],
            "| Rejected:", attempt["rejected"]
        )


def save_result(result, session_id):

    output_path = RUN_DIR / f"{session_id}.json"

    temporary_path = output_path.with_suffix(
        ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(output_path)

    print("\nResults saved to:", output_path)


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - AUTOMATED RESEARCH")
    print("=" * 60)

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_PATH)
    ) as checkpointer:

        graph = build_automated_graph(
            checkpointer
        )

        session_id = ""

        if SESSION_PATH.exists():

            session_id = SESSION_PATH.read_text(
                encoding="utf-8"
            ).strip()

        if session_id and "--new" in sys.argv:

            previous = graph.get_state(
                get_config(session_id)
            )

            if previous.next:

                print(
                    "A research session is still pending."
                )

                print(
                    "Resume it before starting "
                    "a new session."
                )

                return

            session_id = ""

        if not session_id:

            session_id = uuid4().hex

            SESSION_PATH.write_text(
                session_id,
                encoding="utf-8"
            )

        config = get_config(session_id)

        vector_store.COLLECTION_NAME = (
            f"scholarflow_auto_{session_id}"
        )

        print("\nSession ID:", session_id)

        print(
            "Vector collection:",
            vector_store.COLLECTION_NAME
        )

        snapshot = graph.get_state(config)

        if snapshot.values and snapshot.next:

            print("\n[RECOVERY MODE]")

            print(
                "Pending nodes:",
                ", ".join(snapshot.next)
            )

            graph_input = None

        elif snapshot.values.get("final_answer"):

            print("\n[COMPLETED SESSION FOUND]")

            result = dict(snapshot.values)

            show_results(result)

            output_path = (
                RUN_DIR / f"{session_id}.json"
            )

            if not output_path.exists():

                result["session_id"] = session_id

                save_result(result, session_id)

            print(
                "\nUse --new to begin "
                "another research project."
            )

            return

        else:

            print("\n[NEW RESEARCH SESSION]")

            question = input(
                "\nEnter your research objective: "
            ).strip()

            if not question:

                print(
                    "Research objective cannot be empty."
                )

                return

            graph_input = {
                "question": question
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

            print(
                "\nWORKFLOW PAUSED - API RATE LIMIT"
            )

            print(
                "Pending nodes:",
                ", ".join(saved.next)
            )

            print(
                "Saved evidence:",
                len(saved.values.get("evidence", []))
            )

            delay = get_retry_delay(error)

            if delay is not None:

                print(
                    "Provider retry delay:",
                    delay,
                    "seconds"
                )

            print(
                "Completed workflow state is saved."
            )

            print(
                "Resume using the same command "
                "after the rate limit resets."
            )

            return

        except Exception as error:

            print(
                "\nWorkflow interrupted:",
                type(error).__name__
            )

            print(
                "HTTP status:",
                getattr(
                    error,
                    "status_code",
                    "Unavailable"
                )
            )

            saved = graph.get_state(config)

            print(
                "Pending nodes:",
                ", ".join(saved.next)
            )

            return

        result["session_id"] = session_id

        result["last_execution_time"] = round(
            time.perf_counter() - start_time,
            2
        )

        show_results(result)

        print(
            "\nCurrent execution time:",
            result["last_execution_time"],
            "seconds"
        )

        save_result(result, session_id)


if __name__ == "__main__":
    main()
