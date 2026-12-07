
import re
import json
import argparse

from config import DATA_DIR
from agents.human_review import run_human_review


SESSION_PATH = (
    DATA_DIR / "active_automated_session.txt"
)


THEME_NAMES = {
    "methodology": "Methodology",
    "experimental_setup": "Experimental Setup",
    "performance": "Performance Analysis",
    "limitations": "Research Limitations"
}


def get_arguments():

    parser = argparse.ArgumentParser(
        description="ScholarFlow AI Human Review"
    )

    parser.add_argument(
        "--deep",
        action="store_true",
        help="Review Deep Research findings"
    )

    return parser.parse_args()


def get_session_id():

    if not SESSION_PATH.exists():

        raise ValueError(
            "No automated research session found."
        )

    session_id = SESSION_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not re.fullmatch(
        r"[a-f0-9]{32}",
        session_id
    ):

        raise ValueError("Invalid session ID.")

    return session_id


def get_paths(session_id, deep):

    if deep:

        result_folder = (
            DATA_DIR / "deep_synthesis_v2"
        )

        review_folder = (
            DATA_DIR / "deep_human_reviews"
        )

    else:

        result_folder = (
            DATA_DIR / "automated_runs"
        )

        review_folder = (
            DATA_DIR / "human_reviews"
        )

    result_path = (
        result_folder / f"{session_id}.json"
    )

    review_path = (
        review_folder / f"{session_id}.json"
    )

    review_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    return result_path, review_path


def load_result(result_path):

    with open(
        result_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def display_research_overview(result, deep):

    print("\nResearch objective:")
    print(result["question"])

    print("\nOriginal workflow status:",
          result["status"])

    findings = result.get(
        "valid_findings", []
    )

    print(
        "Findings available:",
        len(findings)
    )

    if deep:

        print("\nSECTION OVERVIEW")

        for theme, summary in result.get(
            "section_summary", {}
        ).items():

            label = THEME_NAMES.get(
                theme, theme
            )

            print(
                f"{label}: "
                f"{summary['supported']} findings"
            )

        print("\nFINDING INDEX")

        for i, finding in enumerate(
            findings, 1
        ):

            theme = finding.get(
                "theme", "Unknown"
            )

            label = THEME_NAMES.get(
                theme, theme
            )

            citations = finding.get(
                "citations", []
            )

            evidence_ids = ", ".join(
                citation["evidence_id"]
                for citation in citations
            )

            print(
                f"Finding {i}: "
                f"{label} | {evidence_ids}"
            )

        print("\nIMPORTANT REVIEW GUIDELINES")

        print(
            "- Verify numerical values and units."
        )

        print(
            "- Check which model achieved "
            "the reported results."
        )

        print(
            "- Check whether lower or higher "
            "values indicate improvement."
        )

        print(
            "- Distinguish proposed methods "
            "from previous research."
        )

        print(
            "- Distinguish unresolved limitations "
            "from mitigated problems."
        )

        print(
            "- Inspect original PDF pages "
            "when the evidence is ambiguous."
        )

        print(
            "- Do not approve a claim merely "
            "because the AI accepted it."
        )

        print(
            "\nDeep Research citations contain "
            "full retrieved passages, "
            "not precise highlighted quotations."
        )


def show_deep_coverage(result, review):

    findings = result.get(
        "valid_findings", []
    )

    selected = result.get(
        "selected_papers", []
    )

    papers = {
        paper["paper_id"]: paper["title"]
        for paper in selected
    }

    decisions = review["decisions"]

    print("\nHUMAN-APPROVED SECTION COVERAGE")

    gaps = []

    for theme, label in THEME_NAMES.items():

        approved = []

        covered = set()

        for i, finding in enumerate(
            findings, 1
        ):

            if finding.get("theme") != theme:

                continue

            decision = decisions.get(
                str(i), {}
            )

            if decision.get(
                "status"
            ) == "APPROVED":

                approved.append(finding)

                covered.add(
                    finding["paper_id"]
                )

        print(
            f"{label}: "
            f"{len(approved)} approved | "
            f"Papers {len(covered)}/{len(papers)}"
        )

        for paper_id, title in papers.items():

            if paper_id not in covered:

                gaps.append(
                    (label, title)
                )

    print(
        "\nPaper-section gaps after human review:",
        len(gaps)
    )

    for label, title in gaps:

        print("GAP:", label, "|", title)

    if gaps:

        print(
            "\nThe detailed literature review "
            "has incomplete evidence coverage."
        )

        print(
            "Missing sections must not be "
            "filled with unsupported information."
        )


def main():

    args = get_arguments()

    mode = (
        "DEEP RESEARCH"
        if args.deep
        else "QUICK RESEARCH"
    )

    print("=" * 60)

    print(
        "SCHOLARFLOW AI - HUMAN REVIEW"
    )

    print("Mode:", mode)

    print("=" * 60)

    try:

        session_id = get_session_id()

        result_path, review_path = get_paths(
            session_id,
            args.deep
        )

        print("\nSession ID:", session_id)

        if not result_path.exists():

            print(
                "Research results are not available."
            )

            if args.deep:

                print(
                    "Run test_deep_synthesis.py first."
                )

            else:

                print(
                    "Run test_automated_research.py first."
                )

            return

        result = load_result(result_path)

        if result.get(
            "session_id"
        ) != session_id:

            raise ValueError(
                "Research session mismatch."
            )

        if args.deep and result.get(
            "mode"
        ) != "deep_synthesis_v2":

            raise ValueError(
                "Expected Deep Research V2 results."
            )

        display_research_overview(
            result,
            args.deep
        )

        review = run_human_review(
            result_path,
            review_path
        )

        if review is None:

            return

        summary = review["summary"]

        print("\n" + "=" * 60)

        print("HUMAN REVIEW SUMMARY")

        print("=" * 60)

        print("Research mode:", mode)

        print(
            "Total findings:",
            summary["total_findings"]
        )

        print(
            "Approved:",
            summary["approved"]
        )

        print(
            "Rejected:",
            summary["rejected"]
        )

        print(
            "Pending:",
            summary["pending"]
        )

        print(
            "Original research status:",
            review["original_status"]
        )

        print(
            "Review status:",
            review["status"]
        )

        if args.deep:

            show_deep_coverage(
                result,
                review
            )

        if review["status"] == "approved_for_export":

            print(
                "\nHuman review is complete."
            )

            print(
                "Approved findings are eligible "
                "for report generation."
            )

            print(
                "Research gaps must still "
                "be disclosed."
            )

        elif review["status"] == "review_pending":

            print(
                "\nReview is incomplete."
            )

            if args.deep:

                print(
                    "Resume: python "
                    "test_human_review.py --deep"
                )

            else:

                print(
                    "Resume: python "
                    "test_human_review.py"
                )

        else:

            print(
                "\nNo approved findings "
                "available for export."
            )

        print(
            "\nReview saved to:",
            review_path
        )

    except Exception as error:

        print(
            "\nReview failed:",
            type(error).__name__
        )

        print("Reason:", str(error))


if __name__ == "__main__":
    main()
