
import json
import re
import unicodedata
import tempfile

from pathlib import Path
from copy import deepcopy
from datetime import datetime, timezone

import pymupdf

from docx import Document

from qdrant_client import QdrantClient

from config import (
    DATA_DIR,
    REPORTS_DIR,
    VECTOR_DIR
)

from core.discovery import remove_duplicates

from core.report_generator import prepare_report

from agents.research_agent import citation_check_node


TEST_RESULTS = []


def run_test(name, function):

    try:

        passed = bool(function())

        detail = ""

    except Exception as error:

        passed = False

        detail = (
            f"{type(error).__name__}: {error}"
        )

    TEST_RESULTS.append({
        "name": name,
        "passed": passed,
        "detail": detail
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if detail:
        print("       Reason:", detail)


def normalize(text):

    text = unicodedata.normalize(
        "NFKC", text
    ).casefold()

    for character in [
        "\u2010",
        "\u2011",
        "\u2012",
        "\u2013",
        "\u2014",
        "\u2212"
    ]:

        text = text.replace(character, "-")

    text = text.replace("\u00ad", "")

    return "".join(text.split())


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def rejects_export(result_path, review_path):

    try:

        prepare_report(
            result_path,
            review_path
        )

    except ValueError:

        return True

    return False


def test_duplicate_merge():

    papers = [
        {
            "title": "Deep Learning for GNSS",
            "doi": "https://doi.org/10.0000/example",
            "sources": ["OpenAlex"],
            "abstract": None,
            "pdf_url": None
        },
        {
            "title": "Deep Learning for GNSS",
            "doi": "10.0000/example",
            "sources": ["arXiv"],
            "abstract": "Example research abstract.",
            "pdf_url": "https://example.org/paper.pdf"
        }
    ]

    result = remove_duplicates(
        deepcopy(papers)
    )

    return (
        len(result) == 1
        and set(result[0]["sources"])
        == {"OpenAlex", "arXiv"}
        and result[0]["abstract"]
        == "Example research abstract."
        and result[0]["pdf_url"] is not None
    )


def test_distinct_papers():

    papers = [
        {
            "title": "Research Paper A",
            "doi": None,
            "sources": ["OpenAlex"]
        },
        {
            "title": "Research Paper B",
            "doi": None,
            "sources": ["arXiv"]
        }
    ]

    return len(
        remove_duplicates(papers)
    ) == 2


def test_citation(evidence_id, quote, expected):

    passage = (
        "The proposed neural network estimates "
        "position corrections using satellite "
        "measurement features."
    )

    state = {
        "evidence": [
            {
                "evidence_id": "E1",
                "title": "Synthetic Test Paper",
                "page_number": 1,
                "source_url": "https://example.org",
                "text": passage
            }
        ],
        "draft": {
            "findings": [
                {
                    "claim": (
                        "The network estimates "
                        "position corrections."
                    ),
                    "citations": [
                        {
                            "evidence_id": evidence_id,
                            "quote": quote
                        }
                    ]
                }
            ]
        }
    }

    checked = citation_check_node(state)

    accepted = bool(
        checked["valid_findings"]
    )

    return accepted == expected


def test_index(result):

    info = result["index_info"]

    client = QdrantClient(
        path=str(VECTOR_DIR)
    )

    try:

        collection = info["collection"]

        if not client.collection_exists(
            collection
        ):
            return False

        count = client.count(
            collection_name=collection,
            exact=True
        ).count

        return (
            count == info["indexed_chunks"]
            and count > 0
        )

    finally:

        client.close()


def test_pending_review(result_path, review):

    modified = deepcopy(review)

    modified["status"] = "review_pending"

    with tempfile.TemporaryDirectory() as folder:

        path = Path(folder) / "review.json"

        path.write_text(
            json.dumps(modified),
            encoding="utf-8"
        )

        return rejects_export(
            result_path,
            path
        )


def test_tampered_result(result_path, review_path):

    with tempfile.TemporaryDirectory() as folder:

        path = Path(folder) / "result.json"

        path.write_bytes(
            result_path.read_bytes() + b"\n"
        )

        return rejects_export(
            path,
            review_path
        )


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - SYSTEM EVALUATION")
    print("=" * 60)

    session_id = (
        DATA_DIR / "active_automated_session.txt"
    ).read_text(encoding="utf-8").strip()

    if not re.fullmatch(
        r"[a-f0-9]{32}", session_id
    ):

        print("Invalid session ID.")
        return

    result_path = (
        DATA_DIR
        / "automated_runs"
        / f"{session_id}.json"
    )

    review_path = (
        DATA_DIR
        / "human_reviews"
        / f"{session_id}.json"
    )

    report_folder = REPORTS_DIR / session_id

    pdf_path = (
        report_folder
        / "ScholarFlow_Research_Report.pdf"
    )

    word_path = (
        report_folder
        / "ScholarFlow_Research_Report.docx"
    )

    required_files = [
        result_path,
        review_path,
        pdf_path,
        word_path
    ]

    for path in required_files:

        if not path.exists():

            print("Required file missing:", path)
            return

    result = read_json(result_path)

    review = read_json(review_path)

    report = prepare_report(
        result_path,
        review_path
    )

    with pymupdf.open(pdf_path) as pdf:

        pdf_text = normalize(
            " ".join(
                page.get_text()
                for page in pdf
            )
        )

        pdf_pages = len(pdf)

    word = Document(word_path)

    word_text = normalize(
        " ".join(
            paragraph.text
            for paragraph in word.paragraphs
        )
    )

    approved = []
    rejected = []

    for i, finding in enumerate(
        result["valid_findings"], 1
    ):

        decision = review["decisions"].get(
            str(i), {}
        )

        status = decision.get("status")

        if status == "APPROVED":

            approved.append(finding["claim"])

        elif status == "REJECTED":

            rejected.append(finding["claim"])

    print("\n1. DISCOVERY TESTS")

    run_test(
        "Duplicate publications are merged",
        test_duplicate_merge
    )

    run_test(
        "Distinct publications remain separate",
        test_distinct_papers
    )

    print("\n2. CITATION VALIDATION TESTS")

    valid_quote = (
        "The proposed neural network estimates "
        "position corrections"
    )

    run_test(
        "Valid quotation is accepted",
        lambda: test_citation(
            "E1",
            valid_quote,
            True
        )
    )

    run_test(
        "Fabricated evidence ID is rejected",
        lambda: test_citation(
            "E999",
            valid_quote,
            False
        )
    )

    run_test(
        "Fabricated quotation is rejected",
        lambda: test_citation(
            "E1",
            "The model achieves perfect positioning "
            "accuracy in every possible environment",
            False
        )
    )

    print("\n3. DATABASE TESTS")

    run_test(
        "Actual vector count matches saved index",
        lambda: test_index(result)
    )

    print("\n4. APPROVAL AND SECURITY TESTS")

    run_test(
        "Completed review permits export",
        lambda: (
            report["approved_count"] > 0
            and review["status"]
            == "approved_for_export"
        )
    )

    run_test(
        "Pending review prevents export",
        lambda: test_pending_review(
            result_path,
            review
        )
    )

    run_test(
        "Modified research result invalidates approval",
        lambda: test_tampered_result(
            result_path,
            review_path
        )
    )

    print("\n5. REPORT CONTENT TESTS")

    run_test(
        "PDF includes approved findings",
        lambda: bool(approved) and all(
            normalize(claim) in pdf_text
            for claim in approved
        )
    )

    run_test(
        "Word includes approved findings",
        lambda: bool(approved) and all(
            normalize(claim) in word_text
            for claim in approved
        )
    )

    run_test(
        "PDF excludes rejected findings",
        lambda: bool(rejected) and all(
            normalize(claim) not in pdf_text
            for claim in rejected
        )
    )

    run_test(
        "Word excludes rejected findings",
        lambda: bool(rejected) and all(
            normalize(claim) not in word_text
            for claim in rejected
        )
    )

    run_test(
        "All report sections appear in PDF",
        lambda: all(
            normalize(heading) in pdf_text
            for heading, paragraphs
            in report["sections"]
        )
    )

    run_test(
        "All report sections appear in Word",
        lambda: all(
            normalize(heading) in word_text
            for heading, paragraphs
            in report["sections"]
        )
    )

    total = len(TEST_RESULTS)

    passed = sum(
        test["passed"]
        for test in TEST_RESULTS
    )

    failed = total - passed

    pass_rate = round(
        passed / total * 100, 2
    ) if total else 0

    metrics = {
        "publications_retrieved":
            result["discovery"]["total_retrieved"],

        "unique_publications":
            result["discovery"]["unique_count"],

        "duplicates_removed":
            result["discovery"]["duplicates_removed"],

        "documents_processed":
            len(result["selected_papers"]),

        "indexed_chunks":
            result["index_info"]["indexed_chunks"],

        "evidence_passages":
            len(result["evidence"]),

        "generation_attempts":
            result["attempts"],

        "human_approved_findings":
            len(approved),

        "human_rejected_findings":
            len(rejected),

        "pdf_pages":
            pdf_pages
    }

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print("Total tests:", total)
    print("Passed:", passed)
    print("Failed:", failed)
    print("Functional test pass rate:", pass_rate, "%")

    print("\nRESEARCH PIPELINE METRICS")

    for name, value in metrics.items():

        label = name.replace("_", " ").title()

        print(f"{label}: {value}")

    output = {
        "session_id": session_id,
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": failed,
        "functional_pass_rate": pass_rate,

        "tests": TEST_RESULTS,
        "pipeline_metrics": metrics,

        "verification_history":
            result.get("verification_history", []),

        "limitations": [
            "Functional tests do not measure factual accuracy.",
            "Semantic verification uses the generation model.",
            "Research quality requires independent human review.",
            "Retrieval benchmarking requires labeled relevance data.",
            "The rejected-content tests check exact claims, not paraphrases."
        ]
    }

    output_folder = DATA_DIR / "evaluation"

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_folder
        / f"{session_id}.json"
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nEvaluation saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
