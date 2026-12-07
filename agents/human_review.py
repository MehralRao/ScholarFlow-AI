
import json
import hashlib

from datetime import datetime, timezone


def get_result_hash(result_path):

    return hashlib.sha256(
        result_path.read_bytes()
    ).hexdigest()


def save_review(review, output_path):

    temporary_path = output_path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            review,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(output_path)


def display_finding(finding, evidence_map, number):

    print("\n" + "=" * 60)
    print(f"RESEARCH FINDING {number}")
    print("=" * 60)

    print("\nClaim:")
    print(finding["claim"])

    for citation in finding["citations"]:

        evidence_id = citation["evidence_id"]

        original = evidence_map.get(
            evidence_id, {}
        )

        print("\n" + "-" * 60)

        print("Paper:", citation["title"])
        print("Page:", citation["page"])
        print("Evidence ID:", evidence_id)

        print("\nSupporting quotation:")
        print(citation["quote"])

        print("\nOriginal retrieved passage:")
        print(
            original.get(
                "text",
                "Original passage unavailable."
            )
        )

        print("\nSource URL:", citation["url"])

        print(
            "PDF URL:",
            original.get("pdf_url", "Unavailable")
        )


def update_summary(review, findings, evidence_map):

    approved = []
    rejected = []
    pending = []
    covered_papers = set()

    for i, finding in enumerate(findings, 1):

        decision = review["decisions"].get(
            str(i), {}
        )

        status = decision.get("status", "PENDING")

        if status == "APPROVED":

            approved.append({
                **finding,
                "finding_id": i,
                "review_note": decision.get("note", "")
            })

            for citation in finding["citations"]:

                source = evidence_map.get(
                    citation["evidence_id"], {}
                )

                paper_id = source.get("paper_id")

                if paper_id:
                    covered_papers.add(paper_id)

        elif status == "REJECTED":

            rejected.append({
                **finding,
                "finding_id": i,
                "review_note": decision.get("note", "")
            })

        else:

            pending.append(i)

    review["approved_findings"] = approved
    review["rejected_findings"] = rejected
    review["pending_findings"] = pending

    review["covered_papers"] = sorted(
        covered_papers
    )

    review["summary"] = {
        "total_findings": len(findings),
        "approved": len(approved),
        "rejected": len(rejected),
        "pending": len(pending)
    }

    if pending:

        review["status"] = "review_pending"

    elif approved:

        review["status"] = "approved_for_export"

    else:

        review["status"] = "no_approved_findings"

    review["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()


def run_human_review(result_path, output_path):

    with open(
        result_path,
        "r",
        encoding="utf-8"
    ) as file:

        result = json.load(file)

    findings = result.get("valid_findings", [])

    evidence_map = {
        item["evidence_id"]: item
        for item in result.get("evidence", [])
    }

    if not findings:

        print("No research findings available.")
        return

    result_hash = get_result_hash(result_path)

    if output_path.exists():

        with open(
            output_path,
            "r",
            encoding="utf-8"
        ) as file:

            review = json.load(file)

        if review["result_hash"] != result_hash:

            raise ValueError(
                "Research results have changed. "
                "Previous approvals cannot be reused."
            )

        print("\n[PREVIOUS REVIEW LOADED]")

    else:

        review = {
            "session_id": result["session_id"],
            "question": result["question"],
            "result_hash": result_hash,
            "original_status": result["status"],
            "original_issues": result.get("issues", []),
            "decisions": {}
        }

    print("\nResearch objective:")
    print(result["question"])

    print("\nOriginal workflow status:", result["status"])

    print("Findings available:", len(findings))

    for i, finding in enumerate(findings, 1):

        previous = review["decisions"].get(
            str(i), {}
        )

        if previous.get("status") in {
            "APPROVED", "REJECTED"
        }:

            print(
                f"\nFinding {i} already reviewed:",
                previous["status"]
            )

            continue

        display_finding(
            finding,
            evidence_map,
            i
        )

        print("\nReview options:")
        print("A - Approve finding")
        print("R - Reject finding")
        print("H - Hold for later review")
        print("Q - Save progress and exit")

        while True:

            choice = input(
                "\nYour decision: "
            ).strip().upper()

            if choice in {"A", "R", "H", "Q"}:
                break

            print("Please enter A, R, H or Q.")

        if choice == "Q":
            break

        statuses = {
            "A": "APPROVED",
            "R": "REJECTED",
            "H": "PENDING"
        }

        note = input(
            "Review note (optional): "
        ).strip()

        review["decisions"][str(i)] = {
            "status": statuses[choice],
            "note": note,
            "reviewed_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        update_summary(
            review,
            findings,
            evidence_map
        )

        save_review(review, output_path)

        print("Decision saved:", statuses[choice])

    update_summary(
        review,
        findings,
        evidence_map
    )

    save_review(review, output_path)

    return review
