
import json
import time

from collections import Counter

from config import DATA_DIR
from agents.verification_agent import verify_findings


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - CLAIM VERIFICATION")
    print("=" * 60)

    input_path = DATA_DIR / "agent_result.json"

    if not input_path.exists():

        print("Run test_agent.py first.")
        return

    with open(input_path, "r", encoding="utf-8") as file:

        result = json.load(file)

    findings = result.get("valid_findings", [])
    evidence = result.get("evidence", [])

    if not findings:

        print("No findings available for verification.")
        return

    print("\nResearch question:")
    print(result["question"])

    print("\nFindings to verify:", len(findings))
    print("Available evidence:", len(evidence))

    print("\nRunning AI claim verification...")

    start_time = time.perf_counter()

    try:

        reviews = verify_findings(findings, evidence)

    except Exception as error:

        print("Verification failed:", type(error).__name__)

        print(
            "HTTP status:",
            getattr(error, "status_code", "Unavailable")
        )

        return

    elapsed = time.perf_counter() - start_time

    for review in reviews:

        print("\n" + "=" * 60)

        print("FINDING", review["finding_id"])

        print("=" * 60)

        print("Claim:")
        print(review["claim"])

        print("\nVerdict:", review["verdict"])

        print("\nReason:")
        print(review["reason"])

        if review["missing_details"]:

            print("\nMissing details:")

            for detail in review["missing_details"]:

                print("-", detail)

    counts = Counter(
        review["verdict"] for review in reviews
    )

    supported = counts.get("SUPPORTED", 0)

    support_rate = (
        supported / len(reviews) * 100
        if reviews else 0
    )

    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    print("Total findings:", len(reviews))

    for verdict in [
        "SUPPORTED",
        "PARTIALLY_SUPPORTED",
        "UNSUPPORTED",
        "CONTRADICTED",
        "UNVERIFIED"
    ]:

        print(verdict + ":", counts.get(verdict, 0))

    print(
        "Full support rate:",
        round(support_rate, 2),
        "%"
    )

    print(
        "Execution time:",
        round(elapsed, 2),
        "seconds"
    )

    output = {
        "question": result["question"],
        "total_findings": len(reviews),
        "verdict_counts": dict(counts),
        "support_rate": round(support_rate, 2),
        "execution_time": round(elapsed, 2),
        "reviews": reviews
    }

    output_path = DATA_DIR / "verification_results.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nVerification results saved to:", output_path)


if __name__ == "__main__":
    main()
