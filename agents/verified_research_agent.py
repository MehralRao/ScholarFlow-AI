
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

from agents.research_agent import (
    ResearchState,
    planning_node,
    retrieval_node,
    synthesis_node,
    citation_check_node
)

from agents.verification_agent import verify_findings
from core.vector_store import retrieve_evidence


class VerifiedResearchState(ResearchState, total=False):

    reviews: list[dict]
    rejected_claims: list[dict]
    verification_history: list[dict]
    repair_queries: list[str]
    covered_papers: int


def semantic_verification_node(state):

    print("\n[SEMANTIC VERIFICATION NODE]")

    findings = state.get("valid_findings", [])

    reviews = verify_findings(
        findings,
        state["evidence"]
    )

    accepted = []
    rejected = []
    issues = list(state.get("issues", []))

    for review in reviews:

        finding_id = review["finding_id"]

        verdict = review["verdict"]

        print(f"Finding {finding_id}: {verdict}")

        if (
            verdict == "SUPPORTED"
            and not review["missing_details"]
        ):

            accepted.append(
                findings[finding_id - 1]
            )

        else:

            rejected.append(review)

            missing = ", ".join(
                str(detail)
                for detail in review["missing_details"]
            )

            feedback = (
                f"Claim: {review['claim']}. "
                f"Verdict: {verdict}. "
                f"Reason: {review['reason']}. "
                f"Missing evidence: {missing}. "
                "Find stronger quotations or narrow "
                "the claim to supported details."
            )

            issues.append(feedback)

    if not accepted:

        issues.append(
            "No fully supported findings available."
        )

    history = list(
        state.get("verification_history", [])
    )

    history.append({
        "attempt": state["attempts"],
        "citation_checked_findings": len(findings),
        "supported": len(accepted),
        "rejected": len(rejected),
        "reviews": reviews,
        "issues": list(issues)
    })

    print("Supported findings:", len(accepted))
    print("Rejected findings:", len(rejected))

    return {
        "reviews": reviews,
        "valid_findings": accepted,
        "rejected_claims": rejected,
        "verification_history": history,
        "issues": issues
    }


def repair_retrieval_node(state):

    print("\n[TARGETED EVIDENCE RETRIEVAL NODE]")

    collected = {
        item["evidence_id"]: item
        for item in state["evidence"]
    }

    repair_queries = list(
        state.get("repair_queries", [])
    )

    rejected = state.get("rejected_claims", [])

    original_count = len(collected)

    for review in rejected[:2]:

        missing = review.get("missing_details", [])

        if missing:

            query = " ".join(
                str(detail) for detail in missing
            )

            query = (
                state["question"] + " " + query
            )[:600]

        else:

            query = review["claim"][:600]

        if query in repair_queries:
            continue

        repair_queries.append(query)

        print("Targeted search:", query)

        for paper_id in state["paper_ids"]:

            results = retrieve_evidence(
                query=query,
                limit=2,
                paper_id=paper_id
            )

            for item in results:

                evidence_id = item["evidence_id"]

                if evidence_id not in collected:

                    collected[evidence_id] = item

    evidence = list(collected.values())

    evidence.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    print(
        "New evidence passages:",
        len(evidence) - original_count
    )

    print("Total evidence passages:", len(evidence))

    return {
        "evidence": evidence,
        "repair_queries": repair_queries
    }


def decide_after_verification(state):

    if (
        state.get("issues")
        and state["attempts"] < 2
        and state.get("evidence")
    ):

        print("\n[DECISION] Retrieve evidence and revise.")

        return "repair"

    print("\n[DECISION] Finalize supported findings.")

    return "finish"


def verified_finalize_node(state):

    print("\n[VERIFIED FINALIZATION NODE]")

    findings = state.get("valid_findings", [])

    if not findings:

        return {
            "final_answer": (
                "Insufficient supported evidence "
                "to produce a reliable research answer."
            ),
            "status": "insufficient_evidence",
            "covered_papers": 0
        }

    sections = []

    evidence_map = {
        item["evidence_id"]: item
        for item in state["evidence"]
    }

    covered_papers = set()

    for i, finding in enumerate(findings, 1):

        sections.append(
            f"{i}. {finding['claim']}"
        )

        for source in finding["citations"]:

            evidence_id = source["evidence_id"]

            original = evidence_map[evidence_id]

            covered_papers.add(
                original["paper_id"]
            )

            sections.append(
                f"   Paper: {source['title']}"
            )

            sections.append(
                f"   Page: {source['page']}"
                f" | Evidence: {evidence_id}"
            )

            sections.append(
                f"   Quote: \"{source['quote']}\""
            )

            sections.append(
                f"   URL: {source['url']}"
            )

        sections.append("")

    incomplete_coverage = (
        len(covered_papers)
        < len(state["paper_ids"])
    )

    if incomplete_coverage:

        sections.append(
            "Note: Accepted findings do not cover "
            "all selected research papers."
        )

    if state.get("issues"):

        sections.append(
            "Some findings failed automated validation "
            "and were excluded."
        )

    sections.append(
        "The remaining findings passed automated "
        "citation and semantic support checks. "
        "Human review is still required."
    )

    return {
        "final_answer": "\n".join(sections),
        "covered_papers": len(covered_papers),
        "status": (
            "partial"
            if state.get("issues") or incomplete_coverage
            else "needs_human_review"
        )
    }


def build_verified_graph():

    graph = StateGraph(VerifiedResearchState)

    graph.add_node("planner", planning_node)

    graph.add_node("retriever", retrieval_node)

    graph.add_node("synthesizer", synthesis_node)

    graph.add_node("citation_checker", citation_check_node)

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
        verified_finalize_node
    )

    graph.add_edge(START, "planner")

    graph.add_edge("planner", "retriever")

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

    return graph.compile()


verified_graph = build_verified_graph()
