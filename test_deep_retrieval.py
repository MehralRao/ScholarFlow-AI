"""ScholarFlow: section-specific evidence retrieval on a completed research run.

Read-only against the saved vector collection; writes a separate candidate bundle.
Candidate passages are NOT approved findings.
"""
import json
import math
import re
from datetime import datetime, timezone
from time import perf_counter

from config import DATA_DIR
from core import vector_store

THEMES = {
    "methodology": (
        "proposed model architecture, algorithm, input features and prediction outputs",
        "training procedure, model design, loss function and positioning correction method",
    ),
    "experimental_setup": (
        "experimental datasets, data collection, evaluation protocol and baseline methods",
        "training and testing datasets, test environment, experimental conditions and evaluation metrics",
    ),
    "performance": (
        "quantitative experimental results, positioning error, RMSE and comparison with baselines",
        "reported performance values, numerical accuracy results, error reduction and result tables",
    ),
    "limitations": (
        "limitations, failure cases, assumptions, weaknesses and computational constraints",
        "discussion of generalization, challenging conditions, unresolved problems and future work",
    ),
}
CANDIDATES_PER_QUERY = 4
KEEP_PER_THEME = 3


def select_candidates(groups, paper_id, limit=KEEP_PER_THEME):
    best = {}
    for group in groups:
        for item in group:
            if item.get("paper_id") != paper_id:
                raise ValueError("Retrieved evidence belongs to a different paper.")
            evidence_id = item["evidence_id"]
            score = float(item["similarity_score"])
            if not math.isfinite(score):
                raise ValueError("Invalid similarity score.")
            if not item.get("text", "").strip():
                continue
            if evidence_id not in best or score > float(best[evidence_id]["similarity_score"]):
                best[evidence_id] = dict(item)
    ordered = sorted(best.values(), key=lambda x: float(x["similarity_score"]), reverse=True)
    selected = []
    pages = set()
    for item in ordered:
        page = item["page_number"]
        if page not in pages:
            selected.append(item)
            pages.add(page)
        if len(selected) >= limit:
            return selected
    selected_ids = {item["evidence_id"] for item in selected}
    for item in ordered:
        if item["evidence_id"] not in selected_ids:
            selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def retrieve_sections(result):
    collection = result["index_info"]["collection"]
    old_collection = vector_store.COLLECTION_NAME
    vector_store.COLLECTION_NAME = collection
    sections = {}
    try:
        for theme, queries in THEMES.items():
            print("\n" + "=" * 64)
            print(theme.replace("_", " ").upper())
            sections[theme] = []
            for paper in result["selected_papers"]:
                paper_id = paper["paper_id"]
                print("\nPaper:", paper["title"])
                groups = []
                for query in queries:
                    # Include the publication's topic, rather than the full broad objective.
                    search = f"{query}. Research topic: {paper['title']}"
                    groups.append(vector_store.retrieve_evidence(
                        search, limit=CANDIDATES_PER_QUERY, paper_id=paper_id
                    ))
                chosen = select_candidates(groups, paper_id)
                for item in chosen:
                    print(f"  {item['evidence_id']} | Page {item['page_number']} | Score {float(item['similarity_score']):.4f}")
                    print("  " + " ".join(item["text"].split())[:230])
                if not chosen:
                    print("  No candidate evidence returned.")
                sections[theme].append({
                    "paper_id": paper_id,
                    "title": paper["title"],
                    "candidates": chosen,
                })
    finally:
        vector_store.COLLECTION_NAME = old_collection
    return sections


def main():
    print("SCHOLARFLOW AI - SECTION-FOCUSED RETRIEVAL")
    session = (DATA_DIR / "active_automated_session.txt").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[a-f0-9]{32}", session):
        raise ValueError("Invalid active session ID.")
    source = DATA_DIR / "automated_runs" / f"{session}.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    if result.get("session_id") != session:
        raise ValueError("Session mismatch.")
    if not result.get("selected_papers") or not result.get("index_info", {}).get("collection"):
        raise ValueError("No completed document index is available.")
    print("Session:", session)
    print("Collection:", result["index_info"]["collection"])
    print("Papers:", len(result["selected_papers"]))
    started = perf_counter()
    sections = retrieve_sections(result)
    unique = set()
    total = 0
    print("\n" + "=" * 64)
    print("RETRIEVAL SUMMARY (candidate evidence, not validated claims)")
    for theme, groups in sections.items():
        count = sum(len(group["candidates"]) for group in groups)
        covered = sum(bool(group["candidates"]) for group in groups)
        total += count
        for group in groups:
            unique.update(item["evidence_id"] for item in group["candidates"])
        print(f"{theme}: {count} candidates | papers with candidates: {covered}/{len(groups)}")
    print("Total candidate assignments:", total)
    print("Unique evidence passages:", len(unique))
    print("Previous run evidence passages:", len(result.get("evidence", [])))
    print("Groq API requests: 0")
    print("Retrieval time:", round(perf_counter() - started, 2), "seconds")
    output = {
        "session_id": session,
        "question": result["question"],
        "collection": result["index_info"]["collection"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "unverified_candidates",
        "themes": sections,
        "candidate_assignments": total,
        "unique_passages": len(unique),
    }
    folder = DATA_DIR / "deep_retrieval"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{session}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
    print("Saved to:", path)
    print("Original research results and approvals were not changed.")
    print("Candidate passages require relevance and claim-support review.")


if __name__ == "__main__":
    main()
