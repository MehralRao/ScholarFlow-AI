"""Local, single-user FastAPI adapter for the existing ScholarFlow engine.
Run: python -m uvicorn scholarflow_api:app --host 127.0.0.1 --port 8000
Use one server process and do not run research CLI commands concurrently.
"""
import hashlib
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from config import DATA_DIR, REPORTS_DIR

app = FastAPI(title="ScholarFlow AI API", version="1.0.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

Mode = Literal["quick", "deep"]
Kind = Literal["draft", "final"]
Format = Literal["pdf", "docx"]
LOCK = threading.RLock()
POOL = ThreadPoolExecutor(max_workers=1)
ACTIVE = None
LOG = logging.getLogger("scholarflow")


@app.middleware("http")
async def local_origin(request: Request, call_next):
    # Prevent arbitrary web origins from sending browser mutation requests.
    # This is not authentication; keep the server bound to loopback.
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Cross-origin mutation denied"}, status_code=403)
    return await call_next(request)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_id(sid):
    if not re.fullmatch(r"[a-f0-9]{32}", sid):
        raise HTTPException(404, "Invalid research session")
    return sid


def result_path(sid, mode):
    return DATA_DIR / ("automated_runs" if mode == "quick" else "deep_research") / f"{valid_id(sid)}.json"


def review_path(sid, mode):
    return DATA_DIR / ("human_reviews" if mode == "quick" else "deep_final_reviews") / f"{valid_id(sid)}.json"


def job_path(sid):
    return DATA_DIR / "api_jobs" / f"{valid_id(sid)}.json"


def get_result(sid, mode):
    path = result_path(sid, mode)
    if not path.is_file():
        raise HTTPException(404, "Research results not available yet")
    data = read(path)
    if data.get("session_id") != sid:
        raise HTTPException(409, "Research session mismatch")
    return data


def get_review(sid, mode):
    path = review_path(sid, mode)
    if not path.exists():
        return None
    review = read(path)
    if review.get("session_id") != sid or review.get("result_hash") != sha(result_path(sid, mode)):
        raise HTTPException(409, "Review does not match current research results")
    return review


def job_status(sid):
    path = job_path(sid)
    if path.exists():
        job = read(path)
        if job["status"] in {"queued", "running"} and ACTIVE != sid:
            job = {**job, "status": "interrupted", "message": "Server stopped; resume this session"}
        return job
    if result_path(sid, "quick").exists():
        result = get_result(sid, "quick")
        return {"session_id": sid, "question": result["question"], "mode": "deep" if result_path(sid, "deep").exists() else "quick", "status": "completed", "stage": "imported", "message": "Existing research session"}
    raise HTTPException(404, "Unknown session")


def set_job(sid, **changes):
    with LOCK:
        path = job_path(sid)
        data = read(path) if path.exists() else {"session_id": sid}
        data.update(changes, updated_at=now())
        save(path, data)


def ensure_idle():
    if ACTIVE is not None:
        raise HTTPException(409, "A research workflow is running. Try again after it finishes or pauses.")


def run_quick(sid, question):
    path = result_path(sid, "quick")
    if path.exists():
        return get_result(sid, "quick")
    from langgraph.checkpoint.sqlite import SqliteSaver
    from agents.automated_research_agent import build_automated_graph
    from core import vector_store
    cfg = {"configurable": {"thread_id": sid}, "recursion_limit": 40}
    old_collection = vector_store.COLLECTION_NAME
    vector_store.COLLECTION_NAME = f"scholarflow_auto_{sid}"
    try:
        with SqliteSaver.from_conn_string(str(DATA_DIR / "automated_checkpoints.sqlite")) as saver:
            graph = build_automated_graph(saver)
            snapshot = graph.get_state(cfg)
            if snapshot.values.get("final_answer") and not snapshot.next:
                result = dict(snapshot.values)
            else:
                inp = None if snapshot.next else {"question": question}
                for update in graph.stream(inp, config=cfg, stream_mode="updates", durability="sync"):
                    if isinstance(update, dict):
                        for node in update:
                            if not node.startswith("__"):
                                set_job(sid, stage=node, message=f"Completed: {node}")
                snapshot = graph.get_state(cfg)
                if snapshot.next or not snapshot.values.get("final_answer"):
                    raise RuntimeError("Research graph did not finalize")
                result = dict(snapshot.values)
        result["session_id"] = sid
        save(path, result)
        return result
    finally:
        vector_store.COLLECTION_NAME = old_collection


def run_deep(sid, result):
    # Invoke existing functions directly. No active-session pointer changes.
    if result_path(sid, "deep").exists():
        return get_result(sid, "deep")
    if not result.get("selected_papers") or not result.get("index_info", {}).get("collection"):
        raise ValueError("No indexed papers available for Deep Research")
    from core import vector_store, research_quality as quality
    from core.llm import generate_json
    import test_deep_retrieval_v2 as retrieval
    import test_deep_synthesis as synthesis
    if getattr(synthesis, "VERSION", None) != "deep_synthesis_v2":
        raise RuntimeError("Install the evidence-ID V2 code in test_deep_synthesis.py first")
    source = DATA_DIR / "deep_retrieval_v2" / f"{sid}.json"
    set_job(sid, stage="hybrid_retrieval", message="Retrieving section-specific evidence")
    if not source.exists():
        themes = retrieval.retrieve_sections(result)
        save(source, {"session_id": sid, "question": result["question"], "collection": result["index_info"]["collection"], "retrieval_version": "hybrid_v2", "themes": themes, **retrieval.summarize(themes), "created_at": now(), "status": "unverified_candidates"})
    original = result_path(sid, "quick")
    syn_path = DATA_DIR / "deep_synthesis_v2" / f"{sid}.json"
    checkpoint = syn_path.with_name(f"{sid}.checkpoint.json")
    identity = {"session_id": sid, "version": "deep_synthesis_v2", "source_hash": sha(source), "result_hash": sha(original)}
    set_job(sid, stage="deep_synthesis", message="Synthesizing and verifying research sections")
    if not syn_path.exists():
        papers, sections = synthesis.inputs(read(source), result, sid)
        state = read(checkpoint) if checkpoint.exists() else {**identity, "sections": {}, "created_at": now()}
        if any(state.get(k) != v for k, v in identity.items()):
            raise ValueError("Deep synthesis checkpoint inputs changed")
        save(checkpoint, state)
        synthesis.run_sections(checkpoint, state, result["question"], papers, sections, generate_json)
        save(syn_path, synthesis.finalize(state, result, papers, sections))
    deep = read(syn_path)
    if deep.get("session_id") != sid or deep.get("source_hash") != sha(source) or deep.get("result_hash") != sha(original):
        raise ValueError("Deep synthesis result provenance mismatch")
    prior_path = DATA_DIR / "deep_human_reviews" / f"{sid}.json"
    prior = read(prior_path) if prior_path.exists() else {}
    if prior and (prior.get("session_id") != sid or prior.get("result_hash") != sha(syn_path)):
        raise ValueError("Earlier review does not match synthesis")
    repair_checkpoint = DATA_DIR / "deep_research" / f"{sid}.checkpoint.json"
    repair_identity = {"source_hash": sha(syn_path), "review_hash": sha(prior_path) if prior_path.exists() else None}
    state = read(repair_checkpoint) if repair_checkpoint.exists() else repair_identity.copy()
    if any(state.get(k) != v for k, v in repair_identity.items()):
        raise ValueError("Repair checkpoint inputs changed")
    set_job(sid, stage="gap_repair", message="Repairing missing evidence and applying safeguards")
    old_collection = vector_store.COLLECTION_NAME
    vector_store.COLLECTION_NAME = result["index_info"]["collection"]
    try:
        output = quality.run(deep, prior, state, repair_checkpoint, vector_store.retrieve_evidence, generate_json)
        save(result_path(sid, "deep"), output)
        return output
    finally:
        vector_store.COLLECTION_NAME = old_collection


def worker(sid, question, mode):
    global ACTIVE
    try:
        set_job(sid, status="running", stage="planning", message="Research started")
        result = run_quick(sid, question)
        if mode == "deep":
            result = run_deep(sid, result)
        set_job(sid, status="completed", stage="complete", message="Research ready for review", research_status=result.get("status"))
    except Exception as error:
        rate_limited = getattr(error, "status_code", None) == 429
        # Do not expose provider responses or API credentials to the client.
        LOG.warning("Research session %s stopped: %s (HTTP %s)", sid, type(error).__name__, getattr(error, "status_code", "N/A"))
        set_job(sid, status="paused" if rate_limited else "interrupted", message="API rate limit; resume after quota recovers" if rate_limited else "Research interrupted; checkpoint retained. Check server terminal and resume.", error_type=type(error).__name__)
    finally:
        with LOCK:
            ACTIVE = None


def launch(sid, question, mode):
    global ACTIVE
    with LOCK:
        ensure_idle()
        set_job(sid, question=question, mode=mode, status="queued", stage="queued", message="Research queued", error_type=None)
        ACTIVE = sid
        try:
            POOL.submit(worker, sid, question, mode)
        except Exception:
            ACTIVE = None
            set_job(sid, status="interrupted", message="Could not start research")
            raise
        return job_status(sid)


class ResearchRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)
    mode: Mode = "quick"


class Decision(BaseModel):
    finding_index: int = Field(ge=1)
    status: Literal["APPROVED", "REJECTED", "PENDING"]
    note: str = Field(default="", max_length=2000)


class ReviewRequest(BaseModel):
    result_hash: str = Field(min_length=64, max_length=64)
    decisions: list[Decision] = Field(min_length=1, max_length=100)


@app.get("/")
def root():
    return {"name": "ScholarFlow AI", "status": "online", "docs": "/docs", "scope": "Local single-user API; frontend pending"}


@app.get("/api/health")
def health():
    return {"status": "ok", "busy": ACTIVE is not None, "active_session": ACTIVE}


@app.get("/api/sessions")
def sessions():
    with LOCK:
        paths = list((DATA_DIR / "automated_runs").glob("*.json")) + list((DATA_DIR / "api_jobs").glob("*.json"))
        ids = {p.stem for p in paths if re.fullmatch(r"[a-f0-9]{32}", p.stem)}
        output = []
        for sid in sorted(ids, key=lambda s: max((p.stat().st_mtime for p in (result_path(s,"quick"), job_path(s)) if p.exists()), default=0), reverse=True):
            job = job_status(sid)
            output.append({**job, "quick_available": result_path(sid, "quick").exists(), "deep_available": result_path(sid, "deep").exists()})
        return output


@app.post("/api/research", status_code=202)
def start(payload: ResearchRequest):
    question = payload.question.strip()
    if len(question) < 5:
        raise HTTPException(422, "Enter a research objective")
    return launch(uuid4().hex, question, payload.mode)


@app.get("/api/sessions/{sid}/status")
def status(sid: str):
    with LOCK:
        return job_status(valid_id(sid))


@app.post("/api/sessions/{sid}/resume", status_code=202)
def resume(sid: str):
    with LOCK:
        ensure_idle()
        job = job_status(valid_id(sid))
        if job["status"] not in {"paused", "interrupted"}:
            raise HTTPException(409, "Only paused or interrupted research can be resumed")
        return launch(sid, job["question"], job["mode"])


@app.post("/api/sessions/{sid}/deep", status_code=202)
def extend_deep(sid: str):
    with LOCK:
        ensure_idle()
        result = get_result(sid, "quick")
        if result_path(sid, "deep").exists():
            raise HTTPException(409, "Deep Research already exists for this session")
        if not result.get("index_info", {}).get("collection"):
            raise HTTPException(409, "No document index is available")
        return launch(sid, result["question"], "deep")


def report_file(sid, mode, kind, fmt):
    root = REPORTS_DIR / valid_id(sid)
    if mode == "quick":
        if kind != "final":
            raise HTTPException(400, "Quick Research supports approved final reports only")
        return root / f"ScholarFlow_Research_Report.{fmt}"
    return root / "deep" / f"Literature_Review_{kind.title()}.{fmt}"


def report_available(sid, mode, kind, fmt):
    path = report_file(sid, mode, kind, fmt)
    if not path.is_file():
        return False
    result = result_path(sid, mode)
    if not result.exists() or result.stat().st_mtime_ns > path.stat().st_mtime_ns:
        return False
    review = get_review(sid, mode)
    rp = review_path(sid, mode)
    if rp.exists() and rp.stat().st_mtime_ns > path.stat().st_mtime_ns:
        return False
    if kind == "final" and (not review or review.get("status") != "approved_for_export"):
        return False
    return True


@app.get("/api/sessions/{sid}")
def detail(sid: str, mode: Mode = "quick"):
    with LOCK:
        result = get_result(sid, mode)
        review = get_review(sid, mode)
        decisions = review.get("decisions", {}) if review else {}
        evidence = {e["evidence_id"]: e for e in result.get("evidence", [])}
        findings = []
        for i, f in enumerate(result.get("valid_findings", []), 1):
            decision = decisions.get(str(i), {"status": "PENDING", "note": ""})
            findings.append({**f, "finding_index": i, "decision": decision,
                             "sources": [evidence[c["evidence_id"]] for c in f.get("citations", []) if c["evidence_id"] in evidence]})
        reports = []
        for kind in (["final"] if mode == "quick" else ["draft", "final"]):
            for fmt in ["pdf", "docx"]:
                if report_available(sid, mode, kind, fmt):
                    reports.append({"kind": kind, "format": fmt, "url": f"/api/sessions/{sid}/reports/{kind}/{fmt}?mode={mode}"})
        counts = {k: sum(f["decision"]["status"] == v for f in findings) for k, v in [("approved","APPROVED"),("rejected","REJECTED"),("pending","PENDING")]}
        return {"session_id": sid, "mode": mode, "question": result["question"], "research_status": result.get("status"), "result_hash": sha(result_path(sid, mode)), "findings": findings, "review_status": review.get("status") if review else "review_pending", "review_counts": counts,
                "selected_papers": result.get("selected_papers", []), "discovery": {k:v for k,v in result.get("discovery", {}).items() if k != "papers"}, "index_info": result.get("index_info", {}), "evidence_count": len(evidence), "section_summary": result.get("section_summary", {}), "evidence_gaps": result.get("evidence_gaps", []), "issues": result.get("issues", []), "reports": reports}


@app.post("/api/sessions/{sid}/review")
def update_review(sid: str, payload: ReviewRequest, mode: Mode = "quick"):
    from agents.human_review import update_summary
    with LOCK:
        ensure_idle()
        result = get_result(sid, mode)
        current_hash = sha(result_path(sid, mode))
        if payload.result_hash != current_hash:
            raise HTTPException(409, "Research data changed. Reload before reviewing.")
        findings = result.get("valid_findings", [])
        ids = [d.finding_index for d in payload.decisions]
        if len(set(ids)) != len(ids) or any(i > len(findings) for i in ids):
            raise HTTPException(422, "Invalid or repeated finding index")
        review = get_review(sid, mode) or {"session_id": sid, "question": result["question"], "result_hash": current_hash, "original_status": result.get("status"), "original_issues": result.get("issues", []), "decisions": {}}
        for d in payload.decisions:
            review["decisions"][str(d.finding_index)] = {"status": d.status, "note": d.note.strip(), "reviewed_at": now()}
        evidence = {e["evidence_id"]: e for e in result.get("evidence", [])}
        update_summary(review, findings, evidence)
        save(review_path(sid, mode), review)
        return {"status": review["status"], "summary": review["summary"]}


@app.post("/api/sessions/{sid}/reports")
def generate_reports(sid: str, mode: Mode = "quick", kind: Kind = "final"):
    with LOCK:
        ensure_idle()
        get_result(sid, mode)
        get_review(sid, mode)
        pdf = report_file(sid, mode, kind, "pdf")
        word = report_file(sid, mode, kind, "docx")
        rpath, vpath = result_path(sid, mode), review_path(sid, mode)
        try:
            if mode == "quick":
                from core.report_generator import prepare_report as prepare, export_pdf, export_word
                if not vpath.exists():
                    raise ValueError("Complete human review before export")
                report = prepare(rpath, vpath)
            else:
                from core.deep_report import prepare, export_pdf, export_word
                report = prepare(rpath, vpath, final=(kind == "final"))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        pdf.parent.mkdir(parents=True, exist_ok=True)
        token = uuid4().hex
        tmp_pdf = pdf.with_name(f".{token}.pdf")
        tmp_word = word.with_name(f".{token}.docx")
        try:
            export_pdf(report, tmp_pdf)
            export_word(report, tmp_word)
            import pymupdf
            from docx import Document
            with pymupdf.open(tmp_pdf) as d:
                text = "".join(page.get_text() for page in d)
                if not text.strip() or "\x00" in text or "\ufffd" in text:
                    raise ValueError("PDF extraction validation failed")
            Document(tmp_word)
            tmp_pdf.replace(pdf)
            tmp_word.replace(word)
        except Exception as exc:
            LOG.warning("Export stopped: %s", type(exc).__name__)
            raise HTTPException(500, "Report generation failed; close existing documents and check the server terminal") from None
        finally:
            tmp_pdf.unlink(missing_ok=True)
            tmp_word.unlink(missing_ok=True)
        return {"status": "success", "kind": kind, "reports": [{"format": f, "url": f"/api/sessions/{sid}/reports/{kind}/{f}?mode={mode}"} for f in ["pdf", "docx"]]}


@app.get("/api/sessions/{sid}/reports/{kind}/{fmt}")
def download(sid: str, kind: Kind, fmt: Format, mode: Mode = "quick"):
    with LOCK:
        get_result(sid, mode)
        if not report_available(sid, mode, kind, fmt):
            raise HTTPException(404, "Report missing or outdated. Generate it again.")
        path = report_file(sid, mode, kind, fmt)
        return FileResponse(path, filename=path.name, media_type="application/pdf" if fmt == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document")


@app.get("/api/sessions/{sid}/evaluation")
def evaluation(sid: str):
    valid_id(sid)
    folder = DATA_DIR / "evaluation"
    paths = {"functional": folder / f"{sid}.json", "reference_audit": folder / f"{sid}.research_quality.json"}
    return {key: read(path) if path.is_file() else None for key, path in paths.items()}
