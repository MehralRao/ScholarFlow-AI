<div align="center">

# ScholarFlow AI
### Agentic Research Intelligence & Automated Report Generation

**Discover academic literature. Retrieve evidence. Verify claims. Review findings. Export reports.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-1C3C3C)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Search-DC244C)
![Groq](https://img.shields.io/badge/Groq-GPT--OSS%2020B-F55036)
![Functional tests](https://img.shields.io/badge/Development%20functional%20tests-15%2F15-159b80)

Local single-user research prototype · Quick & Deep Research · PDF & DOCX

</div>

## Overview

ScholarFlow AI is an evidence-driven research automation application that transforms a research objective into a traceable academic research brief or a section-focused literature review draft. It combines multi-source paper discovery, semantic ranking, retrieval-augmented generation (RAG), agentic orchestration, deterministic validation and human review in a FastAPI-powered web workspace.

The project focuses on the engineering problem of **traceability and reliability in LLM-generated academic synthesis**, rather than treating fluent generated text as verified research.

## Application preview

![ScholarFlow AI research workspace](screenshots/01-workspace.png)

*Actual local application, showing the research workspace and session history.*

<details>
<summary><b>Explore the complete workflow</b></summary>

| Academic discovery | Evidence review |
| --- | --- |
| ![Paper library and relevance scores](screenshots/05-paper-library.png) | ![Claim review with source evidence](screenshots/06-evidence-review.png) |
| **Live workflow progress** | **Rate-limit pause and recovery** |
| ![Research in progress](screenshots/03-live-progress.png) | ![Paused research with resume control](screenshots/10-rate-limit-pause.png) |
| **Quick Research results** | **Deep Research results** |
| ![Quick research completed](screenshots/04-quick-results.png) | ![Deep research completed](screenshots/11-deep-results.png) |
| **Report export** | **Evaluation analytics** |
| ![PDF and Word download controls](screenshots/09-report-download.png) | ![Functional and reference audit metrics](screenshots/14-analytics.png) |

[View all 16 website screenshots](screenshots/README.md), including the human-approval export gate and FastAPI documentation.

</details>

## Documentation and example outputs

| Resource | File |
| --- | --- |
| Technical project documentation | [PDF](docs/ScholarFlow_Technical_Documentation.pdf) · [Editable Word](docs/ScholarFlow_Technical_Documentation.docx) |
| Quick Research sample | [GNSS human-reviewed research brief (PDF)](sample_reports/GNSS_Quick_Research_Brief.pdf) |
| Deep Research sample | [GNSS literature review draft (PDF)](sample_reports/GNSS_Deep_Research_Draft.pdf) |
| Visual documentation | [Architecture](docs/architecture.png) · [Retrieval benchmark](docs/retrieval_benchmark.png) |
| Interface gallery | [Screenshots](screenshots/README.md) |

The sample reports document the GNSS development case. The Deep Research sample is explicitly unverified and incomplete.

## Key features

| Capability | Implementation |
| --- | --- |
| Academic discovery | OpenAlex and arXiv; title and DOI deduplication |
| Document intelligence | Eligible arXiv PDFs, page-aware extraction and overlapping chunks |
| Semantic ranking | MiniLM sentence embeddings, cosine similarity |
| Vector retrieval | Local Qdrant collections with paper-level filtering |
| Agentic research | LangGraph planning, retrieval, synthesis, citation checking, semantic verification and bounded revision |
| Deep Research | Theme-specific hybrid reranking, evidence-ID synthesis, conservative safeguards and targeted gap repair |
| Fault tolerance | Groq rate-limit handling, SQLite and section-level JSON checkpoints, workflow resumption |
| Human oversight | Approve, reject or hold individual claims; source passages, notes and persisted decisions |
| Report generation | Human-reviewed PDF/DOCX briefs and clearly labeled Deep Research drafts; final exports require review |
| Web workspace | Research history, live status, paper library, review controls, reports and evaluation analytics |

## Architecture

![ScholarFlow AI system architecture](docs/architecture.png)

<details>
<summary>Detailed workflow diagram</summary>

```mermaid
flowchart TD
    U[Research objective] --> W[Web workspace]
    W --> A[FastAPI session controller]
    A --> P[LangGraph research planning]
    P --> D[OpenAlex and arXiv discovery]
    D --> R[Deduplication and semantic ranking]
    R --> X[PDF extraction and chunking]
    X --> V[(Local Qdrant index)]
    V --> Q[Quick research retrieval and synthesis]
    Q --> C[Citation and semantic validation]
    C -->|Repair needed| T[Targeted retrieval]
    T --> Q
    C -->|Bounded revision complete| H[Human review]
    C -->|Deep mode| B[Section-focused hybrid retrieval]
    B --> S[Evidence-ID synthesis and verification]
    S --> G[Safeguards and bounded gap repair]
    G --> H
    G --> F[Unverified literature review draft]
    H -->|Review completed and approved findings exist| E[PDF and DOCX final reports]
    P -.-> K[(SQLite and JSON checkpoints)]
    S -.-> K
    K -.-> A
```


</details>

## Research modes

| | Quick Research | Deep Research |
| --- | --- | --- |
| Demonstrated full-text scope | 2 eligible papers | Extends a 2-paper research session |
| Retrieval | General semantic evidence retrieval | Methodology, experimental setup, performance and limitations |
| Output | Concise research brief | Structured literature review draft and evidence audit |
| Evidence repair | Bounded self-correction | Targeted paper-section gap repair |
| Final export | Human approval required | Human approval required; unreviewed drafts explicitly labeled |

## Development evaluation

### GNSS positioning case study

| Metric | Observed result |
| --- | ---: |
| Academic records retrieved | 16 |
| Unique records | 15 |
| Full-text papers processed | 2 |
| Indexed chunks | 175 |
| Functional tests | 15 / 15 passed |
| Quick Research approved / rejected findings | 2 / 2 |

### Retrieval experiment

| Metric | Semantic V1 | Hybrid V2 |
| --- | ---: | ---: |
| Candidate assignments | 24 | 24 |
| Unique passages | 10 | 24 |
| Known reference evidence hits | 2 / 8 | 7 / 8 |
| Retrieval time (single observed run) | 7.62 s | 7.42 s |

![Semantic and hybrid retrieval benchmark](docs/retrieval_benchmark.png)

The reference audit retained all four labeled supported claims and excluded both labeled unsupported claims after safeguards. One retained candidate was unlabeled and not scored. These six labeled cases are development examples, not an independent held-out benchmark. Functional test success is **not** a factual accuracy score.

### End-to-end web demonstration

A second topic explored deep learning for brain tumor detection using MRI images. The Quick Research workflow retrieved 16 records, processed two papers, indexed 139 chunks and presented three findings for human review. Two were approved and one rejected in the demonstration; PDF and Word export was blocked before review and enabled afterward. A Deep Research run resumed after API rate-limit interruptions and produced five pending candidates with five recorded paper-section gaps.

This is a software demonstration, not clinical validation of the generated claims.

## Technology stack

| Layer | Tools |
| --- | --- |
| Language / runtime | Python, tested locally on Windows |
| LLM | Groq API, configurable GPT-OSS 20B model |
| Agent orchestration | LangGraph, SQLite checkpoint saver |
| Embeddings / vector database | Sentence Transformers (all-MiniLM-L6-v2), Qdrant |
| Academic sources | OpenAlex, arXiv |
| PDF processing | PyMuPDF |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Reports | ReportLab, python-docx |
| Configuration | python-dotenv, environment variables |

## Installation (Windows PowerShell)

The dependency snapshot records the original Windows development environment, including a CPU-specific PyTorch build. A clean installation on other platforms has not yet been verified. Install the CPU build from the PyTorch index first.

```powershell
git clone https://github.com/MehralRao/ScholarFlow-AI.git
cd ScholarFlow-AI
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If the pinned environment cannot be resolved on your platform, consult the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and use a compatible Python and dependency set. Do not commit real credentials.

Edit your local `.env` file:

```dotenv
GROQ_API_KEY=your_groq_key
GROQ_MODEL=openai/gpt-oss-20b
OPENALEX_API_KEY=your_openalex_key
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Obtain your own keys from [Groq Console](https://console.groq.com/) and [OpenAlex](https://openalex.org/). The first run may download embedding model weights.

### Run the application

```powershell
python -m uvicorn scholarflow_web:app --host 127.0.0.1 --port 8000
```

- Workspace: http://127.0.0.1:8000/workspace
- API documentation: http://127.0.0.1:8000/docs

Enter a research objective, choose a research mode, inspect findings and source passages, record review decisions and generate reports. If the provider rate limit is reached, resume the existing session after quota recovery.

**Keep this version bound to localhost.** Use a single server process and avoid running research CLI scripts concurrently. The application has no multi-user authentication or tenant isolation.

## Repository structure

```text
ScholarFlow-AI/
├── agents/                  # LangGraph workflows and human review
├── core/                    # Retrieval, LLM, safeguards and report exporters
├── tools/                   # Academic discovery and PDF extraction
├── scholarflow_api.py       # FastAPI adapter
├── scholarflow_web.py       # Integrated browser workspace
├── config.py                # Paths and environment settings
├── test_*.py                # Development tests and pipeline runners
├── docs/                    # Technical documentation and diagrams
├── screenshots/             # Actual web application demonstrations
├── sample_reports/          # Example research outputs
├── requirements.txt         # Development dependency snapshot
├── .env.example             # Credential placeholders
└── .gitignore
```

Local data, checkpoints, vector indexes, generated reports and credentials are excluded from Git. A fresh clone starts without existing research sessions or saved evaluation results.

## Limitations and future work

- Semantic verification uses the generation model and can miss factual errors, numerical attribution mistakes and ambiguous PDF tables.
- PDF eligibility and extraction heuristics restrict literature coverage. Scanned PDFs and complex layouts may require additional parsing.
- Deep Research may leave gaps instead of generating unsupported claims; its draft is not a validated systematic review.
- Numerical safeguards are conservative and may exclude valid findings.
- The reference audit is small and development-specific; broader independently labeled evaluation is future work.
- Public deployment requires authentication, per-user data isolation, durable hosting, resource controls and secure credential management.

## Author

**Mehral Arif Rao** · [GitHub profile](https://github.com/MehralRao)

Built as an AI engineering portfolio project exploring agentic workflows, RAG, trustworthy research automation and full-stack AI application development.
