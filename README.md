# Campus Policy Helpdesk — Multi-Agent RAG Application

An end-to-end, production-style multi-agent AI application built with **Streamlit**, **CrewAI**, **Google Gemini**, **LangChain**, **ChromaDB**, **Sentence Transformers**, **PyMuPDF**, **SQLite**, and **Plotly** that answers student questions strictly from uploaded college policy PDFs with citation verification, conflict detection, and human-in-the-loop review.

---

## 1. Problem Statement

Students frequently face fragmented, lengthy, and sometimes contradictory college policy PDFs covering attendance, examinations, library borrowing, scholarships, and fees. Standard chatbots often hallucinate percentages, dates, or rules when evidence is missing or pick one circular arbitrarily when two circulars disagree.

## 2. Objectives

- Answer student queries grounded **exclusively** in uploaded institutional PDF documents.
- Provide verifiable inline citations in `[Source: document.pdf, Page X]` format.
- Enforce multi-agent verification before any answer is marked as approved.
- Detect missing evidence and conflicting policy circulars automatically, escalating ambiguous cases to human reviewers.
- Maintain persistent storage for uploaded PDFs, vector embeddings, query logs, reviewer edits, and audit trails.

## 3. Key Features

- **Three Sequential CrewAI Agents:** Query Agent → Policy Agent → Review Agent with structured Pydantic handoffs.
- **Complete RAG Pipeline:** PyMuPDF page-preserving extraction → LangChain `RecursiveCharacterTextSplitter` (800 chars, 150 overlap) → Sentence Transformers (`all-MiniLM-L6-v2`) → ChromaDB persistent vector store.
- **Deterministic Citation & Grounding Guard:** Validates every `[Source: ..., Page ...]` citation against retrieved chunks and original PDF pages, and flags ungrounded numeric claims.
- **Cross-Document Conflict Detection:** Identifies contradictory rules across documents (e.g., 75% vs. 85% attendance across circulars) and escalates instead of guessing.
- **Human-in-the-Loop Review Dashboard:** Reviewers can approve, edit/correct, or reject escalated answers with comments and immutable audit history.
- **Live Analytics Dashboard:** Plotly visualizations backed directly by live SQLite and ChromaDB data.
- **Document Management:** Multi-PDF upload, duplicate prevention (filename + SHA-256 hash), re-indexing, and synchronized ChromaDB + SQLite deletion.

## 4. Technology Stack

| Layer | Technology |
|---|---|
| Frontend UI | Streamlit + Custom SaaS CSS |
| Multi-Agent Orchestration | CrewAI |
| Language Model | Google Gemini API (`gemini/gemini-3.5-flash-lite`) |
| PDF Processing | PyMuPDF (`pymupdf`) |
| Text Splitting | LangChain (`langchain-text-splitters`) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB (persistent local storage) |
| Relational Persistence | SQLite |
| Analytics Charts | Plotly + Pandas |
| Containerization | Docker & Docker Compose |
| Automated Testing | Pytest |

## 5. System Architecture

```text
Student Question
      |
      v
   Query Agent
      |
      v
   Policy Agent
      |
      v
  ChromaDB RAG
      |
      v
   Review Agent
      |
      v
   Decision
   /       \
Approved  Escalated
  |           |
Student    Human Reviewer
Answer        |
          Correction/
           Approval
```

## 6. Three AI Agents

1. **Query Agent (`Student Query Classifier` — `agents/query_agent.py`)**
   - Analyzes the student's question, classifies it into `attendance`, `examination`, `library`, `scholarship`, `fees`, or `general`, writes a normalized `query_summary`, and extracts `search_keywords`.
2. **Policy Agent (`College Policy Research Specialist` — `agents/policy_agent.py`)**
   - Queries ChromaDB using the `search_campus_policies` tool, retrieves relevant passages with document names and page numbers, drafts an answer strictly from retrieved passages, and flags missing information or conflicts.
3. **Review Agent (`Policy Verification and Compliance Reviewer` — `agents/review_agent.py`)**
   - Audits the Policy Agent's proposed response alongside programmatic citation checks and conflict detection (`agents/verification.py`). Outputs `APPROVED`, `NEEDS_REVISION`, or `ESCALATED`.

## 7. RAG Pipeline

1. Admin uploads PDFs via the Document Management page.
2. `rag/document_loader.py` validates PDFs and extracts text page-by-page with PyMuPDF.
3. `rag/text_splitter.py` splits text into ~800-character chunks with 150-character overlap, preserving:
   - `source_document`
   - `page_number`
   - `chunk_id`
   - `document_category`
   - `upload_date`
4. `rag/embeddings.py` computes normalized vector embeddings using `all-MiniLM-L6-v2`.
5. `rag/vector_store.py` stores chunks and metadata in ChromaDB (`data/chroma_db/`).
6. `rag/retriever.py` retrieves and reranks passages above `MIN_SIMILARITY_THRESHOLD`.

## 8. Database Design (SQLite)

Located at `data/helpdesk.db` (`database/db.py`):

- **`documents`**: Tracks uploaded PDFs, SHA-256 hashes, categories, page/chunk counts, and indexing status.
- **`query_logs`**: Persists every student question, detected category, proposed & final answers, `answer_source` (`AI_APPROVED`, `HUMAN_APPROVED`, `HUMAN_CORRECTED`, `PENDING_REVIEW`, `REJECTED`), citations, evidence, conflict flags, and agent execution logs.
- **`review_cases`**: Escalated cases pending or resolved by a human reviewer.
- **`review_audit_history`**: Immutable log of every action (`CREATED`, `APPROVED`, `CORRECTED`, `REJECTED`) with timestamps and reviewer notes.

## 9. Folder Structure

```text
campus-policy-helpdesk/
├── app.py
├── config.py
├── ui_context.py
├── ui_styles.py
├── requirements.txt
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── README.md
├── agents/
│   ├── __init__.py
│   ├── schemas.py
│   ├── verification.py
│   ├── query_agent.py
│   ├── policy_agent.py
│   ├── review_agent.py
│   └── crew.py
├── rag/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── retriever.py
├── database/
│   ├── __init__.py
│   ├── db.py
│   └── models.py
├── services/
│   ├── __init__.py
│   ├── chat_service.py
│   ├── review_service.py
│   ├── document_service.py
│   └── analytics_service.py
├── pages/
│   ├── __init__.py
│   ├── student_chat.py
│   ├── document_management.py
│   ├── review_dashboard.py
│   ├── analytics.py
│   └── about.py
├── sample_documents/
│   ├── generate_sample_pdfs.py
│   ├── attendance_policy.pdf
│   ├── examination_rules.pdf
│   ├── library_policy.pdf
│   ├── scholarship_guidelines.pdf
│   ├── circular_attendance_update_a.pdf
│   └── circular_attendance_update_b.pdf
├── tests/
│   ├── __init__.py
│   ├── test_rag.py
│   ├── test_agents.py
│   ├── test_citations.py
│   └── test_conflicts.py
└── data/
    └── .gitkeep
```

## 10. Installation & Environment Configuration

1. Clone the repository and enter the project folder:
   ```bash
   git clone <your-repo-url>
   cd campus-policy-helpdesk
   ```
2. Create and activate a Python 3.11+ virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini/gemini-3.5-flash-lite
   ```
   Never commit `.env` or hardcode API keys in source code.

## 11. Running Locally

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser, navigate to **Document Management**, and click **Load 4 Core Sample Policies** (or upload your own PDFs).

## 12. Running Tests

```bash
pytest tests/ -v
```

## 13. Running with Docker

Ensure `.env` exists with your `GEMINI_API_KEY`, then build and start the container with persistent volumes for ChromaDB and SQLite:

```bash
docker compose up --build
```

The application will be available at `http://localhost:8501`, and `./data` is mounted into `/app/data` so indexed vectors and SQLite records persist across restarts.

## 14. Sample Test Questions & Demonstrations

- **Normal Grounded Question:** *"What is the minimum attendance requirement?"*
  - Expected Citation: `[Source: attendance_policy.pdf, Page 1]`
- **Examination Rule:** *"What happens if I miss an internal examination?"*
  - Expected Citation: `[Source: examination_rules.pdf, Page 1]`
- **Missing Evidence Escalation:** *"What is the procedure for international student hostel refunds?"*
  - Expected Outcome: Evidence unavailable → `ESCALATED` to Human Review Dashboard.
- **Conflict Demonstration:** Load both `circular_attendance_update_a.pdf` (75%) and `circular_attendance_update_b.pdf` (85%) from **Document Management**, then ask *"What is the minimum attendance requirement?"*.
  - Expected Outcome: Both circulars retrieved, conflict detected, both citations shown, status `ESCALATED`.
- **Human Review Demonstration:** Open **Human Review**, edit the escalated response, add a reviewer comment, and click **Edit & Approve Correction**. The updated answer is marked `Human-Corrected` and logged in `review_audit_history`.

## 15. Deployment on Streamlit Community Cloud

1. Push this repository (without `.env` or `data/` runtime files) to GitHub.
2. Create a new app on Streamlit Community Cloud pointing to `app.py`.
3. Add `GEMINI_API_KEY` and `GEMINI_MODEL = "gemini/gemini-3.5-flash-lite"` under **App Settings → Secrets**.
4. Deploy and upload policy PDFs via the Admin **Document Management** tab.

## 16. Screenshots

> Add screenshots of your running deployment in a `docs/screenshots/` folder after capturing:
> - Student Chat (with citations & agent execution logs)
> - Admin Document Management
> - Human Policy Review Dashboard
> - Analytics Dashboard (Plotly charts)
