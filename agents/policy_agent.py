"""Agent 2: College Policy Research Specialist and ChromaDB search tool."""

from __future__ import annotations

from typing import Any

from crewai import Agent, LLM, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from agents.schemas import PolicyResearchOutput
from rag.retriever import PolicyRetriever, RetrievedPassage


class PolicySearchInput(BaseModel):
    """Input schema for ChromaPolicySearchTool."""

    query: str = Field(..., description="Search query summarizing the student's question.")
    keywords: list[str] = Field(
        default_factory=list,
        description="Important search keywords from the Query Agent.",
    )


class RetrievalCollector:
    """Thread-safe per-run collector capturing exact RetrievedPassage objects."""

    def __init__(self) -> None:
        self.passages: list[RetrievedPassage] = []
        self._seen_ids: set[str] = set()

    def add_passages(self, passages: list[RetrievedPassage]) -> None:
        for p in passages:
            if p.chunk_id not in self._seen_ids:
                self._seen_ids.add(p.chunk_id)
                self.passages.append(p)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": p.chunk_id,
                "source_document": p.source_document,
                "page_number": p.page_number,
                "document_category": p.document_category,
                "upload_date": p.upload_date,
                "text": p.text,
                "similarity": p.similarity,
                "citation": p.citation,
            }
            for p in self.passages
        ]


class ChromaPolicySearchTool(BaseTool):
    """CrewAI tool that queries ChromaDB via PolicyRetriever."""

    name: str = "search_campus_policies"
    description: str = (
        "Search uploaded college policy PDF chunks in ChromaDB. "
        "Returns exact document names, page numbers, citations, and passages. "
        "Always call this tool before answering any student question."
    )
    args_schema: type[BaseModel] = PolicySearchInput
    retriever: Any = Field(exclude=True)
    collector: Any = Field(exclude=True)

    def _run(self, query: str, keywords: list[str] | None = None) -> str:
        passages = self.retriever.retrieve(query=query, keywords=keywords or [])
        self.collector.add_passages(passages)
        if not passages:
            return (
                "NO_RELEVANT_EVIDENCE_FOUND: Zero passages exceeded the similarity "
                "threshold in the uploaded policy documents."
            )

        formatted_blocks: list[str] = []
        for idx, p in enumerate(passages, start=1):
            formatted_blocks.append(
                f"--- Passage {idx} | {p.citation} | Similarity: {p.similarity:.3f} ---\n"
                f"{p.text}"
            )
        return "\n\n".join(formatted_blocks)


def create_policy_agent(
    llm: LLM,
    search_tool: ChromaPolicySearchTool,
) -> Agent:
    """Create the College Policy Research Specialist CrewAI agent."""
    return Agent(
        role="College Policy Research Specialist",
        goal=(
            "Retrieve relevant passages from uploaded college policy PDFs via ChromaDB "
            "and synthesize a strictly evidence-grounded answer with exact "
            "[Source: document.pdf, Page X] citations, explicitly flagging any "
            "missing information or conflicting policy statements."
        ),
        backstory=(
            "You are a meticulous academic compliance researcher. You NEVER rely on "
            "prior assumptions or general knowledge about university rules. Every number, "
            "percentage, fee, deadline, and rule in your answer must come directly "
            "from retrieved passages. If two circulars contradict each other, you present "
            "both citations neutrally without picking a winner."
        ),
        llm=llm,
        tools=[search_tool],
        verbose=False,
        allow_delegation=False,
    )


def create_policy_task(
    agent: Agent,
    context_tasks: list[Task],
    pre_retrieved_passages: list[RetrievedPassage],
) -> Task:
    """Create the CrewAI Task for researching and drafting the policy answer."""
    if pre_retrieved_passages:
        evidence_preview = "\n\n".join(
            f"[{p.citation} | sim={p.similarity:.3f}]\n{p.text}"
            for p in pre_retrieved_passages
        )
    else:
        evidence_preview = "NO_PASSAGES_ABOVE_THRESHOLD"

    return Task(
        description=(
            "Using the Query Agent's classification output from context, research the "
            "uploaded college policy documents.\n\n"
            "First, call the `search_campus_policies` tool using the Query Agent's "
            "`query_summary` and `search_keywords` to verify retrieved passages.\n\n"
            f"Initial ChromaDB retrieval snapshot:\n{evidence_preview}\n\n"
            "STRICT RULES:\n"
            "1. Answer ONLY using facts explicitly stated in the retrieved passages.\n"
            "2. Cite every factual statement inline using the exact format: "
            "[Source: <filename.pdf>, Page <number>].\n"
            "3. NEVER invent page numbers, filenames, percentages, dates, or fees.\n"
            "4. If no relevant evidence is found (or NO_RELEVANT_EVIDENCE_FOUND), set "
            "`evidence_available` to false, explain clearly that the uploaded documents "
            "do not contain this policy, and recommend human review.\n"
            "5. If two documents state different rules (e.g., 75% vs 85% attendance), "
            "report BOTH rules with BOTH citations in `proposed_answer` and describe "
            "the contradiction clearly in `conflicting_information`. Do NOT choose one.\n"
            "6. Populate `document_citations` and `page_numbers` accurately from the "
            "passages you relied on."
        ),
        expected_output=(
            "A structured JSON object matching PolicyResearchOutput containing "
            "proposed_answer, document_citations, page_numbers, confidence_assessment, "
            "evidence_available, missing_information, and conflicting_information."
        ),
        agent=agent,
        context=context_tasks,
        output_pydantic=PolicyResearchOutput,
    )
