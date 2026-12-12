"""Agent 1: Student Query Classifier using CrewAI."""

from __future__ import annotations

from crewai import Agent, LLM, Task

from agents.schemas import QueryClassificationOutput


def create_query_agent(llm: LLM) -> Agent:
    """Create the Student Query Classifier CrewAI agent."""
    return Agent(
        role="Student Query Classifier",
        goal=(
            "Accurately classify student college policy questions into one of "
            "attendance, examination, library, scholarship, fees, or general, "
            "summarize the intent, and extract high-signal search keywords."
        ),
        backstory=(
            "You are an experienced university academic helpdesk intake specialist. "
            "You analyze student inquiries carefully without answering policy rules "
            "yourself, producing structured classification metadata and search terms "
            "for the Policy Research Specialist."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def create_query_task(agent: Agent, student_question: str) -> Task:
    """Create the CrewAI Task for classifying a student's policy question."""
    return Task(
        description=(
            f"Analyze the following student question and classify it.\n\n"
            f"Student Question: {student_question}\n\n"
            "Instructions:\n"
            "1. Keep `original_question` verbatim.\n"
            "2. Set `detected_category` to exactly one of: "
            "attendance, examination, library, scholarship, fees, general.\n"
            "3. Write a clear, concise `query_summary` capturing the student's intent.\n"
            "4. Extract 4 to 8 important `search_keywords` relevant to college policy documents.\n"
            "Do NOT answer the policy question itself."
        ),
        expected_output=(
            "A structured JSON object matching QueryClassificationOutput with "
            "original_question, detected_category, query_summary, and search_keywords."
        ),
        agent=agent,
        output_pydantic=QueryClassificationOutput,
    )
