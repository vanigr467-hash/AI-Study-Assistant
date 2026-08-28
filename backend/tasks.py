from crewai import Task
from backend.prompts import (
    RESEARCH_TASK_PROMPT,
    ANALYSIS_TASK_PROMPT,
    REVIEW_TASK_PROMPT
)

def create_research_task(agent, question: str, retrieved_context_str: str) -> Task:
    """
    Create Research Task for analyzing vector context and extracting evidence.
    """
    description = RESEARCH_TASK_PROMPT.format(
        question=question,
        retrieved_context=retrieved_context_str
    )
    return Task(
        description=description,
        expected_output="Structured research findings with exact source metadata and supporting text.",
        agent=agent
    )

def create_analysis_task(agent, question: str, study_mode: str = "Ask Question", research_task: Task = None) -> Task:
    """
    Create Analysis Task for formulating answer based on research output.
    """
    description = f"""
Analyze the research findings for the question: '{question}'.
Study Mode: {study_mode}

Synthesize the evidence into a clear, student-friendly response.
"""
    task_kwargs = {
        "description": description,
        "expected_output": f"Clear, student-friendly answer formatted according to {study_mode}.",
        "agent": agent
    }
    if research_task:
        task_kwargs["context"] = [research_task]

    return Task(**task_kwargs)

def create_review_task(agent, question: str, has_document_evidence: bool = True, research_task: Task = None, analysis_task: Task = None) -> Task:
    """
    Create Review Task for verification, hallucination check, and citation formatting.
    """
    description = f"""
Verify the analysis draft answer for question: '{question}'.
Document evidence available: {has_document_evidence}

Ensure zero hallucinations, verify facts against research evidence, and format final response:

### Answer
[Detailed answer]

### Key Points
- Point 1
- Point 2
- Point 3

### Sources
📄 [Filename] — Page [Page Number]
"""
    context_list = []
    if research_task:
        context_list.append(research_task)
    if analysis_task:
        context_list.append(analysis_task)

    task_kwargs = {
        "description": description,
        "expected_output": "Verified, hallucination-free final response with formatted Answer, Key Points, and Sources.",
        "agent": agent
    }
    if context_list:
        task_kwargs["context"] = context_list

    return Task(**task_kwargs)
