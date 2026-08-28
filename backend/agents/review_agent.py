from crewai import Agent
from backend.prompts import (
    REVIEW_AGENT_ROLE,
    REVIEW_AGENT_GOAL,
    REVIEW_AGENT_BACKSTORY
)

def create_review_agent(llm) -> Agent:
    """
    Instantiate and return the Review Agent for verification and citation enforcement.
    """
    return Agent(
        role=REVIEW_AGENT_ROLE,
        goal=REVIEW_AGENT_GOAL,
        backstory=REVIEW_AGENT_BACKSTORY,
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
