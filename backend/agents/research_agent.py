from crewai import Agent
from backend.prompts import (
    RESEARCH_AGENT_ROLE,
    RESEARCH_AGENT_GOAL,
    RESEARCH_AGENT_BACKSTORY
)

def create_research_agent(llm) -> Agent:
    """
    Instantiate and return the Research Agent for document retrieval and evidence collection.
    """
    return Agent(
        role=RESEARCH_AGENT_ROLE,
        goal=RESEARCH_AGENT_GOAL,
        backstory=RESEARCH_AGENT_BACKSTORY,
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
