from crewai import Agent
from backend.prompts import (
    ANALYSIS_AGENT_ROLE,
    ANALYSIS_AGENT_GOAL,
    ANALYSIS_AGENT_BACKSTORY
)

def create_analysis_agent(llm) -> Agent:
    """
    Instantiate and return the Analysis Agent for reasoning and answer formulation.
    """
    return Agent(
        role=ANALYSIS_AGENT_ROLE,
        goal=ANALYSIS_AGENT_GOAL,
        backstory=ANALYSIS_AGENT_BACKSTORY,
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
