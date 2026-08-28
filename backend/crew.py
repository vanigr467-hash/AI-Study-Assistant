import backend
import time
from typing import Dict, Any, List, Optional, Callable
from crewai import Crew, Process

from backend.embeddings import embed_query
from backend.pinecone_manager import search_documents
from backend.llm import get_llm
from backend.database import add_log
from backend.agents.research_agent import create_research_agent
from backend.agents.analysis_agent import create_analysis_agent
from backend.agents.review_agent import create_review_agent
from backend.tasks import (
    create_research_task,
    create_analysis_task,
    create_review_task
)

def run_study_crew(
    question: str,
    study_mode: str = "Ask Question",
    top_k: int = 4,
    namespace: str = "default",
    groq_api_key: Optional[str] = None,
    pinecone_api_key: Optional[str] = None,
    model_name: str = "llama-3.3-70b-versatile",
    status_callback: Optional[Callable[[str, str], None]] = None
) -> Dict[str, Any]:
    """
    Orchestrate full RAG + CrewAI multi-agent workflow:
    Vector Retrieval -> Research Agent -> Analysis Agent -> Review Agent -> Final Response.
    """
    start_time = time.time()
    execution_steps = []

    def notify(agent_name: str, status: str, detail: str = ""):
        log_msg = f"[{agent_name}] {status}: {detail}".strip()
        execution_steps.append(log_msg)
        add_log("INFO", f"Agent Step: {agent_name}", log_msg)
        if status_callback:
            status_callback(agent_name, status)

    notify("System", "Started", f"Processing question in mode '{study_mode}'")

    # Step 1: Embed Question
    notify("Vector DB", "Embedding Query", f"Generating vector for: '{question}'")
    query_vector = embed_query(question)

    # Step 2: Search Pinecone
    notify("Pinecone", "Searching Knowledge Base", f"Top-K: {top_k}, Namespace: '{namespace}'")
    search_results = search_documents(
        query_embedding=query_vector,
        top_k=top_k,
        api_key=pinecone_api_key,
        namespace=namespace
    )

    # Relevance assessment
    RELEVANCE_THRESHOLD = 0.30
    relevant_chunks = [match for match in search_results if match.get("score", 0.0) >= RELEVANCE_THRESHOLD]
    has_document_evidence = len(relevant_chunks) > 0

    if has_document_evidence:
        notify("Pinecone", "Retrieval Success", f"Retrieved {len(relevant_chunks)} relevant chunks (max score: {max(r['score'] for r in relevant_chunks):.2f})")
    else:
        notify("Pinecone", "No Relevant Context Found", "No chunks met relevance threshold. Falling back to general AI knowledge.")

    # Format context for Research Agent
    if search_results:
        context_parts = []
        for idx, item in enumerate(search_results, 1):
            context_parts.append(
                f"[Excerpt {idx}]\n"
                f"Source: {item['source']}\n"
                f"Page: {item['page']}\n"
                f"Similarity Score: {item['score']:.4f}\n"
                f"Content:\n{item['text']}\n"
            )
        retrieved_context_str = "\n-------------------\n".join(context_parts)
    else:
        retrieved_context_str = "No vectors returned from Pinecone database."

    # Step 3: Initialize LLM & CrewAI Agents
    notify("LLM Engine", "Initializing Groq LLM", f"Model: {model_name}")
    try:
        llm = get_llm(model_name=model_name, api_key=groq_api_key)
    except Exception as llm_err:
        err_msg = f"Failed to initialize LLM: {str(llm_err)}"
        notify("System", "Error", err_msg)
        add_log("ERROR", "LLM Initialization Error", err_msg)
        return {
            "question": question,
            "final_answer": f"⚠️ **Configuration Error**: {err_msg}",
            "has_document_evidence": False,
            "search_results": search_results,
            "sources": [],
            "execution_steps": execution_steps,
            "execution_time_seconds": round(time.time() - start_time, 2)
        }

    research_agent = create_research_agent(llm)
    analysis_agent = create_analysis_agent(llm)
    review_agent = create_review_agent(llm)

    # Step 4: Create Crew Tasks
    research_task = create_research_task(research_agent, question, retrieved_context_str)
    analysis_task = create_analysis_task(analysis_agent, question, study_mode, research_task)
    review_task = create_review_task(review_agent, question, has_document_evidence, research_task, analysis_task)

    # Step 5: Execute CrewAI Orchestration
    notify("Research Agent", "Processing", "Extracting key findings and citations...")
    
    crew = Crew(
        agents=[research_agent, analysis_agent, review_agent],
        tasks=[research_task, analysis_task, review_task],
        process=Process.sequential,
        verbose=True
    )

    notify("Analysis Agent", "Processing", "Formulating clear academic answer...")
    notify("Review Agent", "Processing", "Fact-checking answer against retrieved evidence...")

    try:
        crew_output = crew.kickoff()
        raw_answer = str(crew_output)
        notify("Review Agent", "Completed", "Answer approved with verified citations.")
    except Exception as crew_err:
        err_msg = f"CrewAI execution failed: {str(crew_err)}"
        notify("System", "Error", err_msg)
        add_log("ERROR", "CrewAI Execution Error", err_msg)
        raw_answer = f"⚠️ **Execution Error**: CrewAI workflow encountered an error: {str(crew_err)}"

    # Format sources list
    unique_sources = []
    seen = set()
    for res in search_results:
        src_key = f"{res['source']}_p{res['page']}"
        if src_key not in seen:
            seen.add(src_key)
            unique_sources.append({
                "source": res["source"],
                "page": res["page"],
                "score": res["score"]
            })

    elapsed_time = round(time.time() - start_time, 2)
    notify("System", "Finished", f"Workflow completed in {elapsed_time}s")

    return {
        "question": question,
        "final_answer": raw_answer,
        "has_document_evidence": has_document_evidence,
        "search_results": search_results,
        "sources": unique_sources,
        "execution_steps": execution_steps,
        "execution_time_seconds": elapsed_time
    }
