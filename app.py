import os
import time
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import backend

# Load environment variables
load_dotenv()

from backend.database import (
    init_db, add_document, get_documents, delete_document_db,
    clear_all_documents, get_logs, clear_logs, add_log
)
from backend.document_processor import extract_pdf_text, split_text_into_chunks
from backend.embeddings import embed_documents, embed_query
from backend.pinecone_manager import (
    upsert_documents, search_documents, delete_document,
    delete_namespace, get_stats, create_index_if_needed
)
from backend.llm import validate_groq_config
from backend.crew import run_study_crew

# ---------------------------------------------------------
# Streamlit Page Setup & Custom Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Study Assistant using CrewAI & Pinecone",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .status-card {
        background-color: #F3F4F6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3B82F6;
        margin-bottom: 1rem;
    }
    .source-tag {
        background-color: #EFF6FF;
        color: #1D4ED8;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
        margin-right: 5px;
    }
    .agent-card {
        border: 1px solid #E5E7EB;
        padding: 0.8rem;
        border-radius: 6px;
        background-color: #FAFAFA;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Database
init_db()

# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "latest_workflow" not in st.session_state:
    st.session_state.latest_workflow = None

if "groq_key_override" not in st.session_state:
    st.session_state.groq_key_override = ""

if "pinecone_key_override" not in st.session_state:
    st.session_state.pinecone_key_override = ""

if "chunk_size" not in st.session_state:
    st.session_state.chunk_size = 1000

if "chunk_overlap" not in st.session_state:
    st.session_state.chunk_overlap = 150

if "top_k" not in st.session_state:
    st.session_state.top_k = 4

if "model_name" not in st.session_state:
    st.session_state.model_name = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")

if "namespace" not in st.session_state:
    st.session_state.namespace = os.getenv("PINECONE_NAMESPACE", "default")

# ---------------------------------------------------------
# Sidebar Navigation & Settings Overview
# ---------------------------------------------------------
with st.sidebar:
    st.title("📚 STUDY ASSISTANT")
    st.caption("Powered by CrewAI & Pinecone")
    st.markdown("---")

    navigation = st.radio(
        "Navigation",
        options=[
            "📄 Upload Documents",
            "💬 Ask Questions",
            "🔎 Search Knowledge Base",
            "🤖 Agent Workflow",
            "⚙️ Settings",
            "ℹ️ About"
        ],
        index=1
    )

    st.markdown("---")
    st.subheader("🔑 API Key Status")

    # Groq Status
    active_groq_key = st.session_state.groq_key_override or os.getenv("GROQ_API_KEY", "")
    is_groq_ok = validate_groq_config(active_groq_key)
    if is_groq_ok:
        st.success("Groq API: Configured ✓")
    else:
        st.error("Groq API: Not Configured ✗")

    # Pinecone Status
    active_pinecone_key = st.session_state.pinecone_key_override or os.getenv("PINECONE_API_KEY", "")
    p_stats = get_stats(api_key=active_pinecone_key, namespace=st.session_state.namespace)
    if p_stats.get("connected"):
        st.success("Pinecone DB: Configured ✓")
        st.caption(f"Indexed Vectors: {p_stats.get('namespace_vectors', 0)}")
    else:
        st.error("Pinecone DB: Not Configured ✗")

    st.markdown("---")
    st.caption("AI Study Assistant v1.0.0")

# ---------------------------------------------------------
# PAGE 1: Upload Documents
# ---------------------------------------------------------
if navigation == "📄 Upload Documents":
    st.markdown('<div class="main-title">📄 Document Upload & Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Upload your PDF study materials to chunk, embed, and index into Pinecone.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Upload PDF Files")
        uploaded_files = st.file_uploader(
            "Select one or multiple PDF study materials",
            type=["pdf"],
            accept_multiple_files=True,
            help="Maximum size limit: 50MB per document."
        )

        if uploaded_files:
            if st.button("🚀 Process & Index Documents", type="primary"):
                for uploaded_file in uploaded_files:
                    filename = uploaded_file.name
                    file_bytes = uploaded_file.read()
                    file_size = len(file_bytes)

                    st.markdown(f"### 📄 Processing: `{filename}` ({file_size / (1024*1024):.2f} MB)")
                    
                    with st.status(f"Indexing {filename}...", expanded=True) as status:
                        # 1. Extract
                        st.write("Extracting PDF page text...")
                        extraction = extract_pdf_text(file_bytes, filename)
                        
                        if extraction["error"]:
                            st.error(f"Extraction failed: {extraction['error']}")
                            status.update(label=f"Failed: {filename}", state="error")
                            continue

                        st.write(f"✓ Extracted {extraction['page_count']} pages ({extraction['total_chars']} characters)")

                        # 2. Chunk
                        st.write("Splitting text into overlapping chunks...")
                        chunks = split_text_into_chunks(
                            extraction,
                            chunk_size=st.session_state.chunk_size,
                            chunk_overlap=st.session_state.chunk_overlap
                        )
                        st.write(f"✓ Created {len(chunks)} chunks")

                        # 3. Embed
                        st.write("Generating sentence embeddings using `all-MiniLM-L6-v2`...")
                        chunk_texts = [c["text"] for c in chunks]
                        embeddings = embed_documents(chunk_texts)
                        st.write(f"✓ Generated {len(embeddings)} vector embeddings")

                        # 4. Upsert Pinecone
                        st.write("Indexing vectors into Pinecone...")
                        upsert_res = upsert_documents(
                            chunks=chunks,
                            embeddings=embeddings,
                            api_key=active_pinecone_key,
                            namespace=st.session_state.namespace
                        )

                        if upsert_res["success"]:
                            st.write(f"✓ Successfully indexed {upsert_res['upserted_count']} vectors in Pinecone")
                            # Save in SQLite DB
                            add_document(
                                filename=filename,
                                file_size=file_size,
                                page_count=extraction["page_count"],
                                chunk_count=len(chunks),
                                namespace=st.session_state.namespace,
                                status="Indexed"
                            )
                            status.update(label=f"Completed: {filename}", state="complete")
                        else:
                            st.error(f"Pinecone indexing error: {upsert_res['error']}")
                            status.update(label=f"Error: {filename}", state="error")

                st.success("All documents processed successfully!")
                st.rerun()

    with col2:
        st.subheader("📚 Knowledge Base Overview")
        indexed_docs = get_documents(namespace=st.session_state.namespace)

        st.metric("Total Indexed PDFs", len(indexed_docs))
        total_chunks = sum(doc["chunk_count"] for doc in indexed_docs)
        st.metric("Total Indexed Chunks", total_chunks)

        st.markdown("### Currently Indexed Study Materials")
        if not indexed_docs:
            st.info("No documents currently indexed in this namespace.")
        else:
            for doc in indexed_docs:
                with st.expander(f"📄 {doc['filename']}"):
                    st.write(f"**Pages:** {doc['page_count']}")
                    st.write(f"**Chunks:** {doc['chunk_count']}")
                    st.write(f"**Size:** {doc['file_size'] / 1024:.1f} KB")
                    st.write(f"**Uploaded:** {doc['upload_timestamp']}")
                    
                    if st.button(f"🗑️ Delete {doc['filename']}", key=f"del_{doc['id']}"):
                        delete_document(doc['filename'], api_key=active_pinecone_key, namespace=st.session_state.namespace)
                        delete_document_db(doc['filename'], namespace=st.session_state.namespace)
                        st.success(f"Removed {doc['filename']}")
                        st.rerun()

            if st.button("🚨 Clear Entire Knowledge Base", type="secondary"):
                delete_namespace(api_key=active_pinecone_key, namespace=st.session_state.namespace)
                clear_all_documents(namespace=st.session_state.namespace)
                st.success("Knowledge base cleared.")
                st.rerun()

# ---------------------------------------------------------
# PAGE 2: Ask Questions & Study Modes
# ---------------------------------------------------------
elif navigation == "💬 Ask Questions":
    st.markdown('<div class="main-title">📚 AI Study Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Learn faster with intelligent document-based AI agents.</div>', unsafe_allow_html=True)

    # Top Toolbar for Study Mode Selection
    col_mode, col_info = st.columns([3, 2])
    with col_mode:
        study_mode = st.selectbox(
            "Select Study Mode",
            options=["Ask Question", "Summarize", "Explain Simply", "Generate Quiz", "Generate Flashcards"],
            help="Choose how the AI agents synthesize and present the study material."
        )

    with col_info:
        st.info(f"Active Model: `{st.session_state.model_name}` | Namespace: `{st.session_state.namespace}`")

    st.markdown("---")

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                st.markdown("#### 📄 Sources Used")
                for src in msg["sources"]:
                    st.markdown(f"- 📄 **{src['source']}** — Page {src['page']} *(Relevance Score: {src['score']:.2f})*")

    # Chat Input
    prompt_placeholder = {
        "Ask Question": "Ask any question about your uploaded study materials...",
        "Summarize": "Enter the topic or document section you want summarized...",
        "Explain Simply": "Enter the complex concept you want explained simply...",
        "Generate Quiz": "Enter the topic to generate practice quiz questions for...",
        "Generate Flashcards": "Enter the subject to generate study flashcards for..."
    }

    user_query = st.chat_input(prompt_placeholder.get(study_mode, "Type your query here..."))

    if user_query:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Assistant response generation
        with st.chat_message("assistant"):
            if not active_groq_key:
                st.error("⚠️ Groq API key is missing. Please add `GROQ_API_KEY` in `.env` or Settings.")
            else:
                with st.status("🤖 CrewAI Agents Orchestrating...", expanded=True) as status_container:
                    def agent_callback(agent_name: str, step_status: str):
                        status_container.write(f"👉 **{agent_name}**: {step_status}")

                    # Run Multi-Agent Crew Workflow
                    result = run_study_crew(
                        question=user_query,
                        study_mode=study_mode,
                        top_k=st.session_state.top_k,
                        namespace=st.session_state.namespace,
                        groq_api_key=active_groq_key,
                        pinecone_api_key=active_pinecone_key,
                        model_name=st.session_state.model_name,
                        status_callback=agent_callback
                    )

                    status_container.update(label=f"✓ Crew Completed in {result['execution_time_seconds']}s", state="complete")

                st.session_state.latest_workflow = result

                final_ans = result["final_answer"]
                st.markdown(final_ans)

                if result["sources"]:
                    st.markdown("### 📄 Verified Sources")
                    for src in result["sources"]:
                        st.markdown(f"- 📄 **{src['source']}** — Page {src['page']}")

                # Save assistant response to session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_ans,
                    "sources": result["sources"]
                })

# ---------------------------------------------------------
# PAGE 3: Search Knowledge Base
# ---------------------------------------------------------
elif navigation == "🔎 Search Knowledge Base":
    st.markdown('<div class="main-title">🔎 Vector Knowledge Base Search</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Perform raw semantic similarity queries against your Pinecone index.</div>', unsafe_allow_html=True)

    query_input = st.text_input("Enter Search Term or Question", placeholder="e.g. What is supervised learning?")
    top_k_search = st.slider("Top K Chunks to Retrieve", min_value=1, max_value=10, value=4)

    if st.button("🔎 Search Pinecone Vectors", type="primary"):
        if not query_input:
            st.warning("Please enter a search query.")
        else:
            with st.spinner("Generating query embedding & searching Pinecone..."):
                q_vector = embed_query(query_input)
                results = search_documents(
                    query_embedding=q_vector,
                    top_k=top_k_search,
                    api_key=active_pinecone_key,
                    namespace=st.session_state.namespace
                )

            if not results:
                st.info("No matching vectors found in Pinecone index.")
            else:
                st.subheader(f"Retrieved Top {len(results)} Matches")
                for idx, match in enumerate(results, 1):
                    with st.expander(f"Match #{idx} | Similarity Score: {match['score']:.4f} | 📄 {match['source']} (Page {match['page']})", expanded=True):
                        st.markdown(f"**Chunk ID:** `{match['chunk_id']}`")
                        st.text_area("Extracted Context Text", value=match["text"], height=140, key=f"text_{idx}")

# ---------------------------------------------------------
# PAGE 4: Agent Workflow & Observability
# ---------------------------------------------------------
elif navigation == "🤖 Agent Workflow":
    st.markdown('<div class="main-title">🤖 Multi-Agent Workflow & Observability</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Monitor CrewAI agent execution, task dependencies, and raw database logs.</div>', unsafe_allow_html=True)

    st.markdown("""
    ### CrewAI Multi-Agent Pipeline Architecture
    ```
    User Question
          ↓
    Pinecone Vector Similarity Search
          ↓
    🔎 Research Agent (Extracts factual context & page metadata)
          ↓
    🧠 Analysis Agent (Synthesizes concepts & drafts structured response)
          ↓
    ✅ Review Agent (Fact-checks against context & formats final citations)
          ↓
    Final Verified Answer
    ```
    """)

    st.markdown("---")

    # Table of Agent Roles
    st.subheader("Agent Roles & Specifications")
    agent_df = pd.DataFrame([
        {
            "Agent": "🔎 Research Agent",
            "Role": "Study Research Specialist",
            "Responsibility": "Searches Pinecone, extracts evidence, avoids hallucinations",
            "Output": "Factual context excerpts with page metadata"
        },
        {
            "Agent": "🧠 Analysis Agent",
            "Role": "Academic Analysis Specialist",
            "Responsibility": "Connects concepts, provides student-friendly explanations",
            "Output": "Structured draft answer tailored to study mode"
        },
        {
            "Agent": "✅ Review Agent",
            "Role": "Academic Review Specialist",
            "Responsibility": "Audits draft answer against context, enforces zero-hallucination",
            "Output": "Final verified answer with exact source citations"
        }
    ])
    st.table(agent_df)

    st.markdown("---")

    # Latest Workflow Execution Telemetry
    st.subheader("Latest Workflow Execution Telemetry")
    if st.session_state.latest_workflow:
        wf = st.session_state.latest_workflow
        st.write(f"**Question:** `{wf['question']}`")
        st.write(f"**Execution Time:** `{wf['execution_time_seconds']}s`")
        st.write(f"**Document Evidence Available:** `{wf['has_document_evidence']}`")

        with st.expander("View Agent Execution Steps"):
            for step in wf.get("execution_steps", []):
                st.code(step, language="text")
    else:
        st.info("No workflow executed in this session yet. Ask a question on the 'Ask Questions' tab.")

    st.markdown("---")

    # System Logs
    st.subheader("📜 Database Execution Logs")
    logs = get_logs(limit=50)
    if logs:
        log_df = pd.DataFrame(logs)
        st.dataframe(log_df[["timestamp", "level", "message", "details"]], use_container_width=True)
        if st.button("🗑️ Clear Logs"):
            clear_logs()
            st.rerun()
    else:
        st.info("Log table is currently empty.")

# ---------------------------------------------------------
# PAGE 5: Settings
# ---------------------------------------------------------
elif navigation == "⚙️ Settings":
    st.markdown('<div class="main-title">⚙️ Application Settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Configure LLM models, vector retrieval parameters, and API credentials.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🤖 LLM Configuration")
        model_choice = st.selectbox(
            "Groq Model Name",
            options=["llama-3.3-70b-versatile", "llama-3.1-70b-versatile", "llama3-8b-8192", "mixtral-8x7b-32768"],
            index=0
        )
        st.session_state.model_name = model_choice

        groq_key_input = st.text_input(
            "Groq API Key (Optional Override)",
            type="password",
            value=st.session_state.groq_key_override,
            help="Enter key if not set in .env"
        )
        if groq_key_input:
            st.session_state.groq_key_override = groq_key_input

        st.subheader("🌲 Pinecone DB Configuration")
        pinecone_key_input = st.text_input(
            "Pinecone API Key (Optional Override)",
            type="password",
            value=st.session_state.pinecone_key_override,
            help="Enter key if not set in .env"
        )
        if pinecone_key_input:
            st.session_state.pinecone_key_override = pinecone_key_input

        namespace_input = st.text_input(
            "Pinecone Namespace",
            value=st.session_state.namespace
        )
        st.session_state.namespace = namespace_input

    with col2:
        st.subheader("✂️ Document Text Chunking")
        st.session_state.chunk_size = st.slider("Chunk Size (characters)", min_value=200, max_value=2000, value=st.session_state.chunk_size, step=50)
        st.session_state.chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=400, value=st.session_state.chunk_overlap, step=10)

        st.subheader("🔎 Retrieval Settings")
        st.session_state.top_k = st.slider("Top K Relevant Chunks", min_value=1, max_value=10, value=st.session_state.top_k)

    st.success("Settings applied to active session.")

# ---------------------------------------------------------
# PAGE 6: About
# ---------------------------------------------------------
elif navigation == "ℹ️ About":
    st.markdown('<div class="main-title">ℹ️ About AI Study Assistant</div>', unsafe_allow_html=True)
    st.markdown("""
    ### Project Overview
    The **AI Study Assistant** is a production-grade multi-agent RAG (Retrieval-Augmented Generation) application designed to help students analyze and master complex study materials.
    
    ### Tech Stack
    - **Frontend:** Streamlit
    - **Multi-Agent Orchestration:** CrewAI (Research, Analysis, Review Agents)
    - **Vector Database:** Pinecone (384-dimensional Cosine Metric Index)
    - **Local Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
    - **LLM Provider:** Groq API (`llama-3.3-70b-versatile`)
    - **PDF Parser:** PyPDF
    - **Metadata Database:** SQLite
    
    ### Key Features
    - Multi-PDF document ingestion and chunking with source metadata.
    - Local vector embedding generation with sentence-transformers.
    - True multi-agent workflow where agents have specific roles, backstories, and task dependencies.
    - Multiple study modes: Ask Question, Summarize, Explain Simply, Practice Quiz, and Flashcards.
    - Strict citation verification ensuring answer claims map directly to document page numbers.
    """)
