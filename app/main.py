
from typing import List, Optional
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    status,
    Response,
)

from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import text, func
from sqlalchemy.orm import Session

from . import (
    models,
    rag_service,
    schemas,
    security,
    semantic_cache,
    milvus_benchmark,
    agentic_tools,
    agent_memory,
    langgraph_agent,
    mcp_langgraph_agent,
)
from .database import engine, get_db


# --------------------------------------------------
# 1. ENABLE PGVECTOR AND CREATE DATABASE TABLES
# --------------------------------------------------

with engine.begin() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

models.Base.metadata.create_all(bind=engine)


# --------------------------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------------------------

TAGS_METADATA = [
    {
        "name": "Authentication",
        "description": "User registration and login.",
    },
    {
        "name": "RAG Knowledge Base",
        "description": (
            "Document ingestion, recursive text chunking, "
            "pgvector indexing, and semantic retrieval."
        ),
    },
    {
        "name": "Agentic AI Workflows",
        "description": "Dynamic multi-tool agent for knowledge search, finance calculations, and user lookup.",
    },
]

app = FastAPI(
    title="RAG Document Knowledge Base API",
    description="Document ingestion and semantic search using PostgreSQL and pgvector.",
    version="1.0.0",
    openapi_tags=TAGS_METADATA,
)


# --------------------------------------------------
# 3. USER REGISTRATION
# --------------------------------------------------

@app.post(
    "/register",
    tags=["Authentication"],
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    user: schemas.UserCreate,
    db: Session = Depends(get_db),
):
    existing_user = db.query(models.User).filter(
        models.User.email == user.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="Email already registered",
        )

    new_user = models.User(
        email=user.email,
        hashed_password=security.hash_password(user.password),
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return {
        "message": "User registered successfully",
        "email": new_user.email,
    }


# --------------------------------------------------
# 4. USER LOGIN
# --------------------------------------------------

@app.post(
    "/login",
    response_model=schemas.Token,
    tags=["Authentication"],
)
def login_user(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = db.query(models.User).filter(
        models.User.email == form_data.username
    ).first()

    if not user or not security.verify_password(
        form_data.password,
        user.hashed_password,
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = security.create_access_token(
        data={"sub": user.email}
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
    }


# --------------------------------------------------
# 5. PROTECTED: INGEST DOCUMENT INTO PGVECTOR
# --------------------------------------------------

@app.post(
    "/rag/ingest",
    response_model=schemas.IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["RAG Knowledge Base"],
    summary="Upload, chunk & embed a document into pgvector",
    description=(
        "Accepts a .txt, .md, or .pdf file, splits text into "
        "overlapping 500-character chunks via LangChain "
        "RecursiveCharacterTextSplitter, generates 384-dim "
        "embeddings, and stores vectors in PostgreSQL."
    ),
    responses={
        400: {"description": "Unsupported or empty file"},
        401: {"description": "Unauthorized access"},
    },
)
async def ingest_document_endpoint(
    file: UploadFile = File(
        ...,
        description="Knowledge base document (.txt, .md, or .pdf)",
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    chunks = await rag_service.ingest_document(
        db=db,
        file=file,
        user_id=current_user.id,
    )

    # Clear semantic cache because the knowledge base has changed.
    semantic_cache.clear_semantic_cache()

    sample_previews = [
        schemas.ChunkPreview(
            chunk_index=c.chunk_index,
            content=c.content,
            metadata_json=c.metadata_json,
        )
        for c in chunks[:3]
    ]

    return schemas.IngestResponse(
        source_filename=file.filename or "untitled.txt",
        chunks_indexed=len(chunks),
        embedding_dimension=rag_service.EMBEDDING_DIM,
        sample_chunks=sample_previews,
    )


# --------------------------------------------------
# 6. PROTECTED: SEMANTIC VECTOR SEARCH
# --------------------------------------------------

@app.post(
    "/rag/search",
    response_model=schemas.VectorSearchResponse,
    tags=["RAG Knowledge Base"],
    summary="Retrieve top-k semantically similar chunks from pgvector",
    description=(
        "Embeds the user's natural language query and executes "
        "cosine similarity search against document_chunks, "
        "with optional source_filename filtering."
    ),
    responses={
        401: {"description": "Unauthorized access"},
    },
)
def search_knowledge_base(
    payload: schemas.VectorSearchRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    matches = rag_service.search_similar_chunks(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        source_filename=payload.source_filename,
    )

    return schemas.VectorSearchResponse(
        query=payload.query,
        results=matches,
    )


# --------------------------------------------------
# 7. PROTECTED: GROUNDED RAG QUESTION & ANSWER
# --------------------------------------------------

@app.post(
    "/rag/ask",
    response_model=schemas.AskResponse,
    tags=["RAG Knowledge Base"],
    summary="Answer questions using grounded RAG generation",
    description=(
        "Retrieves relevant document chunks from pgvector, "
        "filters them by minimum similarity, and generates "
        "grounded answer using the configured LLM provider (Ollama or OpenAI). "
        "Redis semantic caching can serve previously generated answers."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        502: {"model": schemas.ErrorResponse, "description": "LLM provider request failed"},
        503: {"model": schemas.ErrorResponse, "description": "LLM provider configuration error"},
    },
)

def ask_knowledge_base(
    payload: schemas.AskRequest,
    response: Response,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    result = rag_service.answer_question(
        db=db,
        question=payload.question,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        source_filename=payload.source_filename,
        use_cache=payload.use_cache,
        user_id=current_user.id,
    )

    response.headers["X-Semantic-Cache"] = (
        "HIT" if result.get("cache_hit", False) else "MISS"
    )

    return result

# --------------------------------------------------
# 8. PROTECTED: CLEAR REDIS SEMANTIC CACHE
# --------------------------------------------------

@app.delete(
    "/rag/cache",
    tags=["RAG Knowledge Base"],
    summary="Clear Redis semantic cache",
    description="Deletes all cached RAG responses from Redis.",
)
def clear_rag_cache(
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    deleted_count = semantic_cache.clear_semantic_cache()

    return {
        "message": "Semantic cache cleared successfully",
        "deleted_keys": deleted_count,
    }

# --------------------------------------------------
# 9. PROTECTED: VIEW RAG EVALUATION LOGS
# --------------------------------------------------

@app.get(
    "/rag/evals",
    tags=["RAG Knowledge Base"],
    summary="View RAG evaluation logs and average relevance score",
)
def get_rag_evaluations(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    evaluations = (
        db.query(models.RagEvalLog)
        .filter(models.RagEvalLog.user_id == current_user.id)
        .order_by(models.RagEvalLog.created_at.desc())
        .all()
    )

    average_score = (
        db.query(func.avg(models.RagEvalLog.relevance_score))
        .filter(
            models.RagEvalLog.user_id == current_user.id,
            models.RagEvalLog.relevance_score.isnot(None),
        )
        .scalar()
    )

    return {
        "total_evaluations": len(evaluations),
        "average_relevance_score": (
            round(float(average_score), 2)
            if average_score is not None
            else None
        ),
        "evaluations": [
            schemas.RagEvalResponse.model_validate(item)
            for item in evaluations
        ],
    }

# --------------------------------------------------
# 10. PROTECTED: UPDATE HUMAN EVALUATION SCORE
# --------------------------------------------------

@app.patch(
    "/rag/evals/{eval_id}/score",
    response_model=schemas.RagEvalResponse,
    tags=["RAG Knowledge Base"],
    summary="Submit a human relevance score for an evaluation",
)
def update_rag_evaluation_score(
    eval_id: int,
    payload: schemas.EvalScoreUpdate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    evaluation = (
        db.query(models.RagEvalLog)
        .filter(
            models.RagEvalLog.id == eval_id,
            models.RagEvalLog.user_id == current_user.id,
        )
        .first()
    )

    if not evaluation:
        raise HTTPException(
            status_code=404,
            detail="Evaluation record not found",
        )

    evaluation.relevance_score = payload.relevance_score
    evaluation.reviewer_notes = payload.reviewer_notes

    db.commit()
    db.refresh(evaluation)

    return evaluation

# --------------------------------------------------
# 11. PROTECTED: PGVECTOR VS MILVUS BENCHMARK
# --------------------------------------------------

@app.post(
    "/rag/benchmark/compare",
    response_model=schemas.VectorStoreBenchmarkResult,
    tags=["RAG Knowledge Base"],
    summary="Compare pgvector and Milvus search performance",
)
def compare_vector_stores(
    payload: schemas.BenchmarkRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    import time
    import statistics
    import os

    # Measure Milvus setup and synchronization time.
    setup_start = time.perf_counter()

    milvus_client, chunks_indexed = (
        milvus_benchmark.sync_chunks_to_milvus(db)
    )

    milvus_setup_ms = (
        time.perf_counter() - setup_start
    ) * 1000

    if chunks_indexed == 0:
        raise HTTPException(
            status_code=400,
            detail="No document chunks are available for benchmarking.",
        )

    # Measure database storage footprints.
    pgvector_storage_bytes = db.execute(
        text(
            "SELECT pg_total_relation_size("
            "CAST(:table_name AS regclass))"
        ),
        {"table_name": models.DocumentChunk.__tablename__},
    ).scalar() or 0

    milvus_storage_bytes = 0

    for suffix in ("", "-wal", "-shm"):
        file_path = milvus_benchmark.MILVUS_DB_PATH + suffix
        if os.path.exists(file_path):
            milvus_storage_bytes += os.path.getsize(file_path)

    pgvector_times = []
    milvus_times = []
    comparisons = []
    agreements = 0
    filter_matches = 0

    for question in payload.questions:

        # Search pgvector.
        start = time.perf_counter()

        pg_results = rag_service.search_similar_chunks(
            db=db,
            query=question,
            top_k=payload.top_k,
            source_filename=payload.source_filename,
        )

        pg_latency = (time.perf_counter() - start) * 1000
        pgvector_times.append(pg_latency)

        # Search Milvus using the same query and filter.
        start = time.perf_counter()

        milvus_results = milvus_benchmark.search_milvus(
            client=milvus_client,
            query=question,
            top_k=payload.top_k,
            source_filename=payload.source_filename,
        )

        milvus_latency = (time.perf_counter() - start) * 1000
        milvus_times.append(milvus_latency)

        # Compare top-1 chunk IDs.
        pg_top_id = pg_results[0]["id"] if pg_results else None
        milvus_top_id = (
            milvus_results[0]["id"] if milvus_results else None
        )

        agreement = pg_top_id == milvus_top_id

        if agreement:
            agreements += 1

        # Verify metadata filtering in both databases.
        if payload.source_filename:
            pg_filtered = all(
                item["source_filename"] == payload.source_filename
                for item in pg_results
            )

            milvus_filtered = all(
                item["source_filename"] == payload.source_filename
                for item in milvus_results
            )

            if pg_filtered and milvus_filtered:
                filter_matches += 1

        comparisons.append({
            "question": question,
            "pgvector_top1_id": pg_top_id,
            "milvus_top1_id": milvus_top_id,
            "top1_agreement": agreement,
            "pgvector_latency_ms": round(pg_latency, 2),
            "milvus_latency_ms": round(milvus_latency, 2),
        })

    # Calculate P95 latency.
    def calculate_p95(values):
        if len(values) < 2:
            return round(values[0], 2)

        return round(
            statistics.quantiles(values, n=100)[94],
            2,
        )

    query_count = len(payload.questions)

    return {
        "queries_tested": query_count,
        "chunks_indexed": chunks_indexed,
        "milvus_setup_latency_ms": round(milvus_setup_ms, 2),
        "pgvector_storage_bytes": int(pgvector_storage_bytes),
        "milvus_storage_bytes": int(milvus_storage_bytes),
        "pgvector_avg_latency_ms": round(
            statistics.mean(pgvector_times), 2
        ),
        "milvus_avg_latency_ms": round(
            statistics.mean(milvus_times), 2
        ),
        "pgvector_p95_latency_ms": calculate_p95(pgvector_times),
        "milvus_p95_latency_ms": calculate_p95(milvus_times),
        "top1_agreement_rate": round(
            agreements / query_count, 2
        ),
        "metadata_filter_tested": payload.source_filename is not None,
        "metadata_filter_parity": (
            filter_matches == query_count
            if payload.source_filename
            else None
        ),
        "sample_comparison": comparisons,
    }

# --------------------------------------------------
# 12. PROTECTED: AGENTIC AI MULTI-TOOL CHAT
# --------------------------------------------------

@app.post(
    "/agent/tools-chat",
    response_model=schemas.MultiToolResponse,
    tags=["Agentic AI Workflows"],
    summary="Run the dynamic multi-tool AI agent",
    description="Dynamically selects and executes the available agent tools.",
    responses={
        401: {"description": "Unauthorized access"},
    },
)
def run_multi_tool_agent(
    payload: schemas.MultiToolRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return agentic_tools.execute_multi_tool_query(
        db=db,
        query=payload.query,
        user_id=current_user.id,
    )


# --------------------------------------------------
# 13. LAB 17: REDIS-BACKED AGENT MEMORY
# --------------------------------------------------

@app.post(
    "/agent/memory-chat",
    response_model=schemas.AgentMemoryResponse,
    tags=["Agentic AI Workflows"],
    summary="Run multi-tool agent with Redis short-term memory",
)
def run_agent_memory_chat(
    payload: schemas.AgentMemoryRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return agent_memory.run_agent_with_redis_memory(
        db=db,
        user_id=current_user.id,
        session_id=payload.session_id,
        query=payload.query,
        max_history_turns=payload.max_history_turns,
    )


@app.get(
    "/agent/memory/{session_id}",
    response_model=schemas.RedisMemoryInspectResponse,
    tags=["Agentic AI Workflows"],
    summary="Inspect Redis agent memory",
)
def inspect_agent_memory(
    session_id: str,
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return agent_memory.inspect_short_term_memory(
        user_id=current_user.id,
        session_id=session_id,
    )


@app.delete(
    "/agent/memory/{session_id}",
    tags=["Agentic AI Workflows"],
    summary="Clear Redis agent memory",
)
def clear_agent_memory(
    session_id: str,
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    deleted = agent_memory.clear_short_term_memory(
        user_id=current_user.id,
        session_id=session_id,
    )

    return {
        "session_id": session_id,
        "deleted": deleted,
        "message": "Memory cleared." if deleted else "No memory found.",
    }

# --------------------------------------------------
# 14. LAB 18: LANGGRAPH AGENT WORKFLOW
# --------------------------------------------------

@app.post(
    "/agent/graph",
    response_model=schemas.GraphChatResponse,
    tags=["Agentic AI Workflows"],
    summary="Run the LangGraph agent workflow",
    description=(
        "Classifies user intent and conditionally routes "
        "requests through RAG retrieval, tool execution, "
        "and final response nodes. Uses Redis short-term memory."
    ),
)
def run_langgraph_chat(
    payload: schemas.GraphChatRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return langgraph_agent.run_langgraph_assistant(
        db=db,
        user_id=current_user.id,
        session_id=payload.session_id,
        query=payload.query,
    )


@app.post(
    "/agent/mcp-graph",
    response_model=schemas.GraphChatResponse,
    tags=["Agentic AI Workflows"],
    summary="Run the MCP-powered LangGraph agent",
    description="Uses dynamically discovered MCP tools with Redis memory and agent decision observability.",
)
async def run_mcp_langgraph_chat(
    payload: schemas.GraphChatRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return await mcp_langgraph_agent.run_mcp_langgraph_assistant(
        db=db,
        user_id=current_user.id,
        session_id=payload.session_id,
        query=payload.query,
    )

@app.get(
    "/agent/graph/diagram",
    tags=["Agentic AI Workflows"],
    summary="View the LangGraph workflow diagram",
)
def get_langgraph_diagram(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    graph = langgraph_agent.build_assistant_graph(
        db=db,
        user_id=current_user.id,
    )

    return {
        "diagram": graph.get_graph().draw_mermaid()
    }
@app.get(
    "/agent/traces",
    response_model=List[schemas.AgentDecisionLogResponse],
    tags=["Agent Observability"],
    summary="Retrieve agent decision traces",
)
def get_agent_traces(
    session_id: Optional[str] = None,
    tool_name: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    query = db.query(models.AgentDecisionLog).filter(
        models.AgentDecisionLog.user_id == current_user.id
    )

    if session_id:
        query = query.filter(
            models.AgentDecisionLog.session_id == session_id
        )

    if tool_name:
        query = query.filter(
            models.AgentDecisionLog.tool_name == tool_name
        )

    return (
        query.order_by(models.AgentDecisionLog.created_at.desc())
        .offset(skip)
        .limit(min(limit, 500))
        .all()
    )


@app.get(
    "/agent/traces/summary",
    response_model=schemas.AgentObservabilitySummary,
    tags=["Agent Observability"],
    summary="Get agent observability summary",
)
def get_agent_traces_summary(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    records = db.query(models.AgentDecisionLog).filter(
        models.AgentDecisionLog.user_id == current_user.id
    ).all()

    run_latencies = {}
    tool_call_counts = {}

    for record in records:
        run_latencies[record.run_id] = record.latency_ms

        if record.tool_name != "direct_response_no_tool":
            tool_call_counts[record.tool_name] = (
                tool_call_counts.get(record.tool_name, 0) + 1
            )

    average_latency = (
        sum(run_latencies.values()) / len(run_latencies)
        if run_latencies else 0.0
    )

    return {
        "total_agent_runs": len(run_latencies),
        "tool_call_counts": tool_call_counts,
        "average_run_latency_ms": round(average_latency, 2),
    }






# --------------------------------------------------
# LAB 24 - UNIFIED CAPSTONE CHAT ENDPOINTS
# --------------------------------------------------

from . import capstone_chat


@app.post(
    "/chat",
    response_model=schemas.CapstoneChatResponse,
    tags=["Capstone Chat"],
    summary="Unified authenticated AI chat",
)
async def unified_chat(
    request: schemas.CapstoneChatRequest,
    token: str = Depends(security.oauth2_scheme),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    return await capstone_chat.run_capstone_chat(
        db=db,
        user_id=current_user.id,
        session_id=request.session_id,
        message=request.message,
        bearer_token=token,
        use_semantic_cache=request.use_semantic_cache,
    )


@app.get(
    "/chat/history",
    response_model=List[schemas.ChatTurnLogResponse],
    tags=["Capstone Chat"],
    summary="Retrieve authenticated user's chat history",
)
def get_capstone_chat_history(
    session_id: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    query = db.query(models.ChatTurnLog).filter(
        models.ChatTurnLog.user_id == current_user.id
    )

    if session_id:
        query = query.filter(
            models.ChatTurnLog.session_id == session_id
        )

    return (
        query.order_by(models.ChatTurnLog.created_at.desc())
        .offset(max(skip, 0))
        .limit(min(max(limit, 1), 200))
        .all()
    )
