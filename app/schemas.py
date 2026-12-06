
from typing import List, Dict, Any, Optional, Literal
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, ConfigDict


# --------------------------------------------------
# AUTHENTICATION SCHEMAS
# --------------------------------------------------

class UserCreate(BaseModel):
    email: EmailStr
    password: str


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# --------------------------------------------------
# RAG INGESTION SCHEMAS
# --------------------------------------------------

class ChunkPreview(BaseModel):
    chunk_index: int = Field(..., examples=[0])
    content: str = Field(
        ...,
        examples=[
            "FastAPI is a modern, high-performance web framework for building APIs..."
        ]
    )
    metadata_json: Dict[str, Any] = Field(
        ...,
        examples=[{"source": "ai_handbook.md", "chunk_index": 0}]
    )


class IngestResponse(BaseModel):
    source_filename: str = Field(..., examples=["ai_handbook.md"])
    chunks_indexed: int = Field(
        ...,
        description="Total number of vector chunks persisted in pgvector",
        examples=[12]
    )
    embedding_dimension: int = Field(default=384, examples=[384])
    sample_chunks: List[ChunkPreview]


# --------------------------------------------------
# RAG VECTOR SEARCH SCHEMAS
# --------------------------------------------------

class VectorSearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description="Natural language search query",
        examples=["How does OAuth2 token expiration work?"]
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of top matching chunks to retrieve",
        examples=[3]
    )
    source_filename: Optional[str] = Field(
        None,
        description="Optional metadata filter by exact document filename",
        examples=["ai_handbook.md"]
    )


class RetrievedChunk(BaseModel):
    id: int
    source_filename: str
    chunk_index: int
    content: str
    metadata_json: Dict[str, Any]
    similarity_score: float = Field(
        ...,
        description="Cosine similarity score (0.0 to 1.0, higher is more relevant)",
        examples=[0.8642]
    )


class VectorSearchResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        description="Natural language question to answer using ingested documents",
        examples=[
            "What is our engineering policy on API authentication and token expiration?"
        ],
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of context chunks to retrieve from pgvector",
        examples=[3],
    )
    min_similarity: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold required to include a chunk",
        examples=[0.30],
    )
    source_filename: Optional[str] = Field(
        None,
        description="Optional filter to restrict answering to a specific uploaded document",
        examples=["engineering_policy.md"],
    )
    use_cache: bool = Field(
        default=True,
        description="Whether to use Redis semantic caching",
    )


class AskResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str
    answer: str = Field(
        ...,
        description="LLM-generated answer grounded strictly in retrieved context",
    )
    citations: List[RetrievedChunk] = Field(
        ...,
        description="Exact document chunks used to synthesize the answer",
    )
    model_used: str = Field(..., examples=["llama3.2:1b"])
    latency_ms: float = Field(
        ...,
        description="End-to-end retrieval and generation latency in milliseconds",
        examples=[642.5],
    )
    cache_hit: bool = Field(
        default=False,
        description="Whether the response was served from semantic cache",
    )
    cache_similarity: Optional[float] = Field(
        default=None,
        description="Similarity score of the matched cached question",
    )


class ErrorResponse(BaseModel):
    detail: str


# --------------------------------------------------
# LAB 11 - RAG EVALUATION SCHEMAS
# --------------------------------------------------

class EvalScoreUpdate(BaseModel):
    relevance_score: int = Field(
        ...,
        ge=1,
        le=5,
        description="Human relevance score from 1 to 5"
    )
    reviewer_notes: Optional[str] = None


class RagEvalResponse(BaseModel):
    id: int
    user_id: int
    question: str
    retrieved_chunks_json: List[Dict[str, Any]]
    generated_answer: str
    retrieval_latency_ms: float
    total_latency_ms: float
    relevance_score: Optional[int] = None
    reviewer_notes: Optional[str] = None
    created_at: Optional[Any] = None

    model_config = ConfigDict(from_attributes=True)


class VectorStoreBenchmarkResult(BaseModel):
    queries_tested: int
    chunks_indexed: int
    milvus_setup_latency_ms: float
    pgvector_storage_bytes: int
    milvus_storage_bytes: int
    pgvector_avg_latency_ms: float
    milvus_avg_latency_ms: float
    pgvector_p95_latency_ms: float
    milvus_p95_latency_ms: float
    top1_agreement_rate: float
    metadata_filter_tested: bool
    metadata_filter_parity: Optional[bool] = None
    sample_comparison: List[Dict[str, Any]]


class BenchmarkRequest(BaseModel):
    questions: List[str] = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    source_filename: Optional[str] = None


# --------------------------------------------------
# LAB 12 - GENERATIVE AI STRUCTURED EXTRACTION
# --------------------------------------------------

class SupportTicketExtraction(BaseModel):
    customer_name: Optional[str] = Field(
        None,
        description="Customer or reporter name if mentioned"
    )
    category: Literal[
        "billing",
        "authentication",
        "bug_report",
        "feature_request",
        "general"
    ]
    priority: Literal["low", "medium", "high", "critical"]
    sentiment: Literal[
        "positive",
        "neutral",
        "frustrated",
        "angry"
    ]
    summary: str
    action_items: List[str]


class CandidateProfileExtraction(BaseModel):
    full_name: str
    total_years_experience: float = Field(ge=0)
    primary_skills: List[str]
    highest_education: Optional[str] = None
    recommended_track: Literal[
        "data_engineering",
        "cognitive_ai",
        "backend_platform",
        "general"
    ]


class TokenUsageTelemetry(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_used: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class ExtractionRequest(BaseModel):
    raw_text: str = Field(..., min_length=15)
    extraction_type: Literal[
        "support_ticket",
        "candidate_profile"
    ] = "support_ticket"
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=64, le=2048)


class ExtractionResponse(BaseModel):
    extraction_type: str
    extracted_data: Dict[str, Any]
    telemetry: TokenUsageTelemetry


# --------------------------------------------------
# LAB 13 - REAL-TIME SSE TOKEN STREAMING
# --------------------------------------------------

class StreamChatRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=3,
        description="User prompt to stream a real-time response for",
        examples=[
            "Explain how FastAPI async generators enable SSE."
        ],
    )
    system_prompt: str = Field(
        default=(
            "You are a helpful senior AI engineering mentor. "
            "Provide clear, concise technical explanations."
        ),
        description="Optional system persona instruction",
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for response generation",
        examples=[0.3],
    )


# --------------------------------------------------
# LAB 14 - STATEFUL MULTI-TURN CHAT MEMORY
# --------------------------------------------------

class ChatSessionCreate(BaseModel):
    title: str = Field(
        default="Architecture Brainstorm",
        max_length=200,
        examples=["FastAPI & RAG Architecture Review"]
    )
    system_prompt: Optional[str] = Field(
        None,
        description="Optional custom system prompt for this conversation session"
    )


class ChatMessageItem(BaseModel):
    id: int
    role: str
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatSessionResponse(BaseModel):
    id: int
    title: str
    system_prompt: str
    created_at: datetime
    messages: List[ChatMessageItem] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class ChatTurnRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        description="User message to send in this conversation"
    )
    max_history_messages: int = Field(
        default=10,
        ge=0,
        le=30,
        description="Maximum number of previous messages to include",
        examples=[10]
    )


class ChatTurnResponse(BaseModel):
    session_id: int
    user_message: str
    ai_reply: str
    history_messages_used: int
    telemetry: TokenUsageTelemetry


# --------------------------------------------------
# LAB 15 - LLM FUNCTION & TOOL CALLING AGENT
# --------------------------------------------------

class AgentRequest(BaseModel):
    task: str = Field(
        ...,
        min_length=5,
        description=(
            "Complex task or question that may require querying "
            "the knowledge base, user directory, or telemetry"
        ),
        examples=[
            "Search our engineering policy for token expiration rules and list all active users with role ai_engineer."
        ],
    )
    max_iterations: int = Field(
        default=4,
        ge=1,
        le=6,
        description="Safety ceiling on LLM tool-calling reasoning rounds",
        examples=[4],
    )


class ToolCallTrace(BaseModel):
    tool_name: str = Field(
        ...,
        examples=["search_knowledge_base"]
    )
    arguments: Dict[str, Any] = Field(
        ...,
        examples=[{"query": "JWT token expiration policy"}]
    )
    output_preview: str = Field(
        ...,
        examples=["Found 2 matching chunks from engineering_policy.md..."]
    )


class AgentResponse(BaseModel):
    task: str
    final_answer: str
    tool_calls_executed: List[ToolCallTrace]
    iterations_used: int
    telemetry: TokenUsageTelemetry


# --------------------------------------------------
# LAB 16 - AGENTIC AI MULTI-TOOL AGENT SCHEMAS
# --------------------------------------------------

class MultiToolRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=4,
        description="Natural language query for the multi-tool agent",
        examples=[
            "Calculate the ROI for an investment and look up a user"
        ]
    )


class InvokedToolRecord(BaseModel):
    tool_name: str = Field(
        ...,
        examples=["postgres_user_lookup"]
    )
    arguments: Dict[str, Any] = Field(
        ...,
        examples=[{"email": "user@example.com"}]
    )
    output: str = Field(
        ...,
        examples=["User lookup completed."]
    )


class MultiToolResponse(BaseModel):
    query: str
    final_answer: str
    selected_tools: List[InvokedToolRecord]
    latency_ms: float


# --------------------------------------------------
# LAB 17 - REDIS AGENT MEMORY SCHEMAS
# --------------------------------------------------

class AgentMemoryRequest(BaseModel):
    session_id: str = Field(
        default="sprint-planning-01",
        min_length=2,
        max_length=64,
        description="Client-defined session identifier for grouping short-term conversation turns",
        examples=["sprint-planning-01"],
    )
    query: str = Field(
        ...,
        min_length=2,
        description="Current user message or follow-up instruction",
        examples=["Now multiply that headcount by $1,800 to get our quarterly training budget."],
    )
    max_history_turns: int = Field(
        default=10,
        ge=0,
        le=20,
        description="Maximum number of prior messages injected into the prompt template",
        examples=[10],
    )


class AgentMemoryResponse(BaseModel):
    session_id: str
    query: str
    final_answer: str
    selected_tools: List[InvokedToolRecord]
    history_turns_injected: int
    latency_ms: float


class RedisMemoryInspectResponse(BaseModel):
    session_id: str
    ttl_seconds: int
    message_count: int
    messages: List[Dict[str, Any]]


# --------------------------------------------------
# LAB 18 - LANGGRAPH WORKFLOW SCHEMAS
# --------------------------------------------------

class GraphChatRequest(BaseModel):
    session_id: str = Field(
        default="langgraph-demo-01",
        min_length=2,
        max_length=64,
        examples=["langgraph-demo-01"],
    )
    query: str = Field(
        ...,
        min_length=3,
        description="User request routed through the LangGraph StateGraph workflow",
        examples=[
            "Based on our uploaded policy, what is the token TTL, and how many active developers do we have?"
        ],
    )


class GraphChatResponse(BaseModel):
    session_id: str
    query: str
    intent_category: str = Field(
        ...,
        examples=["knowledge_rag"],
    )
    execution_path: List[str] = Field(
        ...,
        description="Ordered trace of LangGraph nodes visited during execution",
        examples=[
            ["understand", "rag_retrieval", "agent_reason", "tools", "agent_reason", "final_respond"]
        ],
    )
    final_answer: str
    selected_tools: List[InvokedToolRecord]
    latency_ms: float


# --------------------------------------------------
# LAB 19 - AGENT OBSERVABILITY SCHEMAS
# --------------------------------------------------

class AgentDecisionLogResponse(BaseModel):
    id: int
    run_id: str
    user_id: int
    session_id: str
    step_order: int
    intent_category: str
    tool_name: str
    tool_input_json: Dict[str, Any]
    tool_output: str
    execution_path: List[str]
    latency_ms: float
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class AgentObservabilitySummary(BaseModel):
    total_agent_runs: int
    tool_call_counts: Dict[str, int]
    average_run_latency_ms: float


# --------------------------------------------------
# LAB 24 - CAPSTONE CHATBOT SCHEMAS
# --------------------------------------------------

class CapstoneChatRequest(BaseModel):
    session_id: str = Field(
        default="graduation-demo-session",
        min_length=2,
        max_length=64,
    )
    message: str = Field(..., min_length=2)
    use_semantic_cache: bool = False


class CapstoneChatResponse(BaseModel):
    session_id: str
    message: str
    reply: str
    intent_category: str
    execution_path: List[str]
    tools_used: List[InvokedToolRecord]
    retrieved_chunks: List[Dict[str, Any]]
    cache_hit: bool = False
    latency_ms: float


class ChatTurnLogResponse(BaseModel):
    id: int
    user_id: int
    session_id: str
    user_query: str
    intent_category: Optional[str] = None
    tool_calls_json: Optional[List[Dict[str, Any]]] = None
    retrieved_chunks_json: Optional[List[Dict[str, Any]]] = None
    assistant_response: str
    cache_hit: bool
    latency_ms: float
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)
