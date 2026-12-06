
from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    JSON,
    Float,
    Boolean,
    func,
)
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

from app.database import Base


# --------------------------------------------------
# USER MODEL
# --------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


# --------------------------------------------------
# DOCUMENT CHUNK MODEL
# --------------------------------------------------

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)

    source_filename = Column(String, index=True, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    metadata_json = Column(JSON, nullable=True)

    uploaded_by = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False
    )

    embedding = Column(Vector(384), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


# --------------------------------------------------
# RAG EVALUATION LOG MODEL
# --------------------------------------------------

class RagEvalLog(Base):
    __tablename__ = "rag_eval_logs"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    question = Column(Text, nullable=False)
    retrieved_chunks_json = Column(JSON, nullable=False)
    generated_answer = Column(Text, nullable=False)

    retrieval_latency_ms = Column(Float, nullable=False)
    total_latency_ms = Column(Float, nullable=False)

    relevance_score = Column(Integer, nullable=True)
    reviewer_notes = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


# --------------------------------------------------
# LAB 19 - AGENT OBSERVABILITY DECISION LOG
# --------------------------------------------------

class AgentDecisionLog(Base):
    __tablename__ = "agent_decision_logs"

    id = Column(Integer, primary_key=True, index=True)

    run_id = Column(String, nullable=False, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    session_id = Column(String, nullable=False, index=True)
    step_order = Column(Integer, nullable=False)
    intent_category = Column(String, nullable=False)
    tool_name = Column(String, nullable=False, index=True)
    tool_input_json = Column(JSON, nullable=False)
    tool_output = Column(Text, nullable=False)
    execution_path = Column(JSON, nullable=False)
    latency_ms = Column(Float, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


# --------------------------------------------------
# LAB 24 - CAPSTONE CHAT TURN LOG
# --------------------------------------------------

class ChatTurnLog(Base):
    __tablename__ = "chat_turn_logs"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    session_id = Column(String, nullable=False, index=True)
    user_query = Column(Text, nullable=False)
    intent_category = Column(String, nullable=True)
    tool_calls_json = Column(JSON, nullable=True)
    retrieved_chunks_json = Column(JSON, nullable=True)
    assistant_response = Column(Text, nullable=False)
    cache_hit = Column(Boolean, default=False, nullable=False)
    latency_ms = Column(Float, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


# --------------------------------------------------
# LAB 12 - GENERATIVE AI TOKEN TELEMETRY
# --------------------------------------------------

class GenAITokenLog(Base):
    __tablename__ = "genai_token_logs"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    endpoint = Column(String, nullable=False, index=True)
    model_name = Column(String, nullable=False)
    extraction_type = Column(String, nullable=True)
    prompt_tokens = Column(Integer, nullable=False, default=0)
    completion_tokens = Column(Integer, nullable=False, default=0)
    total_tokens = Column(Integer, nullable=False, default=0)
    latency_ms = Column(Float, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )


# --------------------------------------------------
# LAB 14 - STATEFUL MULTI-TURN CHAT SESSION
# --------------------------------------------------

class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    title = Column(
        String(200),
        nullable=False,
        default="New AI Conversation"
    )

    system_prompt = Column(
        Text,
        nullable=False,
        default=(
            "You are a helpful AI engineering assistant. "
            "Maintain context across conversation turns."
        )
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False
    )

    messages = relationship(
        "ChatMessage",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.id.asc()"
    )


# --------------------------------------------------
# LAB 14 - CHAT MESSAGE
# --------------------------------------------------

class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)

    session_id = Column(
        Integer,
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    session = relationship(
        "ChatSession",
        back_populates="messages"
    )
