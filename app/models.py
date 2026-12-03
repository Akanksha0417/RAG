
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
    func
)
from pgvector.sqlalchemy import Vector

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )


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
    created_at = Column(DateTime(timezone=True), server_default=func.now())
