import logging
import time

from sqlalchemy.orm import Session

from . import agent_memory, models, rag_service, semantic_cache
from .mcp_langgraph_agent import run_mcp_langgraph_assistant
from .schemas import CapstoneChatResponse, InvokedToolRecord

logger = logging.getLogger(__name__)


def _is_knowledge_query(message: str) -> bool:
    """Limit semantic caching to likely document/knowledge questions."""
    text = message.lower()
    indicators = (
        "policy",
        "document",
        "knowledge base",
        "uploaded",
        "according to",
        "in the file",
        "in the document",
        "what does",
        "summarize",
        "explain the document",
    )
    return any(term in text for term in indicators)


def _retrieve_user_chunks(db: Session, user_id: int, message: str):
    """Retrieve citations only from the authenticated user's documents."""
    query_vector = rag_service.embeddings_model.embed_query(message)

    distance_expr = models.DocumentChunk.embedding.cosine_distance(
        query_vector
    )

    rows = (
        db.query(
            models.DocumentChunk,
            distance_expr.label("distance"),
        )
        .filter(models.DocumentChunk.uploaded_by == user_id)
        .order_by(distance_expr.asc())
        .limit(3)
        .all()
    )

    return [
        {
            "source_filename": chunk.source_filename,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "similarity": round(max(0.0, 1.0 - float(distance)), 4),
        }
        for chunk, distance in rows
    ]


async def run_capstone_chat(
    db: Session,
    user_id: int,
    session_id: str,
    message: str,
    bearer_token: str,
    use_semantic_cache: bool = False,
) -> CapstoneChatResponse:
    start_time = time.perf_counter()
    source_scope = f"user:{user_id}"

    cache_enabled = use_semantic_cache and _is_knowledge_query(message)
    query_vector = None

    if cache_enabled:
        try:
            query_vector = rag_service.embeddings_model.embed_query(message)
            cached, similarity = semantic_cache.get_cached_response(
                question=message,
                embedding=query_vector,
                source_scope=source_scope,
            )

            if cached is not None:
                reply = cached["reply"]
                intent = cached["intent_category"]
                execution_path = ["semantic_cache"]
                tools_used = [
                    InvokedToolRecord(**item)
                    for item in cached.get("tools_used", [])
                ]
                retrieved_chunks = cached.get("retrieved_chunks", [])

                agent_memory.append_short_term_memory(
                    user_id=user_id,
                    session_id=session_id,
                    human_text=message,
                    ai_text=reply,
                )

                cache_hit = True
                latency_ms = round(
                    (time.perf_counter() - start_time) * 1000, 2
                )

                log = models.ChatTurnLog(
                    user_id=user_id,
                    session_id=session_id,
                    user_query=message,
                    intent_category=intent,
                    tool_calls_json=[
                        item.model_dump() for item in tools_used
                    ],
                    retrieved_chunks_json=retrieved_chunks,
                    assistant_response=reply,
                    cache_hit=True,
                    latency_ms=latency_ms,
                )
                db.add(log)
                db.commit()

                return CapstoneChatResponse(
                    session_id=session_id,
                    message=message,
                    reply=reply,
                    intent_category=intent,
                    execution_path=execution_path,
                    tools_used=tools_used,
                    retrieved_chunks=retrieved_chunks,
                    cache_hit=True,
                    latency_ms=latency_ms,
                )

        except Exception:
            logger.exception("Semantic cache lookup failed; continuing.")

    result = await run_mcp_langgraph_assistant(
        db=db,
        user_id=user_id,
        session_id=session_id,
        query=message,
        bearer_token=bearer_token,
    )

    intent = result["intent_category"]
    reply = result["final_answer"]

    tools_used = [
        InvokedToolRecord(**item)
        for item in result.get("selected_tools", [])
    ]

    retrieved_chunks = []
    if intent == "knowledge_rag":
        try:
            retrieved_chunks = _retrieve_user_chunks(
                db=db,
                user_id=user_id,
                message=message,
            )
        except Exception:
            logger.exception("Could not retrieve citation metadata.")

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    log = models.ChatTurnLog(
        user_id=user_id,
        session_id=session_id,
        user_query=message,
        intent_category=intent,
        tool_calls_json=[
            item.model_dump() for item in tools_used
        ],
        retrieved_chunks_json=retrieved_chunks,
        assistant_response=reply,
        cache_hit=False,
        latency_ms=latency_ms,
    )

    try:
        db.add(log)
        db.commit()
    except Exception:
        db.rollback()
        raise

    if cache_enabled and intent == "knowledge_rag" and query_vector is not None:
        try:
            semantic_cache.store_cached_response(
                question=message,
                embedding=query_vector,
                response={
                    "reply": reply,
                    "intent_category": intent,
                    "tools_used": [
                        item.model_dump() for item in tools_used
                    ],
                    "retrieved_chunks": retrieved_chunks,
                },
                source_scope=source_scope,
            )
        except Exception:
            logger.exception("Could not store semantic cache response.")

    return CapstoneChatResponse(
        session_id=session_id,
        message=message,
        reply=reply,
        intent_category=intent,
        execution_path=result["execution_path"],
        tools_used=tools_used,
        retrieved_chunks=retrieved_chunks,
        cache_hit=False,
        latency_ms=latency_ms,
    )
