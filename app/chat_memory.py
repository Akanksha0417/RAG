
import json
import time

from fastapi import HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from sqlalchemy.orm import Session

from app import genai_service, models
from app.semantic_cache import redis_client


SESSION_CACHE_TTL = 1800


def _session_cache_key(session_id):
    return f"chat:session:{session_id}"


def get_user_session_or_404(db, session_id, user_id):
    session = (
        db.query(models.ChatSession)
        .filter(
            models.ChatSession.id == session_id,
            models.ChatSession.user_id == user_id,
        )
        .first()
    )

    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found")

    return session


def _load_recent_history(db, session_id, limit):
    if limit <= 0:
        return []

    key = _session_cache_key(session_id)

    try:
        cached = redis_client.get(key)

        if cached:
            items = json.loads(cached)
            return items[-limit:]

    except Exception:
        pass

    rows = (
        db.query(models.ChatMessage)
        .filter(models.ChatMessage.session_id == session_id)
        .order_by(models.ChatMessage.id.desc())
        .limit(limit)
        .all()
    )

    ordered = [
        {"role": row.role, "content": row.content}
        for row in reversed(rows)
    ]

    try:
        redis_client.setex(
            key,
            SESSION_CACHE_TTL,
            json.dumps(ordered),
        )
    except Exception:
        pass

    return ordered


def send_chat_turn(
    db: Session,
    session,
    user_id,
    user_message,
    max_history_messages=10,
):
    start_time = time.perf_counter()

    prior_items = _load_recent_history(
        db,
        session.id,
        max_history_messages,
    )

    lc_history = [
        HumanMessage(content=item["content"])
        if item["role"] == "human"
        else AIMessage(content=item["content"])
        for item in prior_items
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", session.system_prompt),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    llm = genai_service._build_chat_model(
        temperature=0.3,
        max_tokens=1024,
    )

    chain = prompt | llm

    try:
        ai_msg = chain.invoke({
            "history": lc_history,
            "input": user_message,
        })

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM chat turn failed: {exc}",
        )

    ai_text = (
        ai_msg.content
        if hasattr(ai_msg, "content")
        else str(ai_msg)
    )

    elapsed_ms = round(
        (time.perf_counter() - start_time) * 1000,
        2,
    )

    usage = getattr(ai_msg, "usage_metadata", None) or {}

    prompt_tokens = int(usage.get("input_tokens", 0))
    completion_tokens = int(usage.get("output_tokens", 0))
    total_tokens = int(
        usage.get("total_tokens", prompt_tokens + completion_tokens)
    )

    human_row = models.ChatMessage(
        session_id=session.id,
        role="human",
        content=user_message,
    )

    ai_row = models.ChatMessage(
        session_id=session.id,
        role="ai",
        content=ai_text,
    )

    token_log = models.GenAITokenLog(
        user_id=user_id,
        endpoint="/genai/sessions/messages",
        model_name=genai_service.LLM_MODEL_NAME,
        extraction_type="multi_turn_chat",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=elapsed_ms,
    )

    try:
        db.add_all([human_row, ai_row, token_log])
        db.commit()

    except Exception:
        db.rollback()
        raise

    try:
        redis_client.delete(_session_cache_key(session.id))
    except Exception:
        pass

    return {
        "session_id": session.id,
        "user_message": user_message,
        "ai_reply": ai_text,
        "history_messages_used": len(prior_items),
        "telemetry": {
            "model_used": genai_service.LLM_MODEL_NAME,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": elapsed_ms,
        },
    }
