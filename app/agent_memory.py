
import json
import time
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import HTTPException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from sqlalchemy.orm import Session

from . import agentic_tools, semantic_cache, rag_service


logger = logging.getLogger(__name__)

AGENT_MEMORY_TTL_SECONDS = 1800  # 30 minutes


def _memory_key(user_id: int, session_id: str) -> str:
    return f"agent:memory:{user_id}:{session_id}"


def load_short_term_memory(
    user_id: int,
    session_id: str,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    if limit <= 0:
        return []

    key = _memory_key(user_id, session_id)

    try:
        raw_items = semantic_cache.redis_client.lrange(
            key, -limit, -1
        )
        return [json.loads(item) for item in raw_items]
    except Exception:
        return []


def append_short_term_memory(
    user_id: int,
    session_id: str,
    human_text: str,
    ai_text: str,
    max_store_items: int = 20,
) -> None:
    key = _memory_key(user_id, session_id)
    now_iso = datetime.now(timezone.utc).isoformat()

    human_entry = json.dumps({
        "role": "human",
        "content": human_text,
        "timestamp": now_iso,
    })

    ai_entry = json.dumps({
        "role": "ai",
        "content": ai_text,
        "timestamp": now_iso,
    })

    try:
        pipe = semantic_cache.redis_client.pipeline()
        pipe.rpush(key, human_entry, ai_entry)
        pipe.ltrim(key, -max_store_items, -1)
        pipe.expire(key, AGENT_MEMORY_TTL_SECONDS)
        pipe.execute()
    except Exception:
        logger.exception("Failed to persist agent short-term memory")


def inspect_short_term_memory(
    user_id: int,
    session_id: str,
) -> Dict[str, Any]:
    key = _memory_key(user_id, session_id)

    try:
        raw_items = semantic_cache.redis_client.lrange(
            key, 0, -1
        )
        ttl = semantic_cache.redis_client.ttl(key)
        messages = [json.loads(item) for item in raw_items]

        return {
            "session_id": session_id,
            "ttl_seconds": max(ttl, 0),
            "message_count": len(messages),
            "messages": messages,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Redis memory unavailable: {exc}",
        )


def clear_short_term_memory(
    user_id: int,
    session_id: str,
) -> bool:
    key = _memory_key(user_id, session_id)

    try:
        return bool(semantic_cache.redis_client.delete(key))
    except Exception:
        return False


def run_agent_with_redis_memory(
    db: Session,
    user_id: int,
    session_id: str,
    query: str,
    max_history_turns: int = 10,
) -> Dict[str, Any]:

    start_time = time.perf_counter()

    # 1. Load recent conversation turns from Redis
    stored_turns = load_short_term_memory(
        user_id,
        session_id,
        limit=max_history_turns,
    )

    history_messages = [
        HumanMessage(content=t["content"])
        if t["role"] == "human"
        else AIMessage(content=t["content"])
        for t in stored_turns
    ]

    # 2. Inject history into ChatPromptTemplate
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an enterprise multi-tool assistant with short-term "
            "session memory. Use prior conversation turns to resolve "
            "references such as 'them', 'that count', and 'previous policy'. "
            "Call general_knowledge_search, finance_calculator, and "
            "postgres_user_lookup as needed. Use previous tool results "
            "when answering follow-up questions. "
            "For finance_calculator, provide only valid numeric values "
            "for numeric arguments. Use null for unused optional arguments.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    tools = agentic_tools.build_agentic_toolset(
        db=db,
        user_id=user_id,
    )

    tool_registry = {t.name: t for t in tools}

    llm = rag_service._get_llm()
    llm_with_tools = llm.bind_tools(tools)

    messages = prompt_template.format_messages(
        chat_history=history_messages,
        input=query,
    )

    invoked_records: List[Dict[str, Any]] = []

    for _ in range(5):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        if not getattr(ai_msg, "tool_calls", None):
            final_answer = (
                ai_msg.content
                if isinstance(ai_msg.content, str)
                else str(ai_msg.content)
            ).strip()

            # 3. Persist this turn in Redis
            append_short_term_memory(
                user_id,
                session_id,
                query,
                final_answer,
            )

            elapsed_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            return {
                "session_id": session_id,
                "query": query,
                "final_answer": final_answer,
                "selected_tools": invoked_records,
                "history_turns_injected": len(history_messages),
                "latency_ms": elapsed_ms,
            }

        # 4. Execute selected tools
        for tc in ai_msg.tool_calls:
            name = tc["name"]
            args = tc.get("args", {})

            # Normalize null-like string arguments
            if isinstance(args, dict):
                args = {
                    key: (
                        None
                        if isinstance(value, str)
                        and value.strip().lower()
                        in ("none", "null", "")
                        else value
                    )
                    for key, value in args.items()
                }

            fn = tool_registry.get(name)

            try:
                output = (
                    str(fn.invoke(args))
                    if fn
                    else f"Unknown tool: {name}"
                )
            except Exception as exc:
                output = f"Tool error: {str(exc)}"

            invoked_records.append({
                "tool_name": name,
                "arguments": args,
                "output": output,
            })

            messages.append(
                ToolMessage(
                    content=output,
                    tool_call_id=tc["id"],
                )
            )

    raise HTTPException(
        status_code=500,
        detail="Agent exceeded maximum reasoning iterations.",
    )
