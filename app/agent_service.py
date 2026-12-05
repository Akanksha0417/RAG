
import json
import time
import os
from typing import Optional

from langchain_core.tools import tool
from langchain_core.messages import ToolMessage

from app import models, rag_service
from app.genai_service import _build_chat_model


def run_agent(
    task: str,
    db,
    current_user,
    max_iterations: int = 4,
):
    """Run a bounded tool-calling agent for the authenticated user."""

    tool_trace = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    start_time = time.perf_counter()

    # Tool 1: Search the enterprise knowledge base.
    @tool
    def search_knowledge_base(
        query: str,
        source_filename: Optional[str] = None,
    ) -> str:
        """Search enterprise documents for information relevant to a query."""
        results = rag_service.search_similar_chunks(
            db=db,
            query=query,
            top_k=3,
            source_filename=source_filename,
        )

        # Enforce tenant isolation using document ownership.
        owned_results = []
        for item in results:
            chunk = (
                db.query(models.DocumentChunk)
                .filter(
                    models.DocumentChunk.id == item["id"],
                    models.DocumentChunk.uploaded_by == current_user.id,
                )
                .first()
            )
            if chunk:
                owned_results.append(item)

        return json.dumps(owned_results, default=str)

    # Tool 2: Look up registered team members.
    @tool
    def lookup_team_directory() -> str:
        """List registered team members by email address."""
        users = (
            db.query(models.User)
            .order_by(models.User.id.asc())
            .limit(20)
            .all()
        )

        return json.dumps([
            {"email": user.email}
            for user in users
        ])

    # Tool 3: Retrieve the authenticated user's token telemetry.
    @tool
    def get_platform_telemetry() -> str:
        """Get token usage statistics for the authenticated user."""
        usage = db.query(
            models.GenAITokenLog.endpoint,
            models.GenAITokenLog.model_name,
            models.GenAITokenLog.prompt_tokens,
            models.GenAITokenLog.completion_tokens,
            models.GenAITokenLog.total_tokens,
        ).filter(
            models.GenAITokenLog.user_id == current_user.id
        ).all()

        return json.dumps({
            "request_count": len(usage),
            "total_prompt_tokens": sum(row[2] for row in usage),
            "total_completion_tokens": sum(row[3] for row in usage),
            "total_tokens": sum(row[4] for row in usage),
        })

    tools = [
        search_knowledge_base,
        lookup_team_directory,
        get_platform_telemetry,
    ]

    tools_by_name = {
        item.name: item
        for item in tools
    }

    llm = _build_chat_model(temperature=0.0, max_tokens=2048)
    llm_with_tools = llm.bind_tools(tools)
    simple_task = any(
        keyword in task.lower()
        for keyword in ["calculate", "multiply", "multiplied", "what is", "how much"]
    )

    if simple_task:
        response = llm.invoke([
            ("system", "Answer the user's question directly. Do not use tools."),
            ("human", task),
        ])

        usage = getattr(response, "usage_metadata", None) or {}
        total_prompt_tokens += usage.get("input_tokens", 0)
        total_completion_tokens += usage.get("output_tokens", 0)

        return {
            "task": task,
            "final_answer": response.content,
            "tool_calls_executed": [],
            "iterations_used": 1,
            "telemetry": {
                "model_used": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            },
        }
    
    messages = [
        (
            "system",
            "You are an enterprise AI assistant. "
            "Answer simple arithmetic and general reasoning questions directly without calling tools. "
            "Use tools only when the task requires enterprise documents, team directory information, "
            "or platform telemetry. "
            "Base tool-dependent answers on tool results and never invent data."
        ),
        ("human", task),
    ]

    iterations_used = 0

    for iteration in range(max_iterations):
        iterations_used += 1

        response = llm_with_tools.invoke(messages)
        messages.append(response)

        usage = getattr(response, "usage_metadata", None) or {}
        total_prompt_tokens += usage.get("input_tokens", 0)
        total_completion_tokens += usage.get("output_tokens", 0)

        tool_calls = getattr(response, "tool_calls", [])

        if not tool_calls:
            final_answer = response.content
            break

        for call in tool_calls:
            tool_name = call["name"]
            arguments = call.get("args", {})
            selected_tool = tools_by_name.get(tool_name)

            if selected_tool is None:
                output = "Error: Unknown tool."
            else:
                try:
                    output = selected_tool.invoke(arguments)
                except Exception as exc:
                    output = f"Tool execution failed: {str(exc)}"

            preview = str(output)[:500]

            tool_trace.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "output_preview": preview,
            })

            messages.append(
                ToolMessage(
                    content=str(output),
                    tool_call_id=call["id"],
                )
            )

    else:
        final_answer = (
            "The agent reached its maximum reasoning iterations. "
            "Here are the observations collected so far."
        )

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000,
        2,
    )

    return {
        "task": task,
        "final_answer": final_answer,
        "tool_calls_executed": tool_trace,
        "iterations_used": iterations_used,
        "telemetry": {
            "model_used": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": (
                total_prompt_tokens + total_completion_tokens
            ),
            "latency_ms": latency_ms,
        },
    }
