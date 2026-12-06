import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, List, TypedDict

from sqlalchemy.orm import Session

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from . import agent_memory, langgraph_agent, models, rag_service


class McpAgentGraphState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    intent_category: str
    retrieved_context: str
    execution_path: Annotated[List[str], list.__add__]


def _get_mcp_connections(bearer_token: str | None = None):
    mcp_url = os.getenv("MCP_SERVER_URL", "").strip()

    if mcp_url:
        connection = {
            "transport": "streamable_http",
            "url": mcp_url,
        }
        if bearer_token:
            connection["headers"] = {
                "Authorization": f"Bearer {bearer_token}"
            }
        return {"rag_mcp": connection}

    project_root = Path(__file__).resolve().parent.parent
    server_script = project_root / "mcp_server" / "server.py"

    child_env = os.environ.copy()
    child_env["MCP_TRANSPORT"] = "stdio"

    if not child_env.get("DATABASE_URL"):
        raise RuntimeError(
            "DATABASE_URL must be configured for the MCP stdio connection."
        )

    return {
        "rag_mcp": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(server_script)],
            "env": child_env,
            "cwd": str(project_root),
        }
    }


def build_mcp_assistant_graph(
    db: Session,
    user_id: int,
    mcp_tools: list,
):
    llm = rag_service._get_llm()
    llm_with_tools = llm.bind_tools(mcp_tools)

    classifier = llm.with_structured_output(
        langgraph_agent.IntentClassification
    )

    available_tool_names = {tool.name for tool in mcp_tools}

    async def understand_node(state: McpAgentGraphState):
        latest_human_message = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, HumanMessage)
            ),
            state["messages"][-1],
        )
        query = str(latest_human_message.content)
        query_lower = query.lower()

        knowledge_keywords = [
            "according to",
            "uploaded document",
            "knowledge base",
            "document",
            "policy",
            "guidelines",
            "in the file",
            "from our docs",
            "engineering_policy",
        ]

        tool_keywords = [
            "calculate",
            "calculation",
            "cagr",
            "roi",
            "arithmetic",
            "multiply",
            "divide",
            "subtract",
            "how many users",
            "registered users",
            "registered user",
            "database",
            "count users",
            "look up",
        ]

        needs_knowledge = any(
            word in query_lower for word in knowledge_keywords
        )

        needs_tool = any(
            word in query_lower for word in tool_keywords
        )

        if needs_knowledge:
            intent = "knowledge_rag"

        elif needs_tool:
            intent = "tool_action"

        else:
            classification = await classifier.ainvoke([
                SystemMessage(
                    content=(
                        "Classify the request as knowledge_rag, "
                        "tool_action, or general_chat. Use knowledge_rag "
                        "for uploaded-document questions, tool_action "
                        "when a tool is required, and general_chat "
                        "for ordinary conversation."
                    )
                ),
                HumanMessage(content=query),
            ])

            intent = classification.intent_category

        return {
            "intent_category": intent,
            "execution_path": ["understand"],
        }

    async def rag_retrieval_node(state: McpAgentGraphState):
        latest_human_message = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, HumanMessage)
            ),
            state["messages"][-1],
        )
        query = str(latest_human_message.content)

        query_vector = rag_service.embeddings_model.embed_query(query)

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

        chunks = []

        for chunk, distance in rows:
            similarity = round(
                max(0.0, 1.0 - float(distance)),
                4,
            )

            chunks.append(
                f"[{chunk.source_filename} | "
                f"Chunk #{chunk.chunk_index} | "
                f"Score: {similarity}]: {chunk.content}"
            )

        context = "\n\n".join(chunks)

        if not context:
            context = (
                "No matching documents found in the authenticated "
                "user's knowledge base."
            )

        return {
            "retrieved_context": context,
            "execution_path": ["rag_retrieval"],
        }

    async def agent_reason_node(state: McpAgentGraphState):
        context = state.get("retrieved_context", "")
        intent = state.get("intent_category", "")

        latest_human_message = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, HumanMessage)
            ),
            state["messages"][-1],
        )
        query = str(latest_human_message.content)
        query_lower = query.lower()

        database_request = any(
            word in query_lower
            for word in [
                "how many users",
                "registered users",
                "registered user",
                "database",
                "count users",
                "look up",
            ]
        )

        database_tool_executed = any(
            isinstance(message, ToolMessage)
            and message.name == "postgres_user_lookup"
            for message in state["messages"]
        )

        system_prompt = (
            "You are a helpful enterprise AI assistant. "
            "Use available MCP tools when necessary. "
            "Do not invent facts or claim tools were executed "
            "when they were not. "
            "Review all prior human and assistant messages when "
            "answering follow-up questions. Use relevant previous "
            "answers, calculations, and tool results. Address every "
            "item the user asks about and do not omit known results."
        )

        system_prompt += (
            "\nFor database requests, use postgres_user_lookup. "
            "For ROI, call finance_calculator with "
            "operation='roi', initial_value, and final_value only. "
            "For CAGR, use operation='cagr', initial_value, "
            "final_value, and periods. "
            "For arithmetic, ALWAYS use operation='arithmetic' "
            "and provide expression as a string. "
            "Example: operation='arithmetic', expression='2000 * 1'. "
            "Never use a result field. Never omit operation. "
            "Never pass an object or empty dictionary as a numeric "
            "argument. Use actual tool results rather than guessing."
        )

        if context:
            system_prompt += (
                "\n\nVerified knowledge-base context:\n"
                + context
                + "\nUse this context for document questions and cite "
                "the source filename and chunk number."
            )

        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"],
        ]

        memory_recall = any(
            phrase in query_lower
            for phrase in [
                "what roi did you calculate",
                "what did you calculate",
                "previous question",
                "previous two questions",
                "summarize the answers",
                "what was the",
                "earlier conversation",
                "from our conversation",
            ]
        )

        email_match = re.search(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            query,
        )

        numeric_text = re.sub(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            "",
            query,
        )
        roi_values = re.findall(
            r"(?<![\w.])\d[\d,]*(?:\.\d+)?",
            numeric_text,
        )
        roi_values = [
            float(value.replace(",", ""))
            for value in roi_values
        ]

        roi_request = "roi" in query_lower and len(roi_values) >= 2

        database_tool_executed = any(
            isinstance(message, ToolMessage)
            and message.name == "postgres_user_lookup"
            for message in state["messages"]
        )

        finance_tool_executed = any(
            isinstance(message, ToolMessage)
            and message.name == "finance_calculator"
            for message in state["messages"]
        )

        if memory_recall:
            response = await llm.ainvoke(messages)

        elif (
            database_request
            and not database_tool_executed
            and "postgres_user_lookup" in available_tool_names
        ):
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "postgres_user_lookup",
                        "args": {
                            "email": email_match.group(0) if email_match else None
                        },
                        "id": str(uuid.uuid4()),
                        "type": "tool_call",
                    }
                ],
            )

        elif (
            roi_request
            and not finance_tool_executed
            and "finance_calculator" in available_tool_names
        ):
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "finance_calculator",
                        "args": {
                            "operation": "roi",
                            "initial_value": roi_values[0],
                            "final_value": roi_values[1],
                        },
                        "id": str(uuid.uuid4()),
                        "type": "tool_call",
                    }
                ],
            )

        elif roi_request and finance_tool_executed:
            finance_tool_message = next(
                (
                    message
                    for message in reversed(state["messages"])
                    if isinstance(message, ToolMessage)
                    and message.name == "finance_calculator"
                ),
                None,
            )
            tool_content = (
                str(finance_tool_message.content)
                if finance_tool_message is not None
                else ""
            )
            roi_match = re.search(
                r"roi_percent[\"']?\s*:\s*(-?\d+(?:\.\d+)?)",
                tool_content,
            )

            if roi_match:
                roi_percent = float(roi_match.group(1))
                response = AIMessage(
                    content=f"The ROI is {roi_percent:.1f}%."
                )
            else:
                response = await llm.ainvoke(messages)

        elif database_request and database_tool_executed:
            response = await llm.ainvoke(messages)

        elif intent in ("knowledge_rag", "general_chat"):
            response = await llm.ainvoke(messages)

        else:
            response = await llm_with_tools.ainvoke(messages)
        return {
            "messages": [response],
            "execution_path": ["agent_reason"],
        }

    tool_node = ToolNode(mcp_tools)

    async def tools_node(state: McpAgentGraphState):
        result = await tool_node.ainvoke(state)

        return {
            **result,
            "execution_path": ["tools"],
        }

    async def final_respond_node(state: McpAgentGraphState):
        return {
            "execution_path": ["final_respond"],
        }

    workflow = StateGraph(McpAgentGraphState)

    workflow.add_node("understand", understand_node)
    workflow.add_node("rag_retrieval", rag_retrieval_node)
    workflow.add_node("agent_reason", agent_reason_node)
    workflow.add_node("tools", tools_node)
    workflow.add_node("final_respond", final_respond_node)

    workflow.set_entry_point("understand")

    workflow.add_conditional_edges(
        "understand",
        lambda state: (
            "rag_retrieval"
            if state["intent_category"] == "knowledge_rag"
            else "agent_reason"
        ),
        {
            "rag_retrieval": "rag_retrieval",
            "agent_reason": "agent_reason",
        },
    )

    workflow.add_edge("rag_retrieval", "agent_reason")

    workflow.add_conditional_edges(
        "agent_reason",
        tools_condition,
        {
            "tools": "tools",
            END: "final_respond",
        },
    )

    workflow.add_edge("tools", "agent_reason")
    workflow.add_edge("final_respond", END)

    return workflow.compile()


async def run_mcp_langgraph_assistant(
    db: Session,
    user_id: int,
    session_id: str,
    query: str,
    bearer_token: str | None = None,
):
    start_time = time.perf_counter()

    stored_turns = agent_memory.load_short_term_memory(
        user_id=user_id,
        session_id=session_id,
        limit=8,
    )

    initial_messages = []

    for turn in stored_turns:
        if turn["role"] == "human":
            initial_messages.append(
                HumanMessage(content=turn["content"])
            )

        elif turn["role"] == "ai":
            initial_messages.append(
                AIMessage(content=turn["content"])
            )

    initial_messages.append(HumanMessage(content=query))

    mcp_client = MultiServerMCPClient(_get_mcp_connections(bearer_token))

    mcp_tools = await mcp_client.get_tools()

    if not mcp_tools:
        raise RuntimeError(
            "No tools were discovered from the MCP server."
        )

    graph = build_mcp_assistant_graph(
        db=db,
        user_id=user_id,
        mcp_tools=mcp_tools,
    )

    final_state = await graph.ainvoke(
        {
            "messages": initial_messages,
            "intent_category": "general_chat",
            "retrieved_context": "",
            "execution_path": [],
        },
        config={"recursion_limit": 12},
    )

    ai_messages = [
        message
        for message in final_state["messages"]
        if isinstance(message, AIMessage)
        and not message.tool_calls
    ]

    final_answer = (
        str(ai_messages[-1].content).strip()
        if ai_messages
        else ""
    )

    selected_tools = []
    tool_call_lookup = {}

    for message in final_state["messages"]:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                tool_call_lookup[tool_call["id"]] = tool_call

        elif isinstance(message, ToolMessage):
            tool_call = tool_call_lookup.get(message.tool_call_id)

            if tool_call:
                selected_tools.append(
                    {
                        "tool_name": f"mcp::{tool_call['name']}",
                        "arguments": tool_call["args"],
                        "output": str(message.content),
                    }
                )

    agent_memory.append_short_term_memory(
        user_id=user_id,
        session_id=session_id,
        human_text=query,
        ai_text=final_answer,
    )

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000,
        2,
    )

    run_id = str(uuid.uuid4())
    execution_path = final_state["execution_path"]

    langgraph_agent.persist_agent_decisions(
        db=db,
        run_id=run_id,
        user_id=user_id,
        session_id=session_id,
        intent_category=final_state["intent_category"],
        execution_path=execution_path,
        latency_ms=latency_ms,
        selected_tools=selected_tools,
    )

    return {
        "session_id": session_id,
        "query": query,
        "intent_category": final_state["intent_category"],
        "execution_path": execution_path,
        "final_answer": final_answer,
        "selected_tools": selected_tools,
        "latency_ms": latency_ms,
    }
