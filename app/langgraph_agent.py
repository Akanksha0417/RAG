
import operator
import time
import uuid
from typing import Annotated, List, Literal, TypedDict

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from . import agent_memory, agentic_tools, rag_service, models


# ---------------------------------------------------------
# Agent Graph State
# ---------------------------------------------------------

class AgentGraphState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    intent_category: str
    retrieved_context: str
    execution_path: Annotated[List[str], operator.add]


# ---------------------------------------------------------
# Intent Classification Schema
# ---------------------------------------------------------

class IntentClassification(BaseModel):
    intent_category: Literal[
        "knowledge_rag",
        "tool_action",
        "general_chat",
    ] = Field(description="Category of the user's request")


# ---------------------------------------------------------
# Build Assistant Graph
# ---------------------------------------------------------

def build_assistant_graph(db: Session, user_id: int):

    tools = agentic_tools.build_agentic_toolset(
        db=db,
        user_id=user_id,
    )

    llm = rag_service._get_llm()
    llm_with_tools = llm.bind_tools(tools)

    classifier = llm.with_structured_output(
        IntentClassification
    )

    # -----------------------------------------------------
    # Node 1: Understand User Intent
    # -----------------------------------------------------

    def understand_node(state: AgentGraphState):

        query = str(state["messages"][-1].content)
        query_lower = query.lower()

        knowledge_keywords = [
            "according to",
            "uploaded document",
            "engineering_policy",
            "knowledge base",
            "document",
            "policy",
            "guidelines",
            "in the file",
            "from our docs",
        ]

        database_keywords = [
            "how many users",
            "how many registered",
            "registered users",
            "database",
            "user lookup",
            "number of users",
            "count users",
            "users in the database",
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
            "add ",
            "database lookup",
            "how many users",
            "how many registered",
            "registered users",
            "number of users",
            "count users",
        ]

        needs_knowledge = any(
            keyword in query_lower
            for keyword in knowledge_keywords
        )

        needs_database = any(
            keyword in query_lower
            for keyword in database_keywords
        )

        if needs_knowledge and needs_database:
            return {
                "intent_category": "knowledge_rag",
                "execution_path": ["understand"],
            }

        if any(
            keyword in query_lower
            for keyword in tool_keywords
        ):
            return {
                "intent_category": "tool_action",
                "execution_path": ["understand"],
            }

        classification = classifier.invoke([
            SystemMessage(
                content=(
                    "Classify the user's request into exactly "
                    "one category.\n"
                    "knowledge_rag: Questions about uploaded "
                    "documents or organizational knowledge.\n"
                    "tool_action: Requests requiring an "
                    "available tool.\n"
                    "general_chat: Greetings, casual conversation, "
                    "or general questions that do not require tools."
                )
            ),
            HumanMessage(content=query),
        ])

        return {
            "intent_category": classification.intent_category,
            "execution_path": ["understand"],
        }

    # -----------------------------------------------------
    # Node 2: RAG Retrieval
    # -----------------------------------------------------

    def rag_retrieval_node(state: AgentGraphState):

        query = str(state["messages"][-1].content)

        query_vector = (
            rag_service.embeddings_model.embed_query(query)
        )

        distance_expr = (
            models.DocumentChunk.embedding.cosine_distance(
                query_vector
            )
        )

        rows = (
            db.query(
                models.DocumentChunk,
                distance_expr.label("distance"),
            )
            .filter(
                models.DocumentChunk.uploaded_by == user_id
            )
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
                f"Score: {similarity}]: "
                f"{chunk.content}"
            )

        context = "\n\n".join(chunks)

        if not context:
            context = (
                "No matching documents found in the "
                "authenticated user's knowledge base."
            )

        return {
            "retrieved_context": context,
            "execution_path": ["rag_retrieval"],
        }

    # -----------------------------------------------------
    # Node 3: Agent Reasoning
    # -----------------------------------------------------

    
    def agent_reason_node(state: AgentGraphState):

        context = state.get("retrieved_context", "")
        intent = state.get("intent_category", "")

        query = str(state["messages"][-1].content)
        query_lower = query.lower()

        database_request = any(
            keyword in query_lower
            for keyword in [
                "how many users",
                "registered users",
                "database",
                "count users",
            ]
        )

        # Check whether the database tool has already executed.
        database_tool_executed = any(
            isinstance(message, ToolMessage)
            and any(
                isinstance(previous, AIMessage)
                and any(
                    call.get("name") == "postgres_user_lookup"
                    and call.get("id") == message.tool_call_id
                    for call in previous.tool_calls
                )
                for previous in state["messages"][:index]
            )
            for index, message in enumerate(state["messages"])
        )

        system_prompt = (
            "You are a helpful enterprise AI assistant. "
            "Use available tools when necessary. "
            "Do not invent facts or claim tools were executed "
            "when they were not."
        )

        if context:
            system_prompt += (
                "\n\nVerified knowledge-base context:\n"
                + context
                + "\n\nUse this context to answer the user's "
                "document-related questions. Cite the source "
                "filename and chunk number."
            )

        system_prompt += (
            "\n\nFor database or user lookup requests, use the "
            "postgres_user_lookup tool when applicable. "
            "Use actual tool results rather than guessing."
        )

        if intent == "tool_action":
            system_prompt += (
                "\n\nFor calculations, call the finance_calculator "
                "tool when applicable. Copy the exact numeric values "
                "from the user's request. For CAGR, use operation='cagr', "
                "initial_value, final_value, and periods."
            )

        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"],
        ]

        # Hybrid request: execute the database tool exactly once.
        if context and database_request and not database_tool_executed:
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "postgres_user_lookup",
                        "args": {},
                        "id": "hybrid_user_lookup_01",
                        "type": "tool_call",
                    }
                ],
            )

        # After database execution, combine the actual result with RAG context.
        elif context and database_request and database_tool_executed:
            system_prompt += (
                "\n\nThe database tool has now executed. "
                "Use its actual returned user_count together with "
                "the verified document context to answer the original "
                "question. Do not call another tool."
            )
            messages[0] = SystemMessage(content=system_prompt)
            response = llm.invoke(messages)

        # Pure RAG and general chat.
        elif intent in ("knowledge_rag", "general_chat") and not database_request:
            response = llm.invoke(messages)

        # Other tool requests, including finance calculations.
        else:
            response = llm_with_tools.invoke(messages)

        return {
            "messages": [response],
            "execution_path": ["agent_reason"],
        }

    # -----------------------------------------------------
    # Node 4: Tool Execution
    # -----------------------------------------------------

    tool_node = ToolNode(tools)

    def tools_node(state: AgentGraphState):

        result = tool_node.invoke(state)

        return {
            **result,
            "execution_path": ["tools"],
        }

    # -----------------------------------------------------
    # Node 5: Final Response
    # -----------------------------------------------------

    def final_respond_node(state: AgentGraphState):

        return {
            "execution_path": ["final_respond"],
        }

    # -----------------------------------------------------
    # Graph Construction
    # -----------------------------------------------------

    workflow = StateGraph(AgentGraphState)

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


# ---------------------------------------------------------
# Run LangGraph Assistant
# ---------------------------------------------------------

def run_langgraph_assistant(
    db: Session,
    user_id: int,
    session_id: str,
    query: str,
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

    graph = build_assistant_graph(
        db=db,
        user_id=user_id,
    )

    final_state = graph.invoke(
        {
            "messages": initial_messages,
            "intent_category": "general_chat",
            "retrieved_context": "",
            "execution_path": [],
        },
        config={"recursion_limit": 12},
    )

    # Extract the final AI response.
    ai_messages = [
        message
        for message in final_state["messages"]
        if isinstance(message, AIMessage)
        and not message.tool_calls
    ]

    final_answer = ""

    if ai_messages:
        final_answer = str(ai_messages[-1].content).strip()

    # Collect tools actually executed.
    selected_tools = []

    tool_call_lookup = {}

    for message in final_state["messages"]:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                tool_call_lookup[tool_call["id"]] = tool_call

        elif isinstance(message, ToolMessage):
            tool_call = tool_call_lookup.get(
                message.tool_call_id
            )

            if tool_call:
                selected_tools.append({
                    "tool_name": tool_call["name"],
                    "arguments": tool_call["args"],
                    "output": str(message.content),
                })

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

    persist_agent_decisions(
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


def persist_agent_decisions(
    db: Session,
    run_id: str,
    user_id: int,
    session_id: str,
    intent_category: str,
    execution_path: List[str],
    latency_ms: float,
    selected_tools: List[dict],
):
    records = []

    if selected_tools:
        for step_order, tool in enumerate(selected_tools, start=1):
            records.append(
                models.AgentDecisionLog(
                    run_id=run_id,
                    user_id=user_id,
                    session_id=session_id,
                    step_order=step_order,
                    intent_category=intent_category,
                    tool_name=tool["tool_name"],
                    tool_input_json=tool["arguments"],
                    tool_output=tool["output"],
                    execution_path=execution_path,
                    latency_ms=latency_ms,
                )
            )
    else:
        records.append(
            models.AgentDecisionLog(
                run_id=run_id,
                user_id=user_id,
                session_id=session_id,
                step_order=0,
                intent_category=intent_category,
                tool_name="direct_response_no_tool",
                tool_input_json={},
                tool_output="No tool was invoked. Direct response generated.",
                execution_path=execution_path,
                latency_ms=latency_ms,
            )
        )

    db.add_all(records)
    db.commit()



