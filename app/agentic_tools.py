
import re
import ast
import json
import operator
import time
from typing import Any, Dict, List, Literal, Optional

from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from sqlalchemy.orm import Session

from . import models, rag_service


_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval_arithmetic(expr: str) -> float:
    tree = ast.parse(expr.strip(), mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp):
            operation = _SAFE_OPERATORS.get(type(node.op))
            if operation is None:
                raise ValueError("Unsupported arithmetic operator")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent is too large")

            return operation(left, right)

        if isinstance(node, ast.UnaryOp):
            operation = _SAFE_OPERATORS.get(type(node.op))
            if operation is None:
                raise ValueError("Unsupported unary operator")
            return operation(evaluate(node.operand))

        raise ValueError("Unsafe or unsupported mathematical expression")

    result = evaluate(tree.body)

    if not isinstance(result, (int, float)):
        raise ValueError("Expression must produce a number")

    return round(float(result), 4)


def build_agentic_toolset(db: Session, user_id: int):

    @tool
    def general_knowledge_search(query: str) -> str:
        """Search the authenticated user's uploaded knowledge-base documents."""
        query_vector = rag_service.embeddings_model.embed_query(query)

        distance_expr = models.DocumentChunk.embedding.cosine_distance(
            query_vector
        )

        rows = (
            db.query(models.DocumentChunk, distance_expr.label("distance"))
            .filter(models.DocumentChunk.uploaded_by == user_id)
            .order_by(distance_expr.asc())
            .limit(3)
            .all()
        )

        if not rows:
            return "No matching documents found in the knowledge base."

        return "\n\n".join(
            (
                f"[{chunk.source_filename} | "
                f"Chunk #{chunk.chunk_index} | "
                f"Score: {round(max(0.0, 1.0 - float(distance)), 4)}]: "
                f"{chunk.content}"
            )
            for chunk, distance in rows
        )

    @tool
    def finance_calculator(
        operation: Literal["arithmetic", "roi", "cagr", "budget_split"],
        expression: Optional[str] = None,
        initial_value: Optional[float] = None,
        final_value: Optional[float] = None,
        periods: Optional[float] = None,
    ) -> str:
        """Perform safe arithmetic, ROI, CAGR, or budget-split calculations."""
        try:
            if operation == "arithmetic":
                if not expression:
                    raise ValueError("An arithmetic expression is required")

                result = _safe_eval_arithmetic(expression)

                return json.dumps({
                    "operation": operation,
                    "result": result,
                })

            if operation == "roi":
                if initial_value is None or final_value is None:
                    raise ValueError("Initial and final values are required")

                if initial_value == 0:
                    raise ValueError("Initial value cannot be zero")

                roi = ((final_value - initial_value) / initial_value) * 100

                return json.dumps({
                    "operation": operation,
                    "roi_percent": round(roi, 2),
                })

            if operation == "cagr":
                if (
                    initial_value is None
                    or final_value is None
                    or periods is None
                ):
                    raise ValueError(
                        "Initial value, final value, and periods are required"
                    )

                if (
                    initial_value <= 0
                    or final_value <= 0
                    or periods <= 0
                ):
                    raise ValueError(
                        "CAGR values and periods must be positive"
                    )

                cagr = (
                    (final_value / initial_value) ** (1 / periods) - 1
                ) * 100

                return json.dumps({
                    "operation": operation,
                    "cagr_percent": round(cagr, 2),
                })

            if operation == "budget_split":
                if (
                    initial_value is None
                    or initial_value < 0
                    or not expression
                ):
                    raise ValueError(
                        "Total budget and percentage allocations are required"
                    )

                percentages = [
                    float(value.strip())
                    for value in expression.split(",")
                ]

                if any(value < 0 for value in percentages):
                    raise ValueError("Percentages must be non-negative")

                if abs(sum(percentages) - 100) > 0.0001:
                    raise ValueError("Percentages must add up to 100")

                allocations = [
                    {
                        "percentage": percentage,
                        "amount": round(
                            initial_value * percentage / 100, 2
                        ),
                    }
                    for percentage in percentages
                ]

                return json.dumps({
                    "operation": operation,
                    "total_budget": initial_value,
                    "allocations": allocations,
                })

            raise ValueError("Unsupported finance operation")

        except (
            ValueError,
            SyntaxError,
            ZeroDivisionError,
            OverflowError,
        ) as exc:
            return f"Calculation error: {exc}"

    @tool
    def postgres_user_lookup(
        email: Optional[str] = None,
        role: Optional[str] = None,
        active_only: bool = True,
    ) -> str:
        """Look up registered users using the available database fields."""

        query = db.query(models.User)

        if email:
            query = query.filter(models.User.email == email)

        users = query.order_by(models.User.id.asc()).limit(25).all()

        safe_users = [
            {
                "id": user.id,
                "email": user.email,
                "created_at": (
                    user.created_at.isoformat()
                    if user.created_at
                    else None
                ),
            }
            for user in users
        ]

        result = {
            "user_count": len(safe_users),
            "users": safe_users,
        }

        if role is not None or active_only:
            result["filter_note"] = (
                "Role and active-status filters are unavailable because "
                "the current User model has no role or is_active fields."
            )

        return json.dumps(result)

    return [
        general_knowledge_search,
        finance_calculator,
        postgres_user_lookup,
    ]


def execute_multi_tool_query(
    db: Session,
    query: str,
    user_id: int,
) -> Dict[str, Any]:

    start_time = time.perf_counter()

    tools = build_agentic_toolset(db=db, user_id=user_id)
    tool_registry = {item.name: item for item in tools}

    llm = rag_service._get_llm()
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are an enterprise AI assistant. Follow these rules strictly. "
                "1. For uploaded documents or knowledge-base questions, call "
                "general_knowledge_search using the user's actual topic. "
                "2. For registered-user questions, call postgres_user_lookup. "
                "3. For ROI, CAGR, arithmetic, or budget calculations, call "
                "finance_calculator with the correct operation. "
                "4. For compound requests involving a database count and "
                "a calculation, first call postgres_user_lookup. Read "
                "user_count from its JSON output. Then call finance_calculator "
                "with operation='arithmetic' and an expression containing "
                "only numeric arithmetic, such as '1500 * 2'. "
                "Never use count(), SQL expressions, or field names in "
                "calculator expressions. Do not give the final answer until "
                "the calculator returns a successful result. "
                "5. Base answers only on actual tool results. "
                "6. Summarize retrieved document content in plain language. "
                "7. Never recommend another tool as a substitute. "
                "8. Never invent commands, results, or instructions. "
                "9. If information is missing, say so honestly. "
                "Keep answers concise and relevant."
            )
        ),
        HumanMessage(content=query),
    ]

    invoked_records: List[Dict[str, Any]] = []

    for _ in range(5):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", [])

        if not tool_calls:
            final_answer = response.content

            if isinstance(final_answer, list):
                final_answer = " ".join(
                    str(item.get("text", item))
                    if isinstance(item, dict)
                    else str(item)
                    for item in final_answer
                )

            return {
                "query": query,
                "final_answer": str(final_answer),
                "selected_tools": invoked_records,
                "latency_ms": round(
                    (time.perf_counter() - start_time) * 1000,
                    2,
                ),
            }

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            arguments = tool_call.get("args", {})

            tool_instance = tool_registry.get(tool_name)

            if tool_instance is None:
                output = f"Unknown tool: {tool_name}"

            else:
                try:
                    # Correct invalid calculator expressions in compound
                    # user-count and arithmetic requests.
                    if (
                        tool_name == "finance_calculator"
                        and arguments.get("operation") == "arithmetic"
                        and any(
                            word in str(
                                arguments.get("expression", "")
                            ).lower()
                            for word in ("count", "postgres_user_lookup")
                        )
                    ):
                        lookup_record = next(
                            (
                                record
                                for record in reversed(invoked_records)
                                if record["tool_name"] == "postgres_user_lookup"
                            ),
                            None,
                        )

                        if lookup_record:
                            lookup_data = json.loads(lookup_record["output"])
                            number = re.search(
                                r"\d+(?:\.\d+)?",
                                query,
                            )

                            if number and "user_count" in lookup_data:
                                arguments["expression"] = (
                                    f"{number.group()} * "
                                    f"{lookup_data['user_count']}"
                                )

                    output = tool_instance.invoke(arguments)

                    if not isinstance(output, str):
                        output = json.dumps(output, default=str)

                except Exception as exc:
                    output = f"Tool execution error: {exc}"

            invoked_records.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "output": output,
            })

            messages.append(
                ToolMessage(
                    content=output,
                    tool_call_id=tool_call["id"],
                )
            )

    raise HTTPException(
        status_code=500,
        detail="Agent exceeded the maximum tool-calling iterations.",
    )
