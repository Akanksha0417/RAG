ï»¿import sys
from pathlib import Path

import json
import os

import jwt
from typing import Literal, Optional

from mcp.server.fastmcp import FastMCP, Context
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings
from sqlalchemy import func

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.database import SessionLocal
from app import models, rag_service, security
from app.agentic_tools import _safe_eval_arithmetic


class JWTTokenVerifier(TokenVerifier):
    """Validate MCP bearer tokens using the existing FastAPI JWT settings."""

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            payload = jwt.decode(
                token,
                security.settings.SECRET_KEY,
                algorithms=[security.settings.ALGORITHM],
                options={"require": ["sub", "exp"]},
            )
            email = payload.get("sub")
            if not isinstance(email, str) or not email:
                return None

            db = SessionLocal()
            try:
                user = db.query(models.User).filter(
                    models.User.email == email
                ).first()
                if user is None:
                    return None
                user_id = user.id
            finally:
                db.close()

            return AccessToken(
                token=token,
                client_id=str(user_id),
                scopes=["mcp:tools"],
                expires_at=int(payload["exp"]),
            )
        except (jwt.InvalidTokenError, TypeError, ValueError, KeyError):
            return None


mcp = FastMCP(
    "Enterprise RAG MCP Server",
    auth=AuthSettings(
        issuer_url="http://localhost:8001",
        resource_server_url=None,
        required_scopes=["mcp:tools"],
    ),
    token_verifier=JWTTokenVerifier(),
    transport_security=TransportSecuritySettings(
        allowed_hosts=["mcp:8001", "localhost:8001", "127.0.0.1:8001"],
    ),
)



@mcp.tool()
def search_knowledge_base(
    query: str,
    top_k: int = 3,
    source_filename: Optional[str] = None,
    ctx: Context | None = None,
) -> str:
    """Search the knowledge base, scoped to the authenticated user over HTTP."""
    top_k = max(1, min(top_k, 10))
    db = SessionLocal()
    try:
        stmt = db.query(
            models.DocumentChunk,
            models.DocumentChunk.embedding.cosine_distance(
                rag_service.embeddings_model.embed_query(query)
            ).label("distance"),
        )

        access_token = get_access_token()
        if access_token is not None:
            try:
                user_id = int(access_token.client_id)
            except (TypeError, ValueError):
                return "Unable to identify the authenticated user."
            stmt = stmt.filter(models.DocumentChunk.uploaded_by == user_id)

        if source_filename:
            stmt = stmt.filter(
                models.DocumentChunk.source_filename == source_filename
            )

        rows = (
            stmt.order_by("distance")
            .limit(top_k)
            .all()
        )

        if not rows:
            return "No matching knowledge-base documents were found."

        results = []
        for chunk, distance in rows:
            similarity = round(max(0.0, 1.0 - float(distance)), 4)
            results.append(
                (
                    f"Source: {chunk.source_filename}\n"
                    f"Chunk: {chunk.chunk_index}\n"
                    f"Similarity: {similarity}\n"
                    f"Content: {chunk.content}"
                )
            )
        return "\n\n".join(results)
    finally:
        db.close()


@mcp.tool()
def finance_calculator(
    operation: Literal["arithmetic", "roi", "cagr"],
    expression: Optional[str] = None,
    initial_value: Optional[float] = None,
    final_value: Optional[float] = None,
    periods: Optional[float] = None,
) -> str:
    """Perform safe arithmetic, ROI, or CAGR calculations."""
    try:
        if operation == "arithmetic":
            if not expression:
                raise ValueError("An arithmetic expression is required")
            result = _safe_eval_arithmetic(expression)
            return json.dumps({"operation": operation, "result": result})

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
            if initial_value is None or final_value is None or periods is None:
                raise ValueError("Initial value, final value, and periods are required")
            if initial_value <= 0 or final_value <= 0 or periods <= 0:
                raise ValueError("Values and periods must be positive")
            cagr = ((final_value / initial_value) ** (1 / periods) - 1) * 100
            return json.dumps({
                "operation": operation,
                "cagr_percent": round(cagr, 2),
            })

        raise ValueError("Unsupported operation")
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
def postgres_user_lookup(email: Optional[str] = None) -> str:
    """Look up registered users by email without exposing passwords."""
    db = SessionLocal()
    try:
        query = db.query(models.User)
        if email:
            query = query.filter(models.User.email.ilike(f"%{email}%"))

        users = query.order_by(models.User.id.asc()).limit(20).all()
        return json.dumps([
            {"id": user.id, "email": user.email}
            for user in users
        ])
    finally:
        db.close()


@mcp.resource("enterprise://platform/summary")
def platform_summary() -> str:
    """Return counts of users, document chunks, and agent decision logs."""
    db = SessionLocal()
    try:
        return json.dumps({
            "users": db.query(models.User).count(),
            "document_chunks": db.query(models.DocumentChunk).count(),
            "agent_decision_logs": db.query(models.AgentDecisionLog).count(),
        })
    finally:
        db.close()


@mcp.resource("enterprise://documents/list")
def documents_list() -> str:
    """Return a catalog of indexed document sources."""
    db = SessionLocal()
    try:
        rows = (
            db.query(
                models.DocumentChunk.source_filename,
                func.count(models.DocumentChunk.id).label("chunk_count"),
            )
            .group_by(models.DocumentChunk.source_filename)
            .order_by(models.DocumentChunk.source_filename.asc())
            .all()
        )
        return json.dumps([
            {"source_filename": filename, "chunk_count": count}
            for filename, count in rows
        ])
    finally:
        db.close()


@mcp.prompt()
def audit_policy_compliance(topic: str) -> str:
    """Create a reusable prompt for enterprise policy compliance reviews."""
    return (
        f"Review the following topic for enterprise policy compliance: {topic}\n\n"
        "Identify applicable policy requirements, assess evidence, highlight "
        "gaps or risks, and recommend corrective actions. Do not invent "
        "policy requirements or supporting evidence."
    )


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio").lower()
    if transport in ("http", "streamable-http"):
        mcp.settings.host = "0.0.0.0"
        mcp.settings.port = 8001
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
