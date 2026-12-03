import getpass
import io
import os
import uuid

import requests


BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SESSION_ID = f"graduation-demo-{uuid.uuid4().hex[:8]}"

SAMPLE_POLICY_DOC = """# Enterprise AI Engineering Security & Cloud Policy

1. Authentication Standard: All internal APIs and MCP servers must enforce OAuth2 Password Flow with HS256 JWT Bearer tokens expiring every 60 minutes.
2. Cloud & GPU Budget: Each active AI Engineer receives a monthly cloud sandbox allocation of $1,500 USD.
3. Data Residency: All vector embeddings (384-dim) and chat turn audit logs must be persisted locally in PostgreSQL 16 with pgvector.
"""


def main():
    print("=== STEP 1: OAuth2 Authentication ===")
    email = input("Login email: ").strip()
    password = getpass.getpass("Login password: ")

    login = requests.post(
        f"{BASE_URL}/login",
        data={"username": email, "password": password},
        timeout=30,
    )
    login.raise_for_status()

    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    print("Authentication successful.\n")

    print("=== STEP 2: Ingest Enterprise Policy ===")
    files = {
        "file": (
            "enterprise_policy.md",
            io.BytesIO(SAMPLE_POLICY_DOC.encode("utf-8")),
            "text/markdown",
        )
    }

    ingest = requests.post(
        f"{BASE_URL}/rag/ingest",
        files=files,
        headers=headers,
        timeout=60,
    )
    ingest.raise_for_status()

    ingest_data = ingest.json()
    print(
        f"Ingested {ingest_data['chunks_indexed']} chunks "
        f"from {ingest_data['source_filename']}.\n"
    )

    requests.delete(
        f"{BASE_URL}/agent/memory/{SESSION_ID}",
        headers=headers,
        timeout=15,
    )

    demo_turns = [
        (
            "TURN 1 — RAG POLICY QUESTION",
            "According to our enterprise policy, how often do JWT Bearer tokens expire and what is the monthly cloud budget per AI engineer?",
        ),
        (
            "TURN 2 — MCP MULTI-TOOL QUESTION",
            f"Look up the registered user with email {email} and calculate the ROI for an investment from 25000 to 38500.",
        ),
        (
            "TURN 3 — REDIS MEMORY RECALL",
            "Summarize the answers from my previous two questions. What was the token expiration period and what ROI did you calculate?",
        ),
    ]

    for label, message in demo_turns:
        print(f"=== {label} ===")
        print(f"User: {message}")

        response = requests.post(
            f"{BASE_URL}/chat",
            json={
                "session_id": SESSION_ID,
                "message": message,
                "use_semantic_cache": False,
            },
            headers=headers,
            timeout=300,
        )
        response.raise_for_status()

        data = response.json()

        print(f"Intent: {data['intent_category']}")
        print(f"Execution path: {data['execution_path']}")
        print(f"Tools: {[tool['tool_name'] for tool in data['tools_used']]}")
        print(f"Retrieved chunks: {len(data['retrieved_chunks'])}")
        print(f"Latency: {data['latency_ms']} ms")
        print(f"Assistant: {data['reply']}\n")

    print("=== STEP 4: Verify PostgreSQL Chat Turn Logs ===")

    history = requests.get(
        f"{BASE_URL}/chat/history",
        params={"session_id": SESSION_ID},
        headers=headers,
        timeout=30,
    )
    history.raise_for_status()

    records = history.json()
    print(f"Session ID: {SESSION_ID}")
    print(f"Persisted chat turns: {len(records)}")

    if len(records) != 3:
        raise RuntimeError(
            f"Expected 3 chat turn records, found {len(records)}."
        )

    print("All three graduation demo turns were logged successfully.")


if __name__ == "__main__":
    main()
