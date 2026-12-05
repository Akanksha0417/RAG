# Enterprise AI Assistant — Capstone Project

## Project Overview

The Enterprise AI Assistant is a containerized, general-purpose AI application
that combines Retrieval-Augmented Generation (RAG), tool execution, and
conversational memory.

Users can interact with the assistant through a Streamlit web interface.
The FastAPI backend handles authentication and chat requests, while
LangGraph coordinates the agent workflow and MCP provides access to tools.

### Key Features

- **RAG:** Retrieves relevant user-uploaded document content to support
  knowledge-based answers.
- **AI Agent:** Uses LangGraph to coordinate reasoning and tool execution.
- **MCP Integration:** Provides tools for database lookups and financial
  calculations.
- **Conversational Memory:** Uses Redis to retain short-term conversation
  context across turns.
- **Audit Logging:** Stores chat-turn records in PostgreSQL.
- **Authentication:** Protects chat endpoints using OAuth2 and JWT Bearer tokens.
- **Web Interface:** Provides a Streamlit interface for interacting with
  the assistant.

## Architecture Summary

The application uses a five-service Docker Compose architecture.

| Service | Technology | Responsibility |
|---|---|---|
| `web` | FastAPI | Authentication, chat API, and orchestration |
| `mcp` | MCP Server | Exposes tools for database lookup and financial calculations |
| `ui` | Streamlit | User-facing chat interface |
| `db` | PostgreSQL with pgvector | Stores users, document embeddings, and chat audit logs |
| `redis` | Redis | Stores short-term conversational memory and semantic cache data |

### Request Flow

1. The user signs in through the Streamlit interface.
2. Streamlit sends authenticated chat requests to the FastAPI backend.
3. The backend coordinates the assistant workflow using LangGraph.
4. For knowledge questions, the application retrieves relevant document chunks from PostgreSQL.
5. For supported actions, the agent can invoke tools through the MCP server.
6. Redis maintains short-term conversational memory.
7. PostgreSQL stores chat-turn audit records.
8. The assistant returns its response to the Streamlit interface.

## Quick Start

### Prerequisites

- Docker Desktop
- Git
- Ollama (if running the local Ollama model)

### 1. Clone the Repository

```bash
git clone https://github.com/Akanksha0417/RAG.git
cd RAG
```

### 2. Configure Environment Variables

Create a local `.env` file using `.env.example` as a reference.

For Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Open `.env` and provide your own database URL, secret key, and model configuration.

Do not commit `.env` or expose credentials in the repository.

### 3. Start the Application

```bash
docker compose up -d --build
```

### 4. Verify Running Services

```bash
docker compose ps
```

### 5. Open the Application

- Streamlit interface: http://localhost:8501
- FastAPI Swagger documentation: http://localhost:8000/docs
- MCP server: http://localhost:8001

## API Usage Example

The FastAPI backend provides an authenticated chat endpoint.

1. Open http://localhost:8000/docs.
2. Use the `/login` endpoint to authenticate and obtain an access token.
3. Use the access token as a Bearer token when calling `POST /chat`.

Example request (Windows PowerShell):

```powershell
$token = "<ACCESS_TOKEN>"

$body = @{
    session_id = "demo-session"
    message = "What does the enterprise policy say?"
    use_semantic_cache = $false
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://localhost:8000/chat" `
    -Method Post `
    -Headers @{ Authorization = "Bearer $token" } `
    -ContentType "application/json" `
    -Body $body
```

Replace `<ACCESS_TOKEN>` with the token returned by the login endpoint. Never place real tokens or credentials in the README.


### 6. Stop the Application

```bash
docker compose down
```

**Note:** The Ollama model must be available at the configured endpoint for local model inference.