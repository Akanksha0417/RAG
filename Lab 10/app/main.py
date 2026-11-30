
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    status,
    Response,
)

from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import text
from sqlalchemy.orm import Session

from . import models, rag_service, schemas, security, semantic_cache
from .database import engine, get_db


# --------------------------------------------------
# 1. ENABLE PGVECTOR AND CREATE DATABASE TABLES
# --------------------------------------------------

with engine.begin() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

models.Base.metadata.create_all(bind=engine)


# --------------------------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------------------------

TAGS_METADATA = [
    {
        "name": "Authentication",
        "description": "User registration and login.",
    },
    {
        "name": "RAG Knowledge Base",
        "description": (
            "Document ingestion, recursive text chunking, "
            "pgvector indexing, and semantic retrieval."
        ),
    },
]

app = FastAPI(
    title="RAG Document Knowledge Base API",
    description="Document ingestion and semantic search using PostgreSQL and pgvector.",
    version="1.0.0",
    openapi_tags=TAGS_METADATA,
)


# --------------------------------------------------
# 3. USER REGISTRATION
# --------------------------------------------------

@app.post(
    "/register",
    tags=["Authentication"],
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    user: schemas.UserCreate,
    db: Session = Depends(get_db),
):
    existing_user = db.query(models.User).filter(
        models.User.email == user.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="Email already registered",
        )

    new_user = models.User(
        email=user.email,
        hashed_password=security.hash_password(user.password),
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return {
        "message": "User registered successfully",
        "email": new_user.email,
    }


# --------------------------------------------------
# 4. USER LOGIN
# --------------------------------------------------

@app.post(
    "/login",
    response_model=schemas.Token,
    tags=["Authentication"],
)
def login_user(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = db.query(models.User).filter(
        models.User.email == form_data.username
    ).first()

    if not user or not security.verify_password(
        form_data.password,
        user.hashed_password,
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = security.create_access_token(
        data={"sub": user.email}
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
    }


# --------------------------------------------------
# 5. PROTECTED: INGEST DOCUMENT INTO PGVECTOR
# --------------------------------------------------

@app.post(
    "/rag/ingest",
    response_model=schemas.IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["RAG Knowledge Base"],
    summary="Upload, chunk & embed a document into pgvector",
    description=(
        "Accepts a .txt, .md, or .pdf file, splits text into "
        "overlapping 500-character chunks via LangChain "
        "RecursiveCharacterTextSplitter, generates 384-dim "
        "embeddings, and stores vectors in PostgreSQL."
    ),
    responses={
        400: {"description": "Unsupported or empty file"},
        401: {"description": "Unauthorized access"},
    },
)
async def ingest_document_endpoint(
    file: UploadFile = File(
        ...,
        description="Knowledge base document (.txt, .md, or .pdf)",
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    chunks = await rag_service.ingest_document(
        db=db,
        file=file,
        user_id=current_user.id,
    )

    # Clear semantic cache because the knowledge base has changed.
    semantic_cache.clear_semantic_cache()

    sample_previews = [
        schemas.ChunkPreview(
            chunk_index=c.chunk_index,
            content=c.content,
            metadata_json=c.metadata_json,
        )
        for c in chunks[:3]
    ]

    return schemas.IngestResponse(
        source_filename=file.filename or "untitled.txt",
        chunks_indexed=len(chunks),
        embedding_dimension=rag_service.EMBEDDING_DIM,
        sample_chunks=sample_previews,
    )


# --------------------------------------------------
# 6. PROTECTED: SEMANTIC VECTOR SEARCH
# --------------------------------------------------

@app.post(
    "/rag/search",
    response_model=schemas.VectorSearchResponse,
    tags=["RAG Knowledge Base"],
    summary="Retrieve top-k semantically similar chunks from pgvector",
    description=(
        "Embeds the user's natural language query and executes "
        "cosine similarity search against document_chunks, "
        "with optional source_filename filtering."
    ),
    responses={
        401: {"description": "Unauthorized access"},
    },
)
def search_knowledge_base(
    payload: schemas.VectorSearchRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    matches = rag_service.search_similar_chunks(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        source_filename=payload.source_filename,
    )

    return schemas.VectorSearchResponse(
        query=payload.query,
        results=matches,
    )


# --------------------------------------------------
# 7. PROTECTED: GROUNDED RAG QUESTION & ANSWER
# --------------------------------------------------

@app.post(
    "/rag/ask",
    response_model=schemas.AskResponse,
    tags=["RAG Knowledge Base"],
    summary="Answer questions using grounded RAG generation",
    description=(
        "Retrieves relevant document chunks from pgvector, "
        "filters them by minimum similarity, and generates "
        "grounded answer using the configured LLM provider (Ollama or OpenAI). "
        "Redis semantic caching can serve previously generated answers."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        502: {"model": schemas.ErrorResponse, "description": "LLM provider request failed"},
        503: {"model": schemas.ErrorResponse, "description": "LLM provider configuration error"},
    },
)

def ask_knowledge_base(
    payload: schemas.AskRequest,
    response: Response,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    result = rag_service.answer_question(
        db=db,
        question=payload.question,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        source_filename=payload.source_filename,
        use_cache=payload.use_cache,
    )

    response.headers["X-Semantic-Cache"] = (
        "HIT" if result.get("cache_hit", False) else "MISS"
    )

    return result

# --------------------------------------------------
# 8. PROTECTED: CLEAR REDIS SEMANTIC CACHE
# --------------------------------------------------

@app.delete(
    "/rag/cache",
    tags=["RAG Knowledge Base"],
    summary="Clear Redis semantic cache",
    description="Deletes all cached RAG responses from Redis.",
)
def clear_rag_cache(
    current_user: models.User = Depends(
        security.get_current_active_user
    ),
):
    deleted_count = semantic_cache.clear_semantic_cache()

    return {
        "message": "Semantic cache cleared successfully",
        "deleted_keys": deleted_count,
    }