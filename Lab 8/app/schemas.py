
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, EmailStr, Field


# Authentication schemas

class UserCreate(BaseModel):
    email: EmailStr
    password: str


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# RAG ingestion schemas

class ChunkPreview(BaseModel):
    chunk_index: int = Field(..., examples=[0])
    content: str = Field(
        ...,
        examples=["FastAPI is a modern, high-performance web framework for building APIs..."]
    )
    metadata_json: Dict[str, Any] = Field(
        ...,
        examples=[{"source": "ai_handbook.md", "chunk_index": 0}]
    )


class IngestResponse(BaseModel):
    source_filename: str = Field(..., examples=["ai_handbook.md"])
    chunks_indexed: int = Field(
        ...,
        description="Total number of vector chunks persisted in pgvector",
        examples=[12]
    )
    embedding_dimension: int = Field(default=384, examples=[384])
    sample_chunks: List[ChunkPreview]


# RAG vector search schemas

class VectorSearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description="Natural language search query",
        examples=["How does OAuth2 token expiration work?"]
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of top matching chunks to retrieve",
        examples=[3]
    )
    source_filename: Optional[str] = Field(
        None,
        description="Optional metadata filter by exact document filename",
        examples=["ai_handbook.md"]
    )


class RetrievedChunk(BaseModel):
    id: int
    source_filename: str
    chunk_index: int
    content: str
    metadata_json: Dict[str, Any]
    similarity_score: float = Field(
        ...,
        description="Cosine similarity score (0.0 to 1.0, higher is more relevant)",
        examples=[0.8642]
    )


class VectorSearchResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]
