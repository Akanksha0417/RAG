import os
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

import io
from typing import List, Dict, Any, Optional, Tuple
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from . import models
from . import semantic_cache

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Initialize embedding model once at module load
embeddings_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n\n", "\n", ". ", " ", ""],
)

async def extract_text_from_upload(file: UploadFile) -> List[Tuple[str, Dict[str, Any]]]:
    filename = file.filename or "untitled.txt"
    ext = filename.lower().split(".")[-1]
    raw_bytes = await file.read()

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if ext in {"txt", "md"}:
        text_content = raw_bytes.decode("utf-8", errors="ignore")
        return [(text_content, {"source": filename, "file_type": ext, "page": 1})]

    if ext == "pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append((page_text, {"source": filename, "file_type": "pdf", "page": idx}))
        if not pages:
            raise HTTPException(status_code=400, detail="No extractable text found in PDF")
        return pages

    raise HTTPException(
        status_code=400,
        detail="Unsupported file type. Please upload .txt, .md, or .pdf files.",
    )

async def ingest_document(
    db: Session, file: UploadFile, user_id: int
) -> List[models.DocumentChunk]:
    pages = await extract_text_from_upload(file)
    filename = file.filename or "untitled.txt"

    chunk_texts: List[str] = []
    chunk_metadatas: List[Dict[str, Any]] = []

    global_idx = 0
    for page_text, base_meta in pages:
        splits = text_splitter.split_text(page_text)
        for split in splits:
            if split.strip():
                meta = {**base_meta, "chunk_index": global_idx, "char_count": len(split)}
                chunk_texts.append(split)
                chunk_metadatas.append(meta)
                global_idx += 1

    if not chunk_texts:
        raise HTTPException(status_code=400, detail="Document produced zero valid text chunks")

    # Batch-generate 384-dim embeddings for all chunks
    vectors = embeddings_model.embed_documents(chunk_texts)

    db_chunks = [
        models.DocumentChunk(
            source_filename=filename,
            chunk_index=meta["chunk_index"],
            content=text,
            metadata_json=meta,
            uploaded_by=user_id,
            embedding=vec,
        )
        for text, meta, vec in zip(chunk_texts, chunk_metadatas, vectors)
    ]

    db.add_all(db_chunks)
    db.commit()
    for chunk in db_chunks:
        db.refresh(chunk)

    return db_chunks

def search_similar_chunks(
    db: Session,
    query: str,
    top_k: int = 3,
    source_filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    query_vector = embeddings_model.embed_query(query)
    distance_expr = models.DocumentChunk.embedding.cosine_distance(query_vector)

    stmt = db.query(models.DocumentChunk, distance_expr.label("distance"))
    if source_filename:
        stmt = stmt.filter(models.DocumentChunk.source_filename == source_filename)

    rows = stmt.order_by(distance_expr.asc()).limit(top_k).all()

    results = []
    for chunk, distance in rows:
        similarity = round(max(0.0, 1.0 - float(distance)), 4)
        results.append(
            {
                "id": chunk.id,
                "source_filename": chunk.source_filename,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "metadata_json": chunk.metadata_json,
                "similarity_score": similarity,
            }
        )
    return results


LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.2:1b")

RAG_SYSTEM_PROMPT = """
You are a precise enterprise knowledge assistant for the AI Engineering team.
Answer the user's question using ONLY the verified context chunks provided below.

Strict Rules:
1. Do NOT use outside knowledge or speculate beyond the provided context.
2. If the context does not contain sufficient information to answer the question, respond exactly with:
   "I do not have enough information in the uploaded knowledge base to answer that question."
3. Cite the source filename and chunk index inline when stating facts (e.g., [engineering_policy.md, Chunk #0]).
4. Keep the answer clear, structured, and concise.

Context Chunks:
{context}
"""

rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)

def _get_llm():
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    if provider == "ollama":
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://host.docker.internal:11434",
            ),
            temperature=0.0,
        )

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not api_key or api_key == "sk-your-openai-api-key-here":
            raise HTTPException(
                status_code=503,
                detail="OpenAI API key is missing.",
            )

        return ChatOpenAI(
            model=LLM_MODEL_NAME,
            temperature=0.0,
            api_key=api_key,
        )

    raise HTTPException(
        status_code=500,
        detail="Invalid LLM_PROVIDER. Use 'ollama' or 'openai'.",
    )

def format_context_for_llm(chunks: List[Dict[str, Any]]) -> str:
    formatted_chunks = []

    for chunk in chunks:
        formatted_chunks.append(
            f"[Source: {chunk['source_filename']} | "
            f"Chunk #{chunk['chunk_index']} | "
            f"Similarity: {chunk['similarity_score']}]\n"
            f"{chunk['content']}"
        )

    return "\n\n---\n\n".join(formatted_chunks)

def _log_rag_evaluation(
    db: Session,
    user_id: int,
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    generated_answer: str,
    retrieval_latency_ms: float,
    total_latency_ms: float,
) -> None:
    try:
        evaluation = models.RagEvalLog(
            user_id=user_id,
            question=question,
            retrieved_chunks_json=retrieved_chunks,
            generated_answer=generated_answer,
            retrieval_latency_ms=retrieval_latency_ms,
            total_latency_ms=total_latency_ms,
        )

        db.add(evaluation)
        db.commit()

    except SQLAlchemyError:
        db.rollback()
        raise

def answer_question(
    db: Session,
    question: str,
    user_id: int,
    top_k: int = 3,
    min_similarity: float = 0.30,
    source_filename: Optional[str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    start_time = time.perf_counter()

    # Use the filename as the cache scope, or "all" for the full knowledge base.
    source_scope = source_filename or "all"
    query_embedding = None

    # Step 1: Check semantic cache before searching PostgreSQL.
    if use_cache:
        try:
            query_embedding = embeddings_model.embed_query(question)

            cached_response, cache_similarity = (
                semantic_cache.get_cached_response(
                    question=question,
                    embedding=query_embedding,
                    source_scope=source_scope,
                )
            )

            if cached_response is not None:
                cached_response["question"] = question
                cached_response["cache_hit"] = True
                cached_response["cache_similarity"] = cache_similarity
                cached_response["latency_ms"] = round(
                    (time.perf_counter() - start_time) * 1000, 2
                )

                return cached_response

        except Exception:
            # If Redis is unavailable, continue with normal RAG.
            pass

    # Step 2: Normal Lab 9 PostgreSQL retrieval.
    retrieval_start = time.perf_counter()
    retrieved_chunks = search_similar_chunks(
        db=db,
        query=question,
        top_k=top_k,
        source_filename=source_filename,
    )
    retrieval_latency_ms = round(
        (time.perf_counter() - retrieval_start) * 1000, 2
    )
    qualified_chunks = [
        chunk
        for chunk in retrieved_chunks
        if chunk["similarity_score"] >= min_similarity
    ]

    abstention = (
        "I do not have enough information in the uploaded knowledge base "
        "to answer that question."
    )

    # Step 3: Abstain if no chunks meet the similarity threshold.
    if not qualified_chunks:
        provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        model_used = (
            os.getenv("OLLAMA_MODEL", "llama3.2:1b")
            if provider == "ollama"
            else LLM_MODEL_NAME
        )

        total_latency_ms = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        response = {
            "question": question,
            "answer": abstention,
            "citations": [],
            "model_used": model_used,
            "latency_ms": total_latency_ms,
            "cache_hit": False,
            "cache_similarity": None,
        }

        _log_rag_evaluation(
            db=db,
            user_id=user_id,
            question=question,
            retrieved_chunks=retrieved_chunks,
            generated_answer=abstention,
            retrieval_latency_ms=retrieval_latency_ms,
            total_latency_ms=total_latency_ms,
        )

        return response
    
    # Step 4: Generate an answer using only qualified context.
    context = format_context_for_llm(qualified_chunks)

    try:
        llm = _get_llm()
        rag_chain = rag_prompt | llm | StrOutputParser()

        answer_text = rag_chain.invoke(
            {
                "context": context,
                "question": question,
            }
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM provider request failed: {str(exc)}",
        )

    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    model_used = (
        os.getenv("OLLAMA_MODEL", "llama3.2:1b")
        if provider == "ollama"
        else LLM_MODEL_NAME
    )

    response = {
        "question": question,
        "answer": answer_text.strip(),
        "citations": qualified_chunks,
        "model_used": model_used,
        "latency_ms": round(
            (time.perf_counter() - start_time) * 1000, 2
        ),
        "cache_hit": False,
        "cache_similarity": None,
    }

    # Step 5: Cache only grounded answers with citations.
    total_latency_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    response["latency_ms"] = total_latency_ms

    _log_rag_evaluation(
        db=db,
        user_id=user_id,
        question=question,
        retrieved_chunks=retrieved_chunks,
        generated_answer=answer_text.strip(),
        retrieval_latency_ms=retrieval_latency_ms,
        total_latency_ms=total_latency_ms,
    )

    if use_cache and query_embedding is not None and response["citations"]:
        try:
            semantic_cache.store_cached_response(
                question=question,
                embedding=query_embedding,
                response=response,
                source_scope=source_scope,
            )
        except Exception:
            # A cache failure must not prevent a valid RAG response.
            pass

    return response
