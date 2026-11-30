
import hashlib
import json
import logging
import os
import uuid

import numpy as np
import redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

INDEX_NAME = "idx:rag_semantic_cache"
CACHE_PREFIX = "rag:semcache:"
CACHE_TTL = 3600
EMBEDDING_DIM = 384
SIMILARITY_THRESHOLD = 0.12

redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=False,
)


def _get_scope_tag(source_scope: str) -> str:
    """Create a safe, consistent Redis tag for a source scope."""
    return hashlib.sha256(
        source_scope.encode("utf-8")
    ).hexdigest()


def ensure_semantic_index():
    """Create the RediSearch vector index if it does not exist."""
    try:
        redis_client.ft(INDEX_NAME).info()
        return
    except ResponseError as exc:
        if "unknown index name" not in str(exc).lower():
            raise

    schema = (
        TextField("question"),
        TagField("source_scope"),
        TextField("response_json"),
        VectorField(
            "embedding",
            "FLAT",
            {
                "TYPE": "FLOAT32",
                "DIM": EMBEDDING_DIM,
                "DISTANCE_METRIC": "COSINE",
            },
        ),
    )

    definition = IndexDefinition(
        prefix=[CACHE_PREFIX],
        index_type=IndexType.HASH,
    )

    try:
        redis_client.ft(INDEX_NAME).create_index(
            schema,
            definition=definition,
        )
        logger.info("Created Redis semantic cache index.")
    except ResponseError as exc:
        if "already exists" not in str(exc).lower():
            raise


def get_cached_response(
    question: str,
    embedding: list,
    source_scope: str = "all",
):
    """
    Search for a semantically similar cached question.

    Returns (cached_response, similarity) on a hit,
    or (None, None) on a miss.
    """
    ensure_semantic_index()

    vector = np.asarray(embedding, dtype=np.float32)

    if vector.size != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM} embedding values, "
            f"received {vector.size}."
        )

    scope_tag = _get_scope_tag(source_scope)

    query = (
        Query(
            f"@source_scope:{{{scope_tag}}}"
            "=>[KNN 1 @embedding $vector AS vector_distance]"
        )
        .sort_by("vector_distance")
        .return_fields(
            "question",
            "response_json",
            "vector_distance",
        )
        .dialect(2)
    )

    results = redis_client.ft(INDEX_NAME).search(
        query,
        query_params={
            "vector": vector.tobytes(),
        },
    )

    if not results.docs:
        return None, None

    result = results.docs[0]
    distance = float(result.vector_distance)

    if distance > SIMILARITY_THRESHOLD:
        return None, None

    cached_response = json.loads(result.response_json)

    # Convert cosine distance into a similarity score.
    similarity = 1.0 - distance

    return cached_response, similarity


def store_cached_response(
    question: str,
    embedding: list,
    response: dict,
    source_scope: str = "all",
):
    """Store a grounded RAG response with a one-hour TTL."""
    ensure_semantic_index()

    vector = np.asarray(embedding, dtype=np.float32)

    if vector.size != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM} embedding values, "
            f"received {vector.size}."
        )

    if hasattr(response, "model_dump"):
        response = response.model_dump()

    cache_key = f"{CACHE_PREFIX}{uuid.uuid4().hex}"

    redis_client.hset(
        cache_key,
        mapping={
            "question": question,
            "source_scope": _get_scope_tag(source_scope),
            "response_json": json.dumps(response),
            "embedding": vector.tobytes(),
        },
    )

    redis_client.expire(cache_key, CACHE_TTL)


def clear_semantic_cache():
    """Delete all semantic cache entries without deleting the index."""
    deleted_count = 0

    for key in redis_client.scan_iter(
        match=f"{CACHE_PREFIX}*",
        count=100,
    ):
        deleted_count += redis_client.delete(key)

    return deleted_count
