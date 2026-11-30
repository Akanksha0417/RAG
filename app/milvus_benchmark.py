

from pymilvus import MilvusClient, DataType

from . import models
from .rag_service import embeddings_model, EMBEDDING_DIM


MILVUS_DB_PATH = "/tmp/ai_track_milvus_bench.db"
MILVUS_COLLECTION = "rag_benchmark_chunks"


def get_milvus_client():
    """Create a local Milvus Lite client."""
    return MilvusClient(uri=MILVUS_DB_PATH)


def sync_chunks_to_milvus(db):
    """
    Copy the existing PostgreSQL document chunks and their stored
    embeddings into Milvus. Rebuild the benchmark collection each run.
    """
    client = get_milvus_client()

    if client.has_collection(MILVUS_COLLECTION):
        client.drop_collection(MILVUS_COLLECTION)

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)

    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
    )
    schema.add_field(
        field_name="source_filename",
        datatype=DataType.VARCHAR,
        max_length=512,
    )
    schema.add_field(
        field_name="chunk_index",
        datatype=DataType.INT64,
    )
    schema.add_field(
        field_name="content",
        datatype=DataType.VARCHAR,
        max_length=65535,
    )
    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=EMBEDDING_DIM,
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="FLAT",
        metric_type="COSINE",
    )

    client.create_collection(
        collection_name=MILVUS_COLLECTION,
        schema=schema,
        index_params=index_params,
    )

    chunks = db.query(models.DocumentChunk).all()

    if not chunks:
        return client, 0

    records = []

    for chunk in chunks:
        records.append(
            {
                "id": chunk.id,
                "source_filename": chunk.source_filename,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "vector": chunk.embedding,
            }
        )

    client.insert(
        collection_name=MILVUS_COLLECTION,
        data=records,
    )

    return client, len(records)


def search_milvus(
    client,
    query: str,
    top_k: int = 3,
    source_filename: str = None,
):
    """Search Milvus using the same embedding model and metadata filter."""
    query_vector = embeddings_model.embed_query(query)

    search_filter = ""

    if source_filename:
        safe_filename = source_filename.replace("\\", "\\\\").replace('"', '\\"')
        search_filter = f'source_filename == "{safe_filename}"'

    results = client.search(
        collection_name=MILVUS_COLLECTION,
        data=[query_vector],
        anns_field="vector",
        limit=top_k,
        filter=search_filter,
        output_fields=[
            "source_filename",
            "chunk_index",
            "content",
        ],
        search_params={
            "metric_type": "COSINE",
            "params": {},
        },
    )

    matches = []

    for hit in results[0]:
        entity = hit["entity"]

        matches.append(
            {
                "id": hit["id"],
                "source_filename": entity["source_filename"],
                "chunk_index": entity["chunk_index"],
                "content": entity["content"],
                "similarity_score": round(float(hit["distance"]), 4),
            }
        )

    return matches
