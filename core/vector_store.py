
from qdrant_client import QdrantClient
from qdrant_client import models

from config import VECTOR_DIR, EMBEDDING_MODEL
from core.relevance import get_embedding_model


COLLECTION_NAME = "scholarflow_demo_v2"


def connect_database():

    return QdrantClient(
        path=str(VECTOR_DIR)
    )


def prepare_chunks(chunks, model):

    prepared = []

    def split_chunk(chunk, words):

        text = " ".join(words)

        token_count = len(
            model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

        if token_count > model.max_seq_length:

            if len(words) <= 1:
                raise ValueError("Chunk exceeds token limit.")

            middle = len(words) // 2

            split_chunk(chunk, words[:middle])
            split_chunk(chunk, words[middle:])

        else:

            prepared.append({
                **chunk,
                "text": text,
                "token_count": token_count,
                "evidence_id": f"E{len(prepared) + 1}"
            })

    for chunk in chunks:

        words = chunk["text"].split()

        if words:
            split_chunk(chunk, words)

    return prepared


def index_documents(chunks):

    if not chunks:
        raise ValueError("No chunks available for indexing.")

    model = get_embedding_model()

    chunks = prepare_chunks(chunks, model)

    texts = [
        chunk["text"] for chunk in chunks
    ]

    print("Generating document embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    dimension = embeddings.shape[1]

    client = connect_database()

    try:

        if client.collection_exists(COLLECTION_NAME):

            client.delete_collection(COLLECTION_NAME)

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE
            )
        )

        points = []

        for i, chunk in enumerate(chunks):

            point = models.PointStruct(
                id=i + 1,
                vector=embeddings[i].tolist(),
                payload={
                    **chunk,
                    "embedding_model": EMBEDDING_MODEL
                }
            )

            points.append(point)

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        expected_count = len(chunks)

        print("Expected indexed chunks:", expected_count)
        print("Actual indexed chunks:", count)

        if count != expected_count:

            raise RuntimeError(
                "Index integrity check failed: "
                "unexpected number of records."
            )

        print("Index integrity check passed!")

        return {
            "collection": COLLECTION_NAME,
            "dimension": dimension,
            "indexed_chunks": count,
            "max_sequence_length": model.max_seq_length
        }

    finally:

        client.close()


def retrieve_evidence(query, limit=5, paper_id=None):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    query_filter = None

    if paper_id:

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="paper_id",
                    match=models.MatchValue(
                        value=paper_id
                    )
                )
            ]
        )

    client = connect_database()

    try:

        if not client.collection_exists(COLLECTION_NAME):
            raise ValueError("Index documents first.")

        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            query_filter=query_filter,
            limit=limit,
            with_payload=True
        )

        results = []

        for point in response.points:

            results.append({
                **point.payload,
                "similarity_score": round(
                    float(point.score), 4
                )
            })

        return results

    finally:

        client.close()
