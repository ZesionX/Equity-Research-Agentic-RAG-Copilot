"""Qdrant collection, payload indexes, embedding and upserts (SPEC.md, ingestion step 6)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from urllib.parse import urlsplit

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import Settings, get_settings
from app.ingest.sections import Chunk

log = logging.getLogger(__name__)

EMBED_BATCH = 64
UPSERT_BATCH = 128

PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "ticker": models.PayloadSchemaType.KEYWORD,
    "form_type": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
    "fiscal_period": models.PayloadSchemaType.KEYWORD,
    "section": models.PayloadSchemaType.KEYWORD,
    "filed_date": models.PayloadSchemaType.DATETIME,
    "accession_no": models.PayloadSchemaType.KEYWORD,  # not in SPEC: re-run bookkeeping
}

qdrant_retry = retry(
    retry=retry_if_exception_type(
        (ResponseHandlingException, UnexpectedResponse, httpx.TransportError)
    ),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    reraise=True,
)


def qdrant_port(url: str) -> int:
    """Port for a Qdrant URL: an explicit one, else 443 for https (Qdrant Cloud serves REST there;
    qdrant-client would default to 6333, which some networks block), else 6333."""
    parsed = urlsplit(url)
    if parsed.port:
        return parsed.port
    return 443 if parsed.scheme == "https" else 6333


def get_client(s: Settings | None = None) -> QdrantClient:
    s = s or get_settings()
    return QdrantClient(
        url=s.QDRANT_URL,
        port=qdrant_port(s.QDRANT_URL),
        api_key=s.QDRANT_API_KEY or None,
        timeout=60,
    )


@qdrant_retry
def ensure_collection(client: QdrantClient, name: str, dim: int) -> bool:
    """Create the hybrid collection and payload indexes if missing. Returns True if created."""
    created = False
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config={
                "dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        created = True
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(name, field, schema)  # idempotent
    return created


class Embedder:
    """FastEmbed dense (bge-small, 384-d) + BM25 sparse, models cached under data/cache/models."""

    def __init__(self, s: Settings | None = None):
        from fastembed import SparseTextEmbedding, TextEmbedding

        s = s or get_settings()
        cache = str(s.CACHE_DIR / "models")
        self.dense = TextEmbedding(s.DENSE_MODEL, cache_dir=cache)
        self.sparse = SparseTextEmbedding(s.SPARSE_MODEL, cache_dir=cache)

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], list[models.SparseVector]]:
        dense = [v.tolist() for v in self.dense.embed(list(texts), batch_size=EMBED_BATCH)]
        sparse = [
            models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())
            for v in self.sparse.embed(list(texts), batch_size=EMBED_BATCH)
        ]
        return dense, sparse


def _accession_filter(accession_no: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key="accession_no", match=models.MatchValue(value=accession_no))
        ]
    )


@qdrant_retry
def count_accession(client: QdrantClient, name: str, accession_no: str) -> int:
    return client.count(name, count_filter=_accession_filter(accession_no), exact=True).count


@qdrant_retry
def delete_accession(client: QdrantClient, name: str, accession_no: str) -> None:
    client.delete(
        name, points_selector=models.FilterSelector(filter=_accession_filter(accession_no))
    )


@qdrant_retry
def _upsert(client: QdrantClient, name: str, points: list[models.PointStruct]) -> None:
    client.upsert(name, points=points, wait=True)


def upsert_chunks(
    client: QdrantClient, name: str, chunks: Sequence[Chunk], embedder: Embedder
) -> int:
    """Embed and upsert chunks; point IDs are deterministic, so re-upserting is idempotent."""
    if not chunks:
        return 0
    dense, sparse = embedder.embed([c.text for c in chunks])
    points = [
        models.PointStruct(id=c.id, vector={"dense": d, "bm25": sp}, payload=c.payload)
        for c, d, sp in zip(chunks, dense, sparse, strict=True)
    ]
    for i in range(0, len(points), UPSERT_BATCH):
        _upsert(client, name, points[i : i + UPSERT_BATCH])
    return len(points)


@qdrant_retry
def counts_by(client: QdrantClient, name: str, ticker: str, form_type: str) -> int:
    flt = models.Filter(
        must=[
            models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker)),
            models.FieldCondition(key="form_type", match=models.MatchValue(value=form_type)),
        ]
    )
    return client.count(name, count_filter=flt, exact=True).count
