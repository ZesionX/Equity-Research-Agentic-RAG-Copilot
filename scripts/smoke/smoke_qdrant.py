"""Smoke: qdrant-client hybrid collection (named dense + bm25 sparse w/ IDF), filter, RRF query."""

from qdrant_client import QdrantClient, models

from app.core.config import get_settings
from app.ingest.index import qdrant_port

s = get_settings()
client = QdrantClient(
    url=s.QDRANT_URL, port=qdrant_port(s.QDRANT_URL), api_key=s.QDRANT_API_KEY or None, timeout=15
)
name = "smoke_test"
if client.collection_exists(name):
    client.delete_collection(name)
client.create_collection(
    name,
    vectors_config={"dense": models.VectorParams(size=4, distance=models.Distance.COSINE)},
    sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
)
client.create_payload_index(name, "ticker", models.PayloadSchemaType.KEYWORD)
pts = [
    models.PointStruct(
        id=i,
        vector={
            "dense": [i, 1, 0, 1],
            "bm25": models.SparseVector(indices=[1, i + 2], values=[1.0, 1.0]),
        },
        payload={"ticker": t},
    )
    for i, t in enumerate(["NVDA", "AAPL", "NVDA"])
]
client.upsert(name, pts)
flt = models.Filter(
    must=[models.FieldCondition(key="ticker", match=models.MatchValue(value="NVDA"))]
)
res = client.query_points(
    name,
    prefetch=[
        models.Prefetch(query=[1, 1, 0, 1], using="dense", filter=flt, limit=10),
        models.Prefetch(
            query=models.SparseVector(indices=[1], values=[1.0]), using="bm25", filter=flt, limit=10
        ),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=10,
    with_payload=True,
)
print("server version:", client.info().version)
print("RRF results:", [(p.id, p.payload["ticker"], round(p.score, 3)) for p in res.points])
client.delete_collection(name)
