"""Smoke: fastembed dense (bge-small-en-v1.5, 384 dims) + Qdrant/bm25 sparse."""

from fastembed import SparseTextEmbedding, TextEmbedding

from app.core.config import get_settings

s = get_settings()
cache = str(s.CACHE_DIR / "models")
docs = ["[NVDA | 10-Q | FY2026 Q3 | Item 1A] Export controls may limit data center sales."]

dense = TextEmbedding(s.DENSE_MODEL, cache_dir=cache)
vec = next(iter(dense.embed(docs)))
print(f"dense model={s.DENSE_MODEL} dims={len(vec)} first3={vec[:3].round(4).tolist()}")

sparse = SparseTextEmbedding(s.SPARSE_MODEL, cache_dir=cache)
sv = next(iter(sparse.embed(docs)))
print(f"sparse model={s.SPARSE_MODEL} nnz={len(sv.indices)} indices[:5]={sv.indices[:5].tolist()}")
qv = next(iter(sparse.query_embed("export controls")))
print(f"sparse query nnz={len(qv.indices)} values={qv.values.tolist()}")
