"""Smoke: FlashRank CPU reranker."""

from flashrank import Ranker, RerankRequest

from app.core.config import get_settings

s = get_settings()
ranker = Ranker(model_name=s.RERANK_MODEL, cache_dir=str(s.CACHE_DIR / "models"))
passages = [
    {"id": "a", "text": "The company declared a quarterly dividend."},
    {"id": "b", "text": "Export controls on advanced chips could reduce data center revenue."},
    {"id": "c", "text": "Our headquarters are located in Santa Clara, California."},
]
req = RerankRequest(query="What are the risks from export restrictions?", passages=passages)
for r in ranker.rerank(req):
    print(r["id"], round(float(r["score"]), 4), r["text"][:60])
