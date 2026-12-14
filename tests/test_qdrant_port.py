import pytest

from app.ingest.index import qdrant_port


@pytest.mark.parametrize(
    ("url", "port"),
    [
        ("http://localhost:6333", 6333),
        ("http://qdrant:6333", 6333),
        ("https://abc.eu-central-1-0.aws.cloud.qdrant.io", 443),
        ("https://abc.eu-central-1-0.aws.cloud.qdrant.io:6333", 6333),
        ("https://abc.cloud.qdrant.io:443/", 443),
        ("http://localhost", 6333),
    ],
)
def test_qdrant_port(url, port):
    assert qdrant_port(url) == port
