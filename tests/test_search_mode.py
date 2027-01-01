"""The search flag picks the SQL function; no database is needed to check that."""
from unittest.mock import MagicMock

import pytest

import app.retrieval as retrieval


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_query", lambda text: [0.0])
    return MagicMock()


def test_default_search_calls_match_chunks(client):
    retrieval.retrieve_chunks(client, "q", match_count=3)
    client.rpc.assert_called_once_with(
        "match_chunks", {"query_embedding": [0.0], "match_count": 3}
    )


def test_hybrid_search_also_sends_the_question_text(client):
    retrieval.retrieve_chunks(client, "q", match_count=3, search="hybrid")
    client.rpc.assert_called_once_with(
        "match_chunks_hybrid",
        {"query_embedding": [0.0], "match_count": 3, "query_text": "q"},
    )


def test_unknown_search_mode_is_rejected(client):
    with pytest.raises(ValueError):
        retrieval.retrieve_chunks(client, "q", search="keyword")
    client.rpc.assert_not_called()
