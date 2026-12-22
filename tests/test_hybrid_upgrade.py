import pytest
from doubtdesk.retrieval.hybrid import reciprocal_rank_fusion
from doubtdesk.memory.store import (
    claim_or_check_conversation, save_exchange,
    ConversationLimitReached, delete_user_conversation,
    list_user_conversations, get_user_recent_exchanges,
)


def test_rrf_merges_dense_and_bm25_without_duplicate_chunks():
    a = {"chunk_id": "a", "text": "first", "doc_id": "doc", "page_number": 1, "distance": 0.1}
    b = {"chunk_id": "b", "text": "second", "doc_id": "doc", "page_number": 2}
    c = {"chunk_id": "c", "text": "third", "doc_id": "doc", "page_number": 3}
    result = reciprocal_rank_fusion([[a, b], [b, a, c]], top_k=3)
    assert [chunk["chunk_id"] for chunk in result] == ["a", "b", "c"] or [chunk["chunk_id"] for chunk in result] == ["b", "a", "c"]
    assert len({chunk["chunk_id"] for chunk in result}) == 3
    assert result[0]["rrf_score"] > result[2]["rrf_score"]


def test_conversation_limit_preserves_existing_history_and_rejects_new(tmp_path):
    assert claim_or_check_conversation("first", "u", max_conversations=2)
    save_exchange("first", "first question", "first answer", [], "grounded", user_id="u")
    assert claim_or_check_conversation("second", "u", max_conversations=2)
    assert claim_or_check_conversation("first", "u", max_conversations=2)

    with pytest.raises(ConversationLimitReached, match="2-conversation limit"):
        claim_or_check_conversation("third", "u", max_conversations=2)

    assert {row["conversation_id"] for row in list_user_conversations("u")} == {"first", "second"}
    assert get_user_recent_exchanges("first", "u")[0]["answer"] == "first answer"
    assert delete_user_conversation("second", "u")
    assert claim_or_check_conversation("third", "u", max_conversations=2)
    assert not claim_or_check_conversation("second", "u", max_conversations=2)
