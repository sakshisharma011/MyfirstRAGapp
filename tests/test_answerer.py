import pytest

from answerer import Exchange, ask
from chunker import Chunk
from cloudflare_client import ModelResponseError
from retriever import VectorIndex

INDEX = VectorIndex(
    [Chunk(1, "Refunds take 14 days.", [1], 0), Chunk(2, "Cats sleep a lot.", [2], 0)],
    [[1, 0], [0, 1]],
)
GOOD = {"found": True, "answer": "14 days.", "chunk_numbers": [1]}


class FakeClient:
    """Stands in for Cloudflare: returns prepared replies and records what was sent."""

    def __init__(self, *replies, vector=(1, 0)):
        self.replies = list(replies)
        self.vector = list(vector)
        self.sent = []
        self.embedded = []

    def embed(self, texts):
        self.embedded += texts
        return [self.vector for _ in texts]

    def chat_json(self, messages, schema):
        self.sent.append(messages[-1]["content"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def run(client, question="How long do refunds take?", history=(), minimum=0.5):
    return ask(client, INDEX, question, list(history), top_k=4, min_similarity=minimum)


def test_answer_with_sources():
    client = FakeClient(GOOD)
    result = run(client)
    assert result.found and result.answer == "14 days."
    assert [s.chunk.number for s in result.sources] == [1]
    # The chunk below the minimum similarity must not be sent.
    assert "Refunds" in client.sent[0] and "Cats" not in client.sent[0]


def test_nothing_similar_skips_the_model():
    client = FakeClient(vector=(-1, -1))
    result = run(client)
    assert not result.found and result.answer == ""
    assert client.sent == []
    assert len(result.closest) == 2


def test_model_says_not_found():
    result = run(FakeClient({"found": False, "answer": "A guess", "chunk_numbers": []}))
    assert not result.found and result.answer == ""


BAD_REPLIES = [
    {},
    {"found": "true", "answer": "x", "chunk_numbers": [1]},
    {"found": True, "answer": " ", "chunk_numbers": [1]},
    {"found": True, "answer": "x", "chunk_numbers": []},
    {"found": True, "answer": "x", "chunk_numbers": [2]},  # exists, but was not sent
    {"found": True, "answer": "x", "chunk_numbers": [True]},
    ModelResponseError("bad"),
]


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_invalid_reply_is_retried_once(bad):
    assert run(FakeClient(bad, GOOD)).found


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_two_invalid_replies_raise(bad):
    client = FakeClient(bad, bad, GOOD)
    with pytest.raises(ModelResponseError):
        run(client)
    assert len(client.sent) == 2


def test_follow_up_is_rewritten_before_searching():
    client = FakeClient({"standalone_question": "Why do refunds take 14 days?"}, GOOD)
    result = run(client, "Why?", [Exchange("How long do refunds take?", "EARLIER ANSWER")])
    assert client.embedded == ["Why do refunds take 14 days?"]
    assert result.searched_for == "Why do refunds take 14 days?"
    # Earlier answers help with rewriting, but are never evidence for the answer.
    assert "EARLIER ANSWER" in client.sent[0]
    assert "EARLIER ANSWER" not in client.sent[1]


def test_only_last_three_exchanges_are_used():
    client = FakeClient({"standalone_question": "Q"}, GOOD)
    run(client, "Why?", [Exchange(f"question-{i}", None) for i in range(5)])
    assert "question-1" not in client.sent[0] and "question-2" in client.sent[0]
