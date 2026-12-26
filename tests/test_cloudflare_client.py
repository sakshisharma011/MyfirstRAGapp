import pytest
import requests

import cloudflare_client
import config
from cloudflare_client import CloudflareClient, CloudflareError, ModelResponseError


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self.ok, self._body = status, status < 400, body

    def json(self):
        if self._body is None:
            raise ValueError
        return self._body


@pytest.fixture
def post(monkeypatch):
    """Replace the network with prepared responses, and record the requests."""
    calls, responses = [], []

    def fake_post(url, **kwargs):
        calls.append(kwargs["json"])
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(cloudflare_client.requests, "post", fake_post)
    return calls, responses


def error(code, message=""):
    return {"success": False, "errors": [{"code": code, "message": message}]}


@pytest.mark.parametrize(
    "response, expected",
    [
        (FakeResponse(401, error(10000)), "credentials"),
        (FakeResponse(404, error(7003)), "credentials"),
        (FakeResponse(429, error(4006, "you have used up your daily free allocation")), "allowance"),
        (FakeResponse(429, error(3040)), "too many requests"),
        (FakeResponse(502, None), "temporary problem"),
        (FakeResponse(400, None), "HTTP 400"),
        (requests.Timeout("my-account"), "too long"),
        (requests.ConnectionError("my-account"), "Could not reach"),
    ],
)
def test_failures_give_clear_errors(post, response, expected):
    post[1].append(response)
    with pytest.raises(CloudflareError, match=expected) as caught:
        CloudflareClient("my-account", "my-token").embed(["a"])
    assert "my-account" not in str(caught.value) and "my-token" not in str(caught.value)


def test_missing_credentials():
    with pytest.raises(CloudflareError, match="missing"):
        CloudflareClient("", "")


def test_embeddings_are_batched(post, monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_BATCH_SIZE", 2)
    calls, responses = post
    responses += [
        FakeResponse(200, {"result": {"data": [[1], [2]]}}),
        FakeResponse(200, {"result": {"data": [[3]]}}),
    ]
    progress = []
    vectors = CloudflareClient("a", "t").embed(["a", "b", "c"], lambda *p: progress.append(p))
    assert vectors == [[1], [2], [3]]
    assert [c["text"] for c in calls] == [["a", "b"], ["c"]]
    assert all(c["pooling"] == "cls" for c in calls)
    assert progress == [(2, 3), (3, 3)]


@pytest.mark.parametrize("reply", [{"found": False}, '{"found": false}'])
def test_chat_accepts_parsed_or_text_json(post, reply):
    post[1].append(FakeResponse(200, {"result": {"response": reply}}))
    assert CloudflareClient("a", "t").chat_json([], {}) == {"found": False}


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, {"result": {"response": "not json"}}),
        FakeResponse(200, {"result": {}}),
        FakeResponse(400, error(5024, "JSON Mode couldn't be met")),
    ],
)
def test_bad_chat_replies(post, response):
    post[1].append(response)
    with pytest.raises(ModelResponseError):
        CloudflareClient("a", "t").chat_json([], {})
