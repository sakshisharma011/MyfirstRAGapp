"""Talks to Cloudflare Workers AI. Every failure becomes a clear CloudflareError."""

import json
from collections.abc import Callable

import requests

import config


class CloudflareError(Exception):
    """A problem calling Cloudflare. The message is safe to show to the user."""


class ModelResponseError(CloudflareError):
    """The model replied, but not in the format we asked for."""


CREDENTIALS_MESSAGE = (
    "Cloudflare rejected your credentials. Check CLOUDFLARE_ACCOUNT_ID and "
    "CLOUDFLARE_API_TOKEN in your .env file, and that the token has "
    "Workers AI Read and Edit permissions."
)
BAD_RESPONSE_MESSAGE = "The AI model returned an invalid response. Please try asking again."


def _error_from_response(status: int, body: object) -> CloudflareError:
    """Translate a failed response. Only our own wording is ever shown."""
    errors = body.get("errors") if isinstance(body, dict) else None
    errors = [e for e in errors if isinstance(e, dict)] if isinstance(errors, list) else []
    codes = {e.get("code") for e in errors}
    details = " ".join(str(e.get("message", "")) for e in errors).lower()

    if "json mode" in details:
        return ModelResponseError(BAD_RESPONSE_MESSAGE)
    if 4006 in codes or "daily free allocation" in details:
        return CloudflareError(
            "You have used up Cloudflare's free daily allowance. It resets at 00:00 UTC."
        )
    if status == 429:
        return CloudflareError("Cloudflare is receiving too many requests. Wait a minute, then retry.")
    # 7003 is what Cloudflare returns when the account ID in the URL is wrong.
    if status in (401, 403) or codes & {7003, 10000}:
        return CloudflareError(CREDENTIALS_MESSAGE)
    if status >= 500:
        return CloudflareError("Cloudflare is having a temporary problem. Please try again shortly.")
    return CloudflareError(
        f"Cloudflare could not process the request (HTTP {status}). "
        "Check that the model names in config.py are still available."
    )


class CloudflareClient:
    def __init__(self, account_id: str, api_token: str):
        if not account_id or not api_token:
            raise CloudflareError(
                "Cloudflare credentials are missing. Add CLOUDFLARE_ACCOUNT_ID and "
                "CLOUDFLARE_API_TOKEN to your .env file (see README.md)."
            )
        self._url = f"{config.API_BASE_URL}/accounts/{account_id}/ai/run/"
        self._headers = {"Authorization": f"Bearer {api_token}"}

    def _run(self, model: str, payload: dict) -> dict:
        # "from None" keeps the original error, which contains the account ID, out of logs.
        try:
            response = requests.post(
                self._url + model,
                headers=self._headers,
                json=payload,
                timeout=config.REQUEST_TIMEOUT_SECONDS,
            )
        except requests.Timeout:
            raise CloudflareError("Cloudflare took too long to respond. Please try again.") from None
        except (requests.RequestException, UnicodeError):
            raise CloudflareError(
                "Could not reach Cloudflare. Check your internet connection and your .env file."
            ) from None

        try:
            body = response.json()
        except ValueError:
            body = None
        if not response.ok or (isinstance(body, dict) and body.get("success") is False):
            raise _error_from_response(response.status_code, body)
        if not isinstance(body, dict) or not isinstance(body.get("result"), dict):
            raise ModelResponseError(BAD_RESPONSE_MESSAGE)
        return body["result"]

    def embed(
        self, texts: list[str], on_progress: Callable[[int, int], None] | None = None
    ) -> list[list[float]]:
        """Turn texts into vectors, in batches."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), config.EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + config.EMBEDDING_BATCH_SIZE]
            result = self._run(
                config.EMBEDDING_MODEL, {"text": batch, "pooling": config.EMBEDDING_POOLING}
            )
            data = result.get("data")
            if not isinstance(data, list) or len(data) != len(batch):
                raise CloudflareError("Cloudflare returned incomplete embeddings. Please try again.")
            vectors.extend(data)
            if on_progress:
                on_progress(len(vectors), len(texts))
        return vectors

    def chat_json(self, messages: list[dict], schema: dict) -> dict:
        """Ask the chat model for a reply that follows a JSON schema."""
        result = self._run(
            config.ANSWER_MODEL,
            {
                "messages": messages,
                "response_format": {"type": "json_schema", "json_schema": schema},
                "max_tokens": config.MAX_ANSWER_TOKENS,
                "temperature": 0,
            },
        )
        reply = result.get("response")
        # The reply can arrive already parsed or as a JSON string.
        if isinstance(reply, str):
            try:
                reply = json.loads(reply)
            except ValueError:
                reply = None
        if not isinstance(reply, dict):
            raise ModelResponseError(BAD_RESPONSE_MESSAGE)
        return reply
