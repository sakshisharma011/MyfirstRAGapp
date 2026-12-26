"""All settings in one place, so models and defaults are easy to change."""

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Models (Cloudflare Workers AI) ---
EMBEDDING_MODEL = "@cf/baai/bge-base-en-v1.5"
# Chunks and questions must use the same pooling, or their vectors can't be compared.
EMBEDDING_POOLING = "cls"
ANSWER_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"

API_BASE_URL = "https://api.cloudflare.com/client/v4"
REQUEST_TIMEOUT_SECONDS = 90
EMBEDDING_BATCH_SIZE = 50
MAX_ANSWER_TOKENS = 1024

# --- Upload ---
# If you change this, also change maxUploadSize in .streamlit/config.toml.
MAX_PDF_MB = 50

# --- Chunking (all in characters) ---
CHUNK_SIZE_MIN, CHUNK_SIZE_MAX, CHUNK_SIZE_DEFAULT, CHUNK_SIZE_STEP = 100, 1500, 800, 50
OVERLAP_MAX, OVERLAP_DEFAULT, OVERLAP_STEP = 750, 150, 10
CHUNKS_PER_PAGE = 20

# --- Retrieval ---
TOP_K_MAX, TOP_K_DEFAULT = 10, 4
MIN_SIMILARITY_DEFAULT = 0.5
HISTORY_EXCHANGES = 3
CLOSEST_CHUNKS_SHOWN = 4

NOT_FOUND_MESSAGE = "Error: No answer to your question was found in the uploaded document."

ENV_FILE = Path(__file__).parent / ".env"


def get_credentials() -> tuple[str, str]:
    """Return (account_id, api_token) from .env. Either may be an empty string."""
    # override=True means edits to .env apply without restarting the app.
    load_dotenv(ENV_FILE, override=True)
    return (
        os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
        os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
    )
