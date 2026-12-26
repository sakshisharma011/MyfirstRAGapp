"""RAG step 1: turn a PDF into plain text, remembering where each page starts."""

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

import config


class PdfError(Exception):
    """A problem with the PDF. The message is safe to show to the user."""


@dataclass
class PageSpan:
    page: int  # 1-based page number
    start: int  # position of the page's first character in Document.text
    end: int


@dataclass
class Document:
    name: str
    text: str
    pages: list[PageSpan]
    page_count: int


def clean_text(text: str) -> str:
    """Tidy up whitespace and remove characters that can't be stored or displayed."""
    text = text.encode("utf-8", "ignore").decode("utf-8")
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)  # runs of spaces and tabs -> one space
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_document(name: str, page_texts: list[str]) -> Document:
    """Join the pages into one string and record which characters belong to which page."""
    parts: list[str] = []
    spans: list[PageSpan] = []
    position = 0
    for number, raw in enumerate(page_texts, start=1):
        text = clean_text(raw)
        if not text:
            continue
        if parts:
            position += 1  # the newline that joins the pages
        spans.append(PageSpan(number, position, position + len(text)))
        parts.append(text)
        position += len(text)
    return Document(name, "\n".join(parts), spans, len(page_texts))


def load_pdf(name: str, data: bytes) -> Document:
    if len(data) > config.MAX_PDF_MB * 1024 * 1024:
        raise PdfError(f"This file is larger than the {config.MAX_PDF_MB} MB limit.")
    if b"%PDF-" not in data[:1024]:
        raise PdfError("This file is not a PDF. Please upload a PDF document.")

    # pypdf can raise many different exceptions on damaged files, so catch them all.
    try:
        reader = PdfReader(io.BytesIO(data))
        # Some PDFs are encrypted but open with an empty password.
        locked = reader.is_encrypted and not reader.decrypt("")
        page_texts = [] if locked else [page.extract_text() or "" for page in reader.pages]
    except Exception:
        raise PdfError("This PDF could not be read. It may be corrupted.") from None

    if locked:
        raise PdfError("This PDF is password-protected. Remove the password and try again.")

    document = build_document(name, page_texts)
    if not document.text:
        raise PdfError(
            "No text could be extracted from this PDF. It may be a scanned document, "
            "which this app does not support."
        )
    return document
