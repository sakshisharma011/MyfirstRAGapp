"""RAG step 2: split the text into overlapping chunks.

A chunk is always an exact slice of the original text, so page numbers and
overlaps are worked out from positions rather than guessed.
"""

import re
from dataclasses import dataclass

from pdf_loader import Document

SENTENCE_END = re.compile(r"[.!?][\"')\]\u201d\u2019]*(?=\s)")


@dataclass
class Chunk:
    number: int  # 1-based
    text: str
    pages: list[int]
    overlap: int  # how many leading characters are repeated from the previous chunk

    @property
    def page_label(self) -> str:
        if len(self.pages) == 1:
            return f"page {self.pages[0]}"
        return f"pages {self.pages[0]}-{self.pages[-1]}"


def _find_break(text: str, earliest: int, latest: int) -> int:
    """Best place to end a chunk between two positions: paragraph, sentence, then word."""
    paragraph = text.rfind("\n\n", earliest, latest + 2)
    if paragraph != -1:
        return paragraph

    sentence_ends = [
        match.end()
        for match in SENTENCE_END.finditer(text, earliest, min(latest + 1, len(text)))
        if match.end() <= latest
    ]
    if sentence_ends:
        return sentence_ends[-1]

    for position in range(latest, earliest - 1, -1):
        if text[position].isspace():
            return position

    return latest  # one very long word: we have to cut through it


def _find_next_start(text: str, end: int, overlap: int) -> int:
    """Step back by the overlap, then move forward to the start of a word."""
    start = end - overlap
    if overlap == 0 or text[start - 1].isspace() or text[start].isspace():
        return start
    for position in range(start, end):
        if text[position].isspace():
            return position + 1
    return start


def split_text(document: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    if chunk_size < 2:
        raise ValueError("Chunk size must be at least 2 characters.")
    if not 0 <= overlap <= chunk_size // 2:
        raise ValueError("Overlap must be between 0 and half the chunk size.")

    text = document.text
    text_end = len(text.rstrip())
    chunks: list[Chunk] = []
    start = 0
    previous_end = 0

    while start < text_end:
        while text[start].isspace():
            start += 1

        latest = start + chunk_size
        if latest >= text_end:
            end = text_end
        else:
            # Don't look for a break in the first half, or chunks could be tiny.
            # Going past the overlap guarantees each chunk adds new text.
            earliest = start + max(chunk_size // 2, overlap + 1)
            end = _find_break(text, earliest, latest)

        chunk_text = text[start:end].rstrip()
        chunk_end = start + len(chunk_text)
        chunks.append(
            Chunk(
                number=len(chunks) + 1,
                text=chunk_text,
                pages=[p.page for p in document.pages if p.start < chunk_end and p.end > start],
                overlap=max(0, previous_end - start),
            )
        )
        if end >= text_end:
            break
        previous_end = chunk_end
        start = _find_next_start(text, end, overlap)

    return chunks
