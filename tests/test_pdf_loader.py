import io

import pytest
from pypdf import PdfWriter

import config
from pdf_loader import PdfError, clean_text, load_pdf


def blank_pdf(password=None) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    if password:
        writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"hello", "not a PDF"),
        (b"%PDF-1.7 this is broken", "corrupted"),
        (blank_pdf(), "No text"),
        (blank_pdf("secret"), "password-protected"),
    ],
)
def test_bad_files_give_clear_errors(data, expected):
    with pytest.raises(PdfError, match=expected):
        load_pdf("a.pdf", data)


def test_size_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_PDF_MB", 0)
    with pytest.raises(PdfError, match="larger"):
        load_pdf("a.pdf", b"%PDF-")


def test_clean_text():
    assert clean_text(" a \t b \r\n c\n\n\n\nd\x00 \ud800") == "a b\nc\n\nd"
