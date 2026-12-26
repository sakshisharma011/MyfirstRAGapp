import pytest

from chunker import split_text
from pdf_loader import build_document

PROSE = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(200))


@pytest.mark.parametrize("size", [100, 350, 800, 1500])
@pytest.mark.parametrize("overlap_share", [0, 0.2, 0.5])
def test_limits_and_full_coverage(size, overlap_share):
    overlap = int(size * overlap_share)
    chunks = split_text(build_document("a.pdf", [PROSE]), size, overlap)

    assert all(0 < len(c.text) <= size for c in chunks)
    assert all(c.overlap <= overlap for c in chunks)
    assert chunks[0].overlap == 0
    for before, after in zip(chunks, chunks[1:]):
        if after.overlap:
            assert before.text.endswith(after.text[: after.overlap])
    # Removing the overlaps must give back every word, in order.
    rebuilt = " ".join(c.text[c.overlap :].strip() for c in chunks)
    assert rebuilt.split() == PROSE.split()


def test_overlap_repeats_text():
    chunks = split_text(build_document("a.pdf", [PROSE]), 400, 100)
    assert all(c.overlap > 50 for c in chunks[1:])


def test_zero_overlap_repeats_nothing():
    chunks = split_text(build_document("a.pdf", [PROSE]), 400, 0)
    assert all(c.overlap == 0 for c in chunks)


def test_settings_change_the_chunks():
    document = build_document("a.pdf", [PROSE])
    assert len(split_text(document, 200, 20)) > len(split_text(document, 800, 20))
    assert len(split_text(document, 400, 200)) > len(split_text(document, 400, 0))


def test_prefers_paragraph_then_sentence_then_word():
    paragraph = "a" * 60 + ". " + "b" * 10 + "\n\n" + "c" * 80
    assert split_text(build_document("a", [paragraph]), 100, 0)[0].text.endswith("b" * 10)

    sentence = "a" * 60 + ". " + "b" * 10 + " " + "c" * 80
    assert split_text(build_document("a", [sentence]), 100, 0)[0].text.endswith(".")

    word = "a" * 60 + " " + "b" * 80
    assert split_text(build_document("a", [word]), 100, 0)[0].text == "a" * 60


def test_very_long_word_is_cut():
    chunks = split_text(build_document("a", ["x" * 1000]), 100, 50)
    assert all(len(c.text) <= 100 for c in chunks)
    assert sum(len(c.text) - c.overlap for c in chunks) == 1000


def test_exact_size_and_short_text_make_one_chunk():
    assert len(split_text(build_document("a", ["x" * 100]), 100, 50)) == 1
    assert len(split_text(build_document("a", ["short"]), 100, 0)) == 1


def test_empty_text_makes_no_chunks():
    assert split_text(build_document("a", [""]), 100, 0) == []


def test_page_numbers():
    chunks = split_text(build_document("a", ["a" * 60, "", "b" * 60]), 100, 0)
    assert [c.pages for c in chunks] == [[1], [3]]
    assert split_text(build_document("a", ["one", "two"]), 100, 0)[0].pages == [1, 2]


@pytest.mark.parametrize("size, overlap", [(100, 51), (100, -1), (1, 0)])
def test_invalid_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        split_text(build_document("a", ["text"]), size, overlap)
