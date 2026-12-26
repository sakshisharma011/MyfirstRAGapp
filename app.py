"""The Streamlit interface. All the RAG logic lives in the other files.

Streamlit re-runs this file from top to bottom on every click, so anything that
must be remembered is kept in st.session_state.
"""

import html
import math

import streamlit as st

import config
from answerer import AnswerResult, Exchange, ask
from chunker import Chunk, split_text
from cloudflare_client import CloudflareClient, CloudflareError
from pdf_loader import PdfError, load_pdf
from retriever import SearchResult, VectorIndex

st.set_page_config(page_title="Ask your PDF", page_icon="📄", layout="wide")
state = st.session_state


def reset_document() -> None:
    state.document = None
    state.pdf_error = None
    state.process_error = None
    state.chunks = []
    state.index = None
    state.processed_settings = None
    state.messages = []


if "document" not in state:
    reset_document()
    state.file_id = None


# --- Display helpers ---


def show_plain_text(text: str, highlighted: int = 0) -> None:
    """Show text exactly as written, highlighting the first characters if asked.

    Escaping stops text from the PDF or the model being treated as formatting or code.
    """
    marked = ""
    if highlighted:
        marked = (
            '<mark style="background: rgba(255, 193, 7, 0.4); color: inherit;">'
            f"{html.escape(text[:highlighted])}</mark>"
        )
    st.html(
        '<div style="white-space: pre-wrap; overflow-wrap: anywhere;">'
        f"{marked}{html.escape(text[highlighted:])}</div>"
    )


def show_chunk(chunk: Chunk) -> None:
    with st.container(border=True):
        st.caption(
            f"**Chunk {chunk.number}** · {chunk.page_label} · {len(chunk.text)} characters"
            f" · {chunk.overlap} overlapping"
        )
        show_plain_text(chunk.text, highlighted=chunk.overlap)


def show_results(results: list[SearchResult]) -> None:
    for result in results:
        st.caption(
            f"**Chunk {result.chunk.number}** · {result.chunk.page_label}"
            f" · similarity {result.score:.2f}"
        )
        show_plain_text(result.chunk.text)


def show_message(message: dict) -> None:
    with st.chat_message("user"):
        show_plain_text(message["question"])
    with st.chat_message("assistant"):
        if message["error"]:
            st.error(message["error"], icon="⚠️")
            return
        result: AnswerResult = message["result"]
        if result.searched_for != message["question"]:
            st.caption("Searched for:")
            show_plain_text(result.searched_for)
        if result.found:
            show_plain_text(result.answer)
            with st.expander(f"Chunks used ({len(result.sources)})"):
                show_results(result.sources)
        else:
            st.error(config.NOT_FOUND_MESSAGE)
            with st.expander("Why? See the closest chunks"):
                st.write(result.not_found_reason)
                show_results(result.closest)


# --- Actions ---


def process_document(chunk_size: int, overlap: int) -> None:
    """Rebuild the chunks and their embeddings with the current settings."""
    state.messages = []
    state.index = None
    state.process_error = None
    state.chunks = split_text(state.document, chunk_size, overlap)
    state.processed_settings = (chunk_size, overlap)

    bar = st.progress(0.0, text="Creating embeddings...")
    try:
        client = CloudflareClient(*config.get_credentials())
        embeddings = client.embed(
            [chunk.text for chunk in state.chunks],
            on_progress=lambda done, total: bar.progress(
                done / total, text=f"Creating embeddings: {done} of {total} chunks"
            ),
        )
        state.index = VectorIndex(state.chunks, embeddings)
    except CloudflareError as error:
        state.process_error = str(error)
    bar.empty()


def answer_question(question: str, top_k: int, min_similarity: float) -> None:
    message = {"question": question, "result": None, "error": None}
    if not question:
        message["error"] = "Please type a question first."
    elif state.index is None:
        message["error"] = "Please upload a PDF and click Process PDF before asking a question."
    else:
        history = [
            Exchange(m["question"], m["result"].answer or None)
            for m in state.messages
            if m["result"]
        ]
        try:
            client = CloudflareClient(*config.get_credentials())
            message["result"] = ask(
                client, state.index, question, history, top_k, min_similarity
            )
        except CloudflareError as error:
            message["error"] = str(error)
    state.messages.append(message)


# --- Sidebar ---

with st.sidebar:
    st.header("1. Upload")
    uploaded = st.file_uploader("PDF document (English, text-based)", type=["pdf"])
    file_id = uploaded.file_id if uploaded else None
    if file_id != state.file_id:  # a new file was uploaded, or the old one removed
        reset_document()
        state.file_id = file_id
        if uploaded:
            try:
                with st.spinner("Reading PDF..."):
                    state.document = load_pdf(uploaded.name, uploaded.getvalue())
            except PdfError as error:
                state.pdf_error = str(error)

    if state.pdf_error:
        st.error(state.pdf_error, icon="⚠️")
    if state.document:
        st.text(state.document.name)
        st.caption(
            f"{state.document.page_count:,} pages · {len(state.document.text):,} characters"
        )

    st.header("2. Chunking")
    chunk_size = st.slider(
        "Chunk size (characters)",
        config.CHUNK_SIZE_MIN,
        config.CHUNK_SIZE_MAX,
        config.CHUNK_SIZE_DEFAULT,
        config.CHUNK_SIZE_STEP,
    )
    # Overlap can be at most half the chunk size, rounded down to a slider step.
    overlap_limit = min(config.OVERLAP_MAX, chunk_size // 2)
    overlap_limit -= overlap_limit % config.OVERLAP_STEP
    state.overlap = min(state.get("overlap", config.OVERLAP_DEFAULT), overlap_limit)
    overlap = st.slider(
        "Chunk overlap (characters)",
        0,
        overlap_limit,
        step=config.OVERLAP_STEP,
        key="overlap",
        help="At most half the chunk size.",
    )
    if st.button(
        "Process PDF", type="primary", disabled=state.document is None, width="stretch"
    ):
        process_document(chunk_size, overlap)
    st.caption("Processing sends the PDF's text to Cloudflare and clears the chat.")

    st.header("3. Retrieval")
    top_k = st.slider("Chunks to retrieve", 1, config.TOP_K_MAX, config.TOP_K_DEFAULT)
    min_similarity = st.slider(
        "Minimum similarity",
        0.0,
        1.0,
        config.MIN_SIMILARITY_DEFAULT,
        0.05,
        help="Raise this if unrelated chunks get through. Lower it if real answers are missed.",
    )

# --- Main area ---

st.title("📄 Ask your PDF")

if state.process_error:
    st.error(
        f"{state.process_error} You can view the chunks, but can't ask questions yet.", icon="⚠️"
    )
if state.processed_settings and state.processed_settings != (chunk_size, overlap):
    old_size, old_overlap = state.processed_settings
    st.warning(
        f"The chunks shown are out of date: they use size {old_size} and overlap {old_overlap}. "
        "Click Process PDF to apply your new settings."
    )

chunks_tab, chat_tab = st.tabs(["Chunks", "Chat"])

with chunks_tab:
    if not state.chunks:
        st.info("Upload a PDF and click Process PDF to see its chunks.")
    else:
        average = sum(len(chunk.text) for chunk in state.chunks) / len(state.chunks)
        left, right = st.columns(2)
        left.metric("Total chunks", f"{len(state.chunks):,}")
        right.metric("Average length", f"{average:,.0f} characters")

        keyword = st.text_input("Filter by keyword").strip().lower()
        matching = [c for c in state.chunks if keyword in c.text.lower()]
        if not matching:
            st.info("No chunks contain that keyword.")
        else:
            page_total = math.ceil(len(matching) / config.CHUNKS_PER_PAGE)
            page = 1
            if page_total > 1:
                page = st.selectbox(
                    "Page", range(1, page_total + 1), format_func=lambda p: f"{p} of {page_total}"
                )
            st.caption(
                f"{len(matching):,} matching chunks. Highlighted text overlaps the previous chunk."
            )
            first = (page - 1) * config.CHUNKS_PER_PAGE
            for chunk in matching[first : first + config.CHUNKS_PER_PAGE]:
                show_chunk(chunk)

with chat_tab:
    if st.button("Clear chat", disabled=not state.messages):
        state.messages = []
        st.rerun()
    conversation = st.container()
    with conversation:
        if not state.messages:
            st.info("Ask a question about your PDF. Follow-up questions work too.")
        for item in state.messages:
            show_message(item)

    typed = st.chat_input("Ask a question about your PDF", max_chars=1000)
    if typed is not None:
        with conversation, st.spinner("Searching the document..."):
            answer_question(typed.strip(), top_k, min_similarity)
        st.rerun()
