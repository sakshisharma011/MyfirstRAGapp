# Ask your PDF

A small RAG (Retrieval-Augmented Generation) app. Upload a PDF, see how it is
split into chunks, and ask questions that are answered only from those chunks.

## How it works

1. **Extract** the PDF's text (`pdf_loader.py`).
2. **Chunk** it into overlapping pieces (`chunker.py`).
3. **Embed** each chunk, turning its meaning into numbers (`cloudflare_client.py`).
4. **Retrieve** the chunks closest in meaning to your question (`retriever.py`).
5. **Generate** an answer from those chunks, or report that there isn't one (`answerer.py`).

`app.py` is the interface. `config.py` holds the model names and defaults.

## Setup on Windows

You need Python 3.11 or newer. Run these in PowerShell, in this folder.

1. Install Python if `py --version` shows an error, then open a new PowerShell window:

   ```powershell
   winget install -e --id Python.Python.3.12
   ```

2. Create a private environment for the app and install its packages:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Create your settings file:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

4. Get your two Cloudflare values and put them in `.env`:
   - Sign in at <https://dash.cloudflare.com> and open **Workers AI**.
   - Choose **Use REST API**. This page shows your **Account ID**.
   - Create a Workers AI API token there. If you make a custom token instead,
     give it both **Workers AI - Read** and **Workers AI - Edit** permissions.

   Treat the token like a password: don't share it or commit `.env`.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens at <http://localhost:8501>. Press Ctrl+C in PowerShell to stop it.

## Test

The tests use a fake Cloudflare, so they are free and need no credentials.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Good to know

- **Privacy:** processing sends all of the PDF's text to Cloudflare.
- **Cost:** Cloudflare's free plan has a daily allowance that resets at 00:00 UTC.
- **Answers being missed?** Lower the minimum similarity or retrieve more chunks.
- **Unrelated chunks getting through?** Raise the minimum similarity.
- **Scanned PDFs** are not supported, because they contain images rather than text.
