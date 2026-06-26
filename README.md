# Document OCR & Chat

A Streamlit app that combines **Mistral OCR** for document understanding with
**Google Gemini and Ollama local models** for question-answering. Upload a PDF, image, or URL — the app
extracts ordered, interleaved text and images into Markdown via Mistral OCR, then
lets you chat with the content using `Gemini and Ollama local models`.

## Features

- PDF, image, and document-URL input
- Mistral OCR (`mistral-ocr-latest`) extraction with embedded base64 images
- Inline PDF preview and per-page Markdown view
- Chat over the extracted content with a selectable backend:
  - **Google Gemini / Gemma** — pick from a dropdown (`gemini-2.0-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`, `gemma-3-27b-it`)
  - **Ollama (local)** — auto-discovers models installed on your local Ollama server
- API keys via sidebar or environment / `.env`

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # optional — or paste keys in the sidebar
```

Get keys from:
- Mistral: https://console.mistral.ai/
- Google AI Studio: https://aistudio.google.com/app/apikey

## Run

```bash
streamlit run app.py
```

Then enter your Mistral and (for the Gemini backend) Google API keys in the
sidebar, upload a document, and start asking questions.

### Using local Ollama models

1. Install and start Ollama: https://ollama.com/ (`ollama serve`)
2. Pull a model, e.g. `ollama pull llama3`
3. In the sidebar, set **Chat Model → Provider → Ollama (local)**. Installed
   models are discovered automatically from `http://localhost:11434` (override
   the host in the sidebar or via the `OLLAMA_HOST` env var).

With Ollama selected, no Google API key is needed — only the Mistral key for OCR.
