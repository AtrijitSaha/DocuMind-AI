# 📚 DocuMind AI

An AI-powered PDF question-answering application built using
Retrieval-Augmented Generation (RAG).

## Features

- PDF document upload
- Text extraction using PyPDF
- Text chunking with overlap
- Semantic search using embeddings
- AI-generated answers using Gemini
- Page-level source citations
- Chat history
- Clear chat functionality

## Technologies

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- NumPy
- Google Gemini API

## Installation

1. Clone the repository.
2. Create a Python virtual environment.
3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Create `.streamlit/secrets.toml` locally.

```toml
GEMINI_API_KEY = "YOUR_API_KEY"
GEMINI_MODEL = "YOUR_AVAILABLE_MODEL_ID"
```

5. Launch the application.

```bash
python -m streamlit run app.py
```

## How It Works

1. Upload a PDF.
2. Extract text from its pages.
3. Split the text into chunks.
4. Convert chunks into embeddings.
5. Retrieve relevant passages for a question.
6. Generate an answer using Gemini.
7. Display the answer with source passages.

## Limitations

- Scanned PDFs may require OCR.
- AI answers and citations should be verified.
- Gemini API access requires an internet connection.
- Retrieved passages are sent to Google for answer generation.

## Application Demo

![DocuMind AI Chat Interface](screenshots/chat.png)



![DocuMind AI Chat Interface](screenshots/top.png)