# Evidentia – Evidence-Backed PDF Question Answering

Evidentia is an AI-powered document intelligence application that allows users to upload PDF documents and ask questions about their content.

Unlike a basic question-answering system, Evidentia combines hybrid retrieval with claim-level verification to make answers more traceable to the original document.

## Features

- **PDF Processing:** Upload and extract text from PDF documents.
- **Semantic Search:** Retrieve relevant information using sentence embeddings.
- **Keyword Search:** Use BM25 to find relevant terms and phrases.
- **Hybrid Retrieval:** Combine semantic and keyword search to improve document retrieval.
- **AI-Powered Answers:** Generate answers using a locally running LLM.
- **Claim-Level Verification:** Check generated claims against retrieved document evidence.
- **Source References:** Display supporting evidence and document page references.
- **Interactive Interface:** Ask questions and explore retrieved document chunks through Streamlit.


## 🚀 Live Demo

Try Evidentia here: [Open Evidentia](https://evidentiaa.streamlit.app/)

**Every answer. Backed by evidence.**


## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Interface | Streamlit |
| Embeddings | Sentence Transformers |
| Semantic Search | FAISS |
| Keyword Search | BM25 |
| LLM | Ollama – Qwen 2.5 (3B) |
| Document Processing | PDF text extraction |

## Architecture

1. Upload a PDF document.
2. Extract text and divide it into overlapping chunks.
3. Generate embeddings for the chunks.
4. Build semantic and keyword search indexes.
5. Retrieve relevant chunks using hybrid search.
6. Generate an answer using the retrieved context.
7. Extract individual claims from the generated answer.
8. Verify claims against document evidence.
9. Display verified information and supporting sources.

## Project Structure

```text
Evidentia/
│
├── .github/
├── data/
│   └── documents/
│       └── sample.pdf
│
├── scripts/
│   ├── check_bm25.py
│   ├── check_chunking.py
│   ├── check_hybrid.py
│   ├── check_loader.py
│   ├── check_retriever.py
│   ├── run_rag.py
│   └── test_ollama.py
│
├── src/
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── hybrid_search.py
│   ├── keyword_search.py
│   ├── retriever.py
│   ├── text_splitter.py
│   └── vector_store.py
│
├── tests/
│   ├── test_embeddings.py
│   ├── test_generator.py
│   └── test_vector_store.py
│
├── app.py
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Anchal-2005-bot/TrustRAG.git
cd TrustRAG
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up Ollama

Install Ollama and pull the model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before starting the application.

### 5. Run Evidentia

```bash
streamlit run app.py
```

## Testing

Run the test suite:

```bash
python -m pytest tests/ -v
```

## Project Goal

The goal of Evidentia is to explore how retrieval-augmented generation can be combined with evidence verification to make document question answering more transparent and reliable.

---

**Built with Python, RAG, and a focus on evidence-backed AI.**
