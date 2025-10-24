# RAG for QuestDB Docs (Qwen + Qdrant)

This project builds a production-grade Retrieval-Augmented Generation (RAG) system that answers questions about QuestDB using ONLY content from the official docs at `https://questdb.io/docs/`.

## Components

- `scraper/scraper.py`: Crawls QuestDB docs and saves clean text to `scraped_docs.jsonl`.
- `ingest.py`: Chunks, embeds with `BAAI/bge-small-en-v1.5`, uploads to Qdrant collection `questdb_docs`.
- `rag.py`: Retrieval + prompt construction + generation with `Qwen/Qwen2.5-0.6B`.
- `demo.py`: End-to-end example query.

## Prerequisites

- Python 3.10+
- Docker (for Qdrant)
- Internet access to download models

## Setup

```bash
# From project root
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant
Run on new terminal and leave it 
```

## 1) Scrape Docs

```bash
python scraper/scraper.py  # outputs scraped_docs.jsonl and run on new terminal
```

## 2) Ingest to Qdrant

```bash
python ingest.py
```

## 3) Run Demo

```bash
python demo.py
```

## Notes

- Embeddings: cosine similarity, normalized vectors.
- Quantization: Optional 4-bit via `bitsandbytes` (disabled by default, and often unavailable on Windows). Use Linux for best experience.
- Only use retrieved documentation to answer; the prompt instructs the LLM to avoid guessing.


