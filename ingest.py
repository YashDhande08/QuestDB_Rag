import json
import os
from typing import Dict, List

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from transformers import AutoTokenizer, AutoModel


DOCS_JSONL = os.path.join(os.path.dirname(__file__), "scraped_docs.jsonl")
COLLECTION_NAME = "questdb_docs"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_docs(path: str):
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def chunk_text(text: str, chunk_size: int = 500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks


class EmbeddingModel:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    def encode(self, texts: List[str]):
        vectors = []
        for text in texts:
            tokens = self.tokenizer(text, padding=True, truncation=True, max_length=512, return_tensors="pt")
            outputs = self.model(**tokens)
            embedding = outputs.last_hidden_state.mean(dim=1).detach().cpu().numpy()
            vectors.append(embedding[0])
        return np.array(vectors)


def create_collection(client: QdrantClient, vector_size: int):
    try:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
    except:
        pass  # Collection already exists


def ingest():
    # Load documents
    docs = load_docs(DOCS_JSONL)
    print(f"Loaded {len(docs)} documents")
    
    # Create embeddings
    embedder = EmbeddingModel()
    
    all_chunks = []
    all_metadata = []
    
    for doc in docs:
        chunks = chunk_text(doc["text"])
        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadata.append({
                "source_url": doc["url"],
                "title": doc["title"],
                "chunk_text": chunk
            })
    
    print(f"Created {len(all_chunks)} chunks")
    
    # Generate embeddings
    vectors = embedder.encode(all_chunks)
    
    # Upload to Qdrant
    client = QdrantClient(url="http://localhost:6333")
    create_collection(client, vectors.shape[1])
    
    points = []
    for i, vector in enumerate(vectors):
        points.append(PointStruct(id=i, vector=vector.tolist(), payload=all_metadata[i]))
    
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Uploaded {len(points)} chunks to Qdrant")


if __name__ == "__main__":
    ingest()


