import json
from typing import Dict, List

import numpy as np
from qdrant_client import QdrantClient
from transformers import AutoTokenizer, AutoModelForCausalLM


COLLECTION_NAME = "questdb_docs"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
GEN_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def build_prompt(docs, table_metadata, question):
    context = "\n\n".join([doc["chunk_text"] for doc in docs])
    schema = json.dumps(table_metadata, indent=2)
    
    prompt = f"""You are an expert on QuestDB. Answer the question using ONLY the provided documentation.

Documentation:
{context}

Table Schema:
{schema}

Question: {question}

Answer:"""
    return prompt


class DenseRetriever:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModel
        
        self.tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
        self.model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
        self.client = QdrantClient(url="http://localhost:6333")

    def encode(self, text):
        tokens = self.tokenizer(text, padding=True, truncation=True, max_length=512, return_tensors="pt")
        outputs = self.model(**tokens)
        embedding = outputs.last_hidden_state.mean(dim=1).detach().cpu().numpy()
        return embedding[0].tolist()

    def search(self, query, top_k=3):
        vector = self.encode(query)
        results = self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=vector,
            limit=top_k,
        )
        return [result.payload for result in results]


class QwenGenerator:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(GEN_MODEL_NAME, trust_remote_code=True)

    def generate(self, prompt, max_tokens=512):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the prompt from response
        if response.startswith(prompt):
            response = response[len(prompt):].strip()
        return response


def answer_question(table_metadata, question):
    # Retrieve relevant documents
    retriever = DenseRetriever()
    docs = retriever.search(question, top_k=3)
    
    # Build prompt
    prompt = build_prompt(docs, table_metadata, question)
    
    # Generate answer
    generator = QwenGenerator()
    answer = generator.generate(prompt)
    
    return answer, docs


