from sentence_transformers import SentenceTransformer
import json
import torch
from typing import TypedDict

def load_documents(path: str) -> list[dict]:
    with open(path, 'r', encoding='utf-8') as f:
        documents = json.load(f)
    return documents

class SemanticIndex(TypedDict):
    documents: list[dict]
    embeddings: torch.Tensor

def build_index(documents: list[dict], model: SentenceTransformer) -> SemanticIndex:
    texts = [doc['text'] for doc in documents] 
    embeddings = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    return {"documents": documents, "embeddings": embeddings}
