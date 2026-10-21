from src.models import load_embedding_model
from src.indexing import *
import torch

def test_index():
    model = load_embedding_model("sentence-transformers/all-MiniLM-L6-v2")
    documents = load_documents("data/documents.json")
    index = build_index(documents, model)
    assert index['embeddings'].shape[0] == len(documents)
    assert index['embeddings'].ndim == 2
    assert index['documents'][0]['id'] == documents[0]['id']