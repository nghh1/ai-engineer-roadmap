from src.search import search
from src.indexing import build_index, load_documents
from src.models import load_embedding_model
import copy

def test_document_search():
    documents = load_documents("data/documents.json")
    model = load_embedding_model("sentence-transformers/all-MiniLM-L6-v2")
    index = build_index(documents, model)
    untouched = copy.deepcopy(index["documents"])
    query = "How we use pre-trained Transformer models for natural language processing?"
    results = search(query, index, model, top_k=3)
    assert len(results) == 3
    scores = [result["score"] for result in results]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(result["score"], float) for result in results)
    valid_ids = {doc["id"] for doc in index["documents"]}
    assert all(result["id"] in valid_ids for result in results)
    assert index["documents"] == untouched # corpus documents were not mutated
    print(results)