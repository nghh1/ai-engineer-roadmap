from src.evaluation import load_benchmark, top1_accuracy
from src.indexing import load_documents, build_index
from src.models import load_embedding_model
from src.search import search

def test_search_accuracy():
    benchmark = load_benchmark("data/benchmark.json")
    documents = load_documents("data/documents.json")
    model = load_embedding_model()
    index = build_index(documents, model)
    assert 0 <= top1_accuracy(benchmark, index, model) <= 1
    assert top1_accuracy([], index, model) == 0.0
    query = "How we use pre-trained Transformer models for natural language processing?"
    search_result = search(query, index, model, 1)
    assert search_result[0]["id"] == "transformers-001"
