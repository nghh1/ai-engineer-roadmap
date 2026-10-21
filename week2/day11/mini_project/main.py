from src.models import load_embedding_model
from src.indexing import load_documents, build_index
from src.search import search
from src.evaluation import top1_accuracy, load_benchmark

def main():
    model = load_embedding_model()
    documents = load_documents("data/documents.json")
    index = build_index(documents, model)
    queries = [
        "How to containerise software?",
        "How do text embeddings enable retrieval?",
        "What does FastAPI do?"
    ]
    for query in queries:
        results = search(query, index, model, top_k=3)
        print(f"Query: {query}")
        for rank, result in enumerate(results, start=1):
            print(rank, result["title"], result["score"])
    accuracy = top1_accuracy(load_benchmark("data/benchmark.json"), index, model)
    print(f"Top-1 retrieval accuracy: {accuracy:.3f}")

if __name__ == "__main__":
    main()