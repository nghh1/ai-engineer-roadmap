from sentence_transformers import SentenceTransformer
from src.indexing import SemanticIndex
from src.search import search
import json

def load_benchmark(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        benchmark = json.load(f)
    return benchmark

def top1_accuracy(test_cases: list[dict], index: SemanticIndex, model: SentenceTransformer) -> float:
    if not test_cases:
        return 0.0
    total, correct = 0, 0
    for case in test_cases:
        search_result = search(case["query"], index, model, 1)
        if search_result[0]["id"]==case["expected_id"]:
            correct += 1
        total += 1
    return correct / total