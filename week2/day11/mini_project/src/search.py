from sentence_transformers import SentenceTransformer
import torch
from src.indexing import SemanticIndex

def search(query: str, index: SemanticIndex, 
           model: SentenceTransformer, top_k: int = 3) -> list[dict]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    else:
        query_embedding = model.encode(query, convert_to_tensor=True, 
                                    normalize_embeddings=True)
        similarities = index["embeddings"] @ query_embedding
        scores, indices = torch.topk(similarities, k=min(top_k, len(index["embeddings"])))
        search_results = []
        for score, idx in zip(scores, indices):
            result = {
                **index['documents'][idx],
                "score": score.item()
            }
            search_results.append(result)
        return search_results
