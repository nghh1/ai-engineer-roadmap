from sentence_transformers import SentenceTransformer
from torch.nn.functional import cosine_similarity
import torch

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
sentences = [
    "A cat is sleeping on the sofa.",
    "A kitten is resting on the couch.",
    "The stock market fell sharply today."
]
embeddings = model.encode(sentences, convert_to_tensor=True, normalize_embeddings=True)
print(embeddings.shape) # sentence embeddings shape (3, 384)
embedding_dim = model.get_embedding_dimension()
print(embedding_dim)
score = cosine_similarity(embeddings[0], embeddings[1], dim=0)
print(score.item())

# query-document pairwise similarity to retrieval
documents = [
    "Python is widely used for machine learning.",
    "Docker packages applications into containers.",
    "Transformers are neural networks used extensively in NLP.",
    "PostgreSQL is a relational database system.",
    "FastAPI is a Python framework for building APIs."
]
document_embeddings = model.encode(documents, convert_to_tensor=True, normalize_embeddings=True)
query = "How can I build a web API using Python?"
query_embedding = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
scores = document_embeddings @ query_embedding
top_k = 3
values, indices = torch.topk(scores, k=top_k)
for score, idx in zip(values, indices):
    print(f"{documents[idx]}, {score.item()}")

# Structured documents
documents = [
    {
        "id": "doc-001",
        "title": "Python ML",
        "text": "Python is widely used for machine learning.",
        "category": "python",
    },
    {
        "id": "doc-002",
        "title": "Docker",
        "text": "Docker packages applications into containers.",
        "category": "devops",
    }
]
