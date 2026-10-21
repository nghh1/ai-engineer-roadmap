from sentence_transformers import SentenceTransformer
import torch
from torch.nn.functional import cosine_similarity

model_name = "sentence-transformers/all-MiniLM-L6-v2"
# Exercise 1: sentence embeddings
texts = [
    "Machine learning uses data to learn patterns.",
    "Deep learning uses neural networks.",
    "Tokyo is the capital of Japan."
]
model = SentenceTransformer(model_name)
embeddings = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
print(embeddings.shape)
print(model.get_embedding_dimension())
"""
The number of texts refers number of sequences. While embedding dimension refers 
the fixed length of numbers to represent sequences of texts.
"""

# Exercise 2: semantic similarity
provided_texts = [
    "Python is used to build machine learning systems.",
    "Many AI applications are developed using Python.",
    "The restaurant serves Italian food."
]
embeddings = model.encode(provided_texts, convert_to_tensor=True, normalize_embeddings=True)
similarityAB = cosine_similarity(embeddings[0], embeddings[1], dim=0).item()
similarityAC = cosine_similarity(embeddings[0], embeddings[2], dim=0).item()
print(similarityAB)
print(similarityAC)

# Exercise 3: vectorised search
documents = [
    "Python is a programming language widely used for software development, automation, data analysis, and artificial intelligence.",
    "FastAPI is a modern Python web framework for building high-performance RESTful APIs with automatic data validation and documentation.",
    "Docker is a containerisation platform that packages applications and their dependencies into portable containers for consistent deployment.",
    "PostgreSQL is an open-source relational database management system that supports SQL queries, transactions, and complex data operations.",
    "Transformers are deep learning architectures that use self-attention mechanisms to process sequential data and power modern language models.",
    "Embeddings are dense numerical vector representations of data that capture semantic relationships and enable similarity search.",
    "AWS is a cloud computing platform that provides scalable infrastructure, storage, databases, and machine learning services.",
    "Git is a distributed version control system that tracks code changes and enables collaboration through branching and merging.",
    "Testing is the process of verifying software functionality, reliability, and correctness using techniques such as unit and integration testing.",
    "Machine learning is a branch of artificial intelligence that enables models to learn patterns from data and make predictions or decisions."
]
query = "How can I expose my Python model through a web endpoint?"
document_embeddings = model.encode(documents, convert_to_tensor=True, 
                                   normalize_embeddings=True)
query_embedding = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
similarities = document_embeddings @ query_embedding

# Exercise 4: top-k
top_k = 3
scores, indices = torch.topk(similarities, k=top_k)
for score, idx in zip(scores, indices):
    print(f"{documents[idx]}, {score.item()}")
"""
The retrieved results:
FastAPI is a modern Python web framework for building high-performance RESTful APIs with automatic data validation and documentation., 0.41627025604248047
Python is a programming language widely used for software development, automation, data analysis, and artificial intelligence., 0.3398723304271698
AWS is a cloud computing platform that provides scalable infrastructure, storage, databases, and machine learning services., 0.12839585542678833
"""

# Exercise 5: structured results
structured_docs = [
    {
        "id": 1,
        "title": "Python",
        "text": "Python is a programming language widely used for software development, automation, data analysis, and artificial intelligence."
    },
    {
        "id": 2,
        "title": "FastAPI",
        "text": "FastAPI is a modern Python web framework for building high-performance RESTful APIs with automatic data validation and documentation."
    },
    {
        "id": 3,
        "title": "Docker",
        "text": "Docker is a containerisation platform that packages applications and their dependencies into portable containers for consistent deployment."
    },
    {
        "id": 4,
        "title": "PostgreSQL",
        "text": "PostgreSQL is an open-source relational database management system that supports SQL queries, transactions, and complex data operations."
    },
    {
        "id": 5,
        "title": "Transformers",
        "text": "Transformers are deep learning architectures that use self-attention mechanisms to process sequential data and power modern language models."
    },
    {
        "id": 6,
        "title": "Embeddings",
        "text": "Embeddings are dense numerical vector representations of data that capture semantic relationships and enable similarity search."
    },
    {
        "id": 7,
        "title": "AWS",
        "text": "AWS is a cloud computing platform that provides scalable infrastructure, storage, databases, and machine learning services."
    },
    {
        "id": 8,
        "title": "Git",
        "text": "Git is a distributed version control system that tracks code changes and enables collaboration through branching and merging."
    },
    {
        "id": 9,
        "title": "Testing",
        "text": "Testing is the process of verifying software functionality, reliability, and correctness using techniques such as unit and integration testing."
    },
    {
        "id": 10,
        "title": "Machine learning",
        "text": "Machine learning is a branch of artificial intelligence that enables models to learn patterns from data and make predictions or decisions."
    }
]
structured_doc_embeddings = model.encode([sd["text"] for sd in structured_docs], convert_to_tensor=True, 
                                   normalize_embeddings=True)
similarities = structured_doc_embeddings @ query_embedding
for idx, score in enumerate(similarities.tolist()):
    structured_docs[idx]["score"] = score
sorted_docs = sorted(structured_docs, key=lambda doc: doc["score"], reverse=True)
print(sorted_docs)

# Exercise 6: precompute vs recompute
def recompute(query):
    query_embedding = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    docs_embeddings = model.encode(documents, convert_to_tensor=True, normalize_embeddings=True)
    similarities = docs_embeddings @ query_embedding
    top_k = 3
    scores, indices = torch.topk(similarities, k=3)
    for score, idx in zip(scores, indices):
        print(f"{documents[idx]}, {score.item()}")

docs_embeddings = model.encode(documents, convert_to_tensor=True, normalize_embeddings=True)
def precompute(query):
    query_embedding = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    similarities = docs_embeddings @ query_embedding
    top_k = 3
    scores, indices = torch.topk(similarities, k=3)
    for score, idx in zip(scores, indices):
        print(f"{documents[idx]}, {score.item()}")
"""
The precompute approach scales better because documents are encoded only once, while the 
recompute approach takes time to recompute docs_embeddings whenever a query is provided. 
Showing the precompute approach is more computationally efficient.
"""

# Exercise 7: retrieval evaluation

from sklearn.metrics import top_k_accuracy_score
queries = [
    "How to store the data I collected from software?",
    "How to containerise my application?",
    "How to control the version of the application?",
    "What language did I use for this project?",
    "What representations are needed for semantic similarity search?"
]
expected = [3, 2, 7, 0, 5]
query_embeddings = model.encode(queries, convert_to_tensor=True, normalize_embeddings=True)
similarities = (query_embeddings @ docs_embeddings.T).cpu()
top1_indices = similarities.argmax(dim=1)
correct = 0
for pred_idx, expected_idx in zip(top1_indices, expected):
    if pred_idx.item() == expected_idx:
        correct += 1
top1_accuracy = correct / len(expected)
print(top1_accuracy)