from src.tokeniser import tokenise_texts
import torch
from torch.nn.functional import cosine_similarity

def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1)
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return summed / counts

def embed_texts(texts, tokeniser, model, device):
    encoded = tokenise_texts(texts, tokeniser, max_length=128)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    model.eval()
    with torch.no_grad():
        output = model(**encoded)
    embeddings = mean_pool(output.last_hidden_state, encoded["attention_mask"])
    return embeddings.cpu()

def similarity(a, b, tokeniser, model, device):
    embeddings = embed_texts([a, b], tokeniser, model, device)
    score = cosine_similarity(embeddings[0], embeddings[1], dim=0).item()
    return score