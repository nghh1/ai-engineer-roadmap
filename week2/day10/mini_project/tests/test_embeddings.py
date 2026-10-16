from src.embeddings import embed_texts, mean_pool, similarity
from src.tokeniser import load_tokeniser
from src.models import get_device, load_base_model
import torch
import pytest

def test_text_embeddings():
    hidden_state = torch.tensor([
        [
            [1., 1.],
            [3., 3.],
            [100., 100.]
        ]
    ])
    attention_mask = torch.tensor([
        [1, 1, 0]
    ])
    pooled = mean_pool(hidden_state, attention_mask)
    expected = torch.tensor([
        [2., 2.]
    ])
    texts = [
        "The cat sleeps on the couch.",
        "A kitten is resting on the sofa.",
        "The stock market declined today."
    ] 
    device = get_device()
    tokeniser = load_tokeniser("distilbert-base-uncased")
    model = load_base_model("distilbert-base-uncased").to(device)
    embeddings = embed_texts(texts, tokeniser, model, device)
    assert (embeddings.shape == (3, 768)) & (embeddings.dtype == torch.float32)
    assert torch.allclose(pooled, expected)
    score = similarity(texts[0], texts[1], tokeniser, model, device)
    assert (score == pytest.approx(1.0, abs=1e-1)) & (-1 <= score <= 1)
