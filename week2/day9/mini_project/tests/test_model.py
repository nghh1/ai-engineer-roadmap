import torch
from src.model import MulticlassClassifier

def test_model_output_shape():
    X = torch.randn(8, 10)
    model = MulticlassClassifier(10, 4, 0.3)
    logits = model(X)
    assert logits.shape == (8, 4)