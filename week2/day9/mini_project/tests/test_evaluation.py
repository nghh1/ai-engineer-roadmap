import torch
from src.data import create_dataloaders
from src.model import MulticlassClassifier
from src.evaluation import predict, evaluate_predictions

def test_evaluation():
    device = 'mps' if torch.mps.is_available() else 'cpu'
    model = MulticlassClassifier(10, 4, 0.3).to(device)
    _, _, test_loader = create_dataloaders(32)
    all_true, all_pred, all_probs = predict(model, test_loader, device)
    assert len(all_true) == len(all_pred)
    assert all(True for pred in all_pred if pred in {0, 1, 2, 3})
    assert all_probs.shape == (len(all_true), 4)
    assert torch.allclose(all_probs.sum(dim=1), torch.ones(len(all_probs)), atol=1e-5)