import torch
from torch import nn
from src.data import create_dataloaders
from src.model import MulticlassClassifier
from src.training import train_one_epoch, train_val_model
from pathlib import Path

def test_training():
    train_loader, val_loader, test_loader = create_dataloaders(32)
    device = 'mps' if torch.mps.is_available() else 'cpu'
    model = MulticlassClassifier(10, 4, 0.3).to(device)
    history = train_val_model(model, train_loader, val_loader, epochs=150, lr=1e-3, 
                              weight_decay=1e-4, device=device, checkpoint_path='best.pt')
    assert (type(history['train_loss'][0]) == float) & \
        (type(history['val_loss'][0]) == float)
    assert (len(history["train_loss"]) == 150) & (len(history["val_loss"]) == 150)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(8):
        if ep == 0:
            initial_loss = train_one_epoch(model, train_loader, loss_fn, optimiser, device)
        else:
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimiser, device)
    assert train_loss < initial_loss
    assert Path('best.pt').exists()