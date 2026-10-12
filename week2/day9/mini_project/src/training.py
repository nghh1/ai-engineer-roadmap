import torch
from torch import nn

def train_one_epoch(model, dataloader, loss_fn, optimiser, device):
    model.train()
    accum_loss = 0
    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimiser.zero_grad()
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)
        loss.backward()
        optimiser.step()
        accum_loss += loss.item()
    return accum_loss / len(dataloader)

def evaluate_one_epoch(model, dataloader, loss_fn, device):
    model.eval()
    accum_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = loss_fn(logits, y_batch)
            accum_loss += loss.item()
    return accum_loss / len(dataloader)

def train_val_model(model, train_loader, val_loader, epochs, lr, weight_decay, 
                         device, checkpoint_path):
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float('inf')
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for ep in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimiser, device)
        val_loss = evaluate_one_epoch(model, val_loader, loss_fn, device)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
    return history
