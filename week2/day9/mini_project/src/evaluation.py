import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def predict(model, datalaoder, device):
    model.eval()
    with torch.no_grad():
        all_true, all_pred, all_probs = [], [], []
        for X_batch, y_batch in datalaoder:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            probabilities = torch.softmax(logits, dim=1)
            all_probs.append(probabilities)
            predictions = probabilities.argmax(dim=1)
            all_pred.append(predictions)
            all_true.append(y_batch)
        all_probs = torch.cat(all_probs).cpu()
        all_pred = torch.cat(all_pred).cpu()
        all_true = torch.cat(all_true).cpu()
    return all_true, all_pred, all_probs

def evaluate_predictions(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average='macro'),
        "recall_macro": recall_score(y_true, y_pred, average='macro'),
        "f1_macro": f1_score(y_true, y_pred, average='macro'),
    }