import torch
from src.data import create_dataloaders
from src.model import MulticlassClassifier
from src.training import train_val_model
from src.evaluation import predict, evaluate_predictions

def main():
    torch.manual_seed(42)
    device = 'mps' if torch.mps.is_available() else 'cpu'
    train_loader, val_loader, test_loader = create_dataloaders(32)
    model = MulticlassClassifier(10, 4, 0.3).to(device)
    history = train_val_model(model, train_loader, val_loader, epochs=300, 
                    lr=1e-3, weight_decay=1e-4, device=device, checkpoint_path='best.pt')
    model.load_state_dict(torch.load('best.pt', map_location=device))
    all_true, all_pred, all_probs = predict(model, test_loader, device)
    metrics = evaluate_predictions(all_true, all_pred)
    print(metrics)

if __name__ == '__main__':
    main()