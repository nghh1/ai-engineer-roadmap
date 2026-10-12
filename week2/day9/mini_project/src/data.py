from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader

def convertTensor(X_train, X_val, X_test, y_train, y_val, y_test):
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_val = torch.tensor(y_val, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)
    return X_train, X_val, X_test, y_train, y_val, y_test

def create_dataloaders(batch_size):
    X, y = make_classification(n_samples=1200, n_features=10, n_informative=8, n_redundant=2, 
                            n_classes=4, n_clusters_per_class=1, random_state=42)
    X_train, X_valtest, y_train, y_valtest = train_test_split(X, y, test_size=0.3, 
                                                            random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_valtest, y_valtest, test_size=0.5, 
                                                    random_state=42, stratify=y_valtest)
    X_train, X_val, X_test, y_train, y_val, y_test = convertTensor(X_train, X_val, X_test, 
                                                                   y_train, y_val, y_test)
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size, True)
    val_loader = DataLoader(val_dataset, batch_size, False)
    test_loader = DataLoader(test_dataset, batch_size, False)
    return train_loader, val_loader, test_loader