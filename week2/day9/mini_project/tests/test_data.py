import torch
from src.data import create_dataloaders, convertTensor
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

def test_data_loading():
    X, y = make_classification(1000, 10, n_informative=8, n_redundant=2, n_classes=4, 
                        n_clusters_per_class=1, random_state=42)
    X_train, X_valtest, y_train, y_valtest = train_test_split(X, y, test_size=0.3, 
                                                            random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_valtest, y_valtest, test_size=0.5, 
                                                    random_state=42, stratify=y_valtest)
    X_train, X_val, X_test, y_train, y_val, y_test = convertTensor(X_train, X_val, 
                                                                   X_test, y_train, 
                                                                   y_val, y_test)
    train_loader, val_loader, test_loader = create_dataloaders(32)
    assert all(X_split.dtype == torch.float32 for X_split in [X_train, X_val, X_test])
    assert all(y_split.dtype == torch.long for y_split in [y_train, y_val, y_test])
    assert X[1].size == 10
    assert all(split.ndim == 1 for split in [y_train, y_val, y_test])
    assert all(len(loader) != 0 for loader in [train_loader, val_loader, test_loader])
    data_batch, label_batch = next(iter(train_loader))
    assert data_batch.shape == (train_loader.batch_size, 10)
    assert label_batch.shape == (train_loader.batch_size, )