import torch
from torch import nn
torch.manual_seed(1)

# Exercise 1: Softmax
logits = torch.tensor([
    [2.0, 1.0, 0.1],
    [0.5, 2.5, 1.0]
])
probs = torch.softmax(logits, dim=1)
print(probs)
print(probs.sum(dim=1))
predictions = probs.argmax(dim=1)
"""
From logits, predictions should be torch.tensor([0, 1]). 
High value logits = high probabilities, row 1 index 0 and row 2 index 1 has the highest
value logits/probabilities.
"""

# Exercise 2: CrossEntropy target format
logits = torch.tensor([
    [2.0, 0.5, 0.1],
    [0.2, 1.2, 2.1],
    [1.5, 2.2, 0.4]
])
y = torch.tensor([0, 2, 1], dtype=torch.long)
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, y)
print(logits.shape) # shape = (3, 3)
print(y.shape) # shape = (3, ), a 1D tensor contains ground-truth class index for each sample.
print(y.dtype) # torch.long / torch.int64 type indicates indexes are whole number

# Exercise 3: build multiclass network
class MulticlassClassifier(nn.Module):
    def __init__(self, input_features, classes):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, classes)
        )
    def forward(self, x):
        return self.model(x)
X = torch.randn(64, 10)
model = MulticlassClassifier(input_features=10, classes=4)
logits = model(X) 
print(logits.shape) 
"""
logits.shape is expected to be (64, 4), 
from (64, 10) -> (64, 32) -> (64, 16) -> (64, 4)
"""

# Exercise 4: predictions without Softmax
pred_1 = logits.argmax(dim=1)
probabilities = torch.softmax(logits, dim=1)
pred_2 = probabilities.argmax(dim=1)
verify = torch.equal(pred_1, pred_2)
print(verify) # Expected to be true, high value logits = high probabilities

# Exercise 5: Dropout behaviour
class ModelWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 4)
        )
    def forward(self, x):
        return self.model(x)
X = torch.randn(1, 10)
model = ModelWithDropout()
model.train()
print(model(X))
print(model(X))
model.eval()
print(model(X))
print(model(X))
"""
During training, dropout layer randomly sets input tensor elements into zeros, which 
alters hidden layer outputs and eventually influences network outputs.
While in inference/evaluation phase, dropout turns off and acts as identity function
"""

# Exercise 6: train multiclass classifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
X, y = make_classification(n_samples=1000, n_features=10, n_informative=8, n_redundant=2, 
                    n_classes=4, n_clusters_per_class=1, random_state=42)
X_trainVal, X_test, y_trainVal, y_test = train_test_split(X, y, test_size=0.2, 
                                                          random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_trainVal, y_trainVal, test_size=0.1, 
                                                  random_state=42, stratify=y_trainVal)
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
model = MulticlassClassifier(10, 4).to('mps')
loss_fn = nn.CrossEntropyLoss()
optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)
for ep in range(500):
    model.train()
    accum_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to('mps')
        y_batch = y_batch.to('mps')
        optimiser.zero_grad()
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)
        loss.backward()
        optimiser.step()
        accum_loss += loss.item()
    lossAvgBatch = accum_loss / len(train_loader)
    model.eval()
    accum_val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to('mps')
            y_batch = y_batch.to('mps')
            logits = model(X_batch)
            val_loss = loss_fn(logits, y_batch)
            accum_val_loss += val_loss.item()
        valLossAvgBatch = accum_val_loss / len(val_loader)
    if (ep+1) % 50 == 0: print(f"Epoch {ep+1}: loss = {lossAvgBatch}, validate_loss = {valLossAvgBatch}")

# Exercise 7: compare regularisation
from sklearn.metrics import accuracy_score, f1_score
device = 'mps' if torch.mps.is_available() else 'cpu'
class Classifier(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        if dropout > 0:
            self.model = nn.Sequential(
                nn.Linear(10, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 4)
            )
        else:
            self.model = nn.Sequential(
                nn.Linear(10, 32),
                nn.ReLU(),
                nn.Linear(32, 4)
            )
    def forward(self, x):
        return self.model(x)
modelA = Classifier(dropout=0).to(device)
modelB = Classifier(dropout=0.3).to(device)
optimiserA = torch.optim.Adam(modelA.parameters(), lr=1e-3)
optimiserB = torch.optim.Adam(modelB.parameters(), lr=1e-3, weight_decay=1e-4)
for ep in range(350):
    modelA.train()
    modelB.train()
    accum_lossA, accum_lossB = 0, 0
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimiserA.zero_grad()
        logits = modelA(X_batch)
        lossA = loss_fn(logits, y_batch)
        lossA.backward()
        optimiserA.step()
        accum_lossA += lossA.item()

        optimiserB.zero_grad()
        logits = modelB(X_batch)
        lossB = loss_fn(logits, y_batch)
        lossB.backward()
        optimiserB.step()
        accum_lossB += lossB.item()
    lossAvgBatchA = accum_lossA / len(train_loader)
    lossAvgBatchB = accum_lossB / len(train_loader)
    modelA.eval()
    modelB.eval()
    accum_val_lossA, accum_val_lossB = 0, 0
    all_pred_A, all_pred_B = [], []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logitsA = modelA(X_batch)
            predictionA = logitsA.argmax(dim=1)
            val_lossA = loss_fn(logitsA, y_batch)
            accum_val_lossA += val_lossA.item()
            all_pred_A.append(predictionA)

            logitsB = modelB(X_batch)
            predictionB = logitsB.argmax(dim=1)
            val_lossB = loss_fn(logitsB, y_batch)
            accum_val_lossB += val_lossB.item()
            all_pred_B.append(predictionB)
    all_pred_A = torch.cat(all_pred_A).cpu()
    all_pred_B = torch.cat(all_pred_B).cpu()
    valLossAvgBatchA = accum_val_lossA / len(val_loader)
    valLossAvgBatchB = accum_val_lossB / len(val_loader)
    acc_A = accuracy_score(y_val, all_pred_A)
    f1_A = f1_score(y_val, all_pred_A, average='macro')
    acc_B = accuracy_score(y_val, all_pred_B)
    f1_B = f1_score(y_val, all_pred_B, average='macro')
    if (ep+1) % 50 == 0: 
        print(f"Epoch {ep+1}: loss = {lossAvgBatchA}, val_loss = {valLossAvgBatchA}, "
              f"val_acc = {acc_A}, val_f1_macro = {f1_A}")
        print(f"Epoch {ep+1}: loss = {lossAvgBatchB}, val_loss = {valLossAvgBatchB}, "
              f"val_acc = {acc_B}, val_f1_macro = {f1_B}")
"""
In this run, the unregularised model achieved much lower training loss, while the 
regularised model achieved lower validation loss and eventually higher validation 
accuracy and better validation macro F1. This suggest the regularised model is 
generalised better than unregularised model.
"""