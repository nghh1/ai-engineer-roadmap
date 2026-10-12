from torch import nn

class MulticlassClassifier(nn.Module):
    def __init__(self, input_features, num_classes, dropout):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )
    def forward(self, x):
        return self.model(x)