from src.tokeniser import tokenise_texts
from src.models import get_device
import torch

def classify_texts(texts, tokeniser, model, device):
    encoded = tokenise_texts(texts, tokeniser, max_length=128)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    model.eval()
    with torch.no_grad():
        output = model(**encoded)
    probs = torch.softmax(output.logits, dim=1)
    preds = probs.argmax(dim=1)
    result = []
    for text, pred, prob in zip(texts, preds, probs):
        analysis = {}
        analysis["text"] = text
        analysis["label"] = model.config.id2label[pred.item()]
        analysis["confidence"] = prob.max(dim=0).values.item()
        result.append(analysis)
    return result
    