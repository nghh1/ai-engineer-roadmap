from transformers import AutoModel, AutoModelForSequenceClassification
import torch

def load_base_model(model_name="distilbert-base-uncased"):
    return AutoModel.from_pretrained(model_name)

def load_classifier(model_name="distilbert-base-uncased-finetuned-sst-2-english"):
    return AutoModelForSequenceClassification.from_pretrained(model_name)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else 
                        ("mps" if torch.mps.is_available() else "cpu"))