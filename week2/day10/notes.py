from transformers import AutoTokenizer, AutoModel
import torch

model_name = "distilbert-base-uncased"
tokeniser = AutoTokenizer.from_pretrained(model_name)
text = "Transformers are useful for modern NLP."
encoded = tokeniser(text, return_tensors='pt')
print(encoded)
print(f"Converted token ids: {encoded['input_ids']}, "
      f"with shape {encoded['input_ids'].shape}") # (1, sequence_length) for a sentence
tokens = tokeniser.convert_ids_to_tokens(encoded["input_ids"][0])
print(tokens)
texts = ["AI engineering is interesting.", 
         "Transformers are powerful models for natural language processing."]
encoded = tokeniser(texts, padding=True, truncation=True, return_tensors="pt")
print(encoded["input_ids"])
print(encoded["attention_mask"])

model = AutoModel.from_pretrained(model_name)
model.eval()
with torch.no_grad():
    outputs = model(**encoded)
print(outputs.last_hidden_state.shape) # (batch_size, sequence_len, hidden_size)

# Average token embeddings/representations to get a sentence vector
def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1) # (batch_size, sequence_len, 1)
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1) # (batch_size, hidden_size)
    counts = mask.sum(dim=1).clamp(min=1) # (batch_size, hidden_size)
    return summed / counts

# Tokenisation -> model loading -> inference with pretrained model -> postprocessing
from transformers import pipeline
classifier = pipeline("text-classification", 
                      model="distilbert-base-uncased-finetuned-sst-2-english")
result = classifier("I really enjoyed learning PyTorch.")
print(result)

# Manual reproduce text classification pipeline at high-level 
from transformers import AutoModelForSequenceClassification
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokeniser = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name).to('mps')
inputs = tokeniser("This roadmap is going very well", return_tensors='pt')
inputs = {k: v.to('mps') for k, v in inputs.items()}
with torch.no_grad():
    outputs = model(**inputs)
print(outputs.logits)
probs = torch.softmax(outputs.logits, dim=1)
prediction = probs.argmax(dim=1)
print(model.config.id2label)
label = model.config.id2label[prediction.item()]
print(label)