import torch
from transformers import AutoTokenizer, AutoModel

# Exercise 1: inspect tokenisation
sentence = "I am learning how Transformer models process text"
model_name = "distilbert-base-uncased"
tokeniser = AutoTokenizer.from_pretrained(model_name)
encoded = tokeniser(sentence, return_tensors="pt")
print(encoded["input_ids"])
print(encoded["attention_mask"])
print(encoded['input_ids'].shape)
tokens = tokeniser.convert_ids_to_tokens(encoded["input_ids"][0])
print(tokens)
"""
11 tokens were produced, including with special tokens such as [CLS] and [SEP].
Tokens produced showed they are not equal to the number of formal English words.
"""

# Exercise 2: batch + padding
texts = [
    "AI is useful.",
    "Artificial intelligence system can process complex language inputs."
]
encoded = tokeniser(texts, padding=True, truncation=True, return_tensors="pt")
print(encoded["input_ids"].shape)
print(encoded["attention_mask"])
"""
Two sequences with same length, because zero padding is added to the shorter sequence. 
Zeros in the attention_mask indicates token positions are padded instead of real words.
"""

# Exercise 3: hidden-state shape
model = AutoModel.from_pretrained(model_name)
model.eval()
with torch.no_grad():
    output = model(**encoded)
print(output.last_hidden_state.shape)
"""
batch dimension explains the batch size of the texts; sequence dimension shows the 
fixed length of tokens of texts; hidden dimension indicates the size of the contextual
vector representing each token.
"""

# Exercise 4: contextual token representation
token_embeddings = output.last_hidden_state[0] # First sentence tokens embeddings
print(token_embeddings.shape)
print(f"Retrieve one token vector {token_embeddings[1]}")
print(token_embeddings[1].shape)
"""
This shows the token vector representation by 768 numbers
"""

# Exercise 5: mean pooling
def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1)
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1) # not average padding positions
    return summed / counts
mean_pooled = mean_pool(output.last_hidden_state, encoded["attention_mask"])
print(mean_pooled.shape)

# Exercise 6: Cosine similarity
from torch.nn.functional import cosine_similarity
texts = ["The cat is sleeping on the sofa.", 
         "A kitten is resting on the couch.",
         "The stock market fell sharply today."]
encoded = tokeniser(texts, padding=True, truncation=True, return_tensors="pt")
with torch.no_grad():
    output = model(**encoded)
pooled_embeddings = mean_pool(output.last_hidden_state, encoded["attention_mask"])
s12_similarity = cosine_similarity(pooled_embeddings[0], pooled_embeddings[1], dim=0)
s13_similarity = cosine_similarity(pooled_embeddings[0], pooled_embeddings[2], dim=0)
print(s12_similarity)
print(s13_similarity)

# Exercise 7: manual sentiment classification
from transformers import AutoModelForSequenceClassification, pipeline
device = "mps" if torch.mps.is_available() else "cpu"
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
texts = ["This product is fantastic.", "This is one of the worst experiences I've had."]
tokeniser = AutoTokenizer.from_pretrained(model_name)
encoded = tokeniser(texts, padding=True, truncation=True, return_tensors="pt")
encoded = {k: v.to(device) for k, v in encoded.items()}
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
model.eval()
with torch.no_grad():
    output = model(**encoded)
probs = torch.softmax(output.logits, dim=1)
confidences = probs.max(dim=1).values
preds = probs.argmax(dim=1)
labels = [model.config.id2label[pred.item()] for pred in preds]
for label, confidence in zip(labels, confidences):
    print(label, confidence.item())

classifier = pipeline("sentiment-analysis", model=model_name)
results = classifier(texts)
print(results)