from transformers import AutoTokenizer

def load_tokeniser(model_name):
    return AutoTokenizer.from_pretrained(model_name)

def tokenise_texts(texts, tokeniser, max_length):
    encoded = tokeniser(texts, padding=True, truncation=True, 
              max_length=max_length, return_tensors="pt")
    return encoded