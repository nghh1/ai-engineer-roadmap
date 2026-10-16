from src.tokeniser import tokenise_texts, load_tokeniser

def test_tokenisation():
    tokeniser = load_tokeniser("distilbert-base-uncased-finetuned-sst-2-english")
    encoded = tokenise_texts(["short", "this sentence is longer"], tokeniser, max_length=64)
    assert ("input_ids" in encoded) & ("attention_mask" in encoded)
    assert encoded["input_ids"].shape[0] == 2