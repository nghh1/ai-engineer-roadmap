from src.inference import classify_texts
from src.tokeniser import load_tokeniser
from src.models import load_classifier, get_device

def test_model_inference():
    device = get_device()
    texts = ["This is fantastic.", "This is terrible."]
    tokeniser = load_tokeniser("distilbert-base-uncased-finetuned-sst-2-english")
    model = load_classifier("distilbert-base-uncased-finetuned-sst-2-english").to(device)
    results = classify_texts(texts, tokeniser, model, device)
    assert len(results) == 2
    for result in results:
        assert list(result.keys()) == ["text", "label", "confidence"]
        assert 0 <= result["confidence"] <= 1
