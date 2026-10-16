from src.models import get_device
from src.tokeniser import load_tokeniser
from src.models import load_classifier, load_base_model
from src.inference import classify_texts
from src.embeddings import embed_texts, similarity

def main():
    device = get_device()
    # Sentiment classification
    classifier_name = "distilbert-base-uncased-finetuned-sst-2-english"
    sentiment_tokeniser = load_tokeniser(classifier_name)
    classifier = load_classifier(classifier_name).to(device)
    results = classify_texts(["This course is excellent.", "This product is terrible."], 
                             sentiment_tokeniser, 
                             classifier, 
                             device)
    print(results)
    # Embeddings comparison
    base_name = "distilbert-base-uncased"
    embedding_tokeniser = load_tokeniser(base_name)
    base_model = load_base_model(base_name).to(device)
    texts = [
        "The cat sleeps on the couch.",
        "A kitten is resting on the sofa.",
        "The stock market declined today."
    ]
    score = similarity(texts[0], texts[1], embedding_tokeniser, base_model, device)
    print(score)

if __name__ == "__main__":
    main()