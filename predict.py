"""Train the selected model on the development partition and classify a message."""
import argparse
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from experiment import (DATA, SEED, load_sms_data,
                        create_word_vectorizer, normalize_sms_text,
                        create_model_pipeline)


def train_sms_classifier():
    _, df, _ = load_sms_data(DATA)
    train, _ = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.y)
    return create_model_pipeline(
        create_word_vectorizer("tfidf", normalize_sms_text),
        MultinomialNB(alpha=0.1),
    ).fit(train.text, train.y)


def classify_sms(model, message, threshold=0.5):
    p_spam = float(model.predict_proba([message])[0, 1])
    return ("spam" if p_spam >= threshold else "ham"), p_spam


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", help="SMS text to classify")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must lie between 0 and 1")
    result, score = classify_sms(train_sms_classifier(), args.message, args.threshold)
    print(f"Predicted label: {result}; model spam score: {score:.4f}")
    print("The model score is not a calibrated probability; inspect messages before blocking.")
