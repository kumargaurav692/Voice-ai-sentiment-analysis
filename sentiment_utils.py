# =============================================================================
# sentiment_utils.py
# 5-Class Sentiment Prediction Utility
# =============================================================================
# Loads trained model artifacts once (cached) and exposes predict_sentiment()
# for use by app.py or any other module.
#
# Returns:
#   label      — Very Negative / Negative / Neutral / Positive / Very Positive
#   confidence — probability of the predicted class (0.0 – 1.0)
#   scores     — probability for every class as a dict
# =============================================================================

import re
import pickle
import numpy as np
from functools import lru_cache

import nltk
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)

from nltk.corpus import stopwords
from nltk.stem   import WordNetLemmatizer

_STOP_WORDS  = set(stopwords.words("english"))
_LEMMATIZER  = WordNetLemmatizer()


# =============================================================================
# TEXT PREPROCESSING  (must match train_sentiment.py exactly)
# =============================================================================

def _preprocess(text: str) -> str:
    """
    Applies the same 8-step NLP pipeline used during training:
    lowercase → remove URLs → remove mentions/hashtags → strip HTML
    → remove special chars → tokenize → stopword removal → lemmatize
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)       # remove URLs
    text = re.sub(r"@\w+|#\w+",      " ", text)       # remove mentions/hashtags
    text = re.sub(r"<.*?>",           " ", text)       # strip HTML
    text = re.sub(r"[^a-z\s]",        " ", text)       # remove special chars
    tokens = [
        _LEMMATIZER.lemmatize(t)
        for t in text.split()
        if t not in _STOP_WORDS and len(t) > 2
    ]
    return " ".join(tokens)


# =============================================================================
# MODEL LOADING  (cached — loaded from disk only once per session)
# =============================================================================

@lru_cache(maxsize=1)
def _load_artifacts():
    """Loads and caches model, vectorizer, and class names from pkl files."""
    with open("sentiment_model.pkl",   "rb") as f: model   = pickle.load(f)
    with open("tfidf_vectorizer.pkl",  "rb") as f: tfidf   = pickle.load(f)
    with open("sentiment_classes.pkl", "rb") as f: classes = pickle.load(f)
    return model, tfidf, classes


# =============================================================================
# PREDICTION
# =============================================================================

def predict_sentiment(text: str) -> dict:
    """
    Predicts the sentiment of the given text.

    Args:
        text: Raw input string (any length, any style)

    Returns:
        {
            "label":      str,   # e.g. "Positive"
            "confidence": float, # probability of predicted class, 0.0–1.0
            "scores":     dict   # probability for all 5 classes
        }
    """
    model, tfidf, classes = _load_artifacts()

    # Preprocess and vectorize
    cleaned = _preprocess(text)
    vec     = tfidf.transform([cleaned])

    # Predict class
    label_idx = int(model.predict(vec)[0])

    # Get probabilities (softmax fallback for models without predict_proba e.g. SVM)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
    else:
        raw   = model.decision_function(vec)[0]
        e     = np.exp(raw - raw.max())
        proba = e / e.sum()

    return {
        "label":      classes[label_idx],
        "confidence": float(proba[label_idx]),
        "scores":     {cls: float(p) for cls, p in zip(classes, proba)},
    }
