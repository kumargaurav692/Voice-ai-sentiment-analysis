# =============================================================================
# train_sentiment.py
# Robust 5-Class Sentiment Analysis Training Pipeline
# =============================================================================
# Datasets : tweet_eval/sentiment  (Negative / Neutral / Positive)
#            SetFit/sst5           (Very Negative → Very Positive)
# Classes  : Very Negative | Negative | Neutral | Positive | Very Positive
# Models   : Multinomial Naive Bayes | Logistic Regression | Linear SVM
# Outputs  : sentiment_model.pkl | tfidf_vectorizer.pkl | sentiment_classes.pkl
#            confusion_matrix.png | roc_curves.png
# =============================================================================

import re
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── NLTK setup ────────────────────────────────────────────────────────────────
import nltk
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",   quiet=True)

from nltk.corpus import stopwords
from nltk.stem   import WordNetLemmatizer

STOP_WORDS  = set(stopwords.words("english"))
LEMMATIZER  = WordNetLemmatizer()

# 5-class label scheme
CLASS_NAMES = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]


# =============================================================================
# SECTION 1 — LOAD & MERGE DATASETS
# =============================================================================

def load_datasets():
    from datasets    import load_dataset
    from sklearn.utils import resample

    print("[1/5] Loading datasets...")

    # --- tweet_eval/sentiment : 3-class (Neg=0, Neutral=1, Pos=2) ---
    te       = load_dataset("tweet_eval", "sentiment")
    te_train = pd.DataFrame(te["train"])[["text", "label"]]
    te_test  = pd.DataFrame(te["test"])[["text",  "label"]]

    # Remap to unified 5-class: Neg->1, Neutral->2, Pos->3
    remap = {0: 1, 1: 2, 2: 3}
    te_train["label"] = te_train["label"].map(remap)
    te_test["label"]  = te_test["label"].map(remap)

    # --- SetFit/sst5 : 5-class (0=VeryNeg … 4=VeryPos) already aligned ---
    sst       = load_dataset("SetFit/sst5")
    sst_train = pd.DataFrame(sst["train"])[["text", "label"]]
    sst_test  = pd.DataFrame(sst["test"])[["text",  "label"]]

    # --- Combine ---
    train_df = pd.concat([te_train, sst_train], ignore_index=True)
    test_df  = pd.concat([te_test,  sst_test],  ignore_index=True)

    print(f"      Train: {len(train_df):,}  |  Test: {len(test_df):,}")
    print("      Class distribution (train):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"        {i}  {name:<16} : {(train_df['label'] == i).sum():,}")

    # --- Oversample minority classes (Very Neg / Very Pos) to 6,000 each ---
    TARGET = 6_000
    parts  = [train_df]
    for cls_id in [0, 4]:
        minority = train_df[train_df["label"] == cls_id]
        if len(minority) < TARGET:
            parts.append(
                resample(minority, replace=True,
                         n_samples=TARGET - len(minority), random_state=42)
            )
    train_df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=42)

    print(f"\n      After oversampling — Train: {len(train_df):,}")
    print("      Balanced distribution:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"        {i}  {name:<16} : {(train_df['label'] == i).sum():,}")

    return train_df, test_df


# =============================================================================
# SECTION 2 — NLP PREPROCESSING
# =============================================================================

def preprocess(text: str) -> str:
    """
    Pipeline:
      1. Lowercase
      2. Remove URLs
      3. Remove @mentions and #hashtags
      4. Strip HTML tags
      5. Remove special characters / numbers
      6. Tokenize
      7. Remove stopwords
      8. Lemmatize
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)       # URLs
    text = re.sub(r"@\w+|#\w+",      " ", text)       # mentions / hashtags
    text = re.sub(r"<.*?>",           " ", text)       # HTML tags
    text = re.sub(r"[^a-z\s]",        " ", text)       # special chars & numbers
    tokens = [
        LEMMATIZER.lemmatize(t)
        for t in text.split()
        if t not in STOP_WORDS and len(t) > 2
    ]
    return " ".join(tokens)


def preprocess_data(train_df, test_df):
    print("\n[2/5] Preprocessing text...")
    X_train = train_df["text"].map(preprocess)
    X_test  = test_df["text"].map(preprocess)
    y_train = train_df["label"].astype(int)
    y_test  = test_df["label"].astype(int)
    return X_train, X_test, y_train, y_test


# =============================================================================
# SECTION 3 — TF-IDF VECTORIZATION
# =============================================================================

def vectorize(X_train, X_test):
    from sklearn.feature_extraction.text import TfidfVectorizer

    print("[3/5] Vectorizing with TF-IDF...")
    tfidf = TfidfVectorizer(
        max_features=60_000,   # top 60k word/bigram features
        ngram_range=(1, 2),    # unigrams + bigrams
        sublinear_tf=True      # log(TF) dampens high-frequency words
    )
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec  = tfidf.transform(X_test)
    return tfidf, X_train_vec, X_test_vec


# =============================================================================
# SECTION 4 — TRAIN & EVALUATE 3 MODELS
# =============================================================================

def train_and_evaluate(X_train_vec, X_test_vec, y_train, y_test):
    from sklearn.naive_bayes  import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm          import LinearSVC
    from sklearn.metrics      import accuracy_score, classification_report, roc_auc_score

    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0,
            multi_class="multinomial",
            class_weight="balanced"
        ),
        "Linear SVM": LinearSVC(
            C=1.0, max_iter=3000,
            class_weight="balanced"
        ),
    }

    results = {}
    print("\n[4/5] Training & Evaluating Models")
    print("-" * 55)

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        acc   = accuracy_score(y_test, preds)

        # Probability estimates (softmax fallback for SVM)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test_vec)
        else:
            raw   = model.decision_function(X_test_vec)
            e     = np.exp(raw - raw.max(axis=1, keepdims=True))
            proba = e / e.sum(axis=1, keepdims=True)

        auc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro")
        results[name] = {
            "model": model, "acc": acc,
            "auc": auc, "preds": preds, "proba": proba
        }
        print(f"  {name:<22}  Acc={acc:.4f}  Macro-AUC={auc:.4f}")

    # Best model by Macro-AUC
    best_name = max(results, key=lambda k: results[k]["auc"])
    best      = results[best_name]
    print(f"\n  Best model : {best_name}  (Macro-AUC={best['auc']:.4f})")
    print(f"\n  Classification Report ({best_name}):")
    print(classification_report(y_test, best["preds"], target_names=CLASS_NAMES))

    return best_name, best


# =============================================================================
# SECTION 5 — EVALUATION PLOTS
# =============================================================================

def save_plots(best_name, best, y_test):
    from sklearn.metrics       import confusion_matrix, ConfusionMatrixDisplay, roc_curve
    from sklearn.metrics       import auc as sk_auc
    from sklearn.preprocessing import label_binarize
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Confusion Matrix
    cm  = confusion_matrix(y_test, best["preds"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, colorbar=False, xticks_rotation=30
    )
    ax.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    print("  Saved: confusion_matrix.png")

    # ROC Curves (One-vs-Rest per class)
    y_bin  = label_binarize(y_test, classes=list(range(5)))
    colors = ["#ef4444", "#f97316", "#6b7280", "#22c55e", "#3b82f6"]
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    for i, (cls, col) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], best["proba"][:, i])
        ax2.plot(fpr, tpr, color=col, label=f"{cls} (AUC={sk_auc(fpr, tpr):.2f})")
    ax2.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title(f"ROC Curves (OvR) — {best_name}")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=120)
    print("  Saved: roc_curves.png")


# =============================================================================
# SECTION 6 — SAVE MODEL ARTIFACTS
# =============================================================================

def save_artifacts(best_model, tfidf):
    print("\n[5/5] Saving model artifacts...")
    with open("sentiment_model.pkl",   "wb") as f: pickle.dump(best_model, f)
    with open("tfidf_vectorizer.pkl",  "wb") as f: pickle.dump(tfidf, f)
    with open("sentiment_classes.pkl", "wb") as f: pickle.dump(CLASS_NAMES, f)
    print("  Saved: sentiment_model.pkl")
    print("  Saved: tfidf_vectorizer.pkl")
    print("  Saved: sentiment_classes.pkl")
    print("\nDone! Run: streamlit run app.py")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    train_df, test_df               = load_datasets()
    X_train, X_test, y_train, y_test = preprocess_data(train_df, test_df)
    tfidf, X_train_vec, X_test_vec  = vectorize(X_train, X_test)
    best_name, best                 = train_and_evaluate(X_train_vec, X_test_vec, y_train, y_test)
    save_plots(best_name, best, y_test)
    save_artifacts(best["model"], tfidf)
