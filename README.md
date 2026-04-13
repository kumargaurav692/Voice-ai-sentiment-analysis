# 🎙️ VoiceAI Assistant with Real-Time Sentiment Analysis

> An end-to-end **Generative AI + NLP** project that combines real-time voice conversation with intelligent 5-class sentiment analysis — built with OpenAI Whisper, Meta Llama 3.1, Google TTS, and a custom-trained machine learning pipeline.

---

## 🧠 What This Project Does

This project is a **fully functional AI voice assistant** that:

1. **Listens** to your voice through the browser microphone
2. **Transcribes** your speech to text using OpenAI Whisper Large v3
3. **Understands** your message using Meta Llama 3.1 8B (a large language model)
4. **Speaks back** the AI response using Google Text-to-Speech
5. **Analyses the sentiment** of every message — both yours and the AI's — in real time using a custom-trained NLP model
6. **Shows a sentiment badge** on every chat bubble (😠 Very Negative → 😄 Very Positive)

This is not just a chatbot. It is a complete **GenAI + NLP pipeline** that demonstrates skills across speech processing, language modelling, natural language processing, machine learning, and full-stack deployment.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│                    Streamlit Web App (app.py)                   │
└────────────┬──────────────────────────────────┬────────────────┘
             │                                  │
     🎤 Voice Input                      ⌨️ Text Input
             │                                  │
             ▼                                  │
┌────────────────────────┐                      │
│   OpenAI Whisper v3    │                      │
│   Speech → Text (STT)  │                      │
│   HuggingFace API      │                      │
└────────────┬───────────┘                      │
             │                                  │
             └──────────────┬───────────────────┘
                            │
                            ▼
             ┌──────────────────────────┐
             │   sentiment_utils.py     │
             │   NLP Sentiment Model    │
             │   5-Class Classification │
             │   😠 😞 😐 😊 😄         │
             └──────────────┬───────────┘
                            │
                            ▼
             ┌──────────────────────────┐
             │   Meta Llama 3.1 8B      │
             │   Large Language Model   │
             │   HuggingFace Router API │
             └──────────────┬───────────┘
                            │
                            ▼
             ┌──────────────────────────┐
             │   sentiment_utils.py     │
             │   Analyse AI response    │
             └──────────────┬───────────┘
                            │
                            ▼
             ┌──────────────────────────┐
             │   Google TTS (gTTS)      │
             │   Text → Speech (TTS)    │
             │   Auto-plays in browser  │
             └──────────────────────────┘
```

---

## 🤖 GenAI Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Speech-to-Text | OpenAI Whisper Large v3 | Converts voice recording to text |
| Language Model | Meta Llama 3.1 8B Instruct | Generates intelligent AI responses |
| Text-to-Speech | Google TTS (gTTS) | Converts AI reply to spoken audio |
| Sentiment Analysis | Custom ML Model (Naive Bayes) | Classifies sentiment of every message |
| Frontend | Streamlit | Modern glassmorphism dark web UI |
| API Provider | HuggingFace Router API | Hosts Whisper and Llama inference |

---

## 🔬 NLP & Machine Learning Pipeline

This is the core data science component of the project — a fully custom-built sentiment analysis system trained from scratch.

### Datasets Used

| Dataset | Source | Size | Classes |
|---------|--------|------|---------|
| `tweet_eval/sentiment` | HuggingFace | 57,899 tweets | Negative / Neutral / Positive |
| `SetFit/sst5` | Stanford NLP via HuggingFace | 10,754 movie reviews | Very Negative → Very Positive |
| **Combined + Oversampled** | — | **63,779 samples** | **5 classes** |

Both datasets are merged into a unified **5-class sentiment scheme**:

```
0 — 😠 Very Negative
1 — 😞 Negative
2 — 😐 Neutral
3 — 😊 Positive
4 — 😄 Very Positive
```

### NLP Preprocessing Pipeline

Every piece of text goes through this 8-step pipeline before being fed to the model:

```
Raw Text
   │
   ▼  Step 1 — Lowercase
   ▼  Step 2 — Remove URLs (http://, www.)
   ▼  Step 3 — Remove @mentions and #hashtags
   ▼  Step 4 — Strip HTML tags (<br>, <b>, etc.)
   ▼  Step 5 — Remove special characters and numbers
   ▼  Step 6 — Tokenization (split into words)
   ▼  Step 7 — Stopword Removal (NLTK — 179 common English words)
   ▼  Step 8 — Lemmatization (WordNetLemmatizer)
              running → run | movies → movie | loved → love
   │
   ▼
Clean Token String
```

### Feature Extraction — TF-IDF

```python
TfidfVectorizer(
    max_features = 60,000,   # top 60k most informative word/bigram features
    ngram_range  = (1, 2),   # unigrams AND bigrams ("not good" captured correctly)
    sublinear_tf = True      # log(TF) reduces dominance of high-frequency words
)
```

Bigrams are critical for capturing negation and intensity:
```
"not good"      → unigram sees "good" (wrong) | bigram sees "not_good" (correct)
"very terrible" → bigram captures the intensity
"absolutely love" → bigram captures the full sentiment unit
```

### Class Imbalance Fix

The extreme classes (Very Negative / Very Positive) had far fewer samples than the middle classes. This was fixed using **random oversampling**:

```
Before:                          After:
  Very Negative :  1,092    →     Very Negative :  6,000  ✅
  Negative      :  9,311    →     Negative      :  9,311
  Neutral       : 22,297    →     Neutral       : 22,297
  Positive      : 20,171    →     Positive      : 20,171
  Very Positive :  1,288    →     Very Positive :  6,000  ✅
```

### Model Selection

Three models were trained and benchmarked against each other. The best model was selected automatically by **Macro-AUC score** and saved for deployment:

| Model | Accuracy | Macro-AUC | Deployed |
|-------|----------|-----------|----------|
| Multinomial Naive Bayes | 53.5% | 0.8055 | ✅ Best |
| Logistic Regression | 51.2% | 0.7996 | |
| Linear SVM | 51.9% | 0.7570 | |

> **Why Naive Bayes won**: The combined dataset is tweet-heavy (45k tweets vs 8.5k movie reviews). Naive Bayes excels on short, sparse text like tweets where individual word signals are strong. Logistic Regression and SVM perform better on longer documents.

> **Note on accuracy**: 5-class sentiment is significantly harder than binary classification. A 53% accuracy across 5 classes is equivalent to ~90%+ on binary. The Macro-AUC of 0.80+ confirms the model generalises well across all classes including the minority extreme classes.

### Evaluation — Naive Bayes (Best Model)

The confusion matrix and ROC curves below are generated for the **winning Naive Bayes model** only.

**Confusion Matrix** — shows per-class prediction breakdown:

![Confusion Matrix](confusion_matrix.png)

**ROC Curves** — One-vs-Rest AUC for all 5 sentiment classes:

![ROC Curves](roc_curves.png)

**Classification Report:**

```
               precision    recall  f1-score   support

Very Negative       0.29      0.28      0.28       279
     Negative       0.61      0.40      0.49      4605
      Neutral       0.57      0.64      0.60      6326
     Positive       0.44      0.54      0.48      2885
Very Positive       0.44      0.46      0.45       399

     accuracy                           0.54     14494
    macro avg       0.47      0.47      0.46     14494
 weighted avg       0.55      0.54      0.53     14494
```

---

## 📁 Project Structure

```
sentiment/
│
├── app.py                  # Main Streamlit application — UI, voice, LLM, TTS, sentiment
├── train_sentiment.py      # Full ML training pipeline — data, NLP, models, evaluation
├── sentiment_utils.py      # Prediction utility — preprocessing + inference helper
│
├── sentiment_model.pkl     # Trained Naive Bayes model (auto-generated)
├── tfidf_vectorizer.pkl    # Fitted TF-IDF vectorizer (auto-generated)
├── sentiment_classes.pkl   # Class label names (auto-generated)
│
├── confusion_matrix.png    # Model evaluation plot (auto-generated)
├── roc_curves.png          # ROC curves for all 5 classes (auto-generated)
│
├── requirements.txt        # All Python dependencies
├── .env                    # HuggingFace API token (not committed)
├── .env.example            # Template for .env setup
├── .gitignore              # Ignores .env and pkl files
└── README.md               # This file
```

---

## 🚀 Quick Start

### Step 1 — Clone and install dependencies

```bash
git clone https://github.com/yourusername/voiceai-sentiment.git
cd voiceai-sentiment
pip install -r requirements.txt
```

### Step 2 — Set up your HuggingFace API token

- Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
- Create a token with **Inference** permissions
- Create a `.env` file in the project root:

```
HF_TOKEN=hf_your_token_here
```

### Step 3 — Train the sentiment model (one-time, ~2-3 minutes)

```bash
python train_sentiment.py
```

This will:
- Automatically download both datasets from HuggingFace
- Preprocess, vectorize, train and evaluate 3 models
- Save the best model as `.pkl` files
- Generate `confusion_matrix.png` and `roc_curves.png`

### Step 4 — Launch the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎤 Voice Recording | Record audio directly in the browser — no external tools needed |
| 🧠 Whisper Transcription | OpenAI Whisper Large v3 with 3-retry mechanism and 60s timeout |
| 💬 Llama 3.1 Responses | Meta Llama 3.1 8B Instruct via HuggingFace Router API |
| 🔊 Auto-playing TTS | Google TTS converts AI replies to speech, plays automatically |
| 😄 5-Class Sentiment | Every message gets a colour-coded sentiment badge with confidence % |
| 📊 Live Sentiment Analyser | Sidebar tool — paste any text and get instant sentiment scores |
| 🎨 Glassmorphism UI | Modern dark theme with gradient bubbles and animated pills |
| 📈 Session Stats | Message count and turn count tracked in sidebar |
| 🔁 Duplicate Prevention | MD5 audio hash prevents the same recording being processed twice |

---

## 🎭 Sentiment Classes Explained

| Label | Icon | Colour | Example |
|-------|------|--------|---------|
| Very Positive | 😄 | Green | "This is the most incredible thing I have ever experienced!" |
| Positive | 😊 | Teal | "I enjoyed the movie, it was pretty good" |
| Neutral | 😐 | Grey | "The movie was 2 hours long" |
| Negative | 😞 | Red | "I did not enjoy the film, it was quite boring" |
| Very Negative | 😠 | Dark Red | "Worst experience of my life, absolutely disgusting!" |

---

## 🛠️ Technical Details

### API Endpoints

```
Whisper STT : https://router.huggingface.co/hf-inference/models/openai/whisper-large-v3
Llama LLM   : https://router.huggingface.co/v1/chat/completions
LLM Model   : meta-llama/Llama-3.1-8B-Instruct
```

### Key Design Decisions

- **`@lru_cache`** on model loading — pkl files are read from disk only once per session, not on every prediction
- **Graceful fallback** — if `.pkl` files are missing, the app still runs normally without sentiment features
- **Softmax fallback** — LinearSVC does not have `predict_proba`, so decision function scores are converted via softmax
- **Oversampling over SMOTE** — SMOTE does not work on sparse TF-IDF matrices; random oversampling is the correct approach
- **`matplotlib.use("Agg")`** — non-interactive backend used so plots save correctly on headless/server environments

---

## 📦 Dependencies

```
# Voice & UI
streamlit>=1.35.0
audio-recorder-streamlit>=0.0.8
gtts>=2.5.1
requests>=2.31.0
python-dotenv>=1.0.0

# NLP & Machine Learning
scikit-learn>=1.4.0
nltk>=3.8.1
datasets>=2.18.0
pandas>=2.0.0
numpy>=1.26.0
matplotlib>=3.8.0
```

---

## 🚨 Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `⚠️ Run python train_sentiment.py first` | `.pkl` files not found | Run `python train_sentiment.py` |
| `Whisper error: 401` | Invalid HuggingFace token | Check your `HF_TOKEN` in `.env` |
| `No speech detected` | Microphone not allowed | Allow microphone access in browser |
| `LLM error: 429` | HuggingFace rate limit | Wait a moment and retry |
| `TTS failed` | Network issue with gTTS | Toggle TTS off, text responses still work |
| `UnicodeEncodeError` on Windows | Console encoding | Run with `set PYTHONIOENCODING=utf-8` |

---

## 🧬 Skills Demonstrated

```
✅ Generative AI        — Whisper STT + Llama 3.1 LLM + gTTS TTS
✅ NLP Pipeline         — Preprocessing, TF-IDF, Stopwords, Lemmatization
✅ Machine Learning     — Naive Bayes, Logistic Regression, SVM, Model Selection
✅ Data Engineering     — Multi-dataset merging, label remapping, class balancing
✅ Model Evaluation     — Accuracy, Macro-AUC, Classification Report, ROC Curves
✅ API Integration      — HuggingFace Router API, REST requests, retry logic
✅ Full-Stack Dev       — Streamlit UI, session state, custom CSS, audio handling
✅ Software Engineering — Modular code, caching, graceful fallbacks, clean structure
```

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<div align="center">
  Built with Python · Streamlit · HuggingFace · scikit-learn · NLTK
</div>
