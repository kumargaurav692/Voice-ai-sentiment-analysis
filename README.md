# 🎙️ VoiceAI Assistant — Real-time Speech-to-Text & Text-to-Speech AI

A complete GenAI voice assistant built with **Streamlit**, **OpenAI Whisper**, **Llama 3.1**, and **Google TTS**. Speak to it, and it speaks back!

## 🧬 GenAI Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Speech-to-Text** | OpenAI Whisper Large v3 | Converts voice input to text |
| **Language Model** | Meta Llama 3.1 8B Instruct | Generates intelligent responses |
| **Text-to-Speech** | Google TTS (gTTS) | Converts AI responses to speech |
| **Frontend** | Streamlit | Modern web interface |
| **API Provider** | HuggingFace Router API | Model inference hosting |

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get HuggingFace API Token
- Go to https://huggingface.co/settings/tokens
- Create a token with **Inference** permissions
- Paste it in `.env`:

```
HF_TOKEN=hf_your_token_here
```

### 3. Run
```bash
streamlit run app.py
```

## 🎯 Features
- 🎤 Real-time voice recording in browser
- 🧠 Whisper Large v3 transcription
- 💬 Llama 3.1 8B conversational AI
- 🔊 Auto-playing TTS voice responses (toggle on/off)
- ⌨️ Text input fallback
- 📊 Session stats in sidebar
- 🌌 Modern glassmorphism dark UI

## 🔄 Application Workflow

**Voice Input Flow:**
1. User clicks mic → Records audio → Stops recording
2. Audio sent to Whisper API for transcription
3. Text sent to Llama 3.1 for response generation
4. Response displayed in chat + converted to speech (if TTS enabled)

**Text Input Flow:**
1. User types message
2. Text sent directly to Llama 3.1
3. Response displayed + TTS playback

## 🛠️ Technical Details

**Core Functions:**
- `transcribe()` — Whisper API with retry logic
- `ask_llm()` — Llama 3.1 chat completion
- `text_to_speech()` — gTTS audio generation
- `process_input()` — Main workflow orchestrator

**API Endpoints:**
- Whisper: `router.huggingface.co/hf-inference/models/openai/whisper-large-v3`
- Llama: `router.huggingface.co/v1/chat/completions`

**Key Features:**
- No conversation memory (each message independent)
- Audio hash tracking prevents reprocessing
- 3-retry mechanism with 60s timeout
- English-only responses regardless of input language

## 📁 Project Structure
```
Project_Final/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env               # HuggingFace API token
└── README.md          # Documentation
```

## 🚨 Troubleshooting

**"410 Client Error"** → App uses latest HuggingFace router endpoints
**"No speech detected"** → Allow microphone access in browser
**"Whisper error"** → Network timeout, app has retry mechanism
**"TTS failed"** → Toggle TTS off, text responses still work