import streamlit as st
import requests
import tempfile
import os
import base64
from gtts import gTTS
from audio_recorder_streamlit import audio_recorder
from dotenv import load_dotenv

# Sentiment — graceful fallback if model not trained yet
try:
    from sentiment_utils import predict_sentiment
    SENTIMENT_AVAILABLE = True
except Exception:
    SENTIMENT_AVAILABLE = False

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

WHISPER_API = "https://router.huggingface.co/hf-inference/models/openai/whisper-large-v3"
LLM_API = "https://router.huggingface.co/v1/chat/completions"
LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# ── helpers ──────────────────────────────────────────────────────────────────

def transcribe(audio_bytes: bytes) -> str:
    import time
    for attempt in range(3):
        try:
            resp = requests.post(
                WHISPER_API,
                headers={**HEADERS, "Content-Type": "audio/wav"},
                data=audio_bytes,
                timeout=60
            )
            resp.raise_for_status()
            result = resp.json()
            if isinstance(result, dict) and "error" in result:
                raise Exception(result["error"])
            return result.get("text", "")
        except Exception as e:
            if attempt == 2:
                raise e
            time.sleep(2)

def ask_llm(prompt: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful, concise AI voice assistant. Always respond in English only, regardless of the language of the input."},
        {"role": "user", "content": prompt}
    ]
    payload = {"model": LLM_MODEL, "messages": messages, "max_tokens": 300, "temperature": 0.7}
    resp = requests.post(LLM_API, headers=HEADERS, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()

def text_to_speech(text: str) -> str:
    tts = gTTS(text=text, lang="en", slow=False)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
        tts.save(f.name)
        return f.name

def autoplay_audio(path: str):
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    st.markdown(
        f'<audio autoplay controls style="width:100%">'
        f'<source src="data:audio/mp3;base64,{data}" type="audio/mp3"></audio>',
        unsafe_allow_html=True,
    )

# ── sentiment helper ─────────────────────────────────────────────────────────

def get_sentiment(text: str):
    if not SENTIMENT_AVAILABLE:
        return None
    try:
        return predict_sentiment(text)
    except Exception:
        return None

# ── page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="VoiceAI Assistant", page_icon="🎙️", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #f0f0f0;
}

.chat-bubble-user {
    background: linear-gradient(90deg, #6a11cb, #2575fc);
    color: white;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0;
    max-width: 80%;
    margin-left: auto;
    font-size: 0.95rem;
}

.chat-bubble-ai {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    color: #e0e0e0;
    padding: 12px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 8px 0;
    max-width: 80%;
    font-size: 0.95rem;
    backdrop-filter: blur(10px);
}

.title-glow {
    text-align: center;
    font-size: 2.4rem;
    font-weight: 600;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.subtitle {
    text-align: center;
    color: rgba(255,255,255,0.45);
    font-size: 0.9rem;
    margin-bottom: 2rem;
}

.status-pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 4px 0;
}

.pill-green  { background: rgba(52,211,153,0.2); color: #34d399; border: 1px solid #34d399; }
.pill-blue   { background: rgba(96,165,250,0.2); color: #60a5fa; border: 1px solid #60a5fa; }
.pill-purple { background: rgba(167,139,250,0.2); color: #a78bfa; border: 1px solid #a78bfa; }
.pill-vpos   { background: rgba(34,197,94,0.2);   color: #22c55e; border: 1px solid #22c55e; font-size:0.72rem; padding:2px 10px; border-radius:12px; }
.pill-pos    { background: rgba(52,211,153,0.15); color: #34d399; border: 1px solid #34d399; font-size:0.72rem; padding:2px 10px; border-radius:12px; }
.pill-neu    { background: rgba(156,163,175,0.2); color: #9ca3af; border: 1px solid #9ca3af; font-size:0.72rem; padding:2px 10px; border-radius:12px; }
.pill-neg    { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid #f87171; font-size:0.72rem; padding:2px 10px; border-radius:12px; }
.pill-vneg   { background: rgba(185,28,28,0.2);   color: #dc2626; border: 1px solid #dc2626; font-size:0.72rem; padding:2px 10px; border-radius:12px; }

div[data-testid="stTextInput"] input {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    color: white !important;
    border-radius: 12px !important;
}

div[data-testid="stButton"] button {
    background: linear-gradient(90deg, #6a11cb, #2575fc) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
}
</style>
""", unsafe_allow_html=True)

# ── session state ─────────────────────────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []
if "tts_enabled" not in st.session_state:
    st.session_state.tts_enabled = True
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None

# ── header ────────────────────────────────────────────────────────────────────

st.markdown('<div class="title-glow">🎙️ VoiceAI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Whisper · Llama-3.1-8B · gTTS — Real-time GenAI Voice Pipeline</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
col1.markdown('<span class="status-pill pill-purple">🧠 Llama-3.1-8B</span>', unsafe_allow_html=True)
col2.markdown('<span class="status-pill pill-blue">🎤 Whisper v3</span>', unsafe_allow_html=True)
col3.markdown('<span class="status-pill pill-green">🔊 gTTS</span>', unsafe_allow_html=True)

st.divider()

# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.session_state.tts_enabled = st.toggle("🔊 Voice Response (TTS)", value=st.session_state.tts_enabled)
    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    st.metric("Messages", len(st.session_state.history))
    st.metric("Turns", len(st.session_state.history) // 2)
    if st.button("🗑️ Clear Chat"):
        st.session_state.history = []
        st.rerun()
    st.markdown("---")
    st.markdown("### 🧬 GenAI Stack")
    st.markdown("- **STT**: OpenAI Whisper Large v3\n- **LLM**: Llama 3.1 8B Instruct\n- **TTS**: Google TTS\n- **Infra**: HuggingFace Router API")
    st.markdown("---")
    st.markdown("### 🎭 Sentiment Analysis")
    if SENTIMENT_AVAILABLE:
        st.success("✅ Model loaded")
        # live analyser
        live_text = st.text_area("Analyse any text:", height=80, key="live_sa")
        if live_text:
            r = get_sentiment(live_text)
            if r:
                color_map = {
                    "Very Positive": "#22c55e", "Positive": "#34d399",
                    "Neutral": "#9ca3af", "Negative": "#f87171", "Very Negative": "#dc2626"
                }
                icon_map = {
                    "Very Positive": "😄", "Positive": "😊",
                    "Neutral": "😐", "Negative": "😞", "Very Negative": "😠"
                }
                col = color_map.get(r["label"], "#9ca3af")
                ico = icon_map.get(r["label"], "😐")
                st.markdown(f'<b style="color:{col}">{ico} {r["label"]} ({r["confidence"]:.0%})</b>', unsafe_allow_html=True)
                # show all class scores as a mini bar
                if "scores" in r:
                    for cls, score in r["scores"].items():
                        st.progress(score, text=f"{cls}: {score:.0%}")
    else:
        st.warning("⚠️ Run `python train_sentiment.py` first")

# ── chat history ──────────────────────────────────────────────────────────────

chat_container = st.container()
with chat_container:
    for msg in st.session_state.history:
            sentiment_badge = ""
            if SENTIMENT_AVAILABLE and "sentiment" in msg and msg["sentiment"]:
                s = msg["sentiment"]
                pill_map = {
                    "Very Positive": ("pill-vpos", "😄"),
                    "Positive":      ("pill-pos",  "😊"),
                    "Neutral":       ("pill-neu",  "😐"),
                    "Negative":      ("pill-neg",  "😞"),
                    "Very Negative": ("pill-vneg", "😠"),
                }
                cls, icon = pill_map.get(s["label"], ("pill-neu", "😐"))
                sentiment_badge = f' <span class="status-pill {cls}">{icon} {s["label"]} {s["confidence"]:.0%}</span>'
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-bubble-user">🧑 {msg["content"]}{sentiment_badge}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-bubble-ai">🤖 {msg["content"]}{sentiment_badge}</div>', unsafe_allow_html=True)

st.divider()

# ── input section ─────────────────────────────────────────────────────────────

st.markdown("#### 🎤 Speak or Type")

tab1, tab2 = st.tabs(["🎙️ Voice Input", "⌨️ Text Input"])

def process_input(user_text: str):
    if not user_text.strip():
        return
    user_sentiment = get_sentiment(user_text)
    st.session_state.history.append({"role": "user", "content": user_text, "sentiment": user_sentiment})

    with st.spinner("🧠 Thinking..."):
        try:
            reply = ask_llm(user_text)
        except Exception as e:
            reply = f"⚠️ LLM error: {e}"

    ai_sentiment = get_sentiment(reply)
    st.session_state.history.append({"role": "assistant", "content": reply, "sentiment": ai_sentiment})

    if st.session_state.tts_enabled:
        try:
            audio_path = text_to_speech(reply)
            autoplay_audio(audio_path)
            os.unlink(audio_path)
        except Exception as e:
            st.warning(f"TTS failed: {e}")

    st.rerun()

with tab1:
    st.markdown('<p style="color:rgba(255,255,255,0.5);font-size:0.85rem;">Click mic to start, click again to stop. Processes once per recording.</p>', unsafe_allow_html=True)
    audio_bytes = audio_recorder(
        text="",
        recording_color="#6a11cb",
        neutral_color="#2575fc",
        icon_size="2x",
    )
    if audio_bytes and len(audio_bytes) > 1000:
        import hashlib
        audio_hash = hashlib.md5(audio_bytes).hexdigest()
        if audio_hash != st.session_state.last_audio_hash:
            st.session_state.last_audio_hash = audio_hash
            with st.spinner("🎤 Transcribing with Whisper..."):
                try:
                    transcript = transcribe(audio_bytes)
                    if transcript and transcript.strip() and transcript.strip() != ".":
                        st.success(f"📝 Transcribed: *{transcript}*")
                        process_input(transcript)
                    else:
                        st.warning("⚠️ No speech detected. Please try again.")
                except Exception as e:
                    st.error(f"Whisper error: {e}")

with tab2:
    with st.form("text_form", clear_on_submit=True):
        user_input = st.text_input("Type your message", placeholder="Ask me anything...", label_visibility="collapsed")
        submitted = st.form_submit_button("Send ➤")
        if submitted and user_input:
            process_input(user_input)
