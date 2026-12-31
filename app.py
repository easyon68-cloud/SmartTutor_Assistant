import os
from pathlib import Path

import streamlit as st
from openai import OpenAI

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Smart Study AI Tutor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
PROMPT_FILE = ROOT / "master_prompt.txt"

CLASSES = [f"Class {n}" for n in range(6, 13)]
SUBJECTS = ["Mathematics", "Physics", "English", "Biology", "Chemistry"]
MODES = [
    "Explain a concept",
    "Solve a problem step by step",
    "Practice questions",
    "Quiz me",
    "Exam revision",
    "Homework guidance",
]

def get_secret(name: str, default: str = "") -> str:
    """Read a Streamlit secret first, then an environment variable."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, default)).strip()

def load_master_prompt() -> str:
    try:
        return PROMPT_FILE.read_text(encoding="utf-8")
    except OSError:
        return (
            "You are a patient, accurate school tutor. Teach the selected class "
            "and subject at an age-appropriate level. Explain step by step, check "
            "understanding, and never invent textbook page numbers or quotations."
        )

def build_system_message(class_name: str, subject: str, mode: str,
                         language: str, curriculum: str) -> str:
    return f"""{load_master_prompt()}

CURRENT LEARNING SETTINGS
- Grade: {class_name}
- Subject: {subject}
- Learning mode: {mode}
- Preferred response language: {language}
- Curriculum context: {curriculum}

Keep every answer appropriate to this grade and subject. If a question is
outside the selected subject, briefly explain and offer to switch subjects.
"""

# -------------------- Styling --------------------
st.markdown("""
<style>
    .main .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
    .hero {
        padding: 1.25rem 1.4rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #123b68, #236b91);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0;}
    .hero p {color: #e9f4ff; margin: 0;}
    .small-note {font-size: .88rem; color: #777;}
</style>
""", unsafe_allow_html=True)

# -------------------- Header --------------------
st.markdown("""
<div class="hero">
  <h1>📚 NCERT AI Tutor</h1>
  <p>Your friendly learning companion for Classes 6–12</p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Learn concepts, practise questions and prepare for exams with an AI tutor. "
    "This is an independent learning tool, not an official NCERT service."
)

# -------------------- Sidebar settings --------------------
with st.sidebar:
    st.header("🎓 Learning settings")
    selected_class = st.selectbox("Select class", CLASSES, index=6)
    selected_subject = st.selectbox("Select subject", SUBJECTS)
    selected_mode = st.selectbox("Learning mode", MODES)
    language = st.selectbox(
        "Answer language",
        ["English", "Hindi", "Gujarati", "Arabic"],
        index=0,
    )
    curriculum = st.selectbox(
        "Curriculum context",
        ["NCERT / CBSE-aligned", "General school curriculum"],
        index=0,
    )

    st.divider()
    st.subheader("💡 How to use")
    st.markdown(
        "1. Choose your class and subject.\n"
        "2. Select a learning mode.\n"
        "3. Type your question below.\n"
        "4. Ask follow-up questions to understand better."
    )
    if st.button("🧹 Clear this conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("For students: do not enter passwords, phone numbers, addresses, "
               "or other private information.")

# -------------------- API configuration --------------------
api_key = get_secret("GROQ_API_KEY")
model_name = get_secret("GROQ_MODEL", "openai/gpt-oss-20b")

if not api_key:
    st.warning(
        "The AI service is not configured yet. The app owner must add "
        "`GROQ_API_KEY` in Streamlit Secrets before students can chat."
    )
    st.info(
        "For local testing, create `.streamlit/secrets.toml` and add:\n\n"
        '`GROQ_API_KEY = "your_groq_key_here"`\n'
        '`GROQ_MODEL = "openai/gpt-oss-20b"`\n\n'
        "Never upload this secrets file to GitHub."
    )
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
    timeout=30.0,
    max_retries=2,
)

# -------------------- Chat state --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -------------------- Suggested starter prompts --------------------
if not st.session_state.messages:
    st.markdown("### What would you like to learn today?")
    examples = {
        "Explain a topic": f"Explain an important {selected_subject} concept from {selected_class} in simple words.",
        "Give me practice": f"Give me 5 {selected_class} {selected_subject} practice questions, from easy to challenging.",
        "Test my knowledge": f"Create a short 5-question quiz for {selected_class} {selected_subject}. Ask one question at a time.",
    }
    cols = st.columns(3)
    for col, (label, prompt) in zip(cols, examples.items()):
        if col.button(label, use_container_width=True):
            st.session_state.pending_prompt = prompt
            st.rerun()

# Chat input
typed_prompt = st.chat_input(
    f"Ask your {selected_class} {selected_subject} question..."
)
user_prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    system_message = build_system_message(
        selected_class, selected_subject, selected_mode, language, curriculum
    )

    # Keep the most recent turns to limit token use and avoid sending huge histories.
    recent_messages = st.session_state.messages[-12:]
    api_messages = [{"role": "system", "content": system_message}]
    api_messages.extend(
        {"role": item["role"], "content": item["content"]}
        for item in recent_messages
    )

    with st.chat_message("assistant"):
        with st.spinner("Your tutor is preparing an explanation..."):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=api_messages,
                    reasoning_effort="low",
                    max_completion_tokens=2000,
                )
                answer = response.choices[0].message.content or (
                    "I could not prepare an answer. Please try again."
                )
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except Exception as exc:
                # Show a safe reason (no API key or raw details) to help fix problems.
                status = getattr(exc, "status_code", None)
                code = getattr(exc, "code", None)
                reasons = {
                    400: "The request was rejected. Check the model settings.",
                    401: "The API key is wrong. Check GROQ_API_KEY in Secrets.",
                    403: "This API key is not allowed to make this request.",
                    404: "Model not found. Check GROQ_MODEL in Secrets.",
                    429: "Rate limit or no credit left. Wait and try again (free plan limit).",
                }
                reason = reasons.get(status, "Could not reach the AI service.")
                st.error(f"Sorry, the AI service could not answer. {reason}")
                st.caption(f"Error: {type(exc).__name__} | status: {status} | code: {code}")
                st.session_state.messages.pop()
                print(f"Groq API error: {type(exc).__name__}: {exc}", flush=True)

st.divider()
st.markdown(
    '<p class="small-note">AI can make mistakes. Verify important answers '
    'with your teacher and approved learning materials. Do not use this tool '
    'to submit AI-generated work as your own.</p>',
    unsafe_allow_html=True,
)
