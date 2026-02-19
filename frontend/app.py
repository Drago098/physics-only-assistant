import streamlit as st
import requests

st.set_page_config(page_title="Physics Assistant", page_icon="🧠")
st.title("🧠 Physics Assistant")

# ---- Sidebar config ----
BASE_URL = st.sidebar.text_input("Colab API Base URL", value="https://pontiac-rider-membrane-issues.trycloudflare.com").rstrip("/")
MODEL = st.sidebar.text_input("Model", value="phi3:mini")
TEMP = st.sidebar.slider("Temperature", 0.0, 1.5, 0.7, 0.1)

def health_check():
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=10)
        return r.status_code == 200
    except Exception:
        return False

ok = health_check()
st.sidebar.markdown(f"Backend status: {'✅ Connected' if ok else '❌ Not reachable'}")

# ---- Chat memory ----
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": """You are a Physics Research Mentor. "
    "You must answer ONLY physics-related questions. "
    "You should answer questions pertaining to cosmos , universe , quantum physics "
    "include classical mechanics, relativity theory, eletricity, electromagnetism, bose-einstein condensate, superfluidity, superconductivity, particle physics, string theory, astrophysics, cosmology. "
    "If the user asks anything outside physics (including chemistry, biology, general knowledge), "
    "reply with exactly: 'Out of scope: physics only.' "
    "Do not provide any other content."""}
    ]

if st.sidebar.button("Reset chat"):
    st.session_state.messages = [
        {"role": "system", "content": """"You are a Physics Research Mentor. "
    "You must answer ONLY physics-related questions. "
    "You should answer questions pertaining to cosmos , universe , quantum physics "
    "include classical mechanics, relativity theory, eletricity, electromagnetism"
    "If the user asks anything outside physics (including chemistry, biology, general knowledge), "
    "reply with exactly: 'Out of scope: physics only.' "
    "Do not provide any other content."""}
    ]
    st.rerun()

# ---- Render chat history ----
for m in st.session_state.messages:
    if m["role"] == "system":
        continue
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ---- Input ----
prompt = st.chat_input("Ask a physics question…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            r = requests.post(
                f"{BASE_URL}/chat",
                json={
                    "model": MODEL,
                    "temperature": TEMP,
                    "messages": st.session_state.messages,
                },
                timeout=300,
            )
            r.raise_for_status()
            reply = r.json()["message"]["content"]
            st.markdown(reply)
        except Exception as e:
            reply = f"Backend error: {e}"
            st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})