import streamlit as st
import requests
import uuid

st.set_page_config(page_title="Physics Assistant", page_icon="🧠")
st.title("🧠 Physics Assistant")

# ---- Sidebar config ----
BASE_URL = st.sidebar.text_input("Backend URL", value="http://localhost:8000")
MODEL = st.sidebar.text_input("Model", value="phi3:mini")
TEMP = st.sidebar.slider("Temperature", 0.0, 1.5, 0.7, 0.1)

SHOW_METRICS = st.sidebar.checkbox("Show metrics", value=True)

def health_check():
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=10)
        return r.status_code == 200
    except Exception:
        return False

ok = health_check()
st.sidebar.markdown(f"Backend status: {'✅ Connected' if ok else '❌ Not reachable'}")

# ---- Session ID (for MLflow grouping) ----
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ---- Chat memory ----
SYSTEM_PROMPT = """You are a Physics Research Mentor.
You must answer ONLY physics-related questions.
If the user asks anything outside physics (including chemistry, biology, general knowledge),
reply with exactly: 'Out of scope: physics only.'
Do not provide any other content."""

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

if st.sidebar.button("Reset chat"):
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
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
            headers = {"X-Session-ID": st.session_state.session_id}

            r = requests.post(
                f"{BASE_URL}/chat",
                json={
                    "model": MODEL,
                    "temperature": TEMP,
                    "messages": st.session_state.messages,
                    "include_metrics": True,
                    "physics_only": True,
                    "top_p": 0.9,
                    "num_predict": 128,
                },
                headers=headers,
                timeout=300,
            )
            r.raise_for_status()

            data = r.json()
            reply = data.get("answer", "")
            metrics = data.get("metrics")
            blocked = data.get("blocked", False)

            st.markdown(reply)

            if SHOW_METRICS and metrics:
                with st.expander("Metrics"):
                    st.json(metrics)

        except Exception as e:
            reply = f"Backend error: {e}"
            st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})