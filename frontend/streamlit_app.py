import os
import uuid

import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Enterprise AI Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Enterprise AI Assistant")
st.caption("Powered by Ollama, LangGraph, MCP, and RAG")

if "token" not in st.session_state:
    st.session_state.token = None

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


def api_headers():
    return {"Authorization": f"Bearer {st.session_state.token}"}


with st.sidebar:
    st.header("Account")

    if not st.session_state.token:
        auth_mode = st.radio("Choose an option", ["Login", "Register"])

        with st.form("auth_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button(auth_mode)

        if submitted:
            try:
                if auth_mode == "Register":
                    response = requests.post(
                        f"{API_BASE_URL}/register",
                        json={"email": email, "password": password},
                        timeout=30,
                    )
                    response.raise_for_status()
                    st.success("Registration successful. Please log in.")

                else:
                    response = requests.post(
                        f"{API_BASE_URL}/login",
                        data={"username": email, "password": password},
                        timeout=30,
                    )
                    response.raise_for_status()
                    st.session_state.token = response.json()["access_token"]
                    st.session_state.messages = []
                    st.rerun()

            except requests.RequestException as exc:
                detail = getattr(exc.response, "text", str(exc))
                st.error(f"Authentication failed: {detail}")

    else:
        st.success("Logged in")
        if st.button("Logout"):
            st.session_state.token = None
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.subheader("Chat session")
    st.code(st.session_state.session_id)

    if st.button("Start new session"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    use_cache = st.checkbox("Enable semantic cache", value=False)

    if st.session_state.token:
        if st.button("Load chat history"):
            try:
                response = requests.get(
                    f"{API_BASE_URL}/chat/history",
                    headers=api_headers(),
                    params={"session_id": st.session_state.session_id},
                    timeout=30,
                )
                response.raise_for_status()

                history = response.json()
                if isinstance(history, dict):
                    history = [history]

                st.session_state.messages = []
                for turn in reversed(history):
                    st.session_state.messages.append(
                        {"role": "user", "content": turn["user_query"]}
                    )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": turn["assistant_response"]}
                    )

                st.rerun()

            except requests.RequestException as exc:
                st.error(f"Could not load history: {exc}")


if not st.session_state.token:
    st.info("Please log in or register using the sidebar to start chatting.")
    st.stop()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


prompt = st.chat_input("Ask your question...")

if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/chat",
                    headers=api_headers(),
                    json={
                        "session_id": st.session_state.session_id,
                        "message": prompt,
                        "use_semantic_cache": use_cache,
                    },
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()

                reply = result["reply"]
                st.markdown(reply)

                with st.expander("Execution details"):
                    st.write("Intent:", result["intent_category"])
                    st.write("Execution path:", result["execution_path"])
                    st.write("Cache hit:", result["cache_hit"])
                    st.write("Latency (ms):", result["latency_ms"])

                    st.write("Tools used:")
                    st.json(result["tools_used"])

                    st.write("Retrieved document chunks:")
                    st.json(result["retrieved_chunks"])

                st.session_state.messages.append(
                    {"role": "assistant", "content": reply}
                )

            except requests.RequestException as exc:
                detail = getattr(exc.response, "text", str(exc))
                st.error(f"Chat request failed: {detail}")
