# pages/1_Chat.py
import streamlit as st
from utils.clients import get_ollama_client
from components.chat import render_messages, init_session

st.title("Chat")
init_session("chat_messages")
client = get_ollama_client()

render_messages(st.session_state.chat_messages)

if prompt := st.chat_input("Say something..."):
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model="qwen2.5:3b",
            messages=st.session_state.chat_messages,
            stream=True,
        )
        reply = st.write_stream(stream)
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
