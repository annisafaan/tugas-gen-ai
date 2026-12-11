# app.py - Entry point (Home page) for 18.4 Multi-Page App
import streamlit as st

st.set_page_config(page_title="My AI App", page_icon="🤖", layout="wide")
st.title("My Multi-Page AI App (Ollama Local)")
st.info("Select a page from the sidebar: Chat, RAG, or Evaluation.")
