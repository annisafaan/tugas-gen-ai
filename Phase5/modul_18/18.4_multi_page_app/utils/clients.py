# utils/clients.py
import streamlit as st
from openai import OpenAI


@st.cache_resource
def get_ollama_client() -> OpenAI:
    base_url = st.secrets.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    api_key = st.secrets.get("OLLAMA_API_KEY", "ollama")
    return OpenAI(api_key=api_key, base_url=base_url)
