import streamlit as st
from src.config import Settings
from src.errors import public_error
from src.runtime import create_runtime
from src.ui.sidebar import render_sidebar
from src.ui.chat import render_chat

st.set_page_config(page_title="Document RAG", page_icon="📚", layout="wide")
st.title("Document RAG")
st.caption("Ask your documents. Follow the sources.")
st.info("Each question is independent. Previous messages are displayed but are not sent to the model.", icon="ℹ️")


@st.cache_resource
def get_runtime():
    # A single cached runtime owns startup recovery across Streamlit reruns.
    return create_runtime(Settings.from_env())


try:
    settings = Settings.from_env()
    if not settings.api_key:
        st.warning("Setup needed: add GOOGLE_API_KEY to your local .env file.")
        st.code("cp -n .env.example .env\ndocker compose up -d db\nuv run streamlit run app.py", language="bash")
        st.caption("Read README.md for setup and docs/WALKTHROUGH.md for the implementation guide.")
        st.stop()
    runtime = get_runtime()
    completed, current_ids = render_sidebar(runtime)
    render_chat(runtime, completed, current_ids)
except Exception as exc:
    st.error(public_error(exc))
    st.caption("Check .env and run docker compose up -d db. Restart Streamlit after changing model or database settings.")
