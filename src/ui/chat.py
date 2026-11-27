import streamlit as st
from src.errors import public_error


def render_answer(answer, current_ids):
    if answer.status == "interrupted":
        st.error("Response interrupted. " + answer.warning)
    elif answer.warning:
        st.warning(answer.warning)
    if answer.sources:
        with st.expander(f"Sources and retrieved passages ({len(answer.sources)})"):
            st.caption("Citation checks verify source IDs, not factual accuracy. Compare claims with the passages below.")
            for source in answer.sources:
                label = "Cited" if source.source_id in answer.cited_ids else "Retrieved only"
                st.write(f"[{source.source_id}] {source.filename} · page {source.page_number} · {label}")
                if source.document_id not in current_ids:
                    st.caption("This source is no longer indexed.")
                st.caption(f"Cosine distance: {source.distance:.4f} (lower is closer; not confidence)")
                st.text(source.content)


def render_chat(runtime, completed, current_ids):
    st.session_state.setdefault("messages", [])
    if st.button("Clear conversation", disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()
    if not completed:
        st.info("Index a PDF in the sidebar, then ask a question about its contents.")
    retry = None
    for index, answer in enumerate(st.session_state.messages):
        with st.chat_message("user"):
            st.write(answer.question)
        with st.chat_message("assistant"):
            st.markdown(answer.text)
            render_answer(answer, current_ids)
            if answer.status == "interrupted" and st.button("Retry question", key=f"retry_{index}", disabled=not completed):
                retry = answer.question
    question = st.chat_input("Ask a question about your PDFs", disabled=not completed, max_chars=4000)
    question = question or retry
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Finding relevant passages…"):
                    answer = runtime.chat.prepare(question)
                st.session_state.messages.append(answer)
                st.write_stream(runtime.chat.stream(answer))
                st.rerun()
            except Exception as exc:
                st.error(public_error(exc))
