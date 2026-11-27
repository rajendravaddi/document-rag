import streamlit as st
from src.errors import public_error


def render_sidebar(runtime):
    with st.sidebar:
        st.header("Knowledge base")
        st.caption("Text-based PDFs · stored locally after indexing")
        st.session_state.setdefault("uploader_version", 0)
        uploads = st.file_uploader("Choose PDF documents", type=["pdf"], accept_multiple_files=True,
                                   key=f"uploads_{st.session_state.uploader_version}")
        st.caption(f"Up to {runtime.settings.max_files} files · {runtime.settings.max_file_mb} MB each")
        if st.button("Index documents", disabled=not uploads, type="primary", width="stretch"):
            try:
                if len(uploads) > runtime.settings.max_files:
                    st.error(f"Select at most {runtime.settings.max_files} files.")
                else:
                    with st.status("Indexing documents…", expanded=True) as status:
                        results = runtime.documents.ingest_many(
                            [(f.name, f.getvalue()) for f in uploads], progress=st.write)
                        status.update(label="Indexing finished", state="complete")
                    st.session_state["upload_results"] = results
                    st.session_state.uploader_version += 1
                    st.rerun()
            except Exception as exc:
                st.error(public_error(exc))
        for result in st.session_state.get("upload_results", []):
            show = st.error if result.status == "failed" else st.success if result.status == "completed" else st.info
            show(f"{result.filename}: {result.message}")
        st.divider()
        documents = runtime.store.list_documents()
        completed = sum(d['status'] == 'completed' for d in documents)
        st.subheader(f"Documents ({len(documents)})")
        if not documents:
            st.info("Your knowledge base is empty. Index a PDF to get started.")
        for doc in documents:
            doc_id = str(doc['id'])
            with st.expander(f"{doc['filename']} · {doc['status']}"):
                st.caption(f"ID {doc_id[:8]} · {doc['file_size'] / 1024:.1f} KB")
                if doc['status'] == 'completed':
                    st.write(f"{doc['page_count']} pages · {doc['chunk_count']} chunks")
                if doc['error_message']:
                    st.warning(doc['error_message'])
                    st.caption("Re-upload this PDF to retry indexing.")
                confirmed = st.checkbox("Confirm permanent deletion", key=f"confirm_{doc_id}")
                if st.button("Delete document", key=f"delete_{doc_id}", disabled=not confirmed):
                    try:
                        runtime.documents.delete(doc['id'])
                        st.rerun()
                    except Exception as exc:
                        st.error(public_error(exc))
        st.divider()
        st.caption("Document text and questions are sent to Gemini. Original PDFs are not retained.")
        return completed, {str(d['id']) for d in documents if d['status'] == 'completed'}
