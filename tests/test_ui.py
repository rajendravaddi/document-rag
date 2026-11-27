from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from streamlit.testing.v1 import AppTest
from src.config import Settings
from src.models import Source
from src.services.chat_service import ChatService


def test_setup_without_key(monkeypatch):
    monkeypatch.setattr(Settings, 'from_env', classmethod(lambda cls: Settings(api_key='')))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=10).run()
    assert not app.exception
    assert any('GOOGLE_API_KEY' in item.value for item in app.warning)


def test_chat_rerun_clear_and_delete(monkeypatch):
    import src.runtime
    settings = Settings(api_key='fake-key')
    monkeypatch.setattr(Settings, 'from_env', classmethod(lambda cls: settings))
    store = Mock()
    document = dict(id='doc-1', filename='atlas.pdf', status='completed', file_size=50,
                    page_count=2, chunk_count=2, error_message=None)
    store.list_documents.return_value = [document]
    retriever = SimpleNamespace(retrieve=lambda _: [Source('S1', 'doc-1', 'atlas.pdf', 1, 'Mira owns Atlas.', 0.1)])
    llm = SimpleNamespace(stream=lambda _: iter(['Mira ', 'owns Atlas [S1].']))
    docs = Mock()
    def delete(_):
        store.list_documents.return_value = []
    docs.delete.side_effect = delete
    runtime = SimpleNamespace(settings=settings, store=store, documents=docs, chat=ChatService(retriever, llm))
    monkeypatch.setattr(src.runtime, 'create_runtime', lambda _: runtime)
    import streamlit as st
    st.cache_resource.clear()
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=10).run()
    assert not app.exception
    app.chat_input[0].set_value('Who owns Atlas?').run()
    assert not app.exception
    assert app.session_state['messages'][0].status == 'completed'
    app.run()
    assert len(app.session_state['messages']) == 1
    app.checkbox[0].check().run()
    next(b for b in app.button if b.label == 'Delete document').click().run()
    assert not app.exception
    assert any('no longer indexed' in c.value for c in app.caption)
    next(b for b in app.button if b.label == 'Clear conversation').click().run()
    assert app.session_state['messages'] == []
    assert app.chat_input[0].disabled
    docs.ingest_many.assert_not_called()
    st.cache_resource.clear()
