from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import pymupdf
from src.config import Settings
from src.errors import AppError
from src.rag.loader import load_pdf
from src.rag.splitter import split_pages
from src.services.document_service import DocumentService
from src.rag.retriever import Retriever
from src.services.chat_service import ChatService
from src.rag.prompts import INSUFFICIENT


def fake_store():
    from src.rag.vector_store import VectorStore
    store = Mock(spec=VectorStore)
    store.claim.return_value = 'doc-1'
    store.has_documents.return_value = True
    store.search.return_value = [dict(document_id='doc-1', filename='a.pdf', page_number=2,
                                    content='The budget is 500 credits.', distance=0.1)]
    return store


def test_page_preservation(pdf_bytes, settings):
    pages, count, skipped = load_pdf(pdf_bytes, 'sample.pdf', settings)
    chunks = split_pages(pages, settings)
    assert count == 2 and skipped == 0
    assert [c.page_number for c in chunks] == [1, 2]
    assert 'budget' in chunks[1].content


@pytest.mark.parametrize('data,name', [(b'bad', 'x.pdf'), (b'%PDF-fake', 'x.txt')])
def test_invalid_pdf(data, name, settings):
    with pytest.raises(AppError):
        load_pdf(data, name, settings)


def test_empty_and_protected_pdf(settings):
    with pymupdf.open() as pdf:
        pdf.new_page()
        empty = pdf.tobytes()
        protected = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw='owner', user_pw='password')
    for data in (empty, protected):
        with pytest.raises(AppError):
            load_pdf(data, 'x.pdf', settings)


def test_limits_precede_embedding(pdf_bytes):
    store, embeddings = fake_store(), Mock()
    svc = DocumentService(store, embeddings, Settings(max_pages=1))
    result = svc.ingest_many([('a.pdf', pdf_bytes)])[0]
    assert result.status == 'failed'
    embeddings.embed_documents.assert_not_called()
    store.fail.assert_called_once()


def test_duplicate_skips_provider(pdf_bytes, settings):
    store, embeddings = fake_store(), Mock()
    store.claim.return_value = None
    result = DocumentService(store, embeddings, settings).ingest_many([('renamed.pdf', pdf_bytes)])[0]
    assert result.status == 'skipped'
    embeddings.embed_documents.assert_not_called()


def test_failure_does_not_stop_batch(pdf_bytes, settings):
    store, embeddings = fake_store(), Mock()
    embeddings.embed_documents.side_effect = [RuntimeError('secret-provider-url'), [[1], [1]]]
    results = DocumentService(store, embeddings, settings).ingest_many([('a.pdf', pdf_bytes), ('b.pdf', pdf_bytes)])
    assert [r.status for r in results] == ['failed', 'completed']
    assert 'secret' not in results[0].message
    store.fail.assert_called_once()
    store.complete.assert_called_once()


def test_empty_knowledge_base_no_api(settings):
    store, embeddings, llm = fake_store(), Mock(), Mock()
    store.has_documents.return_value = False
    chat = ChatService(Retriever(store, embeddings, settings), llm)
    answer = chat.prepare('Budget?')
    list(chat.stream(answer))
    assert answer.status == 'empty'
    embeddings.embed_query.assert_not_called()
    llm.stream.assert_not_called()


@pytest.mark.parametrize('text,status', [
    ('500 credits [S1]', 'completed'), ('500 credits [S9]', 'unverified'),
    ('500 credits', 'unverified'), (INSUFFICIENT, 'insufficient')])
def test_citation_validation(settings, text, status):
    chat = ChatService(Retriever(fake_store(), Mock(), settings), SimpleNamespace(stream=lambda _: iter([text])))
    answer = chat.prepare('Budget?')
    assert ''.join(chat.stream(answer)) == text
    assert answer.status == status


def test_partial_stream_retained(settings):
    def broken(_):
        yield 'Partial answer'
        raise RuntimeError('secret')
    chat = ChatService(Retriever(fake_store(), Mock(), settings), SimpleNamespace(stream=broken))
    answer = chat.prepare('Budget?')
    assert ''.join(chat.stream(answer)) == 'Partial answer'
    assert answer.status == 'interrupted' and 'secret' not in answer.warning


def test_context_budget(settings):
    sources = Retriever(fake_store(), Mock(), Settings(max_context_chars=15)).retrieve('Budget?')
    assert len(sources[0].content) + len('[S1]\n') <= 15


def test_embedding_config_checked_before_query(settings):
    store, embeddings = fake_store(), Mock()
    store.assert_compatible.side_effect = AppError('Rebuild required')
    with pytest.raises(AppError):
        Retriever(store, embeddings, settings).retrieve('Budget?')
    embeddings.embed_query.assert_not_called()


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        Settings(embedding_dimensions=1536)
