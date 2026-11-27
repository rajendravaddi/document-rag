from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from google.genai import types
from langchain_core.messages import HumanMessage, AIMessageChunk
from src.config import Settings
from src.errors import AppError
from src.rag.embeddings import GeminiEmbeddings
from src.rag.llm import GeminiLLM
from src.rag.retry import with_retry


def test_embedding_adapter_tasks_dimensions_normalization():
    embeddings = GeminiEmbeddings(Settings(api_key='fake'))
    client = embeddings.model.client
    embeddings.model.client = Mock()
    try:
        embeddings.model.client.models.embed_content.return_value = types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[2.0] + [0.0] * 767)])
        assert embeddings.embed_documents(['fact'])[0][0] == 1.0
        call = embeddings.model.client.models.embed_content.call_args.kwargs
        assert call['config'].task_type == 'RETRIEVAL_DOCUMENT'
        assert call['config'].output_dimensionality == 768
        assert embeddings.embed_query('question')[0] == 1.0
        assert embeddings.model.client.models.embed_content.call_args.kwargs['config'].task_type == 'RETRIEVAL_QUERY'
        with pytest.raises(AppError):
            embeddings.normalize([0.0] * 768)
        with pytest.raises(AppError):
            embeddings.normalize([1.0])
    finally:
        client.close()


def test_llm_real_request_and_stream_conversion(monkeypatch):
    llm = GeminiLLM(Settings(api_key='fake'))
    calls = []
    def stream(**kwargs):
        calls.append(kwargs)
        yield types.GenerateContentResponse(candidates=[types.Candidate(
            content=types.Content(role='model', parts=[types.Part(text='Answer [S1]')]),
            finish_reason='STOP')])
    monkeypatch.setattr(llm.model.client.models, 'generate_content_stream', stream)
    assert ''.join(llm.stream([HumanMessage(content='question')])) == 'Answer [S1]'
    assert calls[0]['config'].http_options.timeout == 60000
    assert calls[0]['config'].http_options.retry_options.attempts == 0
    llm.model.client.close()


def test_retry_transient_only(monkeypatch):
    monkeypatch.setattr('src.rag.retry.time.sleep', lambda _: None)
    error = RuntimeError('transient')
    error.code = 429
    operation = Mock(side_effect=[error, error, 'ok'])
    assert with_retry(operation) == 'ok'
    assert operation.call_count == 3
    operation = Mock(side_effect=ValueError('invalid'))
    with pytest.raises(ValueError):
        with_retry(operation)
    assert operation.call_count == 1


def test_stream_not_retried_after_first_chunk(monkeypatch):
    monkeypatch.setattr('src.rag.retry.time.sleep', lambda _: None)
    error = RuntimeError('transient')
    error.code = 503
    def broken(_):
        yield AIMessageChunk(content='partial')
        raise error
    llm = object.__new__(GeminiLLM)
    llm.model = Mock()
    llm.model.stream.side_effect = broken
    iterator = llm.stream([])
    assert next(iterator) == 'partial'
    with pytest.raises(RuntimeError):
        next(iterator)
    llm.model.stream.assert_called_once()
