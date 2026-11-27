from langchain_google_genai import ChatGoogleGenerativeAI
from src.rag.retry import with_retry
from src.errors import AppError


class GeminiLLM:
    def __init__(self, settings):
        self.model = ChatGoogleGenerativeAI(
            model=settings.gemini_model, google_api_key=settings.api_key, vertexai=False,
            max_output_tokens=settings.max_output_tokens, timeout=settings.api_timeout_seconds,
            max_retries=0)

    def stream(self, messages):
        # Retry only while opening the stream and reading its first event.
        def open_stream():
            iterator = iter(self.model.stream(messages))
            try:
                return iterator, next(iterator)
            except Exception:
                iterator.close()
                raise
        try:
            iterator, first = with_retry(open_stream)
        except StopIteration:
            raise AppError("The model returned no response. Please retry.") from None
        try:
            yield from self._text(first)
            for chunk in iterator:
                yield from self._text(chunk)
        finally:
            iterator.close()

    @staticmethod
    def _text(chunk):
        if chunk.response_metadata.get('finish_reason') in ('MAX_TOKENS', 'SAFETY', 'RECITATION', 'BLOCKLIST', 'PROHIBITED_CONTENT'):
            raise AppError("The model stopped before completing the answer. Try a narrower question or increase the output limit.")
        if isinstance(chunk.content, str):
            if chunk.content:
                yield chunk.content
        else:
            for block in chunk.content:
                if isinstance(block, dict) and block.get('type') == 'text' and not block.get('thought'):
                    yield block['text']
