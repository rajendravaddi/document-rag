import math
from google import genai
from google.genai import types
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.errors import AppError
from src.rag.retry import with_retry


class GeminiEmbeddings:
    def __init__(self, settings):
        self.dimensions = settings.embedding_dimensions
        self.model = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model, google_api_key=settings.api_key,
            output_dimensionality=self.dimensions, vertexai=False)
        # Inject an explicitly configured SDK client: the embedding integration's
        # request_options handling varies between versions. One retry owner only.
        self.model.client.close()
        self.model.client = genai.Client(api_key=settings.api_key, vertexai=False,
            http_options=types.HttpOptions(timeout=settings.api_timeout_seconds * 1000,
                                          retry_options=types.HttpRetryOptions(attempts=1)))

    def normalize(self, vector):
        if len(vector) != self.dimensions or not all(math.isfinite(x) for x in vector):
            raise AppError("Embedding response has invalid dimensions or values.")
        norm = math.sqrt(sum(x * x for x in vector))
        if not norm:
            raise AppError("Embedding response contained a zero vector.")
        return [x / norm for x in vector]

    def embed_documents(self, texts):
        vectors = with_retry(lambda: self.model.embed_documents(texts, task_type="RETRIEVAL_DOCUMENT"))
        if len(vectors) != len(texts):
            raise AppError("Embedding response count does not match the input.")
        return [self.normalize(v) for v in vectors]

    def embed_query(self, text):
        return self.normalize(with_retry(lambda: self.model.embed_query(text, task_type="RETRIEVAL_QUERY")))
