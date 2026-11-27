import atexit
from dataclasses import dataclass
from src.database import Database, initialize_schema
from src.rag.vector_store import VectorStore
from src.rag.retriever import Retriever
from src.rag.embeddings import GeminiEmbeddings
from src.rag.llm import GeminiLLM
from src.services.document_service import DocumentService
from src.services.chat_service import ChatService


@dataclass
class Runtime:
    settings: object
    database: Database
    store: VectorStore
    documents: DocumentService
    chat: ChatService


def create_runtime(settings):
    initialize_schema(settings.database_url)
    database = Database(settings.database_url)
    try:
        database.claim_process()
        store = VectorStore(database)
        store.recover()
        embeddings = GeminiEmbeddings(settings)
        runtime = Runtime(settings, database, store, DocumentService(store, embeddings, settings),
                          ChatService(Retriever(store, embeddings, settings), GeminiLLM(settings)))
        atexit.register(database.close)
        return runtime
    except Exception:
        database.close()
        raise
