from hashlib import sha256
from threading import Lock
from src.errors import AppError, public_error
from src.models import IngestionResult
from src.rag.loader import load_pdf
from src.rag.splitter import split_pages


class DocumentService:
    def __init__(self, store, embeddings, settings):
        self.store, self.embeddings, self.settings = store, embeddings, settings
        self.lock = Lock()

    def ingest_many(self, files, progress=lambda message: None):
        if len(files) > self.settings.max_files:
            raise AppError(f"Select at most {self.settings.max_files} files per submission.")
        if not self.lock.acquire(blocking=False):
            raise AppError("Indexing is already running. Please wait.")
        try:
            return [self._ingest(name, data, progress) for name, data in files]
        finally:
            self.lock.release()

    def _ingest(self, filename, data, progress):
        document_id = None
        try:
            if not data or len(data) > self.settings.max_file_mb * 1024 * 1024:
                raise AppError(f"Upload a nonempty PDF no larger than {self.settings.max_file_mb} MB.")
            if not filename.lower().endswith('.pdf') or not data.startswith(b'%PDF-'):
                raise AppError("Please upload a valid PDF file.")
            self.store.assert_compatible(self.settings.embedding_config)
            document_id = self.store.claim(filename, sha256(data).hexdigest(), len(data), self.settings.ingestion_config)
            if document_id is None:
                return IngestionResult(filename, "skipped", "Already indexed or currently processing.")
            progress(f"Reading {filename}")
            pages, page_count, skipped = load_pdf(data, filename, self.settings)
            chunks = split_pages(pages, self.settings)
            vectors = []
            size = self.settings.embedding_batch_size
            for start in range(0, len(chunks), size):
                progress(f"Embedding {filename}: {min(start + size, len(chunks))}/{len(chunks)} chunks")
                vectors.extend(self.embeddings.embed_documents([c.content for c in chunks[start:start + size]]))
            self.store.complete(document_id, chunks, vectors, page_count)
            message = f"Indexed {len(chunks)} chunks across {page_count} pages."
            if skipped:
                message += f" {skipped} pages had no readable text and were skipped."
            return IngestionResult(filename, "completed", message)
        except Exception as exc:
            message = public_error(exc)
            if document_id:
                try:
                    self.store.fail(document_id, message)
                except Exception:
                    message += " Could not save failure status; restart the app after database recovery."
            return IngestionResult(filename, "failed", message)

    def delete(self, document_id):
        with self.lock:
            self.store.delete(document_id)
