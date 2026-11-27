from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.models import Chunk
from src.errors import AppError


def split_pages(pages, settings):
    splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = []
    for page in pages:
        for text in splitter.split_text(page.page_content):
            if text.strip():
                chunks.append(Chunk(text.strip(), page.metadata["page_number"]))
                if len(chunks) > settings.max_chunks:
                    raise AppError(f"PDF exceeds the {settings.max_chunks}-chunk limit; use a smaller document.")
    if not chunks:
        raise AppError("PDF produced no usable text chunks.")
    return chunks
