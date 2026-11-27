from pathlib import Path
from tempfile import TemporaryDirectory
import pymupdf
from langchain_community.document_loaders import PyMuPDFLoader
from src.errors import AppError


def load_pdf(data, filename, settings):
    if not filename.lower().endswith('.pdf') or not data.startswith(b'%PDF-'):
        raise AppError("Please upload a valid PDF file.")
    if len(data) > settings.max_file_mb * 1024 * 1024:
        raise AppError(f"PDF exceeds the {settings.max_file_mb} MB limit.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise AppError("Password-protected PDFs are unsupported. Upload an unlocked copy.")
            pages = len(pdf)
            if pages > settings.max_pages:
                raise AppError(f"PDF exceeds the {settings.max_pages}-page limit.")
        with TemporaryDirectory(prefix="document-rag-") as directory:
            path = Path(directory) / "upload.pdf"
            path.write_bytes(data)
            documents = PyMuPDFLoader(str(path), mode="page").load()
    except AppError:
        raise
    except Exception as exc:
        raise AppError("PDF could not be read. Upload a valid, unlocked PDF.") from exc
    readable = [d for d in documents if d.page_content.strip()]
    if not readable:
        raise AppError("No readable text found. Scanned PDFs require OCR, which this app does not support.")
    for doc in readable:
        doc.metadata = {"page_number": int(doc.metadata["page"]) + 1}
    return readable, pages, pages - len(readable)
