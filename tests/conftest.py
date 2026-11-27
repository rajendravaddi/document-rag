import pytest
import pymupdf
from src.config import Settings


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def pdf_bytes():
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Project Atlas launched in March. The owner is Mira.")
        doc.new_page().insert_text((72, 72), "Project Atlas has a budget of 500 credits.")
        return doc.tobytes()
