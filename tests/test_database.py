"""Run only against an explicitly supplied, disposable test database."""
import os
import uuid
import pytest
import psycopg
from psycopg import sql
from src.database import Database, initialize_schema
from src.rag.vector_store import VectorStore
from src.models import Chunk

pytestmark = pytest.mark.integration


@pytest.fixture
def store():
    url = os.getenv('TEST_DATABASE_URL')
    if not url:
        pytest.skip('Set TEST_DATABASE_URL to a disposable PostgreSQL database.')
    # A unique schema isolates each test without dropping any existing data.
    schema = 'rag_test_' + uuid.uuid4().hex
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
        conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    isolated = psycopg.conninfo.make_conninfo(url, options=f'-c search_path={schema},public')
    # Test schema migration directly in its isolated namespace.
    from pathlib import Path
    with psycopg.connect(isolated) as conn:
        conn.execute(Path('sql/001_initial.sql').read_text())
    db = Database(isolated)
    try:
        yield VectorStore(db)
    finally:
        db.close()
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


def vector(index=0):
    return [float(i == index) for i in range(768)]


def test_atomic_completion_dedup_cascade(store, settings):
    doc = store.claim('a.pdf', 'a' * 64, 10, settings.ingestion_config)
    assert store.claim('renamed.pdf', 'a' * 64, 10, settings.ingestion_config) is None
    assert store.search(vector(), 5) == []
    store.complete(doc, [Chunk('fact', 1)], [vector()], 1)
    assert store.search(vector(), 5)[0]['document_id'] == doc
    store.delete(doc)
    assert store.search(vector(), 5) == []
    with store.db.connection() as conn:
        assert conn.execute('SELECT count(*) AS n FROM document_chunks').fetchone()['n'] == 0


def test_rollback_retry_recovery_and_compatibility(store, settings):
    doc = store.claim('a.pdf', 'b' * 64, 10, settings.ingestion_config)
    with pytest.raises(psycopg.Error):
        store.complete(doc, [Chunk('valid', 1), Chunk('invalid', 0)], [vector(), vector()], 1)
    with store.db.connection() as conn:
        assert conn.execute('SELECT count(*) AS n FROM document_chunks').fetchone()['n'] == 0
    store.recover()
    assert store.list_documents()[0]['status'] == 'failed'
    assert store.claim('a.pdf', 'b' * 64, 10, settings.ingestion_config) == doc
    store.complete(doc, [Chunk('valid', 1)], [vector()], 1)
    store.assert_compatible(settings.embedding_config)
    from src.errors import AppError
    with pytest.raises(AppError):
        store.assert_compatible({'model': 'different'})


def test_completed_filter_before_limit(store, settings):
    failed = store.claim('failed.pdf', 'c' * 64, 10, settings.ingestion_config)
    good = store.claim('good.pdf', 'd' * 64, 10, settings.ingestion_config)
    store.complete(failed, [Chunk('hidden', 1)], [vector()], 1)
    store.complete(good, [Chunk('visible', 1)], [vector(1)], 1)
    with store.db.connection() as conn:
        conn.execute("UPDATE documents SET status='failed' WHERE id=%s", (failed,))
    assert store.search(vector(), 1)[0]['document_id'] == good
