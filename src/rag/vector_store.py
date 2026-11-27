"""All SQL is owned here; vector search and document writes share a schema."""
from uuid import uuid4
import numpy as np
from psycopg.types.json import Jsonb
from src.errors import AppError


class VectorStore:
    def __init__(self, database):
        self.db = database

    def list_documents(self):
        with self.db.connection() as conn:
            return conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()

    def has_documents(self):
        with self.db.connection() as conn:
            return conn.execute("SELECT EXISTS(SELECT 1 FROM documents WHERE status='completed') AS present").fetchone()["present"]

    def assert_compatible(self, config):
        with self.db.connection() as conn:
            row = conn.execute("""SELECT id FROM documents WHERE status='completed'
                AND (ingestion_config->'embedding') IS DISTINCT FROM %s::jsonb LIMIT 1""",
                (Jsonb(config),)).fetchone()
        if row:
            raise AppError("Embedding configuration differs from the existing index. Delete indexed documents and re-upload to rebuild.")

    def recover(self):
        with self.db.connection() as conn:
            conn.execute("""UPDATE documents SET status='failed',
                error_message='Processing interrupted. Re-upload this PDF to retry.', updated_at=now()
                WHERE status IN ('pending','processing')""")

    def claim(self, filename, digest, size, config):
        with self.db.connection() as conn:
            row = conn.execute("""INSERT INTO documents(id, filename, file_hash, file_size, status, ingestion_config)
                VALUES (%s,%s,%s,%s,'processing',%s)
                ON CONFLICT(file_hash) DO UPDATE SET status='processing', error_message=NULL,
                    ingestion_config=EXCLUDED.ingestion_config, updated_at=now()
                WHERE documents.status='failed'
                RETURNING id""", (uuid4(), filename, digest, size, Jsonb(config))).fetchone()
            return row["id"] if row else None

    def complete(self, document_id, chunks, vectors, page_count):
        if len(chunks) != len(vectors):
            raise AppError("Embedding count does not match chunks; retry indexing.")
        with self.db.connection() as conn:
            conn.execute("DELETE FROM document_chunks WHERE document_id=%s", (document_id,))
            with conn.cursor() as cursor:
                cursor.executemany("""INSERT INTO document_chunks
                    (id,document_id,chunk_index,content,page_number,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s)""",
                    [(uuid4(), document_id, i, c.content, c.page_number, np.asarray(v, dtype=np.float32))
                     for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))])
            conn.execute("""UPDATE documents SET status='completed', page_count=%s, chunk_count=%s,
                error_message=NULL, updated_at=now() WHERE id=%s""", (page_count, len(chunks), document_id))

    def fail(self, document_id, message):
        with self.db.connection() as conn:
            conn.execute("DELETE FROM document_chunks WHERE document_id=%s", (document_id,))
            conn.execute("UPDATE documents SET status='failed',error_message=%s,updated_at=now() WHERE id=%s",
                         (message, document_id))

    def delete(self, document_id):
        with self.db.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id=%s", (document_id,))

    def search(self, vector, top_k):
        with self.db.connection() as conn:
            return conn.execute("""SELECT d.id AS document_id,d.filename,c.page_number,c.content,
                c.embedding <=> %s AS distance FROM document_chunks c
                JOIN documents d ON d.id=c.document_id WHERE d.status='completed'
                ORDER BY distance,c.id LIMIT %s""", (np.asarray(vector, dtype=np.float32), top_k)).fetchall()
