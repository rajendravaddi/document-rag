from pathlib import Path
from contextlib import contextmanager
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from src.errors import AppError

# One process owns startup recovery. PostgreSQL's session lock is held until close.
APPLICATION_LOCK = 749203817


def initialize_schema(url):
    import psycopg
    with psycopg.connect(url, connect_timeout=5) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (APPLICATION_LOCK + 1,))
        exists = connection.execute("SELECT to_regclass('public.schema_migrations')").fetchone()[0]
        if exists is None:
            sql = Path(__file__).resolve().parents[1] / "sql/001_initial.sql"
            connection.execute(sql.read_text())
        else:
            versions = connection.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
            if versions != [(1,)]:
                raise AppError("Unsupported database schema version; apply the matching migration before starting.")


class Database:
    def __init__(self, url):
        def configure(conn):
            register_vector(conn)
            conn.commit()
        self.pool = ConnectionPool(url, min_size=1, max_size=4, timeout=5,
                                   kwargs={"row_factory": dict_row, "connect_timeout": 5},
                                   configure=configure, open=True)
        self.pool.wait(timeout=10)
        self.owner = None

    def claim_process(self):
        import psycopg
        self.owner = psycopg.connect(self.pool.conninfo, autocommit=True, connect_timeout=5)
        if not self.owner.execute("SELECT pg_try_advisory_lock(%s)", (APPLICATION_LOCK,)).fetchone()[0]:
            self.owner.close()
            self.owner = None
            raise AppError("Another application process is using this database. Stop it before starting this one.")

    @contextmanager
    def connection(self):
        with self.pool.connection() as conn:
            yield conn

    def close(self):
        if self.owner:
            self.owner.close()
        self.pool.close()
