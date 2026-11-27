# Document RAG

A local, single-user Streamlit app for asking questions about text-based PDFs. It uses LangChain for PDF loading, splitting, and Gemini integration, and direct Psycopg + pgvector queries for persistence and retrieval.

Upload PDFs, explicitly index them, ask independent questions, and inspect the retrieved passages behind each response. Original PDFs are temporary; extracted text and vectors persist in PostgreSQL. Chat history lasts only for the browser session. Text and questions are sent to Gemini.

## Start locally

Prerequisites: uv, Docker with Compose, permission to access the Docker daemon, and a Gemini API key. uv installs Python 3.12 if needed.

1. Install the locked dependencies:

   ```bash
   uv sync --locked
   ```

2. An empty-key `.env` was created during setup. Open it locally and set `GOOGLE_API_KEY`. For a fresh checkout, first copy `.env.example` to `.env`. Do not commit your key.

3. Start PostgreSQL:

   ```bash
   docker compose up -d db
   docker compose ps
   ```

   The image is pinned to `pgvector/pgvector:0.8.7-pg17-bookworm`, listed in the [official pgvector Docker tags](https://github.com/pgvector/pgvector#docker). Wait for `db` to become healthy. Port 5433 is bound to localhost. If you change `POSTGRES_PASSWORD`, also update the password in `DATABASE_URL` (URL-encode special characters). Changing the environment password does not change credentials inside an existing database volume.

4. Verify the database and initialize the versioned schema:

   ```bash
   uv run python -m scripts.check_setup
   ```

5. Optionally verify model access with small live API requests:

   ```bash
   uv run python -m scripts.check_setup --live
   ```

6. Start the application:

   ```bash
   uv run streamlit run app.py
   ```

   Open http://127.0.0.1:8501. Select PDFs in the sidebar, click **Index documents**, and ask a self-contained question. The app also initializes the schema automatically if step 4 was skipped.

Keep one app process running per database. Stop Streamlit with Ctrl+C. `docker compose stop` stops PostgreSQL while preserving its volume. Do not remove the database volume unless you intend to lose all indexed documents.

## Configuration

All settings are in `.env.example`. Restart Streamlit after changing them.

| Setting | Default | Purpose |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Answer generation; configurable for your account |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Supported text embedding model in this adapter |
| `EMBEDDING_DIMENSIONS` | 768 | Fixed by schema version 1 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 200 | Character splitting within each physical page |
| `TOP_K` | 5 | Maximum number of retrieved chunks |
| `MAX_CONTEXT_CHARS` | 6000 | Retrieved-context budget including source labels |
| `MAX_OUTPUT_TOKENS` | 1024 | Provider output budget |
| `MAX_FILE_MB` / `MAX_FILES` | 20 / 5 | Per-file and per-submission limits |
| `MAX_PAGES` / `MAX_CHUNKS` | 200 / 2000 | Per-document ingestion limits |
| `EMBEDDING_BATCH_SIZE` | 32 | Chunks sent per embedding batch |
| `API_TIMEOUT_SECONDS` | 60 | Provider request timeout |

The UI upload ceiling is also set to 20 MB in `.streamlit/config.toml`; update it if raising the service limit. Existing documents keep the chunking configuration used when indexed. To compare chunking strategies, delete and re-upload the original PDFs. Changing embedding models requires an adapter update and rebuilding the index; dimensions require a schema migration as well. Existing data is never silently reset.

The selected model identifier is listed in the [Gemini model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite). Account access still needs the live smoke test. The embedding adapter follows the [Gemini text embedding guidance](https://ai.google.dev/gemini-api/docs/embeddings) and normalizes 768-dimensional document/query vectors. Temperature is left at the model default rather than imposing a model-specific unsupported value.

## Tests

Run the offline tests:

```bash
uv run pytest -m 'not integration'
```

For PostgreSQL integration tests, create a dedicated database:

```bash
docker compose exec db createdb -U rag document_rag_test
TEST_DATABASE_URL=postgresql://rag:rag_local@localhost:5433/document_rag_test uv run pytest -m integration
```

Each test uses a unique temporary schema and drops only that schema. Tests cover transactional rollback, duplicate hashes, recovery, retry, cascade deletion, and filtering before top K. Use a disposable test database and credentials with extension/schema creation permissions. Running plain `uv run pytest` skips database tests if `TEST_DATABASE_URL` is absent.

For repeatable live evaluation:

```bash
uv run python -m scripts.create_samples
```

Index `data/atlas.pdf` and `data/support.pdf` using the UI, stop Streamlit, then run:

```bash
uv run python -m scripts.evaluate
```

This makes ten live queries and writes an ignored `data/evaluation-results.json` with model/configuration, source hits, answers, and manual review fields. Compare answers against the expected facts in `data/evaluation.json`; a valid citation ID does not prove the cited passage supports every claim.

## Troubleshooting

- **Docker socket permission denied:** this account needs Docker daemon access. Start the database from a terminal/account authorized to use Docker, or configure `DATABASE_URL` for an existing PostgreSQL instance with pgvector. The app does not modify system groups or sudo permissions.
- **Database connection failed:** check `docker compose ps`, port 5433, and matching credentials in `.env`. Errors shown in the UI are sanitized to avoid exposing credentials.
- **Missing or unavailable Gemini model:** run the live setup check, verify your API key, quota, and available model IDs. Change `GEMINI_MODEL` if needed and restart.
- **Failed ingestion:** re-upload the same PDF to retry its record. An embedding or database-write failure cannot make partial chunks searchable.
- **Interrupted processing:** the next app process marks unfinished records failed. Re-upload the original PDF; originals are not kept.
- **Another application process owns the database:** stop the other Streamlit/evaluation process first. A PostgreSQL advisory lock prevents competing startup recovery.
- **Unsupported or scanned PDF:** provide an unlocked PDF with extractable text. OCR is not implemented. Physical page numbers may differ from printed page labels.
- **Unverified answer:** inspect the retrieved passages; the model omitted citations or cited an unknown ID. Retry a narrower question.
- **Interrupted response:** the partial text is retained and marked interrupted. Use **Retry question**. An output-token limit can also interrupt an answer; narrow the question or raise the limit.

## Learn the implementation

Read [the walkthrough](docs/WALKTHROUGH.md) for the upload and chat flows, SQL boundaries, module map, and experiments. [The project plan](prd.md) records the intended MVP and deferred features.

This version has no authentication, OCR, persistent conversations, conversational memory, reranking, or background workers. It is intended for localhost use, one user, and one active browser session.


## Verification status

The first implementation passed 22 offline tests, including Streamlit interactions and mocked SDK requests. Three database tests were skipped because this environment could not access the Docker daemon; sudo requires interactive authentication. Live Gemini calls and the ten-question factual-quality evaluation have not been run. Follow the test commands above after starting PostgreSQL and adding your key.

The pinned `langchain-community` release emits a deprecation warning for the package. Its `PyMuPDFLoader` path works in the PDF tests; migrating to a standalone loader integration can be considered separately.
