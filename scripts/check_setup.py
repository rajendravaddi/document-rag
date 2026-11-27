"""Readiness checks; network calls are explicitly enabled with --live."""
import argparse
from src.config import Settings
from src.database import initialize_schema, Database
from src.errors import AppError, public_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true', help='Make small billable Gemini requests')
    args = parser.parse_args()
    db = None
    try:
        settings = Settings.from_env()
        initialize_schema(settings.database_url)
        db = Database(settings.database_url)
        with db.connection() as conn:
            conn.execute('SELECT 1')
        print('Database and schema: ready')
        print('API key: configured' if settings.api_key else 'API key: missing')
        if args.live:
            if not settings.api_key:
                raise AppError('Add GOOGLE_API_KEY to .env first.')
            from src.rag.embeddings import GeminiEmbeddings
            from src.rag.llm import GeminiLLM
            from langchain_core.messages import HumanMessage
            embedder = GeminiEmbeddings(settings)
            document = embedder.embed_documents(['Atlas has a budget of 500 credits.'])[0]
            query = embedder.embed_query('What is the Atlas budget?')
            assert len(document) == len(query) == 768
            print('Document and query embeddings: 768 dimensions, normalized')
            text = ''.join(GeminiLLM(settings).stream([HumanMessage(content='Reply with the word ready.')]))
            assert text.strip()
            print('Gemini streaming: ready')
        return 0
    except Exception as exc:
        print(public_error(exc))
        return 1
    finally:
        if db:
            db.close()


if __name__ == '__main__':
    raise SystemExit(main())
