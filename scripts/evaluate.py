"""Opt-in live evaluation: index generated sample PDFs in the UI first."""
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from src.config import Settings
from src.runtime import create_runtime
from src.errors import public_error


def main():
    runtime = None
    try:
        settings = Settings.from_env()
        runtime = create_runtime(settings)
        documents = {d['filename'] for d in runtime.store.list_documents() if d['status'] == 'completed'}
        if not {'atlas.pdf', 'support.pdf'} <= documents:
            print('Index data/atlas.pdf and data/support.pdf first, then stop Streamlit before evaluating.')
            return 1
        rows = []
        for case in json.loads(Path('data/evaluation.json').read_text()):
            answer = runtime.chat.prepare(case['question'])
            list(runtime.chat.stream(answer))
            retrieved = {(s.filename, s.page_number) for s in answer.sources}
            expected = {tuple(pair) for pair in case['expected_sources']}
            rows.append({**case, 'answer': asdict(answer),
                         'all_expected_pages_retrieved': expected <= retrieved,
                         'manual_support_review': 'pending'})
            print(case['question'], ':', answer.status)
        report = {'timestamp': datetime.now(timezone.utc).isoformat(),
                  'llm_model': settings.gemini_model, 'ingestion_config': settings.ingestion_config,
                  'top_k': settings.top_k, 'cases': rows}
        Path('data/evaluation-results.json').write_text(json.dumps(report, indent=2))
        print('Saved data/evaluation-results.json. Review factual support manually.')
        return 0
    except Exception as exc:
        print(public_error(exc))
        return 1
    finally:
        if runtime:
            runtime.database.close()


if __name__ == '__main__':
    raise SystemExit(main())
