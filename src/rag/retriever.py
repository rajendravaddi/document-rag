from src.models import Source


class Retriever:
    def __init__(self, store, embeddings, settings):
        self.store, self.embeddings, self.settings = store, embeddings, settings

    def retrieve(self, question):
        if not self.store.has_documents():
            return []
        self.store.assert_compatible(self.settings.embedding_config)
        vector = self.embeddings.embed_query(question)
        rows = self.store.search(vector, self.settings.top_k)
        remaining = self.settings.max_context_chars
        sources = []
        for row in rows:
            source_id = f"S{len(sources) + 1}"
            # Include separators and source labels in the context budget.
            allowance = remaining - len(f"[{source_id}]\n") - (2 if sources else 0)
            if allowance <= 0:
                break
            content = row['content'][:allowance]
            if not content:
                continue
            sources.append(Source(source_id, str(row['document_id']), row['filename'],
                                  row['page_number'], content, float(row['distance'])))
            remaining -= len(content) + len(f"[{source_id}]\n") + (2 if len(sources) > 1 else 0)
        return sources
