import re
from src.models import Answer
from src.errors import AppError, public_error
from src.rag.prompts import INSUFFICIENT, messages


def validate_citations(answer):
    found = set(re.findall(r"\[(S\d+)\]", answer.text))
    available = {s.source_id for s in answer.sources}
    answer.cited_ids = sorted(found & available)
    if answer.text.strip() == INSUFFICIENT:
        answer.status = "insufficient"
    elif found - available or not found:
        answer.status = "unverified"
        answer.warning = "Citation check failed: this answer contains missing or unknown source references."
    else:
        answer.status = "completed"


class ChatService:
    def __init__(self, retriever, llm):
        self.retriever, self.llm = retriever, llm

    def prepare(self, question):
        question = question.strip()
        if not question or len(question) > 4000:
            raise AppError("Enter a question between 1 and 4,000 characters.")
        answer = Answer(question=question, sources=self.retriever.retrieve(question))
        if not answer.sources:
            answer.text = "Upload and index a text-based PDF to ask a question."
            answer.status = "empty"
        return answer

    def stream(self, answer):
        if answer.status == "empty":
            yield answer.text
            return
        try:
            for text in self.llm.stream(messages(answer.question, answer.sources)):
                answer.text += text
                yield text
            if not answer.text.strip():
                raise AppError("The model returned no text. Try a different question or check model access.")
            validate_citations(answer)
        except Exception as exc:
            answer.status = "interrupted"
            answer.warning = public_error(exc)
