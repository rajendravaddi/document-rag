from dataclasses import dataclass, field


@dataclass
class Chunk:
    content: str
    page_number: int


@dataclass
class Source:
    source_id: str
    document_id: str
    filename: str
    page_number: int
    content: str
    distance: float


@dataclass
class Answer:
    question: str
    text: str = ""
    sources: list[Source] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    status: str = "streaming"
    warning: str = ""


@dataclass
class IngestionResult:
    filename: str
    status: str
    message: str
