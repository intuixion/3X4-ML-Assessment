from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class Citation:
    recipe_id: str
    title: str
    link: str


@dataclass
class ChatResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    rewritten_query: str = ""
    dropped_uncited_sentences: int = 0
    retrieval_was_empty: bool = False
