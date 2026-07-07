from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class CitationOut(BaseModel):
    recipe_id: str
    title: str
    link: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    session_id: str
    rewritten_query: str


class SearchResultOut(BaseModel):
    recipe_id: str
    title: str
    link: str
    score: float


class RecipeOut(BaseModel):
    id: str
    title: str
    link: str
    source: str
    ingredients: list[str]
    directions: list[str]
    ner_tags: list[str]
    quantity_flagged: bool
