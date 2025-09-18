# model.py
from pydantic import BaseModel
from typing import List, Optional

class AnalyzeRequest(BaseModel):
    user_id: str
    text: str
    lang: Optional[str] = "en"

class Highligh(BaseModel):
    text: str
    start: int
    end: int
    tag: bool
    reason: Optional[str] = None

class RelatedArticle(BaseModel):
    title: str
    url: str
    snippet: Optional[str] = None
    published_at: Optional[str] = None
    source: Optional[str] = None

class AnalyzeResponse(BaseModel):
    score: int
    verdict: bool
    Highlighs: List[Highligh]
    related_articles: List[RelatedArticle]
    explanation: str
