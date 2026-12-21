from typing import Literal
from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    content: str
    source: str = "unknown"
    page: int | None = None
    url: str | None = None


class AgentRunRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="User question")
    session_id: str = Field(default="default_session", min_length=1, max_length=128)


class AgentRunResponse(BaseModel):
    session_id: str
    route_taken: Literal["general", "rag", "web"] | str
    final_answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=20)