from __future__ import annotations
from typing import Optional, TypedDict, Any
from pydantic import BaseModel, Field
import uuid


class NormalizedItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    source: str
    raw_name: str
    normalized_name: str
    category: Optional[str] = None
    price: Optional[float] = None
    quantity: Optional[int] = None
    date: Optional[str] = None


class MatchGroup(BaseModel):
    canonical_name: str
    items: list[NormalizedItem]
    confidence: float
    method: str
    reason: Optional[str] = None


class MatchingState(TypedDict):
    items: list[NormalizedItem]
    embeddings: list[list[float]]
    candidate_pairs: list[Any]
    high_conf: list[Any]
    to_disambiguate: list[Any]
    final_groups: list[Any]


class CandidatePair(BaseModel):
    item_a: NormalizedItem
    item_b: NormalizedItem
    score: float
    method: str
