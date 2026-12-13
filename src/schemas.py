"""Shared data contracts for conversations and semantic assessments."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(min_length=1)
    speaker: Literal["customer", "agent", "bot"]
    timestamp: AwareDatetime | None = None
    text: str = Field(min_length=1)
    source_turn_ids: list[str] = Field(default_factory=list)


class Conversation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(min_length=1)
    turns: list[Turn] = Field(min_length=1)

    @field_validator("turns")
    @classmethod
    def require_unique_turn_ids(cls, turns: list[Turn]) -> list[Turn]:
        turn_ids = {turn.turn_id for turn in turns}
        if len(turn_ids) != len(turns):
            raise ValueError("turn_id must be unique within a conversation")
        return turns


class SemanticFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    severity: Literal["P0", "P1", "P2"]
    confidence: float = Field(ge=0, le=1)
    evidence_turn_id: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)


class SemanticAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(ge=0, le=1)
    findings: list[SemanticFinding]
