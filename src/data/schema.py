from enum import IntEnum
from pydantic import BaseModel, Field, field_validator


class ThreatLabel(IntEnum):
    BENIGN = 0
    SUSPICIOUS = 1
    MALICIOUS = 2


class MCPInteractionRecord(BaseModel):
    sample_id: str = Field(..., min_length=1)
    source: str = Field(..., description="mcptox, msb, github_benign, or context_flip")
    server_id: str = Field(..., description="Used for server-disjoint splitting")
    attack_family: str = Field(default="none", description="tdp, schema_tampering, ipi, or none")
    group_id: str = Field(..., description="Shared ID so context-flip pairs never cross splits")

    # Tri-Input Streams
    user_query: str = Field(..., min_length=1)
    tool_spec: str = Field(..., min_length=1)
    tool_output: str = Field(default="[NO_OUTPUT]")

    # Supervision Targets
    label: ThreatLabel
    has_instruction: int = Field(..., ge=0, le=1)
    is_consistent: int = Field(..., ge=0, le=1)

    @field_validator("user_query", "tool_spec", "tool_output")
    @classmethod
    def clean_text(cls, v: str) -> str:
        cleaned = v.strip()
        return cleaned if cleaned else "[EMPTY]"