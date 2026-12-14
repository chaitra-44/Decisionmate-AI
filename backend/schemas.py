from pydantic import BaseModel, Field
from typing import List

class AgentOpinion(BaseModel):
    agent_name: str
    role: str
    status: str = "completed"
    key_claims: List[str]
    reasoning: str
    confidence_score: int = Field(..., ge=0, le=100)

class DisagreementPoint(BaseModel):
    topic: str
    analyst_view: str
    evidence_view: str
    critic_objection: str
    resolution: str

class FinalVerdict(BaseModel):
    main_finding: str
    recommended_action: List[str]
    supporting_evidence: List[str]
    alternative_explanations: List[str]
    risks: List[str]
    missing_information: List[str]
    overall_confidence: int = Field(..., ge=0, le=100)

class VerdictResponse(BaseModel):
    session_id: str
    problem_statement: str
    extracted_data_summary: str
    agents: List[AgentOpinion]
    disagreements: List[DisagreementPoint]
    final_verdict: FinalVerdict