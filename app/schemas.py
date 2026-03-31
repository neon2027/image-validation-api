from pydantic import BaseModel


class CriterionResult(BaseModel):
    requirement: str
    status: str  # "pass" or "fail"
    feedback: str


class ValidationResponse(BaseModel):
    overall_pass: bool
    criteria_breakdown: list[CriterionResult]
