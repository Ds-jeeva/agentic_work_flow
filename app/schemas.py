from typing import Any, Literal
from pydantic import BaseModel, Field, HttpUrl, model_validator


class CompanyTarget(BaseModel):
    company_name: str = Field(..., min_length=2, description="Target company name")
    country: str | None = Field(
        default=None,
        min_length=2,
        description="Country for this specific company (e.g., 'India', 'Germany', 'US')",
    )
    url: HttpUrl | None = Field(
        default=None,
        description="Optional official URL if already known for this company",
    )


class BatchTriggerSupervisorRequest(BaseModel):
    companies: list[CompanyTarget] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of companies with individual country/URL context",
    )
    goal: str = Field(..., min_length=3, description="Shared scraping goal across all companies")
    extraction_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="Shared extraction schema across all companies",
    )
    max_pages: int = Field(default=10, ge=1, le=200)
    max_retries: int = Field(default=2, ge=0, le=5)
    concurrency: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Max number of companies processed concurrently",
    )


class CompanySupervisorResult(BaseModel):
    company_name: str
    country: str | None
    task_id: str | None = None
    status: str
    resolved_url: str | None = None
    domain: str | None = None
    skill_loaded: str = "supervisor_scraping_router.md"
    mcp_tools_used: list[str] = Field(default_factory=list)
    memory_context: dict[str, Any] = Field(default_factory=dict)
    plan_summary: str
    error: str | None = None


class BatchTriggerSupervisorResponse(BaseModel):
    batch_id: str
    total_companies: int
    succeeded: int
    failed: int
    results: list[CompanySupervisorResult]

class SchemaKeywordFact(BaseModel):
    keyword: str
    value: Any = None
    sourceURL: str | None = None
    source_type: Literal["html", "pdf"] = "html"
    xpath: str | None = None
    bounding_box: list[float] | None = Field(
        default=None,
        description="[x1, y1, x2, y2] coordinates when source_type is 'pdf'",
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class SchemaFactExtractionResult(BaseModel):
    task_id: str | None = None
    company_name: str
    resolved_url: str
    domain: str
    items: list[SchemaKeywordFact] = Field(default_factory=list)
    notes: str | None = None

class ValidationIssue(BaseModel):
    keyword: str
    reason: str
    severity: Literal["error", "warning"] = "error"


class ValidationResult(BaseModel):
    task_id: str | None = None
    company_name: str
    is_valid: bool = False
    status: Literal["COMPLETED", "PARTIAL"] = "PARTIAL"
    attempt: int = Field(default=1, ge=1)
    max_retries: int = Field(default=2, ge=0)
    should_retry: bool = False
    missing_or_invalid_keywords: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    retry_feedback: str | None = None