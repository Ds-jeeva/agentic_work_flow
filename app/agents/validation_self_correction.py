import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import get_client

from app.schemas import SchemaFactExtractionResult, ValidationIssue, ValidationResult

DEFAULT_VALIDATOR_SKILL = """# Validation & Self-Correction Skill

You are the `validation_self_correction_agent`.
Given deterministic validation issues for extracted schema items, write concise, actionable `retry_feedback` for `source_schema_fact_extractor_agent`.
- For `"html"` sources, require a valid `xpath` (`//...`) and `bounding_box: null`.
- For `"pdf"` sources, require a valid 4-number `[x1, y1, x2, y2]` `bounding_box` and `xpath: null`.
- Provide non-null `value` and a valid `http(s)://` `sourceURL` for every failed keyword.
Keep instructions concise and under 120 words.
"""

PLACEHOLDER_VALUES = {"", "n/a", "na", "null", "none", "unknown", "tbd", "-"}


def _resolve_validator_skill(skill_text: str | None) -> str:
    if skill_text and skill_text.strip():
        return skill_text.strip()

    candidates = [
        Path(__file__).resolve().parent.parent / "skills" / "validation_self_correction.md",
        Path("app/skills/validation_self_correction.md"),
    ]
    for path in candidates:
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content

    return DEFAULT_VALIDATOR_SKILL.strip()


def _is_valid_url(url: Any) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _is_empty_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in PLACEHOLDER_VALUES
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def _is_valid_xpath(xpath: Any) -> bool:
    if not isinstance(xpath, str):
        return False
    cleaned = xpath.strip()
    return len(cleaned) >= 2 and cleaned.startswith("/")


def _is_valid_bbox(bbox: Any) -> bool:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    nums: list[float] = []
    for coord in bbox:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)):
            return False
        val = float(coord)
        if not math.isfinite(val):
            return False
        nums.append(val)
    x1, y1, x2, y2 = nums
    return x2 > x1 and y2 > y1


class ValidationSelfCorrectionAgent:
    """Validates extracted schema facts, sourceURL, HTML xpath, and PDF bounding_box."""

    def __init__(
        self,
        skill_text: str = "",
        llm: Any | None = None,
        langfuse_client: Any | None = None,
    ) -> None:
        self.skill_text = _resolve_validator_skill(skill_text)
        self.llm = llm
        self.langfuse = langfuse_client if langfuse_client is not None else get_client()

    def _deterministic_check(
        self, extraction_result: SchemaFactExtractionResult
    ) -> tuple[list[str], list[ValidationIssue]]:
        failed_keywords: list[str] = []
        issues: list[ValidationIssue] = []

        def record_error(kw: str, reason: str) -> None:
            issues.append(ValidationIssue(keyword=kw, reason=reason, severity="error"))
            if kw not in failed_keywords:
                failed_keywords.append(kw)

        for item in extraction_result.items:
            kw = item.keyword

            if _is_empty_value(item.value):
                record_error(kw, "missing or empty value")

            if not _is_valid_url(item.sourceURL):
                record_error(kw, "missing or invalid sourceURL (must be http/https)")

            if item.source_type == "html":
                if not _is_valid_xpath(item.xpath):
                    record_error(kw, "missing or invalid xpath for html source")
                if item.bounding_box is not None:
                    record_error(kw, "bounding_box must be null for html source")
            elif item.source_type == "pdf":
                if not _is_valid_bbox(item.bounding_box):
                    record_error(
                        kw,
                        "missing or invalid bounding_box [x1, y1, x2, y2] with x2 > x1 and y2 > y1 for pdf source",
                    )
                if item.xpath is not None:
                    record_error(kw, "xpath must be null for pdf source")
                if item.sourceURL and ".pdf" not in item.sourceURL.lower():
                    issues.append(
                        ValidationIssue(
                            keyword=kw,
                            reason="source_type is 'pdf' but sourceURL does not reference a .pdf file",
                            severity="warning",
                        )
                    )
            else:
                record_error(kw, f"unsupported source_type '{item.source_type}'")

            if item.confidence < 0.3 and kw not in failed_keywords:
                issues.append(
                    ValidationIssue(
                        keyword=kw,
                        reason=f"low confidence ({item.confidence})",
                        severity="warning",
                    )
                )

        return failed_keywords, issues

    async def _build_retry_feedback(
        self,
        extraction_result: SchemaFactExtractionResult,
        failed_keywords: list[str],
        issues: list[ValidationIssue],
        goal: str,
        extraction_schema: Any,
        attempt: int,
        max_retries: int,
        callbacks: list[Any] | None = None,
    ) -> str:
        fallback_msg = (
            f"Retry attempt {attempt}/{max_retries}: fix missing/invalid items for "
            f"{failed_keywords}. Ensure every item has a non-empty value, valid http(s) "
            f"sourceURL, non-null xpath (with bounding_box=null) for 'html', and valid "
            f"[x1, y1, x2, y2] bounding_box (with xpath=null) for 'pdf'."
        )

        if self.llm is None:
            return fallback_msg

        prompt_payload = {
            "company_name": extraction_result.company_name,
            "resolved_url": extraction_result.resolved_url,
            "goal": goal,
            "extraction_schema": extraction_schema,
            "attempt": attempt,
            "max_retries": max_retries,
            "failed_keywords": failed_keywords,
            "issues": [i.model_dump() for i in issues if i.severity == "error"],
        }

        try:
            config = {"callbacks": callbacks} if callbacks else None
            msg = await self.llm.ainvoke(
                [
                    SystemMessage(content=DEFAULT_VALIDATOR_SKILL),
                    HumanMessage(
                        content=(
                            "Generate concise retry_feedback for the failed keywords:\n"
                            f"{json.dumps(prompt_payload, indent=2)}"
                        )
                    ),
                ],
                config=config,
            )
            text = str(getattr(msg, "content", "") or "").strip()
            text = re.sub(r"^```(?:text|markdown)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
            return text or fallback_msg
        except Exception:
            return fallback_msg

    async def validate(
        self,
        extraction_result: SchemaFactExtractionResult,
        goal: str = "",
        extraction_schema: Any = None,
        attempt: int = 1,
        max_retries: int = 2,
        task_id: str | None = None,
        callbacks: list[Any] | None = None,
    ) -> ValidationResult:
        with self.langfuse.start_as_current_observation(
            as_type="span",
            name="agent.validation_self_correction",
            input={
                "task_id": task_id or extraction_result.task_id,
                "company_name": extraction_result.company_name,
                "attempt": attempt,
                "max_retries": max_retries,
                "item_count": len(extraction_result.items),
            },
        ) as span:
            failed_keywords, issues = self._deterministic_check(extraction_result)
            has_items = len(extraction_result.items) > 0
            is_valid = has_items and len(failed_keywords) == 0
            should_retry = (not is_valid) and (attempt <= max_retries)

            retry_feedback: str | None = None
            if should_retry:
                retry_feedback = await self._build_retry_feedback(
                    extraction_result=extraction_result,
                    failed_keywords=failed_keywords,
                    issues=issues,
                    goal=goal,
                    extraction_schema=extraction_schema,
                    attempt=attempt,
                    max_retries=max_retries,
                    callbacks=callbacks,
                )

            safe_attempt = max(1, int(attempt))
            is_valid = len(extraction_result.items) > 0 and len(failed_keywords) == 0
            should_retry = (not is_valid) and (safe_attempt <= max_retries)

            result = ValidationResult(
                task_id=task_id or extraction_result.task_id,
                company_name=extraction_result.company_name,
                is_valid=is_valid,
                status="COMPLETED" if is_valid else "PARTIAL",
                attempt=safe_attempt,
                max_retries=max_retries,
                should_retry=should_retry,
                missing_or_invalid_keywords=failed_keywords,
                issues=issues,
                retry_feedback=retry_feedback,
            )

            span.update(
                output={
                    "is_valid": is_valid,
                    "status": "COMPLETED" if is_valid else "PARTIAL",
                    "should_retry": should_retry,
                    "failed_keywords": failed_keywords,
                }
            )
            return result