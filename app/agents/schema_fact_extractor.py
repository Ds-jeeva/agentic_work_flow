import json
import re
from typing import Any
from urllib.parse import urlparse
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import get_client

from app.schemas import SchemaFactExtractionResult, SchemaKeywordFact


DEFAULT_EXTRACTOR_SKILL = """# Source & Schema Fact Extractor Skill

You are the `source_schema_fact_extractor_agent`.
Do NOT crawl, fetch web pages, download files, or parse documents.
Given a company name, resolved base URL, domain memory context, goal, and schema keywords, return ONLY valid JSON:
{
  "items": [
    {
      "keyword": "...",
      "value": ...,
      "sourceURL": "https://...",
      "source_type": "html" | "pdf",
      "xpath": "//..." | null,
      "bounding_box": [x1, y1, x2, y2] | null,
      "confidence": 0.0
    }
  ],
  "notes": "optional short note"
}
"""


def _extract_keywords(extraction_schema: Any, goal: str) -> list[str]:
    if isinstance(extraction_schema, dict):
        keys = [str(k).strip() for k in extraction_schema.keys() if str(k).strip()]
        if keys:
            return keys
    elif isinstance(extraction_schema, list):
        keys: list[str] = []
        for entry in extraction_schema:
            if isinstance(entry, str) and entry.strip():
                keys.append(entry.strip())
            elif isinstance(entry, dict):
                name = entry.get("name") or entry.get("field") or entry.get("keyword")
                if name and str(name).strip():
                    keys.append(str(name).strip())
        if keys:
            return keys

    # Fallback: extract meaningful terms from goal if schema is empty
    tokens = [w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9_ ]{2,}", goal)]
    return tokens[:8] if tokens else ["overview"]


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _normalize_bbox(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        return [round(float(x), 2) for x in bbox]
    except (TypeError, ValueError):
        return None

def _load_default_extractor_skill() -> str:
    skill_path = Path(__file__).resolve().parent.parent / "skills" / "source_schema_fact_extractor.md"
    if skill_path.exists():
        return skill_path.read_text(encoding="utf-8")
    return ""

class SourceSchemaFactExtractorAgent:
    """LLM-only schema-to-source and locator predictor (no crawling or document parsing)."""

    def __init__(
        self,
        skill_text: str,
        llm: Any,
        langfuse_client: Any | None = None,
    ) -> None:
        self.skill_text = skill_text
        self.llm = llm
        self.langfuse = langfuse_client if langfuse_client is not None else get_client()

    async def extract(
        self,
        company_name: str,
        resolved_url: str,
        goal: str,
        extraction_schema: Any,
        memory_context: dict[str, Any] | None = None,
        retry_feedback: str | None = None,
        task_id: str | None = None,
        callbacks: list[Any] | None = None,
    ) -> SchemaFactExtractionResult:
        domain = urlparse(resolved_url).netloc.lower()
        keywords = _extract_keywords(extraction_schema, goal)
        mem_ctx = memory_context or {}

        human_payload: dict[str, Any] = {
            "task_id": task_id,
            "company_name": company_name,
            "resolved_url": resolved_url,
            "domain": domain,
            "goal": goal,
            "extraction_schema": extraction_schema,
            "keywords": keywords,
            "memory_context": mem_ctx,
        }
        if retry_feedback:
            human_payload["validation_retry_feedback"] = retry_feedback

        with self.langfuse.start_as_current_observation(
            as_type="span",
            name="agent.source_schema_fact_extractor",
            input={
                "task_id": task_id,
                "company_name": company_name,
                "resolved_url": resolved_url,
                "keywords": keywords,
                "has_retry_feedback": bool(retry_feedback),
            },
        ) as span:
            prompt = (
                "Predict value, sourceURL, source_type ('html' or 'pdf'), xpath (for 'html'), "
                "and bounding_box (for 'pdf') for each keyword below.\n\n"
                f"{json.dumps(human_payload, indent=2)}"
            )
            config = {"callbacks": callbacks} if callbacks else None
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=DEFAULT_EXTRACTOR_SKILL),
                    HumanMessage(content=prompt),
                ],
                config=config,
            )

            raw_content = str(getattr(response, "content", "") or "")
            parsed = _parse_json_object(raw_content)
            raw_items = parsed.get("items", [])
            by_keyword: dict[str, dict[str, Any]] = {}

            if isinstance(raw_items, list):
                for entry in raw_items:
                    if isinstance(entry, dict) and entry.get("keyword"):
                        by_keyword[str(entry["keyword"]).strip().lower()] = entry

            normalized_items: list[SchemaKeywordFact] = []
            for kw in keywords:
                entry = by_keyword.get(kw.lower(), {})
                source_url = entry.get("sourceURL") or entry.get("source_url")
                if isinstance(source_url, str):
                    source_url = source_url.strip() or None
                else:
                    source_url = None

                raw_type = str(entry.get("source_type") or "").strip().lower()
                if raw_type not in ("html", "pdf"):
                    if source_url and source_url.lower().endswith(".pdf"):
                        raw_type = "pdf"
                    else:
                        raw_type = "html"

                if raw_type == "pdf":
                    xpath = None
                    bbox = _normalize_bbox(entry.get("bounding_box"))
                else:
                    raw_xpath = entry.get("xpath")
                    xpath = str(raw_xpath).strip() if raw_xpath else None
                    bbox = None

                try:
                    conf = float(entry.get("confidence", 0.5 if source_url else 0.0))
                    conf = max(0.0, min(1.0, conf))
                except (TypeError, ValueError):
                    conf = 0.0

                normalized_items.append(
                    SchemaKeywordFact(
                        keyword=kw,
                        value=entry.get("value"),
                        sourceURL=source_url,
                        source_type=raw_type,  # type: ignore[arg-type]
                        xpath=xpath,
                        bounding_box=bbox,
                        confidence=round(conf, 2),
                    )
                )

            result = SchemaFactExtractionResult(
                task_id=task_id,
                company_name=company_name,
                resolved_url=resolved_url,
                domain=domain,
                items=normalized_items,
                notes=parsed.get("notes") if isinstance(parsed.get("notes"), str) else None,
            )

            span.update(
                output={
                    "item_count": len(result.items),
                    "populated_count": sum(1 for i in result.items if i.value is not None),
                }
            )
            return result