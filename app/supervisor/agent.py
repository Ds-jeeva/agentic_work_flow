import asyncio
import json
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langfuse import get_client, propagate_attributes

from app.agents.validation_self_correction import ValidationSelfCorrectionAgent
from app.schemas import (
    BatchTriggerSupervisorRequest,
    BatchTriggerSupervisorResponse,
    CompanySupervisorResult,
    CompanyTarget,
    SchemaFactExtractionResult,
    ValidationResult,
)


def _unwrap_mcp_result(raw: Any) -> dict[str, Any]:
    """Normalize MCP tool output (dict or list of {'type': 'text', 'text': json_str}) into a dict."""
    if isinstance(raw, dict):
        if (
            len(raw) == 1
            and "result" in raw
            and isinstance(raw["result"], list)
            and raw["result"]
        ):
            first = raw["result"][0]
            if isinstance(first, dict) and first.get("type") == "text" and isinstance(first.get("text"), str):
                try:
                    parsed = json.loads(first["text"])
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass
        return raw

    if isinstance(raw, list) and raw:
        first = raw[0]
        if isinstance(first, dict) and first.get("type") == "text" and isinstance(first.get("text"), str):
            try:
                parsed = json.loads(first["text"])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"text": first["text"]}

    return {"result": raw}



from app.agents.schema_fact_extractor import SourceSchemaFactExtractorAgent
from app.schemas import SchemaFactExtractionResult
from pathlib import Path

def _load_default_extractor_skill() -> str:
    skill_path = Path(__file__).resolve().parent.parent / "skills" / "source_schema_fact_extractor.md"
    if skill_path.exists():
        return skill_path.read_text(encoding="utf-8")
    return ""


class SupervisorAgent:
    def __init__(
        self,
        skill_text: str,
        mcp_tools: list[BaseTool],
        llm: Any | None = None,
        langfuse_client: Any | None = None,
        extractor_skill_text: str | None = None,
        fact_extractor: SourceSchemaFactExtractorAgent | None = None,
        validator: ValidationSelfCorrectionAgent | None = None,
    ) -> None:
        self.skill_text = skill_text
        self.tools_by_name: dict[str, BaseTool] = {t.name: t for t in mcp_tools}
        self.llm = llm.bind_tools(mcp_tools) if (llm is not None and mcp_tools) else llm
        self.langfuse = langfuse_client if langfuse_client is not None else get_client()

        resolved_extractor_skill = (
            extractor_skill_text
            if extractor_skill_text is not None
            else _load_default_extractor_skill()
        )
        self.fact_extractor = (
            fact_extractor
            if fact_extractor is not None
            else SourceSchemaFactExtractorAgent(
                skill_text=resolved_extractor_skill,
                llm=self.llm,
                langfuse_client=self.langfuse,
            )
        )

        self.validator = (
            validator
            if validator is not None
            else ValidationSelfCorrectionAgent(
                skill_text=resolved_extractor_skill,
                llm=self.llm,
                langfuse_client=self.langfuse,
            )
        )

    async def trigger_single(
        self,
        target: CompanyTarget,
        goal: str,
        extraction_schema: dict[str, Any],
        max_pages: int = 10,
        max_retries: int = 2,
        batch_id: str | None = None,
        callbacks: list[Any] | None = None,
    ) -> CompanySupervisorResult:
        task_id = f"task_{uuid4().hex[:12]}"
        company_clean = target.company_name.strip()
        country_clean = target.country.strip() if target.country else None

        trace_metadata: dict[str, str] = {
            "task_id": task_id,
            "company_name": company_clean,
            "country": country_clean or "unknown",
        }
        if batch_id:
            trace_metadata["batch_id"] = batch_id

        with self.langfuse.start_as_current_observation(
            as_type="span",
            name="supervisor.trigger_company",
            input={
                "task_id": task_id,
                "batch_id": batch_id,
                "company_name": company_clean,
                "country": country_clean,
                "goal": goal,
                "max_pages": max_pages,
            },
        ) as root_span:
            with propagate_attributes(
                trace_name="supervisor_trigger",
                metadata=trace_metadata,
            ):
                try:
                    result = await self._execute_for_company(
                        task_id=task_id,
                        batch_id=batch_id,
                        target=target,
                        company_clean=company_clean,
                        country_clean=country_clean,
                        goal=goal,
                        extraction_schema=extraction_schema,
                        max_pages=max_pages,
                        max_retries=max_retries,
                        callbacks=callbacks,
                    )
                    root_span.update(
                        output={
                            "task_id": result.task_id,
                            "status": result.status,
                            "resolved_url": result.resolved_url,
                            "domain": result.domain,
                            "mcp_tools_used": result.mcp_tools_used,
                        }
                    )
                    return result
                except Exception as exc:
                    root_span.update(
                        level="ERROR",
                        status_message=str(exc),
                        output={"task_id": task_id, "error": str(exc)},
                    )
                    return CompanySupervisorResult(
                        company_name=company_clean,
                        country=country_clean,
                        task_id=task_id,
                        status="ERROR",
                        plan_summary=f"Failed to plan company '{company_clean}': {exc}",
                        error=str(exc),
                    )

    async def _execute_for_company(
        self,
        task_id: str,
        batch_id: str | None,
        target: CompanyTarget,
        company_clean: str,
        country_clean: str | None,
        goal: str,
        extraction_schema: dict[str, Any],
        max_pages: int,
        max_retries: int,
        callbacks: list[Any] | None = None,
    ) -> CompanySupervisorResult:
        tools_used: list[str] = []

        resolved_url: str | None = str(target.url) if target.url else None
        domain: str | None = urlparse(resolved_url).netloc.lower() if resolved_url else None

        # 1. Resolve official company URL using company_name + country via MCP tool
        if not resolved_url and "resolve_company_url" in self.tools_by_name:
            tools_used.append("resolve_company_url")
            raw_res = await self.tools_by_name["resolve_company_url"].ainvoke(
                {"company_name": company_clean, "country": country_clean}
            )
            res = _unwrap_mcp_result(raw_res)
            resolved_url = res.get("url")
            domain = str(res.get("domain") or urlparse(resolved_url).netloc.lower())
            # if res.get("found") and res.get("url"):
            #     resolved_url = str(res["url"])
            #     domain = str(res.get("domain") or urlparse(resolved_url).netloc.lower())

        # 2. Query domain memory (PostgreSQL + Qdrant)
        memory_context: dict[str, Any] = {}
        if resolved_url and "lookup_domain_memory" in self.tools_by_name:
            tools_used.append("lookup_domain_memory")
            raw_mem = await self.tools_by_name["lookup_domain_memory"].ainvoke(
                {"url": resolved_url, "goal": goal}
            )
            memory_context = _unwrap_mcp_result(raw_mem)

        # 3. Generate execution plan using Skill + LLM (with deterministic fallback)
        domain_meta = (
            memory_context.get("domain_memory", {})
            if isinstance(memory_context, dict)
            else {}
        )
        requires_js = bool(domain_meta.get("requires_js_rendering", False))
        extraction_result: SchemaFactExtractionResult | None = None
        validation_result: ValidationResult | None = None
        retry_feedback: str | None = None
        missing_keywords: list[str] = []

        if resolved_url:
            plan_summary = (
                f"1.source_schema_fact_extractor_agent (predict value, sourceURL, xpath for HTML, bounding_box for PDF from schema keywords without crawling)"
                f"2. validation_self_correction_agent (check schema completeness, sourceURL, and HTML xpath / PDF bounding_box; retry extractor up to max_retries if needed)"
            )
            status = "PLANNED"

            for attempt in range(max_retries + 1):
                extraction_result = await self.fact_extractor.extract(
                    company_name=company_clean,
                    resolved_url=resolved_url,
                    goal=goal,
                    extraction_schema=extraction_schema,
                    memory_context=memory_context,
                    retry_feedback=retry_feedback,
                    task_id=task_id,
                    callbacks=callbacks,
                )

                # # Check for missing values or missing sourceURL / locator
                # missing_keywords = []
                # for item in extraction_result.items:
                #     has_locator = (
                #         bool(item.xpath) if item.source_type == "html" else bool(item.bounding_box)
                #     )
                #     if item.value is None or not item.sourceURL or not has_locator:
                #         missing_keywords.append(item.keyword)

                # if not missing_keywords:
                #     break

                # retry_feedback = (
                #     f"Attempt {attempt + 1}: fill missing/incomplete fields and ensure valid "
                #     f"sourceURL + (xpath for html or bounding_box for pdf) for: {missing_keywords}"
                # )
            
                validation_result = await self.validator.validate(
                    extraction_result=extraction_result,
                    goal=goal,
                    extraction_schema=extraction_schema,
                    attempt=attempt + 1,
                    max_retries=max_retries,
                    task_id=task_id,
                    callbacks=callbacks,
                )
                
                if validation_result.is_valid or not validation_result.should_retry:
                    break

                retry_feedback = validation_result.retry_feedback

                await persist_via_mcp(
                    extraction=extraction_result,
                    validation=validation_result,
                    goal= goal,
                    country = country_clean,
                    requires_js_rendering = False,
                )
        else:
            plan_summary = (
                f"Escalated to human_in_the_loop: Unable to resolve official website URL for "
                f"company '{company_clean}' (country={country_clean})."
            )
            status = "NEEDS_HITL"

        if self.llm is not None:
            config = {"callbacks": callbacks} if callbacks else None
            ai_msg = await self.llm.ainvoke(
                [
                    SystemMessage(content=self.skill_text),
                    HumanMessage(
                        content=(
                            f"Task ID: {task_id}\n"
                            f"Batch ID: {batch_id or 'single'}\n"
                            f"Company Name: {company_clean}\n"
                            f"Country: {country_clean}\n"
                            f"Resolved URL: {resolved_url}\n"
                            f"Domain: {domain}\n"
                            f"Shared Goal: {goal}\n"
                            f"Shared Extraction Schema: {extraction_schema}\n"
                            f"Memory Context: {memory_context}\n"
                            f"Baseline Plan: {plan_summary}\n"
                            "Produce a concise, actionable multi-agent execution plan for this company."
                        )
                    ),
                ],
                config=config,
            )
            if getattr(ai_msg, "content", None):
                plan_summary = str(ai_msg.content)

        # 4. Persist task plan in PostgreSQL & Qdrant via MCP tool
        payload_to_save = {
            "task_id": task_id,
            "batch_id": batch_id,
            "status": status,
            "company_name": company_clean,
            "country": country_clean,
            "resolved_url": resolved_url,
            "domain": domain,
            "goal": goal,
            "extraction_schema": extraction_schema,
            "max_pages": max_pages,
            "max_retries": max_retries,
            "memory_context": memory_context,
            "plan_summary": plan_summary,
            "schema_extraction": extraction_result,
            "missing_keywords": missing_keywords
        }
        if "save_task_plan" in self.tools_by_name:
            tools_used.append("save_task_plan")
            await self.tools_by_name["save_task_plan"].ainvoke(
                {"task_id": task_id, "plan_payload": payload_to_save}
            )

        return CompanySupervisorResult(
            company_name=company_clean,
            country=country_clean,
            task_id=task_id,
            status=status,
            resolved_url=resolved_url,
            domain=domain,
            skill_loaded="supervisor_scraping_router.md",
            mcp_tools_used=tools_used,
            memory_context=memory_context,
            plan_summary=plan_summary,
        )

    async def trigger_batch(
        self,
        req: BatchTriggerSupervisorRequest,
        callbacks: list[Any] | None = None,
    ) -> BatchTriggerSupervisorResponse:
        batch_id = f"batch_{uuid4().hex[:12]}"
        semaphore = asyncio.Semaphore(req.concurrency)

        async def _run_bounded(target: CompanyTarget) -> CompanySupervisorResult:
            async with semaphore:
                return await self.trigger_single(
                    target=target,
                    goal=req.goal,
                    extraction_schema=req.extraction_schema,
                    max_pages=req.max_pages,
                    max_retries=req.max_retries,
                    batch_id=batch_id,
                    callbacks=callbacks,
                )

        results: list[CompanySupervisorResult] = await asyncio.gather(
            *(_run_bounded(item) for item in req.companies)
        )

        failed_count = sum(1 for r in results if r.status == "ERROR")
        succeeded_count = len(results) - failed_count

        return BatchTriggerSupervisorResponse(
            batch_id=batch_id,
            total_companies=len(results),
            succeeded=succeeded_count,
            failed=failed_count,
            results=results,
        )

async def persist_via_mcp(
    extraction: SchemaFactExtractionResult,
    validation: ValidationResult | None,
    goal: str,
    country: str | None = None,
    requires_js_rendering: bool = False,
    ) -> None:
    server_params = StdioServerParameters(
        command="python",
        args=["app/mcp_servers/memory_persistence_server.py"],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            await session.call_tool(
                "save_validated_schema_facts",
                arguments={
                    "task_id": extraction.task_id or f"task-{extraction.domain}",
                    "company_name": extraction.company_name,
                    "domain": extraction.domain,
                    "resolved_url": extraction.resolved_url,
                    "items": [item.model_dump() for item in extraction.items],
                    "missing_or_invalid_keywords": (
                        validation.missing_or_invalid_keywords if validation else []
                    ),
                    "goal": goal,
                    "country": country,
                    "requires_js_rendering": requires_js_rendering,
                },
            )