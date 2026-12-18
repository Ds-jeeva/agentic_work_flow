import json
import os
from typing import Any
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from mcp.server.fastmcp import FastMCP
import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

mcp = FastMCP("ScrapingSupervisorMCP")

QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "company_scraping_memory")
VECTOR_SIZE = 16


class CompanyUrlCandidate(BaseModel):
    url: str | None = Field(
        default=None,
        description="Official company website URL starting with https://, or null if uncertain",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0",
    )
    reasoning: str = Field(default="", description="Brief match rationale including country context")


def _pg_conn() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "scraping_platform"),
        user=os.getenv("POSTGRES_USER", "scraper"),
        password=os.getenv("POSTGRES_PASSWORD", "scraper_pass"),
        row_factory=dict_row,
    )


def _ensure_pg_tables() -> None:
    with _pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS supervisor_tasks (
                    task_id TEXT PRIMARY KEY,
                    company_name TEXT NOT NULL,
                    country TEXT,
                    resolved_url TEXT,
                    domain TEXT,
                    status TEXT NOT NULL DEFAULT 'PLANNED',
                    payload JSONB NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS domain_memory (
                    domain TEXT PRIMARY KEY,
                    known_bot_protection BOOLEAN DEFAULT FALSE,
                    requires_js_rendering BOOLEAN DEFAULT FALSE,
                    past_runs INTEGER DEFAULT 0,
                    notes JSONB DEFAULT '[]'::jsonb,
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
                """
            )
        conn.commit()


def _get_qdrant() -> QdrantClient | None:
    url = os.getenv("QDRANT_URL")
    if not url:
        return None
    client = QdrantClient(url=url)
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    return client


def _simple_embedding(text: str) -> list[float]:
    """Lightweight deterministic vector for local Qdrant similarity lookup; swap for real embeddings."""
    buckets = [0.0] * VECTOR_SIZE
    for idx, ch in enumerate(text.lower().encode("utf-8")):
        buckets[idx % VECTOR_SIZE] += (ch % 31) / 31.0
    norm = sum(v * v for v in buckets) ** 0.5 or 1.0
    return [round(v / norm, 6) for v in buckets]


def _get_ollama_llm() -> ChatOllama:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))
    return ChatOllama(model=model, base_url=base_url, temperature=0, timeout=timeout)


def _resolve_url_via_llm(company_name: str, country: str | None) -> tuple[str | None, float, str]:
    structured_llm = _get_ollama_llm().with_structured_output(CompanyUrlCandidate)
    country_text = (
        f"Country: {country.strip()}"
        if country and country.strip()
        else "Country: Not specified (prefer main/official corporate site)"
    )
    messages = [
        SystemMessage(
            content=(
                "You resolve a company's official website URL. "
                "Account for the specified country when selecting regional/local domains or subsidiaries. "
                "If unsure or ambiguous, return url=null and confidence <= 0.4. Never fabricate URLs."
            )
        ),
        HumanMessage(
            content=(
                f"Company Name: {company_name.strip()}\n"
                f"{country_text}\n"
                "Provide the official website URL, confidence (0.0-1.0), and brief reasoning."
            )
        ),
    ]
    candidate: CompanyUrlCandidate = structured_llm.invoke(messages)
    if not candidate.url:
        return None, candidate.confidence, candidate.reasoning

    raw_url = candidate.url.strip()
    if not raw_url.startswith(("http://", "https://")):
        raw_url = f"https://{raw_url}"

    parsed = urlparse(raw_url)
    if not parsed.netloc or "." not in parsed.netloc:
        return None, 0.0, "Invalid domain returned by LLM"

    normalized_url = f"{parsed.scheme}://{parsed.netloc}"
    return normalized_url, min(candidate.confidence, 0.8), candidate.reasoning


@mcp.tool()
def resolve_company_url(company_name: str, country: str | None = None) -> dict[str, Any]:
    """Resolve the official company website URL using company_name, country, and the configured Ollama LLM."""
    cleaned_company = company_name.strip()
    cleaned_country = country.strip() if country else None

    url, confidence, reasoning = _resolve_url_via_llm(cleaned_company, cleaned_country)
    if not url or confidence < 0.5:
        return {
            "found": False,
            "company_name": cleaned_company,
            "country": cleaned_country,
            "url": None,
            "domain": None,
            "confidence": confidence,
            "reasoning": reasoning or "Insufficient confidence to confirm official company URL",
        }

    domain = urlparse(url).netloc.lower()
    return {
        "found": True,
        "company_name": cleaned_company,
        "country": cleaned_country,
        "url": url,
        "domain": domain,
        "confidence": confidence,
        "reasoning": reasoning,
    }


@mcp.tool()
def lookup_domain_memory(url: str, goal: str = "") -> dict[str, Any]:
    """Query PostgreSQL domain memory and Qdrant vector similarity for prior scraping context."""
    _ensure_pg_tables()
    domain = urlparse(url).netloc.lower()

    pg_record: dict[str, Any] = {
        "domain": domain,
        "known_bot_protection": False,
        "requires_js_rendering": False,
        "past_runs": 0,
        "notes": [],
    }
    with _pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT domain, known_bot_protection, requires_js_rendering, past_runs, notes
                FROM domain_memory
                WHERE domain = %s
                """,
                (domain,),
            )
            row = cur.fetchone()
            if row:
                pg_record.update(dict(row))

    similar_contexts: list[dict[str, Any]] = []
    try:
        qdrant = _get_qdrant()
        if qdrant is not None:
            query_vec = _simple_embedding(f"{domain} {goal}")
            hits = qdrant.query_points(
                collection_name=QDRANT_COLLECTION,
                query=query_vec,
                limit=3,
            ).points
            similar_contexts = [
                {"score": round(float(h.score or 0.0), 4), "payload": h.payload or {}}
                for h in hits
            ]
    except Exception as exc:
        similar_contexts = [{"warning": f"Qdrant lookup skipped: {exc}"}]

    return {
        "domain_memory": pg_record,
        "similar_vector_contexts": similar_contexts,
    }


@mcp.tool()
def save_task_plan(task_id: str, plan_payload: dict[str, Any]) -> dict[str, Any]:
    """Persist the initialized supervisor task and execution plan to PostgreSQL and Qdrant."""
    _ensure_pg_tables()
    company_name = str(plan_payload.get("company_name", ""))
    country = plan_payload.get("country")
    resolved_url = plan_payload.get("resolved_url")
    domain = plan_payload.get("domain")
    status = str(plan_payload.get("status", "PLANNED"))

    with _pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO supervisor_tasks (task_id, company_name, country, resolved_url, domain, status, payload)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (task_id) DO UPDATE SET
                    resolved_url = EXCLUDED.resolved_url,
                    domain = EXCLUDED.domain,
                    status = EXCLUDED.status,
                    payload = EXCLUDED.payload,
                    updated_at = NOW()
                """,
                (
                    task_id,
                    company_name,
                    country,
                    resolved_url,
                    domain,
                    status,
                    json.dumps(plan_payload),
                ),
            )
        conn.commit()

    try:
        qdrant = _get_qdrant()
        if qdrant is not None:
            point_id = abs(hash(task_id)) % (10**12)
            vec_text = f"{company_name} {country or ''} {domain or ''} {plan_payload.get('goal', '')}"
            qdrant.upsert(
                collection_name=QDRANT_COLLECTION,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=_simple_embedding(vec_text),
                        payload={
                            "task_id": task_id,
                            "company_name": company_name,
                            "country": country,
                            "domain": domain,
                            "goal": plan_payload.get("goal", ""),
                        },
                    )
                ],
            )
    except Exception:
        pass

    return {"saved": True, "task_id": task_id, "status": status}


@mcp.tool()
def get_task_plan(task_id: str) -> dict[str, Any]:
    """Retrieve a saved supervisor task from PostgreSQL."""
    _ensure_pg_tables()
    with _pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT task_id, company_name, country, resolved_url, domain, status, payload, created_at, updated_at
                FROM supervisor_tasks
                WHERE task_id = %s
                """,
                (task_id,),
            )
            row = cur.fetchone()
            if not row:
                return {"found": False, "task_id": task_id}
            return {"found": True, "task": dict(row)}


if __name__ == "__main__":
    mcp.run(transport="stdio")