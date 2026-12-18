import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
from mcp.server.fastmcp import FastMCP
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/scraping_platform",
)
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "domain_facts")
VECTOR_SIZE = int(os.getenv("QDRANT_VECTOR_SIZE", "768"))


def _fact_point_id(domain: str, keyword: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain.lower()}::{keyword.strip().lower()}"))


def _build_summary(company_name: str, domain: str, item: dict[str, Any]) -> str:
    return (
        f"Company: {company_name} ({domain}) | "
        f"Keyword: {item.get('keyword')} | "
        f"Value: {json.dumps(item.get('value'))} | "
        f"SourceType: {item.get('source_type', 'html')} | "
        f"SourceURL: {item.get('sourceURL')}"
    )


async def _init_pg_schema(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS domain_memory (
                domain TEXT PRIMARY KEY,
                company_name TEXT,
                country TEXT,
                resolved_url TEXT,
                requires_js_rendering BOOLEAN DEFAULT FALSE,
                last_goal TEXT,
                latest_facts JSONB NOT NULL DEFAULT '[]'::jsonb,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS company_schema_facts (
                id BIGSERIAL PRIMARY KEY,
                task_id TEXT NOT NULL,
                domain TEXT NOT NULL REFERENCES domain_memory(domain) ON DELETE CASCADE,
                company_name TEXT NOT NULL,
                keyword TEXT NOT NULL,
                fact_value JSONB,
                source_url TEXT,
                source_type TEXT NOT NULL DEFAULT 'html',
                xpath TEXT,
                bounding_box JSONB,
                confidence REAL NOT NULL DEFAULT 0.0,
                is_valid BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (task_id, domain, keyword)
            );
            """
        )


def _ensure_qdrant_collection(client: QdrantClient, collection: str, size: int) -> None:
    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        )


@asynccontextmanager
async def app_lifespan(server: FastMCP):
    pg_pool = await asyncpg.create_pool(dsn=DATABASE_URL, min_size=1, max_size=5)
    await _init_pg_schema(pg_pool)

    qdrant = QdrantClient(url=QDRANT_URL)
    _ensure_qdrant_collection(qdrant, QDRANT_COLLECTION, VECTOR_SIZE)

    try:
        yield {"pg_pool": pg_pool, "qdrant": qdrant}
    finally:
        await pg_pool.close()
        qdrant.close()


mcp = FastMCP("DomainMemoryPersistence", lifespan=app_lifespan)


@mcp.tool()
async def save_validated_schema_facts(
    task_id: str,
    company_name: str,
    domain: str,
    resolved_url: str,
    items: list[dict[str, Any]],
    missing_or_invalid_keywords: list[str] | None = None,
    goal: str = "",
    country: str | None = None,
    requires_js_rendering: bool = False,
) -> dict[str, Any]:
    """Persist validated schema facts, sourceURLs, XPaths, and PDF bounding boxes to PostgreSQL and Qdrant."""
    ctx = mcp.get_context()
    pg_pool: asyncpg.Pool = ctx.request_context.lifespan_context["pg_pool"]
    qdrant: QdrantClient = ctx.request_context.lifespan_context["qdrant"]

    domain_clean = domain.strip().lower()
    failed_set = set(missing_or_invalid_keywords or [])

    async with pg_pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO domain_memory (
                    domain, company_name, country, resolved_url,
                    requires_js_rendering, last_goal, latest_facts, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, NOW())
                ON CONFLICT (domain) DO UPDATE SET
                    company_name = COALESCE(EXCLUDED.company_name, domain_memory.company_name),
                    country = COALESCE(EXCLUDED.country, domain_memory.country),
                    resolved_url = COALESCE(EXCLUDED.resolved_url, domain_memory.resolved_url),
                    requires_js_rendering = EXCLUDED.requires_js_rendering,
                    last_goal = EXCLUDED.last_goal,
                    latest_facts = EXCLUDED.latest_facts,
                    updated_at = NOW()
                """,
                domain_clean,
                company_name,
                country,
                resolved_url,
                requires_js_rendering,
                goal,
                json.dumps(items),
            )

            for item in items:
                kw = str(item.get("keyword", "")).strip()
                if not kw:
                    continue
                is_item_valid = kw not in failed_set and item.get("value") is not None
                bbox = item.get("bounding_box")
                await conn.execute(
                    """
                    INSERT INTO company_schema_facts (
                        task_id, domain, company_name, keyword, fact_value,
                        source_url, source_type, xpath, bounding_box,
                        confidence, is_valid
                    )
                    VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7, $8, $9::jsonb, $10, $11)
                    ON CONFLICT (task_id, domain, keyword) DO UPDATE SET
                        fact_value = EXCLUDED.fact_value,
                        source_url = EXCLUDED.source_url,
                        source_type = EXCLUDED.source_type,
                        xpath = EXCLUDED.xpath,
                        bounding_box = EXCLUDED.bounding_box,
                        confidence = EXCLUDED.confidence,
                        is_valid = EXCLUDED.is_valid
                    """,
                    task_id,
                    domain_clean,
                    company_name,
                    kw,
                    json.dumps(item.get("value")),
                    item.get("sourceURL"),
                    item.get("source_type", "html"),
                    item.get("xpath"),
                    json.dumps(bbox) if bbox is not None else None,
                    float(item.get("confidence", 0.0)),
                    is_item_valid,
                )

    points: list[PointStruct] = []
    for item in items:
        kw = str(item.get("keyword", "")).strip()
        if not kw:
            continue
        summary = _build_summary(company_name, domain_clean, item)
        payload = {
            "task_id": task_id,
            "domain": domain_clean,
            "company_name": company_name,
            "resolved_url": resolved_url,
            "goal": goal,
            "keyword": kw,
            "value": item.get("value"),
            "sourceURL": item.get("sourceURL"),
            "source_type": item.get("source_type", "html"),
            "xpath": item.get("xpath"),
            "bounding_box": item.get("bounding_box"),
            "confidence": float(item.get("confidence", 0.0)),
            "is_valid": kw not in failed_set and item.get("value") is not None,
            "text": summary,
        }
        points.append(
            PointStruct(
                id=_fact_point_id(domain_clean, kw),
                vector=[0.0] * VECTOR_SIZE,
                payload=payload,
            )
        )

    if points:
        qdrant.upsert(collection_name=QDRANT_COLLECTION, points=points, wait=True)

    return {
        "status": "saved",
        "domain": domain_clean,
        "task_id": task_id,
        "postgres_rows_upserted": len(points),
        "qdrant_points_upserted": len(points),
    }


@mcp.tool()
async def query_domain_memory(domain: str, keyword: str | None = None) -> dict[str, Any]:
    """Read stored domain_memory and saved company_schema_facts for a domain."""
    ctx = mcp.get_context()
    pg_pool: asyncpg.Pool = ctx.request_context.lifespan_context["pg_pool"]
    domain_clean = domain.strip().lower()

    async with pg_pool.acquire() as conn:
        domain_row = await conn.fetchrow(
            "SELECT * FROM domain_memory WHERE domain = $1",
            domain_clean,
        )
        if keyword:
            fact_rows = await conn.fetch(
                """
                SELECT keyword, fact_value, source_url, source_type, xpath, bounding_box, confidence, is_valid
                FROM company_schema_facts
                WHERE domain = $1 AND LOWER(keyword) = LOWER($2)
                ORDER BY created_at DESC
                """,
                domain_clean,
                keyword.strip(),
            )
        else:
            fact_rows = await conn.fetch(
                """
                SELECT keyword, fact_value, source_url, source_type, xpath, bounding_box, confidence, is_valid
                FROM company_schema_facts
                WHERE domain = $1
                ORDER BY created_at DESC
                """,
                domain_clean,
            )

    return {
        "domain": domain_clean,
        "found": domain_row is not None,
        "domain_memory": dict(domain_row) if domain_row else None,
        "facts": [dict(r) for r in fact_rows],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")