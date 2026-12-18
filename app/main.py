from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langfuse import get_client
from langfuse.langchain import CallbackHandler

# from app.schemas import TriggerSupervisorRequest, TriggerSupervisorResponse
from app.agents.schema_fact_extractor import SourceSchemaFactExtractorAgent
from app.supervisor.agent import SupervisorAgent
from app.supervisor.skills import load_skill
from app.schemas import BatchTriggerSupervisorRequest, BatchTriggerSupervisorResponse
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@asynccontextmanager
async def lifespan(app: FastAPI):
    skill_text = load_skill(BASE_DIR / "skills" / "supervisor_scraping_router.md")
    skill_text1 = load_skill(BASE_DIR / "skills"  / "source_schema_fact_extractor.md")

    mcp_client = MultiServerMCPClient(
        {
            "scraping_tools": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(BASE_DIR / "mcp_servers" / "scraping_tools_server.py")],
                "env": dict(os.environ),
            }
        }
    )
    mcp_tools = await mcp_client.get_tools()

    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        temperature=0,
        timeout=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60")),
    )

    langfuse_client = None
    langfuse_handler = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        langfuse_client = get_client()
        langfuse_handler = CallbackHandler()

    extractor_skill_path = Path("app/skills/source_schema_fact_extractor.md")
    extractor_skill_text = (
    extractor_skill_path.read_text(encoding="utf-8")
    if extractor_skill_path.exists()
    else ""
)

    app.state.supervisor = SupervisorAgent(
        skill_text=skill_text,
        mcp_tools=mcp_tools,
        llm=llm,
        langfuse_client=langfuse_client,
        extractor_skill_text=extractor_skill_text,
    )
    app.state.SourceSchemaFactExtractor = SourceSchemaFactExtractorAgent(
        skill_text=skill_text1,
        llm=llm,
        langfuse_client=langfuse_client,
    )
    app.state.mcp_tools_by_name = {t.name: t for t in mcp_tools}
    app.state.langfuse_client = langfuse_client
    app.state.langfuse_handler = langfuse_handler

    try:
        yield
    finally:
        if langfuse_client is not None:
            langfuse_client.flush()


app = FastAPI(title="Supervisor Agent API", lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict:
    tools = list(getattr(request.app.state, "mcp_tools_by_name", {}).keys())
    return {
        "status": "ok",
        "loaded_mcp_tools": tools,
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen3:8b"),
    }


# @app.post("/v1/supervisor/trigger", response_model=TriggerSupervisorResponse)
# async def trigger_supervisor(
#     payload: TriggerSupervisorRequest,
#     request: Request,
# ) -> TriggerSupervisorResponse:
#     supervisor: SupervisorAgent = request.app.state.supervisor
#     handler = getattr(request.app.state, "langfuse_handler", None)
#     callbacks = [handler] if handler is not None else None
#     return await supervisor.trigger(payload, callbacks=callbacks)


@app.get("/v1/supervisor/tasks/{task_id}")
async def get_task(task_id: str, request: Request) -> dict:
    tool = request.app.state.mcp_tools_by_name.get("get_task_plan")
    if tool is None:
        raise HTTPException(status_code=500, detail="get_task_plan tool unavailable")
    result = await tool.ainvoke({"task_id": task_id})
    if isinstance(result, dict) and not result.get("found", True):
        raise HTTPException(status_code=404, detail="Task not found")
    return result

@app.post(
    "/v1/supervisor/trigger-batch",
    response_model=BatchTriggerSupervisorResponse,
)
async def trigger_supervisor_batch(
    payload: BatchTriggerSupervisorRequest,
    request: Request,
) -> BatchTriggerSupervisorResponse:
    supervisor: SupervisorAgent = request.app.state.supervisor
    handler = getattr(request.app.state, "langfuse_handler", None)
    callbacks = [handler] if handler is not None else None
    return await supervisor.trigger_batch(payload, callbacks=callbacks)