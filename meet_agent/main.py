from __future__ import annotations
import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


 
from contextlib import asynccontextmanager
import logging
import os
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from playwright.async_api import async_playwright

from phase1_coordinator import (
    BotConfig,
    CalendarInviteClient,
    MeetingCandidate,
    SessionCoordinator,
    TransientSessionState,
    calendar_poll_loop,
)
from phase2_bridge_and_consent import (
    BrowserMeetingJoiner,
    KokoroSpeaker,
    MeetParticipantResolver,
    SessionAudioBridge,
    build_consent_announcement,
    unregister_meet_page,
)
from phase3_live_engine import (
    OLLAMA_CHAT_URL,
    OLLAMA_MODEL,
    LiveTranscriptionAndIntelligence,
    LocalDocumentGrounder,
)
from phase4_wrapup_and_email import (
    GmailSummarySender,
    MeetingWrapUpEngine,
)

logger = logging.getLogger("meet_agent.main")

CONSENT_GRANTED_RE = re.compile(
    r"\b(?:yes|yeah|yep|sure|go ahead|ok|okay|sounds good|agreed|consent|fine by me)\b",
    re.I,
)
CONSENT_DENIED_RE = re.compile(
    r"\b(?:no|nope|don't record|do not record|stop recording|not allowed|decline)\b",
    re.I,
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class EndToEndCoordinator(SessionCoordinator):
    """Subclasses Phase 1 SessionCoordinator to execute Phases 2, 3, and 4 per meeting."""

    def __init__(
        self,
        config: BotConfig,
        speaker: KokoroSpeaker,
        meet_resolver: MeetParticipantResolver,
        wrapup_engine: MeetingWrapUpEngine,
        headless: bool = True,
        whisper_model_size: str = "small",
        whisper_compute_type: str = "int8",
        ollama_model: str = OLLAMA_MODEL,
        ollama_url: str = OLLAMA_CHAT_URL,
        docs_dir: str = "./meeting_docs",
        extra_recipients: list[str] | None = None,
    ) -> None:
        super().__init__(max_sessions=config.max_concurrent_sessions)
        self._config = config
        self._speaker = speaker
        self._meet_resolver = meet_resolver
        self._wrapup_engine = wrapup_engine
        self._headless = headless
        self._whisper_model_size = whisper_model_size
        self._whisper_compute_type = whisper_compute_type
        self._ollama_model = ollama_model
        self._ollama_url = ollama_url
        self._docs_dir = docs_dir
        self._extra_recipients = extra_recipients or []

    async def _run_session_guarded(self, candidate: MeetingCandidate) -> None:
        async with self._semaphore:
            session = TransientSessionState(
                meeting_id=candidate.meeting_id,
                platform=candidate.platform,
                title=candidate.title,
                join_url=candidate.join_url,
                invitee_emails=list(candidate.invitee_emails),
            )
            async with self._lock:
                self._active_sessions[candidate.meeting_id] = session

            bridge: SessionAudioBridge | None = None
            joiner: BrowserMeetingJoiner | None = None
            stop_event = asyncio.Event()
            listen_task: asyncio.Task[Any] | None = None
            recipients = list(
                dict.fromkeys([*candidate.invitee_emails, *self._extra_recipients])
            )

            try:
                # Phase 2: Isolated PulseAudio devices + Playwright join + active attendees + consent prompt
                bridge = await SessionAudioBridge.create(session.meeting_id)
                logger.info("Running event loop before Playwright: %s", type(bridge).__name__)
                async with async_playwright() as pw:
                    joiner = BrowserMeetingJoiner(playwright=pw, headless=self._headless)
                    await joiner.join(session, bridge)
                    logger.info(
                        "[DIAG-2] Pre-listen bridge check: bridge_id=%s bridge_page_id=%s joiner_page_id=%s closed=%s",
                        id(bridge),
                        id(getattr(bridge, "page", None)) if getattr(bridge, "page", None) is not None else None,
                    )

                    active_participants: list[str] = []
                    if session.platform == "google_meet":
                        active_participants = await self._meet_resolver.get_active_meet_participants(
                            session.join_url
                        )
                    if not active_participants:
                        active_participants = list(session.invitee_emails)

                    announcement = build_consent_announcement(session, active_participants)
                    await self._speaker.speak(bridge, announcement)

                    # Phase 3: Live STT, local doc grounding, action items & 30s Q&A loop
                    grounder = LocalDocumentGrounder(docs_dir=self._docs_dir)
                    intelligence = LiveTranscriptionAndIntelligence(
                        speaker=self._speaker,
                        grounder=grounder,
                        whisper_model_size=self._whisper_model_size,
                        compute_type=self._whisper_compute_type,
                        ollama_model=self._ollama_model,
                        ollama_url=self._ollama_url,
                    )
                    listen_task = asyncio.create_task(
                        intelligence.listen_loop(session, bridge, stop_event)
                    )

                    # Monitor session until stopped/cancelled or browser page closes
                    while not stop_event.is_set():
                        if joiner._page is not None and joiner._page.is_closed():
                            logger.info("Meeting page closed for %s", session.meeting_id)
                            unregister_meet_page(meeting_id=session.meeting_id)
                            break
                        if not session.consent_granted:
                            recent_joined = " ".join(session.recent_transcript[-5:])
                            if CONSENT_DENIED_RE.search(recent_joined):
                                await self._speaker.speak(
                                    bridge,
                                    "Understood. I will not record or take notes and will leave now.",
                                )
                                break
                            if CONSENT_GRANTED_RE.search(recent_joined):
                                session.consent_granted = True
                                await self._speaker.speak(
                                    bridge,
                                    "Thank you. Consent confirmed; I am now taking notes and tracking action items.",
                                )
                        await asyncio.sleep(2.0)

                    stop_event.set()
                    if listen_task is not None and not listen_task.done():
                        listen_task.cancel()
                        await asyncio.gather(listen_task, return_exceptions=True)

                    # Phase 4: Generate recap via Ollama, send Gmail summary, close joiner/bridge & wipe state
                    await self._wrapup_engine.finalize_and_wipe(
                        session=session,
                        bridge=bridge,
                        joiner=joiner,
                        recipients=recipients,
                    )
                    bridge = None
                    joiner = None

            except asyncio.CancelledError:
                logger.info("Session cancelled during shutdown: %s", session.meeting_id)
                stop_event.set()
                if listen_task is not None and not listen_task.done():
                    listen_task.cancel()
                    await asyncio.gather(listen_task, return_exceptions=True)
                await self._wrapup_engine.finalize_and_wipe(
                    session=session,
                    bridge=bridge,
                    joiner=joiner,
                    recipients=recipients,
                )
                raise
            finally:
                if joiner is not None:
                    try:
                        await joiner.close()
                    except Exception as close_err:
                        logger.warning("Ignoring error while closing browser joiner: %s", close_err)
                if bridge is not None:
                    await bridge.cleanup()
                session.wipe_transient_data()
                async with self._lock:
                    self._active_sessions.pop(candidate.meeting_id, None)
                logger.info("Session slot released for %s", session.meeting_id)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = BotConfig.from_env()
    cal_client = CalendarInviteClient(config=config)
    meet_resolver = MeetParticipantResolver(
        credentials_file=config.credentials_file,
        token_file=os.getenv("GOOGLE_MEET_TOKEN", "token_meet.json"),
    )
    speaker = KokoroSpeaker(
        lang_code=os.getenv("KOKORO_LANG_CODE", "a"),
        voice=os.getenv("KOKORO_VOICE", "af_heart"),
    )
    gmail_sender = GmailSummarySender(
        sender_email=os.getenv("GMAIL_SENDER_EMAIL", config.bot_email),
        credentials_file=config.credentials_file,
        token_file=os.getenv("GOOGLE_GMAIL_TOKEN", "token_gmail.json"),
    )
    wrapup_engine = MeetingWrapUpEngine(
        gmail_sender=gmail_sender,
        ollama_model=os.getenv("OLLAMA_MODEL", OLLAMA_MODEL),
        ollama_url=os.getenv("OLLAMA_CHAT_URL", OLLAMA_CHAT_URL),
    )

    extra_raw = os.getenv("EXTRA_SUMMARY_RECIPIENTS", "")
    extra_recipients = [r.strip() for r in extra_raw.split(",") if r.strip()]

    coordinator = EndToEndCoordinator(
        config=config,
        speaker=speaker,
        meet_resolver=meet_resolver,
        wrapup_engine=wrapup_engine,
        headless=_env_bool("PLAYWRIGHT_HEADLESS", True),
        whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "small"),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
        ollama_model=os.getenv("OLLAMA_MODEL", OLLAMA_MODEL),
        ollama_url=os.getenv("OLLAMA_CHAT_URL", OLLAMA_CHAT_URL),
        docs_dir=os.getenv("LOCAL_DOCS_DIR", "./meeting_docs"),
        extra_recipients=extra_recipients,
    )

    stop_event = asyncio.Event()
    poller_task = asyncio.create_task(
        calendar_poll_loop(
            cal_client=cal_client,
            coordinator=coordinator,
            poll_interval_seconds=config.poll_interval_seconds,
            stop_event=stop_event,
        )
    )

    app.state.coordinator = coordinator
    logger.info("Meet Agent end-to-end FastAPI app started (max_sessions=%d)", config.max_concurrent_sessions)
    try:
        yield
    finally:
        stop_event.set()
        poller_task.cancel()
        await asyncio.gather(poller_task, return_exceptions=True)
        await coordinator.shutdown_all()
        logger.info("Meet Agent shut down cleanly with zero stored runtime meeting data")


app = FastAPI(title="Meet Agent", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    coord: EndToEndCoordinator = app.state.coordinator
    return {
        "status": "ok",
        "active_sessions": coord.active_count,
        "max_concurrent_sessions": coord.max_sessions,
    }


@app.get("/sessions")
async def sessions() -> dict[str, Any]:
    coord: EndToEndCoordinator = app.state.coordinator
    return {"sessions": coord.active_summaries()}


@app.post("/sessions/{meeting_id}/stop")
async def stop_session(meeting_id: str) -> dict[str, Any]:
    coord: EndToEndCoordinator = app.state.coordinator
    async with coord._lock:
        target = coord._active_sessions.get(meeting_id)
        task = target.worker_task if target else None
    if not task or task.done():
        raise HTTPException(status_code=404, detail="Active session not found")
    task.cancel()
    return {"stopping": meeting_id}