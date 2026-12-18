from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
import os
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("meet_agent.phase1")

CALENDAR_SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]

MEET_URL_RE = re.compile(r"https://meet\.google\.com/[a-zA-Z0-9\-]+")
ZOOM_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]*zoom\.us/[jw]/\S+")
TEAMS_URL_RE = re.compile(r"https://teams\.(?:microsoft|live)\.com/l/meetup-join/\S+")


@dataclass
class BotConfig:
    bot_email: str
    calendar_ids: list[str]
    max_concurrent_sessions: int = 2
    poll_interval_seconds: int = 60
    join_lookahead_minutes: int = 2
    credentials_file: str = "credentials.json"
    token_file: str = "token_calendar.json"

    @classmethod
    def from_env(cls) -> BotConfig:
        raw_cals = os.getenv("BOT_CALENDAR_IDS", "primary")
        calendar_ids = [c.strip() for c in raw_cals.split(",") if c.strip()]
        return cls(
            bot_email=os.environ["BOT_GOOGLE_EMAIL"].strip().lower(),
            calendar_ids=calendar_ids or ["primary"],
            max_concurrent_sessions=int(os.getenv("MAX_CONCURRENT_SESSIONS", "2")),
            poll_interval_seconds=int(os.getenv("CALENDAR_POLL_SECONDS", "60")),
            join_lookahead_minutes=int(os.getenv("JOIN_LOOKAHEAD_MINUTES", "2")),
            credentials_file=os.getenv("GOOGLE_OAUTH_CREDENTIALS", "credentials.json"),
            token_file=os.getenv("GOOGLE_CALENDAR_TOKEN", "token_calendar.json"),
        )


@dataclass
class ActionItem:
    task: str
    owner: str | None = None
    due_date: str | None = None
    ambiguous: bool = True


@dataclass
class MeetingCandidate:
    meeting_id: str
    calendar_id: str
    title: str
    platform: str
    join_url: str
    start_time: datetime
    end_time: datetime | None
    invitee_emails: list[str]


@dataclass
class TransientSessionState:
    meeting_id: str
    platform: str
    title: str
    join_url: str
    invitee_emails: list[str]
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    consent_granted: bool = False
    rolling_summary: str = ""
    recent_transcript: list[str] = field(default_factory=list)
    local_doc_context: str = ""
    action_items: list[ActionItem] = field(default_factory=list)
    pending_qa_task: asyncio.Task[Any] | None = None
    worker_task: asyncio.Task[Any] | None = None
    is_answering: bool = False

    def wipe_transient_data(self) -> None:
        """Explicitly clear all ephemeral buffers before releasing memory."""
        self.invitee_emails.clear()
        self.rolling_summary = ""
        self.recent_transcript.clear()
        self.local_doc_context = ""
        self.action_items.clear()
        self.pending_qa_task = None
        self.worker_task = None


class CalendarInviteClient:
    """Polls direct bot calendar and shared/user calendars for explicit bot invites."""

    def __init__(self, config: BotConfig) -> None:
        self._config = config
        self._creds: Credentials | None = None

    def _get_service(self):
        if self._creds is None or not self._creds.valid:
            creds = None
            if os.path.exists(self._config.token_file):
                creds = Credentials.from_authorized_user_file(
                    self._config.token_file, CALENDAR_SCOPES
                )
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        self._config.credentials_file, CALENDAR_SCOPES
                    )
                    creds = flow.run_local_server(port=0)
                with open(self._config.token_file, "w", encoding="utf-8") as token_out:
                    token_out.write(creds.to_json())
            self._creds = creds

        return build("calendar", "v3", credentials=self._creds, cache_discovery=False)

    @staticmethod
    def _detect_platform_and_url(event: dict[str, Any]) -> tuple[str, str] | None:
        hangout_link = event.get("hangoutLink")
        if hangout_link and MEET_URL_RE.search(hangout_link):
            return "google_meet", MEET_URL_RE.search(hangout_link).group(0)  # type: ignore[union-attr]

        conference_data = event.get("conferenceData") or {}
        for entry in conference_data.get("entryPoints", []):
            uri = entry.get("uri", "")
            if MEET_URL_RE.search(uri):
                return "google_meet", MEET_URL_RE.search(uri).group(0)  # type: ignore[union-attr]

        haystack = " ".join(
            str(part)
            for part in (
                event.get("location", ""),
                event.get("description", ""),
                hangout_link or "",
            )
        )
        for platform, pattern in (
            ("google_meet", MEET_URL_RE),
            ("zoom", ZOOM_URL_RE),
            ("teams", TEAMS_URL_RE),
        ):
            match = pattern.search(haystack)
            if match:
                return platform, match.group(0)
        return None

    @staticmethod
    def _parse_dt(raw: str | None) -> datetime | None:
        if not raw:
            return None
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))

    def _fetch_due_candidates_sync(self, now: datetime) -> list[MeetingCandidate]:
        service = self._get_service()
        window_end = now + timedelta(minutes=self._config.join_lookahead_minutes)
        # Look slightly back in case a meeting just started within the last poll window
        window_start = now - timedelta(minutes=1)

        candidates: list[MeetingCandidate] = []
        seen_ids: set[str] = set()

        for cal_id in self._config.calendar_ids:
            page_token: str | None = None
            while True:
                resp = (
                    service.events()
                    .list(
                        calendarId=cal_id,
                        timeMin=window_start.isoformat(),
                        timeMax=window_end.isoformat(),
                        singleEvents=True,
                        orderBy="startTime",
                        pageToken=page_token,
                    )
                    .execute()
                )
                for item in resp.get("items", []):
                    if item.get("status") == "cancelled":
                        continue

                    attendees = item.get("attendees") or []
                    invitee_emails = [
                        att.get("email", "").strip().lower()
                        for att in attendees
                        if att.get("email")
                    ]
                    # Explicit invitation gate: bot email must be explicitly listed
                    if self._config.bot_email not in invitee_emails:
                        continue

                    detected = self._detect_platform_and_url(item)
                    if not detected:
                        continue
                    platform, join_url = detected

                    start_dt = self._parse_dt((item.get("start") or {}).get("dateTime"))
                    if not start_dt:
                        continue  # Skip all-day events without dateTime
                    end_dt = self._parse_dt((item.get("end") or {}).get("dateTime"))

                    unique_key = f"{item.get('iCalUID') or item.get('id')}:{start_dt.isoformat()}"
                    if unique_key in seen_ids:
                        continue
                    seen_ids.add(unique_key)

                    candidates.append(
                        MeetingCandidate(
                            meeting_id=unique_key,
                            calendar_id=cal_id,
                            title=(item.get("summary") or "Untitled Meeting").strip(),
                            platform=platform,
                            join_url=join_url,
                            start_time=start_dt,
                            end_time=end_dt,
                            invitee_emails=invitee_emails,
                        )
                    )

                page_token = resp.get("nextPageToken")
                if not page_token:
                    break

        return candidates

    async def poll_due_meetings(self) -> list[MeetingCandidate]:
        now = datetime.now(timezone.utc)
        return await asyncio.to_thread(self._fetch_due_candidates_sync, now)


class SessionCoordinator:
    """Enforces 16 GB RAM session cap, transient lifecycle, and zero-storage cleanup."""

    def __init__(self, max_sessions: int) -> None:
        self._max_sessions = max_sessions
        self._semaphore = asyncio.Semaphore(max_sessions)
        self._active_sessions: dict[str, TransientSessionState] = {}
        self._seen_meetings: set[str] = set()
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        return len(self._active_sessions)

    @property
    def max_sessions(self) -> int:
        return self._max_sessions

    def active_summaries(self) -> list[dict[str, Any]]:
        return [
            {
                "meeting_id": s.meeting_id,
                "platform": s.platform,
                "title": s.title,
                "started_at": s.started_at.isoformat(),
                "consent_granted": s.consent_granted,
            }
            for s in self._active_sessions.values()
        ]

    async def try_schedule_meeting(self, candidate: MeetingCandidate) -> bool:
        async with self._lock:
            if candidate.meeting_id in self._active_sessions or candidate.meeting_id in self._seen_meetings:
                return False
            if self._semaphore.locked():
                logger.warning(
                    "Session cap (%d) reached on 16GB RAM host; skipping overlapping meeting '%s' (%s)",
                    self._max_sessions,
                    candidate.title,
                    candidate.meeting_id,
                )
                return False
            self._seen_meetings.add(candidate.meeting_id)

        task = asyncio.create_task(self._run_session_guarded(candidate))
        async with self._lock:
            if candidate.meeting_id in self._active_sessions:
                self._active_sessions[candidate.meeting_id].worker_task = task
        return True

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

            logger.info(
                "Starting transient session [%s] on %s (%d/%d slots used)",
                session.title,
                session.platform,
                self.active_count,
                self._max_sessions,
            )
            try:
                await self._execute_meeting_phases_placeholder(session)
            except asyncio.CancelledError:
                logger.info("Session cancelled during shutdown: %s", session.meeting_id)
                raise
            finally:
                if session.pending_qa_task and not session.pending_qa_task.done():
                    session.pending_qa_task.cancel()
                    await asyncio.gather(session.pending_qa_task, return_exceptions=True)

                session.wipe_transient_data()
                async with self._lock:
                    self._active_sessions.pop(candidate.meeting_id, None)
                logger.info("Wiped transient state and freed slot for %s", candidate.meeting_id)

    async def _execute_meeting_phases_placeholder(self, session: TransientSessionState) -> None:
        """Hook replaced in Phases 2-4: join -> greet/consent -> STT/notes/30s Q&A -> email."""
        await asyncio.sleep(5)

    async def shutdown_all(self) -> None:
        async with self._lock:
            tasks = [
                s.worker_task
                for s in self._active_sessions.values()
                if s.worker_task is not None and not s.worker_task.done()
            ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def calendar_poll_loop(
    cal_client: CalendarInviteClient,
    coordinator: SessionCoordinator,
    poll_interval_seconds: int,
    stop_event: asyncio.Event,
) -> None:
    while not stop_event.is_set():
        try:
            candidates = await cal_client.poll_due_meetings()
            for candidate in candidates:
                await coordinator.try_schedule_meeting(candidate)
        except Exception:
            logger.exception("Error while polling calendars for explicit bot invites")

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_seconds)
        except TimeoutError:
            continue


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = BotConfig.from_env()
    cal_client = CalendarInviteClient(config=config)
    coordinator = SessionCoordinator(max_sessions=config.max_concurrent_sessions)
    stop_event = asyncio.Event()

    poller_task = asyncio.create_task(
        calendar_poll_loop(
            cal_client=cal_client,
            coordinator=coordinator,
            poll_interval_seconds=config.poll_interval_seconds,
            stop_event=stop_event,
        )
    )

    app.state.config = config
    app.state.coordinator = coordinator
    logger.info(
        "Phase 1 Meet Agent started for bot=%s calendars=%s max_sessions=%d",
        config.bot_email,
        config.calendar_ids,
        config.max_concurrent_sessions,
    )
    try:
        yield
    finally:
        stop_event.set()
        poller_task.cancel()
        await asyncio.gather(poller_task, return_exceptions=True)
        await coordinator.shutdown_all()
        logger.info("Phase 1 Meet Agent shut down cleanly with zero stored session data")


app = FastAPI(title="Meet Agent - Phase 1", lifespan=lifespan)


class ManualJoinRequest(BaseModel):
    meeting_id: str
    title: str
    platform: str
    join_url: str
    invitee_emails: list[str] = []


@app.get("/health")
async def health() -> dict[str, Any]:
    coord: SessionCoordinator = app.state.coordinator
    return {
        "status": "ok",
        "active_sessions": coord.active_count,
        "max_concurrent_sessions": coord.max_sessions,
    }


@app.get("/sessions")
async def list_sessions() -> dict[str, Any]:
    coord: SessionCoordinator = app.state.coordinator
    return {"sessions": coord.active_summaries()}


@app.post("/sessions/manual-join")
async def manual_join(payload: ManualJoinRequest) -> dict[str, Any]:
    if payload.platform not in {"google_meet", "zoom", "teams"}:
        raise HTTPException(status_code=400, detail="Unsupported platform")
    coord: SessionCoordinator = app.state.coordinator
    now = datetime.now(timezone.utc)
    candidate = MeetingCandidate(
        meeting_id=payload.meeting_id,
        calendar_id="manual",
        title=payload.title,
        platform=payload.platform,
        join_url=payload.join_url,
        start_time=now,
        end_time=None,
        invitee_emails=[e.strip().lower() for e in payload.invitee_emails],
    )
    started = await coord.try_schedule_meeting(candidate)
    return {"accepted": started, "active_sessions": coord.active_count}