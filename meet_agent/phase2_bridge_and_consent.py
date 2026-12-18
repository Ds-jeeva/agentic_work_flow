from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import os
import re
import subprocess
import numpy as np
import sounddevice as sd
from typing import Any
import sys
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
import httpx
from kokoro import KPipeline
import numpy as np
from playwright.async_api import BrowserContext, Page, Playwright, async_playwright
from pathlib import Path
from phase1_coordinator import TransientSessionState
from dataclasses import dataclass, field
logger = logging.getLogger("meet_agent.phase2")
_ACTIVE_MEET_PAGES: dict[str, Any] = {}
_LATEST_MEET_PAGE_KEY = "__latest__"
MEET_SCOPES = ["https://www.googleapis.com/auth/meetings.space.readonly"]
MEET_CODE_RE = re.compile(r"https://meet\.google\.com/([a-zA-Z0-9\-]+)")
KOKORO_SAMPLE_RATE = 24000
MEET_BOT_NAME = os.getenv("MEET_BOT_NAME", "Meet Agent").strip() or "Meet Agent"
CHAT_OPEN_SELECTORS = [
    'button[aria-label="Chat with everyone"]',
    'button[jsname="A5il2e"][aria-controls="ME4pNd"]',
    'button[aria-label*="Chat with everyone" i]',
    '#DARUcf-a9D5U > div > div > div > div.TQ3aBb > div > div:nth-child(1) > div:nth-child(7) > div > div > div.jsNRx > nav > div > div:nth-child(1) > div > div',
]

CHAT_TEXTAREA_SELECTORS = [
    'textarea[aria-label="Send a message"]',
    'textarea[placeholder="Send a message"]',
    'textarea#bfTqV',
    'textarea[jsname="YPqjbf"]',
]

CHAT_SEND_BUTTON_SELECTORS = [
    '#ME4pNd button[aria-label="Send a message"]',
    '#ME4pNd button[jsname="SoqoBf"]',
    'button[aria-label="Send a message"][jsname="SoqoBf"]',
    '#ME4pNd > div.fJsklc.Didmac.ZmuLbd.nulMpf.zvkz0.moNxA.Btjlzb > aside > div:nth-child(3) > div > div.hWX4r > div > div:nth-child(2) > div > div.mcadHd > span > button',
]


def register_meet_page(meeting_id: str = "", page: Any = None, bridge: Any = None) -> None:
    """Store the active Playwright Page so send_chat_message can find it even without meeting_id."""
    if page is not None:
        _ACTIVE_MEET_PAGES[_LATEST_MEET_PAGE_KEY] = page
        if meeting_id:
            _ACTIVE_MEET_PAGES[meeting_id] = page
        if bridge is not None:
            bridge.page = page
            bridge_meeting_id = getattr(bridge, "meeting_id", None)
            if bridge_meeting_id:
                _ACTIVE_MEET_PAGES[bridge_meeting_id] = page

    logger.info(
        "[PAGE-REG] Registered page: meeting_id=%r bridge_id=%s page_id=%s closed=%s",
        meeting_id or getattr(bridge, "meeting_id", None),
        id(bridge) if bridge is not None else None,
        id(page) if page is not None else None,
        page.is_closed() if page is not None else True,
    )

def unregister_meet_page(meeting_id: str = "") -> None:
    if meeting_id:
        _ACTIVE_MEET_PAGES.pop(meeting_id, None)
    _ACTIVE_MEET_PAGES.pop(_LATEST_MEET_PAGE_KEY, None)


async def _find_first_locator(page: Any, selectors: list[str], timeout_ms: int = 1500) -> Any | None:
    """Return the first matching locator on the page, or None if not found."""
    for selector in selectors:
        loc = page.locator(selector).first
        try:
            if await loc.count() > 0:
                return loc
        except Exception:
            continue

    # Fallback check with a short wait on the primary selector
    primary = page.locator(selectors[0]).first
    try:
        await primary.wait_for(state="attached", timeout=timeout_ms)
        return primary
    except Exception:
        return None

async def _fill_guest_name_if_prompted(page: Any, bot_name: str = MEET_BOT_NAME) -> bool:
    """Fill Google Meet's pre-join 'Your name' input when joining as an unauthenticated guest."""
    name_input = page.locator(
        'input[aria-label*="Your name" i], '
        'input[placeholder*="Your name" i], '
        'input[type="text"][aria-label*="name" i]'
    ).first

    try:
        if await name_input.count() == 0:
            return False
        await name_input.wait_for(state="visible", timeout=3000)
        await name_input.click()
        await name_input.fill(bot_name)
        logger.info("Filled Google Meet guest display name: %r", bot_name)
        return True
    except Exception as ex:
        logger.debug("Guest display name input not present or skipped: %s", ex)
        return False


@dataclass
class SessionAudioBridge:
    """Isolated per-session PulseAudio sink (meeting audio) and source (bot mic)."""

    session_slug: str
    sink_name: str
    source_name: str
    module_ids: list[str]
    page: Any = None

    @property
    def chat_lock(self) -> asyncio.Lock:
        lock = getattr(self, "_chat_lock_instance", None)
        if lock is None:
            lock = asyncio.Lock()
            self._chat_lock_instance = lock
        return lock

    @classmethod
    async def create(cls, meeting_id: str) -> SessionAudioBridge:
        slug = re.sub(r"[^a-zA-Z0-9_]", "_", meeting_id)[-24:]
        sink_name = f"meet_agent_sink_{slug}"
        source_name = f"meet_agent_mic_{slug}"
        module_ids: list[str] = []

        if sys.platform == "win32":
            logger.warning(
                "PulseAudio (pactl) is unavailable on Windows; using Windows audio bridge fallback for meeting %s",
                meeting_id,
            )
            bridge = cls(
                session_slug=meeting_id,
                sink_name=f"win_sink_{meeting_id}",
                source_name=f"win_source_{meeting_id}",
                module_ids=[],
            )
            bridge.is_windows_fallback = True
            return bridge
        # 1. Null sink captures incoming meeting audio (read via `<sink_name>.monitor`)
        sink_mod = await cls._pactl(
            "load-module",
            "module-null-sink",
            f"sink_name={sink_name}",
            f"sink_properties=device.description={sink_name}",
        )
        module_ids.append(sink_mod)

        # 2. Virtual source receives bot TTS audio via `paplay --device=<sink_name>` or virtual source
        # Using a null-sink + remap-source or virtual-source lets Playwright capture `<source_name>`
        # while we play PCM/WAV audio directly into `<sink_name>` or a pipe/virtual source.
        source_mod = await cls._pactl(
            "load-module",
            "module-virtual-source",
            f"source_name={source_name}",
            f"master={sink_name}.monitor",
            f"source_properties=device.description={source_name}",
        )
        module_ids.append(source_mod)

        logger.info(
            "Created isolated PulseAudio devices sink=%s source=%s",
            sink_name,
            source_name,
        )
        return cls(
            session_slug=slug,
            sink_name=sink_name,
            source_name=source_name,
            module_ids=module_ids,
        )

    @property
    def monitor_source(self) -> str:
        """Audio source for Phase 3 STT to capture remote meeting participants."""
        return f"{self.sink_name}.monitor"

    def attach_page(self, page: Any) -> None:
        """Bind the active Playwright Page so Phase 3 can post to Google Meet chat."""
        self.page = page
        logger.info(
            "Attached Playwright page to audio bridge: meeting=%s closed=%s",
            self.meeting_id,
            page.is_closed() if page is not None else True,
        )

    async def _ensure_chat_open(self, page: Any) -> Any | None:
        """Ensure the Google Meet chat panel is open and return the message textarea."""
        textarea = await _find_first_locator(page, CHAT_TEXTAREA_SELECTORS, timeout_ms=1000)
        if textarea is not None:
            try:
                if await textarea.is_visible():
                    return textarea
            except Exception:
                pass

        open_btn = await _find_first_locator(page, CHAT_OPEN_SELECTORS, timeout_ms=2000)
        if open_btn is not None:
            try:
                expanded = await open_btn.get_attribute("aria-expanded")
                if expanded != "true":
                    await open_btn.click(timeout=4000)
                    await page.wait_for_timeout(500)
            except Exception as ex:
                logger.warning("Clicked/checked chat open button with warning: %s", ex)

        textarea = await _find_first_locator(page, CHAT_TEXTAREA_SELECTORS, timeout_ms=4000)
        if textarea is not None:
            await textarea.wait_for(state="visible", timeout=4000)
            return textarea
        return None

    async def send_chat_message(self, text: str) -> bool:
        """Open chat if needed, fill the message textarea, and click the Send button."""
        message = (text or "").strip()
        if not message:
            return False

        page = getattr(self, "page", None)
        if page is None:
            meeting_key = getattr(self, "meeting_id", None)
            if meeting_key:
                page = _ACTIVE_MEET_PAGES.get(meeting_key)
                if page is not None:
                    self.page = page

        logger.info(
            "[DIAG-3B] send_chat_message called: bridge_id=%s meeting_id=%s page_id=%s closed=%s",
            id(self),
            getattr(self, "meeting_id", None),
            id(page) if page is not None else None,
            page.is_closed() if page is not None else True,
        )

        if page is None:
            logger.warning(
                "Cannot post to Meet chat: no Playwright page on bridge_id=%s or meeting_id=%r",
                id(self),
                getattr(self, "meeting_id", None),
            )
            return False
        if page.is_closed():
            logger.warning("Cannot post to Meet chat: Playwright page is closed")
            return False

        async with self._chat_lock:
            try:
                textarea = await self._ensure_chat_open(page)
                if textarea is None:
                    logger.warning("Could not locate visible Meet chat textarea for meeting=%s", self.meeting_id)
                    return False

                await textarea.click(timeout=3000)
                await textarea.fill(message)
                await page.wait_for_timeout(200)

                send_btn = await _find_first_locator(page, CHAT_SEND_BUTTON_SELECTORS, timeout_ms=3000)
                if send_btn is not None:
                    # Wait briefly for Meet to enable the send button once text is non-empty
                    for _ in range(15):
                        if await send_btn.is_enabled():
                            break
                        await page.wait_for_timeout(100)

                    if await send_btn.is_enabled():
                        await send_btn.click(timeout=3000)
                    else:
                        await textarea.press("Enter")
                else:
                    await textarea.press("Enter")

                logger.info(
                    "Posted reply to Google Meet chat: meeting=%s chars=%d",
                    self.meeting_id,
                    len(message),
                )
                return True
            except Exception as ex:
                logger.warning(
                    "Failed to post reply to Google Meet chat for meeting=%s: %s",
                    self.meeting_id,
                    ex,
                )
                return False

    @staticmethod
    async def _pactl(*args: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            "pactl",
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"pactl {' '.join(args)} failed: {stderr.decode().strip()}")
        return stdout.decode().strip()

    def _play_blocking(self, samples: np.ndarray, sample_rate: int) -> None:
        mono = samples.reshape(-1, 1)
        with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
            stream.write(mono)

    async def play_pcm_f32(self, audio: np.ndarray, sample_rate: int = KOKORO_SAMPLE_RATE) -> None:
        if isinstance(audio, bytes):
            samples = np.frombuffer(audio, dtype=np.float32)
        else:
            samples = np.asarray(audio, dtype=np.float32)

        if samples.size == 0:
            return

        if self.is_windows_fallback:
            logger.info(
                "Playing Windows TTS audio via sounddevice: meeting=%s rate=%d ",
                self.session_slug,
                sample_rate,
                
            )
            await asyncio.to_thread(self._play_blocking, samples, sample_rate)
            return
        else:
            """Stream float32 mono audio into the session virtual device via parecord/pacat."""
            pcm_int16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            proc = await asyncio.create_subprocess_exec(
                "pacat",
                "--playback",
                f"--device={self.sink_name}",
                "--format=s16le",
                f"--rate={sample_rate}",
                "--channels=1",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate(input=pcm_int16)
            if proc.returncode != 0:
                raise RuntimeError(f"pacat playback failed: {stderr.decode().strip()}")

    async def cleanup(self) -> None:
        """Unload per-session PulseAudio modules so zero audio devices leak."""
        for mod_id in reversed(self.module_ids):
            if not mod_id:
                continue
            proc = await asyncio.create_subprocess_exec(
                "pactl",
                "unload-module",
                mod_id,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.communicate()
        self.module_ids.clear()
        logger.info("Removed PulseAudio devices for session=%s", self.session_slug)


    page: Any = None
    _chat_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # async def send_chat_message(self, text: str) -> bool:
    #     """Type and send a message in the active Google Meet in-call chat."""
    #     message = (text or "").strip()
    #     if not message:
    #         return False

    #     page = getattr(self, "page", None)
    #     if page is None or page.is_closed():
    #         logger.warning("Cannot post to Meet chat: Playwright page unavailable or closed")
    #         return False

    #     async with self._chat_lock:
    #         try:
    #             # 1. Locate the chat input box; open the Chat drawer if it isn't visible yet
    #             chat_input = page.locator(
    #                 'textarea[aria-label*="Send a message" i], '
    #                 'textarea[placeholder*="Send a message" i], '
    #                 'div[role="textbox"][aria-label*="Send a message" i]'
    #             ).first

    #             if await chat_input.count() == 0 or not await chat_input.is_visible():
    #                 chat_btn = page.locator(
    #                     'button[aria-label*="Chat with everyone" i], '
    #                     'button[aria-label*="In-call messages" i], '
    #                     'button:has-text("chat")'
    #                 ).first
    #                 if await chat_btn.count() > 0:
    #                     await chat_btn.click(timeout=3000)
    #                     await page.wait_for_timeout(400)

    #             await chat_input.wait_for(state="visible", timeout=3000)
    #             await chat_input.fill(message)
    #             await chat_input.press("Enter")
    #             logger.info("Posted reply to Google Meet chat: chars=%d", len(message))
    #             return True
    #         except Exception as ex:
    #             logger.warning("Failed to post reply to Google Meet chat: %s", ex)
    #             return False


class GoogleMeetBrowserJoiner:
    """Keeps the Playwright browser/page alive for the full meeting lifecycle."""

    def __init__(self, bot_name: str = MEET_BOT_NAME) -> None:
        self.bot_name = bot_name
        self._playwright = None
        self._browser = None
        self._context = None
        self.page: Any = None

    async def join(self, meet_url: str, bridge: SessionAudioBridge | None = None) -> Any:
        self._playwright = await async_playwright().start()

        user_data_dir = os.getenv("MEET_PLAYWRIGHT_PROFILE_DIR", "").strip()
        headless = os.getenv("MEET_HEADLESS", "false").lower() == "true"
        launch_args = [
            "--use-fake-ui-for-media-stream",
            "--disable-blink-features=AutomationControlled",
        ]

        if user_data_dir:
            self._context = await self._playwright.chromium.launch_persistent_context(
                user_data_dir=user_data_dir,
                headless=headless,
                permissions=["microphone", "camera"],
                args=launch_args,
            )
            self.page = (
                self._context.pages[0]
                if self._context.pages
                else await self._context.new_page()
            )
        else:
            self._browser = await self._playwright.chromium.launch(
                headless=headless,
                args=launch_args,
            )
            self._context = await self._browser.new_context(
                permissions=["microphone", "camera"],
            )
            self.page = await self._context.new_page()

        if bridge is not None:
            bridge.attach_page(self.page)
            logger.info(
                "[DIAG-1] Joiner attached page: bridge_id=%s page_id=%s closed=%s",
                id(bridge),
                id(self.page) if self.page is not None else None,
                self.page.is_closed() if self.page is not None else True,
            )

        await self.page.goto(meet_url, wait_until="domcontentloaded", timeout=30000)
        await self.page.wait_for_timeout(2000)

        got_it = self.page.locator(
            'button:has-text("Got it"), button:has-text("Continue without microphone")'
        ).first
        if await got_it.count() > 0 and await got_it.is_visible():
            await got_it.click()

        await _fill_guest_name_if_prompted(self.page, self.bot_name)

        in_call_marker = self.page.locator(
            'button[aria-label*="Leave call" i], button:has-text("call_end")'
        ).first
        if await in_call_marker.count() == 0:
            join_btn = self.page.locator(
                'button:has-text("Ask to join"), button:has-text("Join now")'
            ).first
            try:
                await join_btn.wait_for(state="visible", timeout=15000)
                await join_btn.click()
                logger.info("Clicked Meet join button as %r for url=%s", self.bot_name, meet_url)
            except Exception as ex:
                logger.warning("Meet join button click skipped/timed out for url=%s: %s", meet_url, ex)

        return self.page

    async def close(self) -> None:
        """Close Playwright page, context, browser, and driver during Phase 4 teardown."""
        if self.page is not None and not self.page.is_closed():
            try:
                await self.page.close()
            except Exception:
                pass
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:
                pass
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
        self.page = None
        logger.info("Closed Playwright browser resources cleanly")

class KokoroSpeaker:
    """Synthesizes speech locally using Kokoro KPipeline and routes to the session mic."""

    def __init__(self, lang_code: str = "a", voice: str = "af_heart") -> None:
        self._pipeline = KPipeline(lang_code=lang_code)
        self._voice = voice
        self._lock = asyncio.Lock()

    def _generate_chunks_sync(self, text: str) -> list[np.ndarray]:
        chunks: list[np.ndarray] = []
        for _, _, audio in self._pipeline(text, voice=self._voice):
            if audio is not None and len(audio) > 0:
                arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
                chunks.append(arr.astype(np.float32, copy=False))
        return chunks

    async def speak(self, bridge: SessionAudioBridge, text: str) -> None:
        if not text.strip():
            return
        async with self._lock:
            chunks = await asyncio.to_thread(self._generate_chunks_sync, text)
            for chunk in chunks:
                await bridge.play_pcm_f32(chunk, sample_rate=KOKORO_SAMPLE_RATE)


class MeetParticipantResolver:
    """Queries Google Meet REST API v2 for active participants where latestEndTime is null."""

    def __init__(
        self,
        credentials_file: str = "credentials.json",
        token_file: str = "token_meet.json",
    ) -> None:
        self._credentials_file = credentials_file
        self._token_file = token_file
        self._creds: Credentials | None = None

    def _get_token_sync(self) -> str:
        if self._creds is None or not self._creds.valid:
            creds = None
            if os.path.exists(self._token_file):
                creds = Credentials.from_authorized_user_file(self._token_file, MEET_SCOPES)
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        self._credentials_file, MEET_SCOPES
                    )
                    creds = flow.run_local_server(port=0)
                with open(self._token_file, "w", encoding="utf-8") as token_out:
                    token_out.write(creds.to_json())
            self._creds = creds
        assert self._creds.token is not None
        return self._creds.token

    async def get_active_meet_participants(self, meet_url: str) -> list[str]:
        match = MEET_CODE_RE.search(meet_url)
        if not match:
            return []
        meeting_code = match.group(1)
        token = await asyncio.to_thread(self._get_token_sync)
        headers = {"Authorization": f"Bearer {token}"}

        names: list[str] = []
        async with httpx.AsyncClient(timeout=15.0) as client:
            # Find matching conference record for the meeting code
            records_resp = await client.get(
                "https://meet.googleapis.com/v2/conferenceRecords",
                headers=headers,
                params={"pageSize": 20},
            )
            if records_resp.status_code != 200:
                logger.warning(
                    "Meet API conferenceRecords lookup returned %s; falling back to invitees",
                    records_resp.status_code,
                )
                return []

            target_record_name: str | None = None
            for rec in records_resp.json().get("conferenceRecords", []):
                space_name = rec.get("space", "")
                if not space_name:
                    continue
                space_resp = await client.get(
                    f"https://meet.googleapis.com/v2/{space_name}",
                    headers=headers,
                )
                if space_resp.status_code == 200:
                    if space_resp.json().get("meetingCode") == meeting_code:
                        target_record_name = rec.get("name")
                        break

            if not target_record_name:
                return []

            page_token: str | None = None
            while True:
                params: dict[str, Any] = {
                    "pageSize": 100,
                    "filter": "latestEndTime IS NULL",  # Active participants only
                }
                if page_token:
                    params["pageToken"] = page_token

                p_resp = await client.get(
                    f"https://meet.googleapis.com/v2/{target_record_name}/participants",
                    headers=headers,
                    params=params,
                )
                if p_resp.status_code != 200:
                    break

                data = p_resp.json()
                for p in data.get("participants", []):
                    if p.get("latestEndTime") is not None:
                        continue
                    display = (
                        (p.get("signedinUser") or {}).get("displayName")
                        or (p.get("anonymousUser") or {}).get("displayName")
                        or (p.get("phoneUser") or {}).get("displayName")
                    )
                    if display and display not in names:
                        names.append(display)

                page_token = data.get("nextPageToken")
                if not page_token:
                    break

        return names


# class BrowserMeetingJoiner:
#     """Joins Google Meet, Zoom, or Microsoft Teams via Playwright with isolated audio."""

#     def __init__(self, playwright: Playwright, headless: bool = True) -> None:
#         self._playwright = playwright
#         self._headless = headless
#         self._context: BrowserContext | None = None
#         self._page: Page | None = None

#     async def join(self, session: TransientSessionState, bridge: SessionAudioBridge) -> Page:
#         env = os.environ.copy()
#         env["PULSE_SINK"] = bridge.sink_name
#         env["PULSE_SOURCE"] = bridge.source_name

#         # Launch persistent/isolated context per session with fake/Pulse media flags
#         self._context = await self._playwright.chromium.launch_persistent_context(
#             user_data_dir="",  # Ephemeral in-memory/temp profile; closed and discarded at end
#             headless=self._headless,
#             env=env,
#             args=[
#                 "--use-gl=angle",
#                 "--use-angle=swiftshader-webgl",
#                 "--enable-webgl",
#                 "--autoplay-policy=no-user-gesture-required",
#                 "--disable-dev-shm-usage",
#                 "--use-fake-ui-for-media-stream",
#                 "--use-fake-device-for-media-stream",
#                 "--disable-blink-features=AutomationControlled",
#             ],
#             permissions=["microphone", "camera"],
#         )
#         self._page = self._context.pages[0] if self._context.pages else await self._context.new_page()
#         await self._page.goto(session.join_url, wait_until="domcontentloaded", timeout=45000)

#         if session.platform == "google_meet":
#             await self._join_google_meet(self._page)
#         elif session.platform == "zoom":
#             await self._join_zoom(self._page)
#         elif session.platform == "teams":
#             await self._join_teams(self._page)
#         else:
#             raise ValueError(f"Unsupported platform: {session.platform}")

#         return self._page

#     async def _click_first_matching(self, page: Page, labels: list[str], timeout_ms: int = 8000) -> bool:
#         for label in labels:
#             btn = page.get_by_role("button", name=re.compile(label, re.I))
#             try:
#                 if await btn.count() > 0 and await btn.first.is_visible():
#                     await btn.first.click(timeout=timeout_ms)
#                     return True
#             except Exception:
#                 continue
#         return False

#     async def _join_google_meet(self, page: Page) -> None:
#         await asyncio.sleep(2)
#         await self._click_first_matching(page, [r"turn off microphone", r"mute microphone"])
#         await self._click_first_matching(page, [r"turn off camera", r"disable camera"])
#         await self._click_first_matching(page, [r"ask to join", r"join now"])

#     async def _join_zoom(self, page: Page) -> None:
#         await asyncio.sleep(2)
#         # Prefer joining from browser if web client prompt appears
#         link = page.get_by_role("link", name=re.compile(r"launch meeting|join from your browser", re.I))
#         if await link.count() > 0:
#             try:
#                 await link.first.click(timeout=5000)
#             except Exception:
#                 pass
#         await self._click_first_matching(page, [r"join", r"join audio by computer"])

#     async def _join_teams(self, page: Page) -> None:
#         await asyncio.sleep(2)
#         await self._click_first_matching(page, [r"continue on this browser", r"join on the web"])
#         await self._click_first_matching(page, [r"mic off", r"mute"])
#         await self._click_first_matching(page, [r"camera off"])
#         await self._click_first_matching(page, [r"join now"])

#     async def close(self) -> None:
#         if self._context is not None:
#             await self._context.close()
#             self._context = None
#             self._page = None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}

def _resolve_profile_dir() -> str:
    default_dir = Path(__file__).resolve().parent.parent / ".playwright_meet_profile1"
    raw = os.getenv("MEET_BROWSER_PROFILE_DIR", "").strip()
    profile_path = Path(raw) if raw else default_dir
    if not profile_path.is_absolute():
        profile_path = (Path(__file__).resolve().parent.parent / profile_path).resolve()
    profile_path.mkdir(parents=True, exist_ok=True)
    return str(profile_path)

class BrowserMeetingJoiner:
    """Joins Google Meet, Zoom, or Microsoft Teams automatically via Playwright."""

    def __init__(
        self,
        playwright: Playwright,
        headless: bool = True,
        display_name: str = "Meet Agent",
        profile_dir: str | None = None,
    ) -> None:
        self._playwright = playwright
        self._headless = headless
        self._display_name = display_name
        self._profile_dir = profile_dir or _resolve_profile_dir()
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self.in_meeting: bool = False

    async def _fill_name_if_present(self, page: Page) -> None:
        locators = [
            page.get_by_label(re.compile(r"your name|name", re.I)),
            page.locator(
                "input[placeholder*='name' i], input[aria-label*='name' i], input[type='text']"
            ),
        ]
        for loc in locators:
            try:
                count = await loc.count()
                for idx in range(min(count, 4)):
                    el = loc.nth(idx)
                    if await el.is_visible() and await el.is_enabled():
                        current = (await el.input_value()).strip()
                        if current != self._display_name:
                            await el.click()
                            await el.fill(self._display_name)
                        return
            except Exception as ex:
                print("Failed to fill name", ex)
                continue

    async def _click_matching_now(self, page: Page, patterns: list[str]) -> bool:
        for pat in patterns:
            candidates = [
                page.get_by_role("button", name=re.compile(pat, re.I)),
                page.locator(
                    f"button[aria-label*='{pat}' i], [role='button'][aria-label*='{pat}' i]"
                ),
            ]
            for loc in candidates:
                try:
                    count = await loc.count()
                    for idx in range(min(count, 5)):
                        el = loc.nth(idx)
                        if await el.is_visible() and await el.is_enabled():
                            await el.click(timeout=4000)
                            return True
                except Exception as ex:
                    print("Failed to click matching now", ex)
                    continue
        return False

    async def join(self, session: TransientSessionState, bridge: SessionAudioBridge) -> bool:
        self.in_meeting = False
        env = os.environ.copy()
        env["PULSE_SINK"] = bridge.sink_name
        env["PULSE_SOURCE"] = bridge.source_name
        self.session = session
        self.bridge = bridge

        args = [
            "--autoplay-policy=no-user-gesture-required",
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            "--disable-blink-features=AutomationControlled",
        ]
        if self._headless:
            args.append("--headless=new")

        self._context = await self._playwright.chromium.launch_persistent_context(
            user_data_dir=self._profile_dir,
            headless=self._headless,
            env=env,
            args=args,
            permissions=["microphone", "camera"],
        )
        self._page = (
            self._context.pages[0]
            if self._context.pages
            else await self._context.new_page()
        )
        self._page.set_default_timeout(15000)

        await self._page.goto(session.join_url, wait_until="domcontentloaded", timeout=45000)

        if session.platform == "google_meet":
            self.in_meeting = await self._join_google_meet(self._page)
        elif session.platform == "zoom":
            self.in_meeting = await self._join_zoom(self._page)
        elif session.platform == "teams":
            self.in_meeting = await self._join_teams(self._page)
        else:
            raise ValueError(f"Unsupported platform: {session.platform}")

        return self.in_meeting

    async def _wait_until_in_meeting(self, page: Page, timeout_seconds: float = 90.0) -> bool:
        # Look for clear in-call controls (leave/hangup button or in-meeting mic/chat/people bar)
        in_call_locators = [
            page.get_by_role("button", name=re.compile(r"leave call|leave meeting|hang up", re.I)),
            page.locator(
                "button[aria-label*='leave call' i], button[aria-label*='hang up' i], "
                "[data-is-muted], [aria-label*='chat with everyone' i], [aria-label*='show everyone' i]"
            ),
        ]
        elapsed = 0.0
        while elapsed < timeout_seconds:
            for loc in in_call_locators:
                try:
                    if await loc.count() > 0 and await loc.first.is_visible():
                        logger.info("Confirmed bot is inside meeting window: url=%s", page.url)
                        register_meet_page(self.session.meeting_id,page, self.bridge)
                        return True
                except Exception:
                    continue
            await asyncio.sleep(1.0)
            elapsed += 1.0

        logger.warning("Timed out waiting for bot to enter meeting window: url=%s", page.url)
        return False

    # async def _join_google_meet(self, page: Page) -> bool:
    #     clicked_join = False
    #     for _ in range(25):
    #         await self._click_matching_now(page, [r"turn off microphone", r"mute microphone"])
    #         await self._click_matching_now(page, [r"turn off camera", r"disable camera"])
    #         await self._fill_name_if_present(page)
    #         if await self._click_matching_now(page, [r"ask to join", r"join now"]):
    #             clicked_join = True
    #             break
    #         await asyncio.sleep(1.0)

    #     if not clicked_join:
    #         logger.warning("Google Meet join/ask-to-join button not clicked within timeout")
    #         return False

    #     logger.info("Join request sent; waiting until admitted into meeting window before greeting")
    #     return await self._wait_until_in_meeting(page, timeout_seconds=90.0)


    async def _click_by_accessible_label(self, page: Page, label_pattern: str) -> bool:
        regex = re.compile(label_pattern, re.I)
        candidates = [
            page.get_by_role("button", name=regex),
            page.get_by_role("link", name=regex),
            page.locator("button:visible, [role='button']:visible").filter(has_text=regex),
        ]
        for loc in candidates:
            try:
                count = await loc.count()
                for idx in range(min(count, 5)):
                    el = loc.nth(idx)
                    if await el.is_visible() and await el.is_enabled():
                        await el.click(timeout=4000)
                        return True
            except Exception as ex:
                logger.debug("Click attempt skipped for label %r: %s", label_pattern, ex)
                continue
        return False

    async def _fill_name_by_label(self, page: Page) -> bool:
        regex = re.compile(r"your name|enter your name|name", re.I)
        candidates = [
            page.get_by_label(regex),
            page.get_by_placeholder(regex),
            page.locator("input[type='text']:visible").first,
        ]
        for loc in candidates:
            try:
                count = await loc.count()
                for idx in range(min(count, 4)):
                    el = loc.nth(idx)
                    if await el.is_visible() and await el.is_enabled():
                        current = (await el.input_value()).strip()
                        if current != self._display_name:
                            await el.click(timeout=4000)
                            await el.fill("")
                            await el.fill(self._display_name)
                        return True
            except Exception as ex:
                logger.debug("Name fill attempt skipped: %s", ex)
                continue
        return False

    async def _join_google_meet(self, page: Page) -> bool:
        use_guest = _env_bool("MEET_USE_GUEST", True)
        clicked_join = False

        for _ in range(30):
            if page.is_closed():
                logger.error("Google Meet page closed before joining")
                return False

            current_url = page.url or ""
            if "meet.google.com" not in current_url:
                logger.warning("Redirected away from Google Meet to url=%s", current_url)
                return False

            await self._click_matching_now(page, [r"turn off microphone", r"mute microphone"])
            await self._click_matching_now(page, [r"turn off camera", r"disable camera"])

            if use_guest:
                await self._click_by_accessible_label(page, r"continue as guest")
                await self._fill_name_by_label(page)

            if await self._click_by_accessible_label(page, r"ask to join|join now"):
                clicked_join = True
                break

            await asyncio.sleep(1.0)

        if not clicked_join:
            try:
                visible_labels = await page.locator("button:visible, [role='button']:visible, input:visible").evaluate_all(
                    """els => els.map(e => (e.innerText || e.getAttribute('aria-label') || e.getAttribute('placeholder') || e.value || '').trim()).filter(Boolean)"""
                )
            except Exception:
                visible_labels = []
            logger.warning(
                "Google Meet join button not clicked within timeout; url=%s visible_labels=%r",
                page.url,
                visible_labels[:20],
            )
            return False

        logger.info("Clicked Ask to join / Join now; waiting until admitted into meeting window")
        return await self._wait_until_in_meeting(page, timeout_seconds=90.0)

    async def _join_zoom(self, page: Page) -> bool:
        for _ in range(25):
            link = page.get_by_role(
                "link", name=re.compile(r"launch meeting|join from your browser", re.I)
            )
            try:
                if await link.count() > 0 and await link.first.is_visible():
                    await link.first.click(timeout=4000)
            except Exception:
                pass

            await self._fill_name_if_present(page)
            if await self._click_matching_now(page, [r"join audio by computer", r"join"]):
                logger.info("Zoom join clicked; waiting for meeting window")
                return await self._wait_until_in_meeting(page, timeout_seconds=90.0)
            await asyncio.sleep(1.0)

        logger.warning("Zoom join button not clicked within timeout")
        return False

    async def _join_teams(self, page: Page) -> bool:
        for _ in range(25):
            await self._click_matching_now(page, [r"continue on this browser", r"join on the web"])
            await self._click_matching_now(page, [r"mic off", r"mute"])
            await self._click_matching_now(page, [r"camera off"])
            await self._fill_name_if_present(page)
            if await self._click_matching_now(page, [r"join now"]):
                logger.info("Teams join clicked; waiting for meeting window")
                return await self._wait_until_in_meeting(page, timeout_seconds=90.0)
            await asyncio.sleep(1.0)

        logger.warning("Teams join button not clicked within timeout")
        return False

    async def close(self) -> None:
        if self._context is not None:
            await self._context.close()
            self._context = None
            self._page = None


def build_consent_announcement(session: TransientSessionState, active_names: list[str]) -> str:
    if active_names:
        joined_str = ", ".join(active_names[:-1]) + f", and {active_names[-1]}" if len(active_names) > 1 else active_names[0]
        greeting = f"Hello {joined_str}."
    else:
        greeting = "Hello everyone."

    return (
        f"{greeting} I am Meet Agent, running locally on this machine with zero persistent storage. "
        f"Before I take notes and track action items for {session.title}, please confirm if everyone "
        "gives permission to listen and take notes."
    )


async def run_phase2_entry(
    session: TransientSessionState,
    speaker: KokoroSpeaker,
    meet_resolver: MeetParticipantResolver,
) -> tuple[SessionAudioBridge, BrowserMeetingJoiner, list[str]]:
    """Executes Phase 2 join, waits for meeting entry, and speaks consent greeting."""
    bridge = await SessionAudioBridge.create(session.meeting_id)
    headless = _env_bool("PLAYWRIGHT_HEADLESS", True)
    bot_name = os.getenv("BOT_DISPLAY_NAME", "Meet Agent").strip() or "Meet Agent"

    async with async_playwright() as pw:
        joiner = BrowserMeetingJoiner(
            playwright=pw,
            headless=headless,
            display_name=bot_name,
        )
        entered = await joiner.join(session, bridge)

        active_participants: list[str] = []
        if session.platform == "google_meet":
            active_participants = await meet_resolver.get_active_meet_participants(session.join_url)

        if not active_participants:
            active_participants = list(session.invitee_emails)

        if entered:
            # Short settle pause so the meeting UI and audio stream finish mounting
            await asyncio.sleep(1.5)
            announcement = build_consent_announcement(session, active_participants)
            await speaker.speak(bridge, announcement)
        else:
            logger.warning(
                "Skipping greeting because bot did not enter meeting window for meeting=%s",
                session.meeting_id,
            )

        return bridge, joiner, active_participants

# async def run_phase2_entry(
#     session: TransientSessionState,
#     speaker: KokoroSpeaker,
#     meet_resolver: MeetParticipantResolver,
# ) -> tuple[SessionAudioBridge, BrowserMeetingJoiner, list[str]]:
#     """Executes Phase 2 join, active attendee lookup, and spoken consent greeting."""
#     bridge = await SessionAudioBridge.create(session.meeting_id)
#     async with async_playwright() as pw:
#         headless = _env_bool("PLAYWRIGHT_HEADLESS", True)
#         bot_name = os.getenv("BOT_DISPLAY_NAME", "Agent(Ollama)").strip()
#         joiner = BrowserMeetingJoiner(playwright=pw, headless=headless, display_name=bot_name)
#         await joiner.join(session, bridge)

#         active_participants: list[str] = []
#         if session.platform == "google_meet":
#             active_participants = await meet_resolver.get_active_meet_participants(session.join_url)

#         if not active_participants:
#             active_participants = list(session.invitee_emails)

#         announcement = build_consent_announcement(session, active_participants)
#         await speaker.speak(bridge, announcement)
#         return bridge, joiner, active_participants