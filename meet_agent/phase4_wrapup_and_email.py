from __future__ import annotations
import time
import asyncio
from base64 import urlsafe_b64encode
from email.message import EmailMessage
import logging
import os
from typing import Any
import os
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import httpx

from phase1_coordinator import TransientSessionState
from phase2_bridge_and_consent import BrowserMeetingJoiner, SessionAudioBridge
from phase3_live_engine import OLLAMA_CHAT_URL, OLLAMA_MODEL, invoke_chat_with_fallback

logger = logging.getLogger("meet_agent.phase4")

GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.send"]


async def generate_meeting_notes(system_prompt: str, user_prompt: str) -> str:
    """Generate structured post-meeting notes via cloud LLM with local Ollama fallback."""
    notes = await invoke_chat_with_fallback(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
        max_tokens=1400,
        caller_tag="phase4-summary",
    )
    return notes.strip()

# def _get_wrapup_ollama_llm() -> ChatOllama:
#     base_url = (
#         os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
#         .rstrip("/")
#         .replace("://localhost:", "://127.0.0.1:")
#     )
#     if base_url.endswith("/api/chat"):
#         base_url = base_url[: -len("/api/chat")]
#     model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
#     timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
#     return ChatOllama(
#         model=model,
#         base_url=base_url,
#         temperature=0.2,
#         timeout=timeout,
#         reasoning=False,
#         num_ctx=4096,
#         num_predict=600,
#     )

def _get_wrapup_ollama_llm() -> ChatOllama:
    base_url = (
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        .rstrip("/")
        .replace("://localhost:", "://127.0.0.1:")
    )
    if base_url.endswith("/api/chat"):
        base_url = base_url[: -len("/api/chat")]
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.2,
        timeout=timeout,
        reasoning=False,
        num_ctx=4096,
        num_predict=600,
    )


def _build_raw_notes_fallback(session: Any) -> str:
    """Deterministic fallback summary built directly from captured session state."""
    transcript_lines = (
        getattr(session, "full_transcript", None)
        or getattr(session, "recent_transcript", None)
        or []
    )
    clean_lines = [line.strip() for line in transcript_lines if isinstance(line, str) and line.strip()]
    rolling = (getattr(session, "rolling_summary", "") or "").strip()
    actions = getattr(session, "action_items", None) or []

    sections: list[str] = [f"Meeting Summary ({getattr(session, 'meeting_id', 'Session')})", ""]

    if rolling:
        sections.extend(["Overview:", rolling, ""])

    if actions:
        sections.append("Action Items:")
        for item in actions:
            task = getattr(item, "task", str(item))
            owner = getattr(item, "owner", None) or "Unassigned"
            due = getattr(item, "due_date", None) or "No deadline"
            sections.append(f"- {task} (Owner: {owner}, Due: {due})")
        sections.append("")

    if clean_lines:
        sections.append("Captured Transcript Notes:")
        sections.extend(f"- {line}" for line in clean_lines)
    else:
        sections.append("No spoken transcript lines were captured during this session.")

    return "\n".join(sections).strip()

class GmailSummarySender:
    """Sends post-meeting notes and action items via Gmail API from the bot account."""

    def __init__(
        self,
        sender_email: str,
        credentials_file: str = "credentials.json",
        token_file: str = "token_gmail.json",
    ) -> None:
        self._sender_email = sender_email.strip()
        self._credentials_file = credentials_file
        self._token_file = token_file
        self._creds: Credentials | None = None

    def _get_service(self):
        if self._creds is None or not self._creds.valid:
            creds = None
            if os.path.exists(self._token_file):
                creds = Credentials.from_authorized_user_file(
                    self._token_file, GMAIL_SCOPES
                )
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        self._credentials_file, GMAIL_SCOPES
                    )
                    creds = flow.run_local_server(port=0)
                with open(self._token_file, "w", encoding="utf-8") as token_out:
                    token_out.write(creds.to_json())
            self._creds = creds

        return build("gmail", "v1", credentials=self._creds, cache_discovery=False)

    # def _send_message_sync(
    #     self,
    #     recipients: list[str],
    #     subject: str,
    #     body_text: str,
    # ) -> str:
    #     safe_body = (body_text or "").strip()
    #     if not safe_body:
    #         safe_body = "Meeting ended. No transcript notes were captured during this session."

    #     safe_subject = (subject or "Meeting Summary").strip() or "Meeting Summary"
    #     clean_recipients = [r.strip() for r in (recipients or []) if r and r.strip()]
    #     if not clean_recipients:
    #         logger.warning("No recipients found for summary email; skipping Gmail send")
    #         return None

    #     msg = EmailMessage()
    #     msg["From"] = self._sender_email
    #     msg["To"] = ", ".join(clean_recipients)
    #     msg["Subject"] = subject
    #     msg.set_content(body_text)

    #     raw_b64 = urlsafe_b64encode(msg.as_bytes()).decode("ascii")
    #     service = self._get_service()
    #     sent = (
    #         service.users()
    #         .messages()
    #         .send(userId="me", body={"raw": raw_b64})
    #         .execute()
    #     )
    #     return str(sent.get("id", ""))

    def _send_message_sync(
        self,
        recipients: list[str],
        subject: str,
        body_text: str | None,
    ) -> str | None:
        safe_body = (body_text or "").strip()
        if not safe_body:
            safe_body = "Meeting ended. No spoken transcript notes were captured during this session."

        clean_recipients = [r.strip() for r in (recipients or []) if r and r.strip()]
        if not clean_recipients:
            logger.warning("Phase 4 skipped Gmail send: empty recipient list")
            return None

        msg = EmailMessage()
        msg["Subject"] = (subject or "Meeting Summary").strip() or "Meeting Summary"
        msg["From"] = self._sender_email
        msg["To"] = ", ".join(clean_recipients)
        msg.set_content(safe_body, subtype="plain", charset="utf-8")

        logger.info(
            "Sending Phase 4 Gmail summary: to=%s subject=%r body_chars=%d",
            clean_recipients,
            msg["Subject"],
            len(safe_body),
        )
        raw_b64 = urlsafe_b64encode(msg.as_bytes()).decode("ascii")
        service = self._get_service()
        sent = (
            service.users()
            .messages()
            .send(userId="me", body={"raw": raw_b64})
            .execute()
        )
        return str(sent.get("id", ""))

    async def send_summary(
        self,
        recipients: list[str],
        subject: str,
        body_text: str,
    ) -> str:
        return await asyncio.to_thread(
            self._send_message_sync,
            recipients,
            subject,
            body_text,
        )


class MeetingWrapUpEngine:
    """Formats final notes via Ollama, sends Gmail summary, tears down I/O, and wipes state."""

    def __init__(
        self,
        gmail_sender: GmailSummarySender,
        ollama_model: str = OLLAMA_MODEL,
        ollama_url: str = OLLAMA_CHAT_URL,
    ) -> None:
        self._gmail_sender = gmail_sender
        self._ollama_model = ollama_model
        self._ollama_url = ollama_url

    # async def generate_final_email_body(self, session: TransientSessionState) -> str:
    #     tracked_actions = "\n".join(
    #         (
    #             f"- Task: {item.task} | Owner: {item.owner or 'MISSING'} | "
    #             f"Due: {item.due_date or 'MISSING'} | Flagged Ambiguous: {item.ambiguous}"
    #         )
    #         for item in session.action_items
    #     ) or "None extracted during call."

    #     transcript_tail = "\n".join(session.recent_transcript[-30:]) or "None captured."
    #     prompt = (
    #         f"Meeting Title: {session.title}\n"
    #         f"Platform: {session.platform}\n"
    #         f"Consent Granted: {session.consent_granted}\n\n"
    #         f"Rolling Summary:\n{session.rolling_summary or 'None'}\n\n"
    #         f"Tail Transcript:\n{transcript_tail}\n\n"
    #         f"Tracked Action Items:\n{tracked_actions}\n"
    #     )
    #     system_prompt = (
    #         "You are Meet Agent generating final post-meeting notes for an email summary. "
    #         "Produce clear, well-structured plain text with:\n"
    #         "1. Meeting Overview & Key Decisions\n"
    #         "2. Action Items (Owner, Task, Due Date)\n"
    #         "3. Ambiguous / Missing Owner or Deadline Flags (explicitly call out any missing owner or due date)\n"
    #         "4. Open Questions & Gaps\n"
    #         "Be concise, accurate, and grounded strictly in the provided meeting state."
    #     )

    #     payload: dict[str, Any] = {
    #         "model": self._ollama_model,
    #         "stream": False,
    #         "messages": [
    #             {"role": "system", "content": system_prompt},
    #             {"role": "user", "content": prompt},
    #         ],
    #     }
    #     try:
    #         llm = _get_wrapup_ollama_llm()
    #         messages = [
    #             SystemMessage(content=system_prompt),
    #             HumanMessage(content=prompt),
    #         ]
    #         response = await llm.ainvoke(messages)
    #         summary_body = (response.content or "").strip()
    #     except Exception:
    #         logger.exception("Ollama final summary call failed; falling back to raw transient notes")
    #         return (
    #             f"Meeting Notes: {session.title}\n\n"
    #             f"Summary:\n{session.rolling_summary or 'No rolling summary generated.'}\n\n"
    #             f"Recent Lines:\n{transcript_tail}\n\n"
    #             f"Action Items:\n{tracked_actions}\n"
    #         )

    async def generate_final_email_body(self, session: Any) -> str:
        fallback_body = _build_raw_notes_fallback(session)

        transcript_lines = (
            getattr(session, "full_transcript", None)
            or getattr(session, "recent_transcript", None)
            or []
        )
        clean_lines = [line.strip() for line in transcript_lines if isinstance(line, str) and line.strip()]
        rolling = (getattr(session, "rolling_summary", "") or "").strip()

        if not clean_lines and not rolling:
            logger.warning(
                "Phase 4 has no transcript or rolling summary for meeting=%s; sending fallback notice",
                getattr(session, "meeting_id", "unknown"),
            )
            return fallback_body

        transcript_block = "\n".join(clean_lines)[-12000:]  # keep most recent 12k chars within num_ctx=4096
        user_prompt = (
            f"Meeting ID: {getattr(session, 'meeting_id', 'unknown')}\n"
            f"Rolling Summary: {rolling or 'None'}\n\n"
            f"Transcript:\n{transcript_block}"
        )
        system_prompt = (
            "You are Meet Agent. Write a clear, plain-text post-meeting summary email with three sections: "
            "1) Key Discussion Points, 2) Decisions Made, and 3) Action Items (with owner and deadline if mentioned). "
            "Use only facts present in the transcript. Do not output empty text."
        )

        llm = _get_wrapup_ollama_llm()
        started_at = time.monotonic()
        try:
            logger.info(
                "Phase 4 invoking ChatOllama: meeting=%s transcript_lines=%d prompt_chars=%d",
                getattr(session, "meeting_id", "unknown"),
                len(clean_lines),
                len(user_prompt),
            )
            generated = await generate_meeting_notes(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            # response = await llm.ainvoke(
            #     [
            #         SystemMessage(content=system_prompt),
            #         HumanMessage(content=user_prompt),
            #     ]
            # )
            # generated = (response.content or "").strip()
            logger.info(
                "Phase 4 ChatOllama completed: elapsed=%.2fs output_chars=%d",
                time.monotonic() - started_at,
                len(generated),
            )
            if generated:
                return generated

            logger.warning("Phase 4 ChatOllama returned empty content; using deterministic fallback notes")
            return fallback_body
        except Exception as ex:
            logger.exception(
                "Phase 4 ChatOllama summary failed after %.2fs; using deterministic fallback notes: %s",
                time.monotonic() - started_at,
                ex,
            )
            return fallback_body

    async def finalize_and_wipe(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge | None = None,
        joiner: BrowserMeetingJoiner | None = None,
        recipients: list[str] | None = None,
    ) -> None:
        """Stops pending timers, sends Gmail recap, closes browser/audio, and wipes memory."""
        if session.pending_qa_task and not session.pending_qa_task.done():
            session.pending_qa_task.cancel()
            await asyncio.gather(session.pending_qa_task, return_exceptions=True)

        target_recipients = recipients if recipients is not None else list(session.invitee_emails)

        try:
            email_body = await self.generate_final_email_body(session)
            subject = f"Meeting Notes & Action Items: {session.title}"
            safe_email_body = (
                email_body.strip()
                if isinstance(email_body, str) and email_body.strip()
                else "Meeting wrap-up completed without generated summary text."
            )
            msg_id = await self._gmail_sender.send_summary(
                recipients=target_recipients,
                subject=subject,
                body_text=safe_email_body,
            )
            logger.info(
                "Dispatched summary email for meeting=%s (gmail_id=%s)",
                session.meeting_id,
                msg_id or "none",
            )
        except Exception:
            logger.exception("Failed during Phase 4 email wrap-up for meeting=%s", session.meeting_id)
        finally:
            if joiner is not None:
                try:
                    await joiner.close()
                except Exception:
                    logger.exception("Error closing Playwright session for %s", session.meeting_id)

            if bridge is not None:
                try:
                    await bridge.cleanup()
                except Exception:
                    logger.exception("Error removing PulseAudio bridge for %s", session.meeting_id)

            # Enforce zero runtime storage: purge all in-memory meeting contents
            session.wipe_transient_data()
            logger.info("Completed zero-storage memory wipe for meeting=%s", session.meeting_id)