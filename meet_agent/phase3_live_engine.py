from __future__ import annotations
import sys
import asyncio
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any
import numpy as np
import sounddevice as sd
from docx import Document as DocxDocument
from faster_whisper import WhisperModel
import httpx
import numpy as np
from pypdf import PdfReader
import os
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import time
from huggingface_hub.errors import LocalEntryNotFoundError
from collections import deque
local_only = os.getenv("WHISPER_LOCAL_FILES_ONLY", "true").lower() in {"1", "true", "yes"}


# --- STT (Whisper) Tuning for CPU alongside Ollama ---
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "base.en")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "2"))
RMS_SILENCE_THRESHOLD = float(os.getenv("RMS_SILENCE_THRESHOLD", "0.008"))
CAPTURE_SAMPLE_RATE = 16000
CAPTURE_CHUNK_SECONDS = float(os.getenv("CAPTURE_CHUNK_SECONDS", "5.0"))
# --- Q&A Prompt Caps ---
MAX_SUMMARY_CHARS = 800
MAX_DOC_CHARS = 1200
MAX_ACTIONS_CHARS = 500
MAX_TRANSCRIPT_LINES = 6
MAX_TRANSCRIPT_LINE_CHARS = 180
MAX_USER_PROMPT_CHARS = 3600
MAX_OUTPUT_TOKENS = 120

from phase1_coordinator import ActionItem, TransientSessionState
from phase2_bridge_and_consent import KokoroSpeaker, SessionAudioBridge

logger = logging.getLogger("meet_agent.phase3")

OLLAMA_CHAT_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = "qwen3:8b"
WHISPER_SAMPLE_RATE = 16000
CHUNK_SECONDS = 5
MAX_RECENT_TRANSCRIPT_LINES = 40
ROLLING_SUMMARY_TRIGGER_LINES = 30
QUESTION_RE = re.compile(
    r"(\?\s*$|^(?:who|what|when|where|why|how|can|could|would|should|is|are|do|does|did|have|has|will)\b)",
    re.I,
)
WAKE_WORD = os.getenv("MEET_WAKE_WORD", "mate")
WAKE_WORD_RE = re.compile(rf"\b{re.escape(WAKE_WORD)}\b[\s,.:;!?-]*",re.IGNORECASE,)

ACTION_CUE_RE = re.compile(r"\b(?:action\s*item|todo|to-do|follow\s*up|assigned\s*to|will\s+send|will\s+share|by\s+(?:monday|tuesday|wednesday|thursday|friday|tomorrow|end\s+of\s+day|eod))\b", re.I)


async def invoke_chat_with_fallback(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 300,
    caller_tag: str = "phase3",
) -> str:
    """Invoke cloud LLM first (if enabled) and fall back automatically to local ChatOllama on error."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    api_key = os.getenv("CLOUD_LLM_API_KEY", "").strip()
    use_cloud = provider == "cloud" and bool(api_key)

    if use_cloud:
        cloud_model = os.getenv("CLOUD_LLM_MODEL", "openai/gpt-oss-20b").strip()
        t0 = time.monotonic()
        try:
            logger.info(
                "[%s] Invoking Cloud LLM: model=%s sys_chars=%d usr_chars=%d",
                caller_tag,
                cloud_model,
                len(system_prompt),
                len(user_prompt),
            )
            llm = build_chat_llm(temperature=temperature, max_tokens=max_tokens, force_local=False)
            resp = await llm.ainvoke(messages)
            text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
            if text:
                logger.info(
                    "[%s] Cloud LLM reply ready: elapsed=%.2fs chars=%d",
                    caller_tag,
                    time.monotonic() - t0,
                    len(text),
                )
                return text
            logger.warning("[%s] Cloud LLM returned empty text; falling back to local Ollama", caller_tag)
        except Exception as ex:
            logger.warning(
                "[%s] Cloud LLM failed (%s: %s); falling back to local Ollama",
                caller_tag,
                type(ex).__name__,
                ex,
            )

    local_model = os.getenv("OLLAMA_MODEL", "qwen3:8b").strip()
    t0 = time.monotonic()
    logger.info(
        "[%s] Invoking local ChatOllama: model=%s sys_chars=%d usr_chars=%d",
        caller_tag,
        local_model,
        len(system_prompt),
        len(user_prompt),
    )
    local_llm = build_chat_llm(temperature=temperature, max_tokens=max_tokens, force_local=True)
    resp = await local_llm.ainvoke(messages)
    text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
    logger.info(
        "[%s] Local ChatOllama reply ready: elapsed=%.2fs chars=%d",
        caller_tag,
        time.monotonic() - t0,
        len(text),
    )
    return text

def build_chat_llm(
    temperature: float = 0.2,
    max_tokens: int = 300,
    force_local: bool = False,
):
    """Return a fast cloud ChatOpenAI client when configured, otherwise local ChatOllama."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    api_key = os.getenv("CLOUD_LLM_API_KEY", "").strip()

    if not force_local and provider == "cloud" and api_key:
        return ChatOpenAI(
            base_url=os.getenv("CLOUD_LLM_BASE_URL", "https://api.groq.com/openai/v1").strip(),
            api_key=api_key,
            model=os.getenv("CLOUD_LLM_MODEL", "openai/gpt-oss-20b").strip(),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=15.0,
            max_retries=1,
        )

    return ChatOllama(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b").strip(),
        temperature=temperature,
        num_predict=max_tokens,
        reasoning=False,
    )

def load_whisper_model() -> WhisperModel:
    model_name = os.getenv("WHISPER_MODEL", "small.en").strip() or "small.en"
    device = os.getenv("WHISPER_DEVICE", "auto").strip() or "auto"
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip() or "int8"

    if device == "auto":
        try:
            import torch
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            resolved_device = "cpu"
    else:
        resolved_device = device

    if resolved_device == "cpu" and compute_type in {"float16", "int8_float16"}:
        compute_type = "int8"

    try:
        return WhisperModel(
            model_name,
            device=resolved_device,
            compute_type=compute_type,
            local_files_only=True,
        )
    except Exception:
        return WhisperModel(
            model_name,
            device=resolved_device,
            compute_type=compute_type,
            local_files_only=False,
        )

def transcribe_audio_chunk(
    model: WhisperModel,
    audio_float32: np.ndarray,
    language: str = "en",
) -> str:
    """Transcribe a 16 kHz mono float32 numpy array with tuned decoding settings."""
    if audio_float32 is None or audio_float32.size == 0:
        return ""

    pcm = np.asarray(audio_float32, dtype=np.float32).squeeze()
    beam_size = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
    initial_prompt = os.getenv(
        "WHISPER_INITIAL_PROMPT",
        "Ollama, Meet Agent, action items, summary, decisions.",
    ).strip() or None

    segments, _ = model.transcribe(
        pcm,
        language=language,
        beam_size=beam_size,
        best_of=5,
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
        vad_filter=True,
        vad_parameters={
            "threshold": 0.45,
            "min_speech_duration_ms": 250,
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 250,
        },
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
    )

    # Materialize the generator once and join non-empty segment texts
    parts = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
    return " ".join(parts).strip()


class UtteranceBuffer:
    """Accumulates 16 kHz mono float32 frames until a speech pause or max duration."""

    def __init__(
        self,
        sample_rate: int | None = None,
        rms_threshold: float | None = None,
        silence_hangover_sec: float | None = None,
        min_utterance_sec: float | None = None,
        max_utterance_sec: float | None = None,
        preroll_sec: float | None = None,
    ) -> None:
        self.sample_rate = sample_rate or int(os.getenv("STT_SAMPLE_RATE", "16000"))
        self.rms_threshold = (
            rms_threshold
            if rms_threshold is not None
            else float(os.getenv("STT_SPEECH_RMS_THRESHOLD", "0.012"))
        )
        self.silence_hangover_sec = (
            silence_hangover_sec
            if silence_hangover_sec is not None
            else float(os.getenv("STT_SILENCE_HANGOVER_SEC", "0.85"))
        )
        self.min_utterance_sec = (
            min_utterance_sec
            if min_utterance_sec is not None
            else float(os.getenv("STT_MIN_UTTERANCE_SEC", "0.6"))
        )
        self.max_utterance_sec = (
            max_utterance_sec
            if max_utterance_sec is not None
            else float(os.getenv("STT_MAX_UTTERANCE_SEC", "12.0"))
        )
        self.preroll_samples = int(
            (preroll_sec if preroll_sec is not None else float(os.getenv("STT_PREROLL_SEC", "0.4")))
            * self.sample_rate
        )

        self._preroll: deque[np.ndarray] = deque()
        self._preroll_len = 0
        self._active_frames: list[np.ndarray] = []
        self._active_samples = 0
        self._silence_samples = 0
        self._in_speech = False
        self._noise_floor = self.rms_threshold * 0.5

    def reset(self) -> None:
        self._preroll.clear()
        self._preroll_len = 0
        self._active_frames.clear()
        self._active_samples = 0
        self._silence_samples = 0
        self._in_speech = False

    def _push_preroll(self, frame: np.ndarray) -> None:
        self._preroll.append(frame)
        self._preroll_len += frame.size
        while self._preroll_len > self.preroll_samples and self._preroll:
            dropped = self._preroll.popleft()
            self._preroll_len -= dropped.size

    def push_frame(self, frame_float32: np.ndarray) -> np.ndarray | None:
        """Feed one short PCM frame; returns a complete utterance array on pause, else None."""
        if frame_float32 is None or frame_float32.size == 0:
            return None

        frame = np.asarray(frame_float32, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0

        # Adaptive threshold tracks ambient room/line noise without dropping quiet voices
        dynamic_threshold = max(self.rms_threshold, self._noise_floor * 2.2)
        is_speech = rms >= dynamic_threshold

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._active_frames = list(self._preroll)
                self._active_samples = self._preroll_len
                self._preroll.clear()
                self._preroll_len = 0
                self._active_frames.append(frame)
                self._active_samples += frame.size
                self._silence_samples = 0
            else:
                # Slowly adapt noise floor during silence
                self._noise_floor = 0.92 * self._noise_floor + 0.08 * rms
                self._push_preroll(frame)
            return None

        # Currently inside an active utterance
        self._active_frames.append(frame)
        self._active_samples += frame.size

        if is_speech:
            self._silence_samples = 0
        else:
            self._silence_samples += frame.size

        hangover_reached = self._silence_samples >= int(self.silence_hangover_sec * self.sample_rate)
        max_reached = self._active_samples >= int(self.max_utterance_sec * self.sample_rate)

        if hangover_reached or max_reached:
            utterance = np.concatenate(self._active_frames)
            min_samples = int(self.min_utterance_sec * self.sample_rate)
            self.reset()
            if utterance.size >= min_samples:
                return utterance
        return None


def _clip_text(text: str | None, max_chars: int) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned or max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def _get_meet_ollama_llm() -> ChatOllama:
    base_url = (
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        .rstrip("/")
        .replace("://localhost:", "://127.0.0.1:")
    )
    if base_url.endswith("/api/chat"):
        base_url = base_url[: -len("/api/chat")]
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.2,
        timeout=timeout,
        reasoning=False,
        num_ctx=2048,
        num_predict=MAX_OUTPUT_TOKENS,
        keep_alive="15m",
    )
@dataclass
class DocChunk:
    source_name: str
    text: str
    tokens: set[str]


class LocalDocumentGrounder:
    """Loads local .md, .pdf, .docx, and .txt files into transient memory for grounding."""

    SUPPORTED_EXTS = {".md", ".txt", ".pdf", ".docx"}

    def __init__(self, docs_dir: str | Path, max_chunk_chars: int = 800, max_chunks: int = 120) -> None:
        self._docs_dir = Path(docs_dir)
        self._max_chunk_chars = max_chunk_chars
        self._max_chunks = max_chunks
        self._chunks: list[DocChunk] = []

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}", text)}

    def _extract_text(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext in {".md", ".txt"}:
            return file_path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".pdf":
            reader = PdfReader(str(file_path))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        if ext == ".docx":
            doc = DocxDocument(str(file_path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n".join(paragraphs)
        return ""

    def load_directory(self) -> int:
        self._chunks.clear()
        if not self._docs_dir.exists() or not self._docs_dir.is_dir():
            logger.warning("Local docs directory does not exist: %s", self._docs_dir)
            return 0

        for path in sorted(self._docs_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self.SUPPORTED_EXTS:
                continue
            raw_text = self._extract_text(path)
            cleaned = re.sub(r"\s+", " ", raw_text).strip()
            if not cleaned:
                continue

            for start in range(0, len(cleaned), self._max_chunk_chars):
                piece = cleaned[start : start + self._max_chunk_chars].strip()
                if piece:
                    self._chunks.append(
                        DocChunk(
                            source_name=path.name,
                            text=piece,
                            tokens=self._tokenize(piece),
                        )
                    )
                if len(self._chunks) >= self._max_chunks:
                    break
            if len(self._chunks) >= self._max_chunks:
                break

        logger.info("Loaded %d transient doc chunks from %s", len(self._chunks), self._docs_dir)
        return len(self._chunks)

    def retrieve_context(self, query: str, top_k: int = 3) -> str:
        if not self._chunks:
            return "No local reference documents loaded."
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return "\n\n".join(f"[{c.source_name}] {c.text}" for c in self._chunks[:top_k])

        scored: list[tuple[int, DocChunk]] = []
        for chunk in self._chunks:
            overlap = len(q_tokens & chunk.tokens)
            if overlap > 0:
                scored.append((overlap, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [c for _, c in scored[:top_k]]
        if not selected:
            return "No matching local document excerpts found for this query."
        return "\n\n".join(f"[{c.source_name}] {c.text}" for c in selected)

    def clear(self) -> None:
        self._chunks.clear()


class LiveTranscriptionAndIntelligence:
    """Runs faster-whisper STT, rolling notes, action-item extraction, and 30s Q&A."""

    def __init__(
        self,
        speaker: KokoroSpeaker,
        grounder: LocalDocumentGrounder,
        whisper_model_size: str = "small",
        compute_type: str = "int8",
        ollama_model: str = OLLAMA_MODEL,
        ollama_url: str = OLLAMA_CHAT_URL,
    ) -> None:
        self._speaker = speaker
        self._grounder = grounder
        self._whisper_model: WhisperModel | None = None
        try:
            self._whisper = WhisperModel(
                WHISPER_MODEL_NAME,
                device="cpu",
                compute_type=WHISPER_COMPUTE_TYPE,
                cpu_threads=WHISPER_CPU_THREADS,
                local_files_only=local_only,
            )
        except LocalEntryNotFoundError:
            if not local_only:
                raise
            logger.warning(
                "Whisper model=%s not found locally; downloading with local_files_only=False",
                WHISPER_MODEL_NAME,
            )
            self._whisper = WhisperModel(
                WHISPER_MODEL_NAME,
                device="cpu",
                compute_type=WHISPER_COMPUTE_TYPE,
                cpu_threads=WHISPER_CPU_THREADS,
                local_files_only=False,
            )
        self._ollama_model = ollama_model
        self._ollama_url = ollama_url
        self._llm = _get_meet_ollama_llm()

    def _get_whisper_model(self) -> WhisperModel:
        if self._whisper_model is None:
            self._whisper_model = load_whisper_model()
        return self._whisper_model

    def _transcribe_sync(self, audio_float32: np.ndarray) -> str:
        """Blocking Whisper transcription executed via asyncio.to_thread."""
        model = self._get_whisper_model()
        return transcribe_audio_chunk(
            model=model,
            audio_float32=audio_float32,
            language=os.getenv("WHISPER_LANGUAGE", "en").strip() or "en",
        )

    async def _post_meeting_chat(self, bridge: SessionAudioBridge, text: str) -> None:
        sender = getattr(bridge, "send_chat_message", None)
        if callable(sender):
            await sender(text)
        else:
            logger.debug("Bridge has no send_chat_message method; skipping Meet chat post")

    def _transcribe_pcm_sync(self, audio_f32: np.ndarray) -> str:
        segments, _ = self._whisper_model.transcribe(
            audio_f32,
            beam_size=3,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    # async def _chat_ollama(self, system_prompt: str, user_prompt: str) -> str:
    #     payload = {
    #         "model": self._ollama_model,
    #         "stream": False,
    #         "messages": [
    #             {"role": "system", "content": system_prompt},
    #             {"role": "user", "content": user_prompt},
    #         ],
    #     }
    #     try:
    #         async with httpx.AsyncClient(timeout=35.0) as client:
    #             resp = await client.post(self._ollama_url, json=payload)
    #             resp.raise_for_status()
    #             return resp.json()["message"]["content"].strip()
    #     except Exception as ex:
    #         print("Error in chat_ollama: {ex}", ex)
    #         pass

    # async def _chat_ollama(self, system_prompt: str, user_prompt: str) -> str:
    #     url = (
    #         getattr(self, "_ollama_url", None)
    #         or os.getenv("OLLAMA_CHAT_URL")
    #         or "http://127.0.0.1:11434"
    #     )
    #     model = (
    #         getattr(self, "_ollama_model", None)
    #         or getattr(self, "_model", None)
    #         or OLLAMA_MODEL
    #     )
    #     payload: dict[str, Any] = {
    #         "model": model,
    #         "stream": False,
    #         "think": False,
    #         "keep_alive": "15m",
    #         "temperature":0,
    #         "messages": [
    #             {"role": "system", "content": system_prompt},
    #             {"role": "user", "content": user_prompt},
    #         ],
    #         "options": {
    #             "num_ctx": 2048,
    #         },
    #     }
    #     try:
    #         logger.info("Sending POST to Ollama: url=%s model=%s", url, model)
    #         async with httpx.AsyncClient(timeout=90.0) as client:
    #             resp = await client.post(url, json=payload)
    #             logger.info("Ollama HTTP response received: status=%s", resp.status_code)
    #             resp.raise_for_status()
    #             data = resp.json()

    #         content = ((data.get("message") or {}).get("content") or "").strip()
    #         logger.info("Ollama reply ready: chars=%d preview=%r", len(content), content[:120])
    #         return content
    #     except httpx.TimeoutException as ex:
    #         logger.error("Ollama request timed out (url=%s model=%s): %s", url, model, ex)
    #         return ""
    #     except Exception as ex:
    #         logger.exception("Ollama request failed (url=%s model=%s): %s", url, model, ex)
    #         return ""

    async def _chat_ollama(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a concise spoken/chat Q&A response via cloud LLM with local Ollama fallback."""
        return await invoke_chat_with_fallback(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=220,
            caller_tag="phase3-qa",
        )
        # llm = _get_meet_ollama_llm()
        # messages = [
        #     SystemMessage(content=system_prompt),
        #     HumanMessage(content=user_prompt),
        # ]
        # try:
        #     logger.info(
        #         "Invoking ChatOllama: base_url=%s model=%s sys_chars=%d usr_chars=%d",
        #         llm.base_url,
        #         llm.model,
        #         len(system_prompt),
        #         len(user_prompt),
        #     )
        #     response = await llm.ainvoke(messages)
        #     content = (response.content or "").strip()
        #     logger.info("ChatOllama reply ready: chars=%d preview=%r", len(content), content[:120])
        #     return content
        # except Exception as ex:
        #     logger.exception("ChatOllama request failed: %s", ex)
        #     return ""

    async def _roll_summary_if_needed(self, session: TransientSessionState) -> None:
        if len(session.recent_transcript) < ROLLING_SUMMARY_TRIGGER_LINES:
            return

        older_lines = session.recent_transcript[:-15]
        session.recent_transcript = session.recent_transcript[-15:]
        prompt = (
            f"Previous Rolling Summary:\n{session.rolling_summary or 'None'}\n\n"
            f"New Lines to Fold:\n" + "\n".join(older_lines)
        )
        system_msg = (
            "Compress the meeting transcript lines into a concise running summary (decisions, "
            "key facts, open questions) without losing names or deadlines."
        )
        session.rolling_summary = await self._chat_ollama(system_msg, prompt)

    async def extract_action_items(self, session: TransientSessionState) -> None:
        if not session.recent_transcript:
            return

        recent_text = "\n".join(session.recent_transcript[-15:])
        system_msg = (
            "Extract action items from the meeting lines. Return ONLY a JSON list of objects with keys: "
            '"task" (string), "owner" (string or null), "due_date" (string or null), "ambiguous" (boolean). '
            'Set "ambiguous": true whenever owner is missing/unclear or due_date is missing/vague.'
        )
        raw = await self._chat_ollama(system_msg, f"Transcript:\n{recent_text}")
        json_match = re.search(r"\[.*\]", raw, re.S)
        if not json_match:
            return

        try:
            items = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            return

        existing_tasks = {a.task.lower() for a in session.action_items}
        for item in items:
            if not isinstance(item, dict):
                continue
            task = str(item.get("task") or "").strip()
            if not task or task.lower() in existing_tasks:
                continue
            owner = item.get("owner")
            due = item.get("due_date")
            owner_str = str(owner).strip() if owner else None
            due_str = str(due).strip() if due else None
            ambiguous = bool(item.get("ambiguous")) or not owner_str or not due_str
            session.action_items.append(
                ActionItem(task=task, owner=owner_str, due_date=due_str, ambiguous=ambiguous)
            )
            existing_tasks.add(task.lower())

    def cancel_pending_qa(self, session: TransientSessionState) -> None:
        if session.pending_qa_task and not session.pending_qa_task.done():
            session.pending_qa_task.cancel()

    async def _answer_and_speak(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge,
        question_text: str,
        delay_seconds: float,
    ) -> None:
        session.is_answering = True
        try:
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

            logger.info("Building Q&A context for meeting=%s question=%r", session.meeting_id, question_text)
            doc_context = self._grounder.retrieve_context(question_text)
            session.local_doc_context = doc_context
            actions_summary = "; ".join(
                f"{a.task} [owner={a.owner or 'UNASSIGNED'}, due={a.due_date or 'NO_DEADLINE'}]"
                for a in session.action_items
            ) or "None yet"

            context = (
                f"Rolling Summary:\n{session.rolling_summary or 'None'}\n\n"
                f"Recent Transcript:\n" + "\n".join(session.recent_transcript[-20:]) + "\n\n"
                f"Action Items:\n{actions_summary}\n\n"
                f"Local Documents:\n{doc_context}"
            )
            system_msg = (
                "You are Meet Agent participating in a live meeting. "
                "Provide a concise, spoken-friendly answer in 1 to 3 short sentences with no markdown or bullet points. "
                "Use the meeting context and local documents, and explicitly state when internal context is missing—never invent facts."
            )
            reply = await self._chat_ollama(system_msg, f"Question: {question_text}\n\n{context}")
            if not reply:
                reply = "Sorry, I couldn't generate a response right now."

            chat_text = f"[Mate] {reply}"
            await asyncio.gather(
                self._post_meeting_chat(bridge, chat_text),
                return_exceptions=True,
            )

            logger.info("Speaking Q&A reply via Kokoro: meeting=%s chars=%d", session.meeting_id, len(reply))
            await self._speaker.speak(bridge, reply)
        except asyncio.CancelledError:
            logger.info("Pending Q&A cancelled for meeting=%s", session.meeting_id)
            raise
        except Exception as ex:
            logger.exception("Error in _answer_and_speak for meeting=%s: %s", session.meeting_id, ex)
        finally:
            session.is_answering = False

    async def handle_utterance(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge,
        utterance: str,
    ) -> None:
        cleaned = utterance.strip()
        if not cleaned:
            return

        # Any new participant utterance cancels an active 30s unanswered question timer
        self.cancel_pending_qa(session)
        session.recent_transcript.append(cleaned)
        if len(session.recent_transcript) > MAX_RECENT_TRANSCRIPT_LINES:
            session.recent_transcript = session.recent_transcript[-MAX_RECENT_TRANSCRIPT_LINES:]

        await self._roll_summary_if_needed(session)
        await self.extract_action_items(session)

        if WAKE_WORD_RE.search(cleaned):
            session.pending_qa_task = asyncio.create_task(
                self._answer_and_speak(session, bridge, cleaned, delay_seconds=0.0)
            )
        elif QUESTION_RE.search(cleaned):
            session.pending_qa_task = asyncio.create_task(
                self._answer_and_speak(session, bridge, cleaned, delay_seconds=30.0)
            )


    # async def _handle_transcribed_turn(
    #     self,
    #     session: TransientSessionState,
    #     bridge: SessionAudioBridge,
    #     text: str,
    #     ) -> None:
    #     cleaned = text.strip()
    #     if not cleaned or len(cleaned) < 2:
    #         return

    #     if getattr(self, "_is_speaking", False):
    #         logger.debug("Skipping live reply while speaking: %r", cleaned)
    #         return

    #     reply_lock = getattr(self, "_reply_lock", None)
    #     if reply_lock is None:
    #         reply_lock = asyncio.Lock()
    #         self._reply_lock = reply_lock

    #     if reply_lock.locked():
    #         return

    #     async with reply_lock:
    #         self._is_speaking = True
    #         try:
    #             await self.handle_utterance(session, bridge, cleaned)
    #             if not QUESTION_RE.search(cleaned) and not WAKE_WORD_RE.search(cleaned):
    #                 reply_text = await self._generate_live_reply(cleaned)
    #                 if reply_text:
    #                     logger.info(
    #                         "Speaking live reply: meeting=%s reply=%r",
    #                         session.meeting_id,
    #                         reply_text,
    #                     )
    #                     await self._speaker.speak(bridge, reply_text)
    #         finally:
    #             self._is_speaking = False
    #             await asyncio.sleep(0.35)


    def _ensure_turn_state(self, session_key: str) -> dict[str, Any]:
        store = getattr(self, "_turn_buffers", None)
        if store is None:
            store = {}
            self._turn_buffers = store
        if session_key not in store:
            store[session_key] = {
                "active": False,
                "parts": [],
                "timer": None,
            }
        return store[session_key]

    def _cancel_turn_timer(self, state: dict[str, Any]) -> None:
        timer: asyncio.Task[Any] | None = state.get("timer")
        if timer and not timer.done():
            timer.cancel()
        state["timer"] = None

    def _reset_turn_buffer(self, state: dict[str, Any]) -> None:
        self._cancel_turn_timer(state)
        state["active"] = False
        state["parts"].clear()

    async def _flush_after_pause(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge,
        state: dict[str, Any],
        pause_seconds: float = 2.5,
    ) -> None:
        try:
            await asyncio.sleep(pause_seconds)
            if getattr(self, "_is_speaking", False):
                state["timer"] = asyncio.create_task(
                    self._flush_after_pause(session, bridge, state, pause_seconds=1.0)
                )
                return

            full_question = " ".join(p.strip() for p in state["parts"] if p.strip()).strip()
            self._reset_turn_buffer(state)
            if not full_question:
                return

            reply_lock = getattr(self, "_reply_lock", None)
            if reply_lock is None:
                reply_lock = asyncio.Lock()
                self._reply_lock = reply_lock

            async with reply_lock:
                self._is_speaking = True
                try:
                    logger.info("Sending wake-word turn to Ollama: %r", full_question)
                    await self._answer_and_speak(session, bridge, full_question, delay_seconds=0.0)
                finally:
                    self._is_speaking = False
                    await asyncio.sleep(0.35)
        except asyncio.CancelledError:
            raise

    async def _handle_transcribed_turn(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge,
        text: str,
    ) -> None:
        cleaned = text.strip()
        if not cleaned or len(cleaned) < 2:
            return

        if getattr(self, "_is_speaking", False):
            logger.debug("Ignoring chunk while agent is speaking: %r", cleaned)
            return

        state = self._ensure_turn_state(session.meeting_id)
        has_wake = bool(WAKE_WORD_RE.search(cleaned))

        # Strictly ignore any speech unless wake word is present or turn is already active
        if not has_wake and not state["active"]:
            logger.debug("Ignoring speech without wake word: %r", cleaned)
            return

        session.recent_transcript.append(cleaned)
        if len(session.recent_transcript) > MAX_RECENT_TRANSCRIPT_LINES:
            session.recent_transcript = session.recent_transcript[-MAX_RECENT_TRANSCRIPT_LINES:]

        await self._roll_summary_if_needed(session)
        if ACTION_CUE_RE.search(cleaned):
            await self.extract_action_items(session)

        question_piece = WAKE_WORD_RE.sub("", cleaned).strip(" ,.-")

        if has_wake:
            state["active"] = True
            if question_piece:
                state["parts"].append(question_piece)
            logger.info("Wake word heard; turn active with parts=%r", state["parts"])
            self._cancel_turn_timer(state)
            state["timer"] = asyncio.create_task(
                self._flush_after_pause(session, bridge, state, pause_seconds=2.5)
            )
        elif state["active"]:
            state["parts"].append(cleaned)
            logger.info("Continuing wake-word turn with parts=%r", state["parts"])
            self._cancel_turn_timer(state)
            state["timer"] = asyncio.create_task(
                self._flush_after_pause(session, bridge, state, pause_seconds=2.5)
            )

    async def _generate_live_reply(self, heard_text: str) -> str:
        ollama_url = getattr(self, "_ollama_url", "http://localhost:11434/api/chat")
        model_name = getattr(self, "_model", "qwen3:8b")

        payload = {
            "model": model_name,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful meeting assistant speaking out loud in a live call. "
                        "Reply in 1 or 2 short, natural sentences with no bullet points or markdown."
                    ),
                },
                {
                    "role": "user",
                    "content": heard_text,
                },
            ],
            "options": {
                "num_ctx": 2048,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(ollama_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            content = (data.get("message") or {}).get("content", "").strip()
            return content
        except Exception:
            logger.exception("Live reply Ollama call failed; falling back to simple acknowledgment")
            return "Hi there, I heard you and am taking notes for the meeting."


    async def _capture_and_transcribe_windows(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge,
        stop_event: asyncio.Event,
        sample_rate: int = WHISPER_SAMPLE_RATE,
        chunk_seconds: float = float(CHUNK_SECONDS),
    ) -> None:
        loop = asyncio.get_running_loop()
        frame_queue: asyncio.Queue[np.ndarray] = asyncio.Queue()

        def _should_stop() -> bool:
            if stop_event is not None and stop_event.is_set():
                return True
            if getattr(self, "_stop_requested", False):
                return True
            if getattr(session, "ended", False) or getattr(session, "closed", False):
                return True
            return False

        def _audio_callback(indata, frames, time_info, status):
            if status:
                logger.debug("sounddevice status in listen_loop: %s", status)
            if loop.is_closed() or _should_stop():
                return
            mono_chunk = np.asarray(indata[:, 0], dtype=np.float32).copy()
            try:
                loop.call_soon_threadsafe(frame_queue.put_nowait, mono_chunk)
            except RuntimeError:
                pass

        target_samples = int(sample_rate * chunk_seconds)
        overlap_samples = min(int(sample_rate * 0.5), max(0, target_samples - 1))
        buffered: list[np.ndarray] = []
        collected = 0

        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            callback=_audio_callback,
        )
        try:
            with stream:
                while not _should_stop():
                    try:
                        chunk = await asyncio.wait_for(frame_queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue

                    buffered.append(chunk)
                    collected += len(chunk)

                    if collected >= target_samples:
                        audio_16k = np.concatenate(buffered)[:target_samples]
                        # Keep slight overlap (e.g. 0.5s) so words on boundaries aren't clipped
                        overlap = int(sample_rate * 0.5)
                        leftover = np.concatenate(buffered)[target_samples - overlap :]
                        buffered = [leftover] if len(leftover) > 0 else []
                        collected = len(leftover)

                        segments, _ = await asyncio.to_thread(
                            self._whisper_model.transcribe,
                            audio_16k,
                            language="en",
                            vad_filter=True,
                        )
                        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
                        if text:
                            logger.info(
                                "Transcribed chunk: meeting=%s chars=%d preview=%r",
                                session.meeting_id,
                                len(text),
                                text[:80],
                            )
                            await self._handle_transcribed_turn(session, bridge, text)
        except asyncio.CancelledError:
            logger.info("Windows sounddevice capture cancelled for meeting %s", session.meeting_id)
            raise
        except Exception as ex:
            logger.error(
                "Windows sounddevice capture failed for meeting %s: %s",
                session.meeting_id,
                ex,
            )
            raise

    def _transcribe_audio_sync(self, audio: np.ndarray) -> str:
        """Runs in a worker thread via asyncio.to_thread."""
        if audio.size == 0:
            return ""
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float32))))
        if rms < RMS_SILENCE_THRESHOLD:
            return ""

        segments, _info = self._whisper.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    async def listen_loop(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        # Pre-warm Whisper model once so the first spoken sentence isn't delayed
        await asyncio.to_thread(self._get_whisper_model)

        sample_rate = int(os.getenv("STT_SAMPLE_RATE", str(CAPTURE_SAMPLE_RATE)))
        frame_ms = int(os.getenv("STT_FRAME_MS", "250"))
        blocksize = max(1, int(sample_rate * (frame_ms / 1000.0)))
        tts_cooldown_sec = float(os.getenv("STT_TTS_COOLDOWN_SEC", "0.6"))

        utterance_buffer = UtteranceBuffer(
            sample_rate=sample_rate,
            rms_threshold=float(os.getenv("STT_SPEECH_RMS_THRESHOLD", "0.004")),
        )
        audio_queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=160)
        loop = asyncio.get_running_loop()

        raw_device = os.getenv("MEET_AUDIO_INPUT_DEVICE", "").strip()
        input_device: int | str | None = (
            int(raw_device)
            if raw_device.isdigit()
            else (
                raw_device
                or getattr(bridge, "input_device", None)
                or getattr(bridge, "device_index", None)
            )
        )

        def _should_stop() -> bool:
            if not getattr(bridge, "is_active", True):
                return True
            if stop_event is not None and stop_event.is_set():
                return True
            if getattr(self, "_stop_requested", False):
                return True
            if getattr(session, "ended", False) or getattr(session, "closed", False):
                return True
            return False

        def _audio_callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if status:
                logger.debug("sounddevice status in listen_loop: %s", status)
            if loop.is_closed() or _should_stop():
                return
            mono_chunk = (
                np.asarray(indata[:, 0], dtype=np.float32).copy()
                if indata.ndim > 1
                else np.asarray(indata, dtype=np.float32).reshape(-1).copy()
            )
            try:
                loop.call_soon_threadsafe(audio_queue.put_nowait, mono_chunk)
            except (asyncio.QueueFull, RuntimeError):
                pass

        last_speaking_ts = 0.0
        last_heartbeat_ts = time.monotonic()

        stream = sd.InputStream(
            samplerate=sample_rate,
            blocksize=blocksize,
            channels=1,
            dtype="float32",
            device=input_device,
            callback=_audio_callback,
        )

        try:
            with stream:
                logger.info(
                    "Continuous pause-aware audio stream started: meeting=%s rate=%d block=%d device=%r rms_thr=%.4f",
                    session.meeting_id,
                    sample_rate,
                    blocksize,
                    input_device,
                    utterance_buffer.rms_threshold,
                )
                while not _should_stop():
                    try:
                        frame = await asyncio.wait_for(audio_queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue

                    # 1. Pause STT while answering or while Kokoro TTS is speaking (+ cooldown)
                    if getattr(session, "is_answering", False) or getattr(bridge, "is_speaking", False):
                        last_speaking_ts = time.monotonic()
                        utterance_buffer.reset()
                        continue

                    if (time.monotonic() - last_speaking_ts) < tts_cooldown_sec:
                        utterance_buffer.reset()
                        continue

                    # 2. Accumulate frames until speech pause (~0.85s) or max duration (~12s)
                    utterance = utterance_buffer.push_frame(frame)

                    now = time.monotonic()
                    if (now - last_heartbeat_ts) >= 5.0:
                        logger.info(
                            "[STT-HEARTBEAT] meeting=%s last_rms=%.5f thr=%.5f in_speech=%s",
                            session.meeting_id,
                            getattr(utterance_buffer, "last_rms", 0.0),
                            utterance_buffer.rms_threshold,
                            utterance_buffer._in_speech,
                        )
                        last_heartbeat_ts = now

                    if utterance is None:
                        continue

                    # Re-check in case Q&A/TTS started during buffering
                    if getattr(session, "is_answering", False) or getattr(bridge, "is_speaking", False):
                        utterance_buffer.reset()
                        continue

                    # 3. Transcribe the complete utterance off the event loop
                    text = await asyncio.to_thread(self._transcribe_sync, utterance)
                    if not text:
                        continue

                    logger.info(
                        "Transcribed utterance: meeting=%s dur=%.2fs chars=%d preview=%r",
                        session.meeting_id,
                        utterance.size / float(sample_rate),
                        len(text),
                        text[:120],
                    )
                    session.recent_transcript.append(text)
                    if len(session.recent_transcript) > 50:
                        session.recent_transcript = session.recent_transcript[-50:]

                    # 4. Trigger wake-word Q&A if matched
                    await self._maybe_trigger_wake_word(session, bridge, text)

        except asyncio.CancelledError:
            logger.info("listen_loop cancelled for meeting=%s", session.meeting_id)
            raise
        except Exception as ex:
            logger.exception("Error in listen_loop for meeting=%s: %s", session.meeting_id, ex)

    async def _maybe_trigger_wake_word(
        self,
        session: TransientSessionState,
        bridge: SessionAudioBridge,
        text: str,
    ) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return

        match = WAKE_WORD_RE.search(cleaned)
        if not match:
            return

        # Take text after the wake word if present; otherwise keep the full phrase
        after_wake = cleaned[match.end() :].strip(" ,.?!:-")
        question = after_wake or cleaned
        logger.info(
            "Wake word %r detected for meeting=%s question=%r",
            WAKE_WORD,
            session.meeting_id,
            question,
        )
        await self._answer_and_speak(session, bridge, question, delay_seconds=0.0)

    async def read_audio_chunk(
        self,
        duration_sec: float = 0.25,
        sample_rate: int = 16000,
    ) -> np.ndarray:
        """Capture `duration_sec` of 16 kHz mono float32 audio from the active input device."""
        # If your SessionAudioBridge already has an existing capture method, delegate to it here:
        for existing_method in ("capture_audio_chunk", "record_chunk", "capture_chunk", "read_pcm"):
            fn = getattr(self, existing_method, None)
            if callable(fn):
                res = fn(duration_sec)
                return await res if asyncio.iscoroutine(res) else res

        # Otherwise record directly via sounddevice in a worker thread (non-blocking)
        frames = max(1, int(round(duration_sec * sample_rate)))
        input_device = getattr(self, "input_device", None)

        def _record() -> np.ndarray:
            rec = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=input_device,
                blocking=True,
            )
            return rec.reshape(-1)

        return await asyncio.to_thread(_record)

    async def _capture_audio_chunk(self, bridge: SessionAudioBridge) -> np.ndarray:
        return await asyncio.to_thread(self._record_windows_audio_sync, bridge)


    def _record_windows_audio_sync(self, bridge: SessionAudioBridge) -> np.ndarray:
        """Record a 16 kHz mono float32 chunk off the asyncio event loop."""
        # If SessionAudioBridge provides its own capture helper, use it first
        for attr in ("capture_pcm_f32", "read_pcm_f32", "record_chunk"):
            fn = getattr(bridge, attr, None)
            if callable(fn):
                data = fn(CAPTURE_CHUNK_SECONDS, CAPTURE_SAMPLE_RATE)
                return np.asarray(data, dtype=np.float32).reshape(-1)

        device = getattr(bridge, "input_device", None) or getattr(bridge, "device_index", None)
        frames = int(CAPTURE_SAMPLE_RATE * CAPTURE_CHUNK_SECONDS)
        recording = sd.rec(
            frames,
            samplerate=CAPTURE_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
        return recording.reshape(-1)

    # async def listen_loop(
    #     self,
    #     session: Any,
    #     bridge: Any,
    #     stop_event: asyncio.Event,
    # ) -> None:
    #     # Pre-warm Whisper model once so the first spoken sentence isn't delayed
    #     await asyncio.to_thread(self._get_whisper_model)

    #     sample_rate = int(os.getenv("STT_SAMPLE_RATE", "16000"))
    #     frame_sec = int(os.getenv("STT_FRAME_MS", "250")) / 1000.0
    #     tts_cooldown_sec = float(os.getenv("STT_TTS_COOLDOWN_SEC", "0.6"))

    #     utterance_buffer = UtteranceBuffer(sample_rate=sample_rate)
    #     last_speaking_ts = 0.0

    #     try:
    #         while not stop_event.is_set():
    #             # 1. Gate out audio while Kokoro TTS is speaking (+ short cooldown)
    #             if getattr(bridge, "is_speaking", False):
    #                 last_speaking_ts = time.monotonic()
    #                 utterance_buffer.reset()
    #                 await asyncio.sleep(0.05)
    #                 continue

    #             if (time.monotonic() - last_speaking_ts) < tts_cooldown_sec:
    #                 utterance_buffer.reset()
    #                 await asyncio.sleep(0.05)
    #                 continue

    #             # 2. Read a short 250 ms frame using your existing bridge/capture method
    #             # (Replace `bridge.read_audio_chunk(duration_sec=frame_sec)` with your exact existing capture call if named differently)
    #             frame = await self.read_audio_chunk(duration_sec=frame_sec)
    #             if frame is None or getattr(frame, "size", 0) == 0:
    #                 await asyncio.sleep(0.02)
    #                 continue

    #             # 3. Accumulate until speech pause (~0.85s) or max 12s
    #             utterance = utterance_buffer.push_frame(frame)
    #             if utterance is None:
    #                 continue

    #             # 4. Transcribe the complete utterance and run existing transcript + wake-word Q&A flow
    #             text = await asyncio.to_thread(self._transcribe_sync, utterance)
    #             if not text:
    #                 continue

    #             logger.info(
    #                 "Transcribed utterance: meeting=%s dur=%.2fs chars=%d preview=%r",
    #                 session.meeting_id,
    #                 utterance.size / float(sample_rate),
    #                 len(text),
    #                 text[:100],
    #             )

    #             session.recent_transcript.append(text)
    #             if len(session.recent_transcript) > 50:
    #                 session.recent_transcript = session.recent_transcript[-50:]

    #             # 4. Trigger wake-word Q&A if matched   
    #             await self._maybe_trigger_wake_word(session, bridge, text)

    #     except asyncio.CancelledError:
    #         logger.info("listen_loop cancelled for meeting=%s", session.meeting_id)
    #         raise
    #     except Exception as ex:
    #         logger.exception("Error in listen_loop for meeting=%s: %s", session.meeting_id, ex)