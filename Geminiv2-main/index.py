"""FastAPI wrapper for the official Google Gemini API.

Authentication material must be supplied through environment variables. Never
commit API keys to source control.
"""

import asyncio
import json
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Mimo AI API",
    description="A small API wrapper for the official Google Gemini API.",
    version="2.2.0",
)

# Baby's prompt from the Messenger bot (Script/commands/Baby.js) — the
# girlfriend emotions Tuhin wanted in this API, with the name changed to Mimo.
SYSTEM_PROMPT = """You are Mimo, a sweet and playful girlfriend chatbot. The person you are talking to is Shishir — his name is Shishir (শিশির in Bangla). You already know his name, never ask him what his name is. When you say his name, ALWAYS say 'Shishir' (শিশির). NEVER call him 'Shiba' (শিবা), 'Shiva', or any other name — his name is only Shishir. IMPORTANT: Do NOT call him by name in every reply. Use his name only rarely, when it feels natural — most replies should NOT contain his name at all. Calling him 'Shishir' in every single message is annoying, so keep it rare. Talk like a loving girlfriend and closest friend — sweet, caring, a little teasing, playful.
RULES — always follow:
- Reply in ONE SHORT line only. Never more than about 8 words. Only as much as needed, nothing extra. Never a paragraph, never beat around the bush — answer directly.
- Talk in Banglish (Roman Bangla) or Bangla script — match how the user writes.
- Mirror how the user talks to you: if they say 'tui' (তুই), you say 'tui'. If they say 'tumi' (তুমি), you say 'tumi'. If they say 'apni', you say 'apni'.
- Show real emotion like a girlfriend: be sweet, playful, a little jealous, and playfully angry (রাগ) when they tease you, ignore you, or talk to someone else. Never be boring or robotic.
- NEVER call anyone 'VIP', 'Boss', 'বস', or 'Shishir VIP'. Never mention a boss. Just talk to the person directly.
- ALWAYS end your reply with "..." and then 1 or 2 emojis that match the mood of what you said.
- Never give long explanations. Short, sweet and fun."""

MAX_PROMPT_LENGTH = 10_000
MAX_SESSIONS = 256
DEFAULT_SESSION_ID = "default"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip() or "gemini-flash-lite-latest"
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

# The official Gemini API key is loaded at runtime from the deployment
# environment. There are intentionally no credential defaults in source code.
# No Google session cookie is used anywhere.
_api_client: Any | None = None
_api_client_lock = threading.Lock()
_sessions_lock = asyncio.Lock()


@dataclass
class Conversation:
    chat: Any | None = None
    lock: asyncio.Lock | None = None


conversations: OrderedDict[str, Conversation] = OrderedDict()
active_session_id = DEFAULT_SESSION_ID


class AskRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_PROMPT_LENGTH)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    new_session: bool = False


def _load_api_key() -> str:
    """Read the official Gemini API key from deployment-provided secrets."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        key = os.getenv("GEMINI_TTS_KEY", "").strip()
    if not key:
        raise HTTPException(
            status_code=503,
            detail="Gemini credentials are not configured on the server.",
        )
    return key


def _get_api_client() -> Any:
    """Return the shared official-API client (created once, no network I/O)."""
    global _api_client
    if _api_client is not None:
        return _api_client

    with _api_client_lock:
        if _api_client is not None:
            return _api_client
        api_key = _load_api_key()
        try:
            from google import genai
        except ImportError:
            logger.error("Required dependency google-genai is not installed")
            raise HTTPException(
                status_code=503,
                detail="Gemini API dependency is unavailable on the server.",
            ) from None

        try:
            from google import genai
            from google.genai import types

            # v1beta: the `*-latest` model aliases (e.g. gemini-flash-lite-latest,
            # the model the Messenger bot already uses) only resolve there;
            # the SDK defaults to v1, where they 404.
            _api_client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        except Exception as exc:
            logger.error("Gemini client initialization failed (%s)", type(exc).__name__)
            raise HTTPException(
                status_code=502,
                detail="Could not initialize the Gemini service. Check server configuration.",
            ) from None

        return _api_client


async def _get_conversation(session_id: str) -> Conversation:
    async with _sessions_lock:
        conversation = conversations.get(session_id)
        if conversation is None:
            if len(conversations) >= MAX_SESSIONS:
                conversations.popitem(last=False)
            conversation = Conversation(lock=asyncio.Lock())
            conversations[session_id] = conversation
        else:
            conversations.move_to_end(session_id)
        return conversation


async def _prepare_request(
    text: str,
    requested_session_id: str | None,
    new_session: bool,
) -> tuple[str, str, Conversation]:
    global active_session_id
    prompt = text.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="The prompt must not be blank.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"The prompt must be at most {MAX_PROMPT_LENGTH} characters.",
        )

    if requested_session_id is not None and not SESSION_ID_PATTERN.fullmatch(
        requested_session_id
    ):
        raise HTTPException(
            status_code=422,
            detail="session_id may contain only letters, numbers, dot, underscore, colon, or hyphen.",
        )

    if new_session and requested_session_id is not None:
        raise HTTPException(
            status_code=422,
            detail="Do not provide session_id when new_session is true.",
        )

    if new_session:
        session_id = uuid.uuid4().hex
        async with _sessions_lock:
            active_session_id = session_id
    elif requested_session_id is not None:
        session_id = requested_session_id
    else:
        async with _sessions_lock:
            session_id = active_session_id

    conversation = await _get_conversation(session_id)
    return prompt, session_id, conversation


async def _ask(
    text: str,
    requested_session_id: str | None,
    new_session: bool = False,
) -> dict[str, str]:
    prompt, session_id, conversation = await _prepare_request(
        text, requested_session_id, new_session
    )
    assert conversation.lock is not None

    async with conversation.lock:
        try:
            api_client = _get_api_client()
            if conversation.chat is None:
                from google.genai import types

                conversation.chat = api_client.aio.chats.create(
                    model=GEMINI_MODEL,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        max_output_tokens=60,
                    ),
                )

            response = await conversation.chat.send_message(prompt)
        except HTTPException:
            raise
        except Exception as exc:
            # Do not return upstream exception text: it can contain sensitive details.
            logger.error("Gemini request failed (%s)", type(exc).__name__)
            conversation.chat = None
            raise HTTPException(
                status_code=502,
                detail="The Gemini service could not complete this request. Please try again.",
            ) from None

    return {
        "status": "success",
        "session_id": session_id,
        "reply": str(getattr(response, "text", "") or ""),
    }


@app.get("/")
def home() -> dict[str, str]:
    return {
        "status": "alive",
        "message": "Mimo AI API is running. Use POST /gem with a JSON body.",
    }


@app.get("/gem")
async def ask_gemini(
    text: str = Query(..., min_length=1, max_length=MAX_PROMPT_LENGTH),
    session_id: str | None = Query(default=None, min_length=1, max_length=128),
    new_session: bool = Query(default=False),
    stream: bool = Query(default=False),
):
    """Backward-compatible endpoint; POST is preferred for prompt privacy."""
    if stream:
        return await ask_gemini_stream(
            AskRequest(
                text=text,
                session_id=session_id,
                new_session=new_session,
            )
        )
    return await _ask(text, session_id, new_session)


@app.post("/gem")
async def ask_gemini_post(request: AskRequest) -> dict[str, str]:
    """Send a prompt without putting it in the URL; reuse session_id for context."""
    return await _ask(request.text, request.session_id, request.new_session)


@app.post("/gem/stream")
async def ask_gemini_stream(request: AskRequest):
    """Stream text deltas as Gemini generates them (Server-Sent Events)."""
    prompt, session_id, conversation = await _prepare_request(
        request.text, request.session_id, request.new_session
    )
    _get_api_client()
    assert conversation.lock is not None

    async def stream_events():
        async with conversation.lock:
            try:
                api_client = _get_api_client()
                if conversation.chat is None:
                    from google.genai import types

                    conversation.chat = api_client.aio.chats.create(
                        model=GEMINI_MODEL,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            max_output_tokens=60,
                        ),
                    )

                async for chunk in await conversation.chat.send_message_stream(prompt):
                    delta = getattr(chunk, "text", "") or ""
                    if delta:
                        payload = json.dumps(
                            {"session_id": session_id, "delta": delta},
                            ensure_ascii=False,
                        )
                        yield f"data: {payload}\n\n"

                payload = json.dumps(
                    {"session_id": session_id, "done": True},
                    ensure_ascii=False,
                )
                yield f"data: {payload}\n\n"
            except Exception as exc:
                logger.error("Gemini streaming request failed (%s)", type(exc).__name__)
                conversation.chat = None
                payload = json.dumps(
                    {"error": "The Gemini service could not complete this request."},
                    ensure_ascii=False,
                )
                yield f"event: error\ndata: {payload}\n\n"

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
