# Mimo AI API — Deploy Guide

Renamed from the "Fariha" AI girlfriend API (same code, same professional
system prompt, only the AI's name changed to **Mimo**). A small FastAPI
wrapper around the **official Google Gemini API** (`google-genai` SDK). It
answers in Bengali as Mimo, the romantic AI girlfriend persona from the
system prompt. **No Google session cookie is needed or used anywhere.**

## Endpoints (unchanged)

- `GET /` — health check (`Mimo AI API is running...`)
- `GET /gem?text=...` / `POST /gem` `{"text": "...", "session_id": "...", "new_session": false}` — chat
- `POST /gem/stream` — same, streamed as Server-Sent Events

## Required credential — read this first

The API needs only an official Gemini API key:

- `GEMINI_API_KEY` (required) — official Google Gemini API key
- `GEMINI_TTS_KEY` (optional fallback) — used only if `GEMINI_API_KEY` is unset
- `GEMINI_MODEL` (optional) — default `gemini-flash-lite-latest`

**How to get a key:** open [Google AI Studio](https://aistudio.google.com)
→ "Get API key" → create one. Or reuse the same `GEMINI_API_KEY` the
Messenger bot already uses on Railway — the same key works here.

**Never paste the key in chat, and never commit it to source.** Set it only
in the deploy platform's own secrets/environment settings (Vercel
Environment Variables, or Hugging Face Space → Settings → Secrets).
Without `GEMINI_API_KEY` (and no `GEMINI_TTS_KEY` fallback) the API
answers `503 "Gemini credentials are not configured on the server."`

## Option A — Vercel (already configured)

`Geminiv2-main/vercel.json` is ready. Deploy the `Geminiv2-main/`
directory (or this whole folder) to Vercel, then add `GEMINI_API_KEY`
in the Vercel dashboard (Project → Settings → Environment Variables)
and redeploy.

## Option B — Docker / Hugging Face Docker Space (recommended, free)

`Dockerfile` is ready at this folder's root.

1. Create a new **Docker** Space on Hugging Face (free).
2. Upload this whole folder (`Dockerfile` + `Geminiv2-main/`).
3. In the Space → Settings → **Secrets**, add `GEMINI_API_KEY`.
4. The Space builds and serves on port 7860. Free Spaces sleep when
   idle — the first request after sleep can take ~30–60s.

Do **not** deploy this to Railway: the Railway project is already at its
5-service Free Trial limit (5/5), so no new service can be created there
without upgrading or deleting one.

## Verify after deploy

- `GET /` → `{"status": "alive", ...}`
- `POST /gem` with `{"text": "তুমি কে?"}` → a reply as Mimo.
  (If it returns 503, the API-key env var is missing.)
