# Mimo AI API — Dockerfile
# For Hugging Face Docker Spaces (or any Docker host). Railway is NOT used
# (the Railway project is already at its 5-service Free Trial limit).
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (cached layer).
COPY Geminiv2-main/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# App code.
COPY Geminiv2-main/index.py ./index.py
COPY Geminiv2-main/vercel.json ./vercel.json

# HF Spaces serves on 7860.
EXPOSE 7860

# Credentials come from environment variables only — never baked into the image.
#   GEMINI_API_KEY (required) — official Google Gemini API key
#   GEMINI_TTS_KEY (optional fallback) — used only if GEMINI_API_KEY is unset
#   GEMINI_MODEL   (optional) — default gemini-flash-lite-latest
# No Google session cookie is needed or used.
CMD ["uvicorn", "index:app", "--host", "0.0.0.0", "--port", "7860"]
