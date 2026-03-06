"""
config.py  –  Centralised configuration loader.
"""
import os
from dotenv import load_dotenv

load_dotenv()   # reads .env if present

# ── Surya OCR ────────────────────────────────────────────────────────────────
# Leave blank to auto-detect (CUDA → MPS → CPU).
# Override with e.g. TORCH_DEVICE=cpu in your .env file.
TORCH_DEVICE: str = os.getenv("TORCH_DEVICE", "")

# ── AI Model API ─────────────────────────────────────────────────────────────
# Set these in a .env file or as environment variables.
# The app sidebar lets users enter keys at runtime without needing .env.
#
#   OPENAI_API_KEY=sk-...
#   GEMINI_API_KEY=AIza...
#   AI_PROVIDER=openai        # 'openai' or 'gemini'
#   AI_MODEL=gpt-4o-mini      # optional – overrides default model
#
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY:   str = os.getenv("GROQ_API_KEY", "")
AI_PROVIDER:    str = os.getenv("AI_PROVIDER", "groq")
AI_MODEL:       str = os.getenv("AI_MODEL", "")
