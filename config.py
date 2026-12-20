"""
Спільні налаштування моделей, локальних адрес, сховищ і лімітів виконання.
"""

import os
from pathlib import Path

BASE_URL = "https://openrouter.ai/api/v1"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000
SITE_URL = os.environ.get("SITE_URL", f"http://localhost:{SERVER_PORT}").rstrip("/")
MCP_URL = os.environ.get("MCP_URL", f"{SITE_URL}/mcp")
MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-6-luna")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "google/gemini-embedding-2")
REASONING = {"effort": "low", "summary": "auto"}
TIMEOUT_SECONDS = 60
MAX_RETRIES = 1
DEFAULT_QUESTION = "What is alpha in FastRP?"
ROOT = Path(__file__).resolve().parent
STATE_DB = ROOT / "agent_state.db"
REVIEW_DB = ROOT / "reviews.db"
MAX_PLAN_STEPS = 5
MAX_EXECUTED_STEPS = 10
MAX_PAPER_TEXT_CHARS = 200_000
MAX_PAPER_RESULT_CHARS = 5 * MAX_PAPER_TEXT_CHARS + 100_000
