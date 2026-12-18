"""Конфигурация проекта hay_v2_bot из .env и общие константы.

Все секреты читаются только из переменных окружения (.env не коммитится).
Вместо прямого OpenAI используется proxyAPI (OpenAI-совместимый base_url),
вместо Pinecone — Qdrant.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Корень проекта (родительская папка, т.к. конфиг лежит в hay_v2_bot/)
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Не задана переменная окружения {name}. "
            f"Скопируйте .env.example в .env и заполните значения."
        )
    return value


# --- Telegram ---
TELEGRAM_BOT_TOKEN: str = _required("TELEGRAM_BOT_TOKEN")

# --- Proxy API (OpenAI-совместимый эндпоинт) ---
PROXY_API_BASE_URL: str = _required("PROXY_API_BASE_URL")
PROXY_API_KEY: str = _required("PROXY_API_KEY")
CHAT_MODEL: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "1536"))

# --- Qdrant (вместо Pinecone) ---
QDRANT_LOCATION: str = os.getenv("QDRANT_LOCATION", "qdrant_data")
QDRANT_API_KEY: str | None = os.getenv("QDRANT_API_KEY") or None
QDRANT_INDEX: str = os.getenv("QDRANT_INDEX", "assistant_memory")

# --- Логирование ---
LOGURU_LEVEL: str = os.getenv("LOGURU_LEVEL", "INFO")

# --- Docling ---
# Разрешить Docling скачивать лёгкий токенизатор для чанков.
DOCLING_CHUNKER_ENABLED: bool = os.getenv("DOCLING_CHUNKER_ENABLED", "true").lower() in (
    "1", "true", "yes",
)

# --- Пути ---
DOWNLOADS_DIR = BASE_DIR / "downloads"
DOWNLOADS_DIR.mkdir(exist_ok=True)

# ID пользователя Telegram по умолчанию (для одиночного бота)
DEFAULT_USER_ID = "default_user"
