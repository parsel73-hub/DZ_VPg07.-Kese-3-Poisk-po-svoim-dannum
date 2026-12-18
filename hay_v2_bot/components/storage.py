"""Настройка и доступ к векторной базе данных Qdrant (вместо Pinecone).

Модуль отвечает за единое подключение к Qdrant для всего бота:
- выбор режима хранения (встроенный по папке, локальный сервер, Cloud);
- создание коллекции с нужной размерностью эмбеддингов и метрикой;
- общие настройки (embedding_dim, similarity, index);
- проверка доступности хранилища.

Через `create_document_store()` создаётся единый экземпляр
QdrantDocumentStore, который переиспользуют и память диалога
(ConversationContext), и ingestion-пайплайн (IngestionPipeline).
"""

from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from loguru import logger

from hay_v2_bot import config


def create_document_store() -> QdrantDocumentStore:
    """Создаёт подключение к Qdrant согласно настройкам из .env.

    Режимы (QDRANT_LOCATION):
    - путь к папке (по умолчанию `qdrant_data`) — встроенный локальный
      Qdrant, данные лежат на диске;
    - `http://...` / `https://...` — сервер Qdrant (локальный или Cloud,
      для Cloud дополнительно QDRANT_API_KEY);
    - `:memory:` — хранение в памяти (только для тестов/проверки).
    """
    store_kwargs: dict = {
        "index": config.QDRANT_INDEX,
        "embedding_dim": config.EMBEDDING_DIM,
        "similarity": "cosine",
        "recreate_index": False,
        "progress_bar": False,
    }
    location = config.QDRANT_LOCATION
    if config.QDRANT_API_KEY:  # Qdrant Cloud
        store_kwargs.update({"url": location, "api_key": config.QDRANT_API_KEY})
    elif location.startswith(("http://", "https://")):  # локальный сервер
        store_kwargs.update({"location": location})
    elif location == ":memory:":  # in-memory (только для тестов)
        store_kwargs.update({"location": location})
    else:  # встроенный режим: данные лежат в папке
        store_kwargs.update({"path": str(config.BASE_DIR / location)})

    logger.info(
        f"Qdrant: подключение — {location}, коллекция «{config.QDRANT_INDEX}», "
        f"размерность {config.EMBEDDING_DIM}, метрика cosine"
    )
    store = QdrantDocumentStore(**store_kwargs)

    # Проверяем, что хранилище доступно и коллекция готова к работе.
    try:
        count = store.count_documents()
        logger.info(f"Qdrant: хранилище готово, документов в коллекции — {count}")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Qdrant: не удалось проверить хранилище — {exc}")
    return store
