"""Ядро ассистента: Haystack Agent + контекст в Qdrant.

- Чат-генерация и эмбеддинги идут через proxyAPI (OpenAI-совместимый base_url).
- Контекст диалога хранится в Qdrant (вместо Pinecone): каждый текст
  пользователя индексируется, а перед ответом агент получает релевантные
  фрагменты прошлого диалога (RAG по cosine similarity).
- Инструменты: погода (новый), факты о кошках, картинки собак + их анализ.
"""

import time
from uuid import NAMESPACE_URL, uuid5

from haystack.components.agents import Agent
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, Document
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.retrievers.qdrant import (
    QdrantEmbeddingRetriever,
)
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from haystack.tools import create_tool_from_function
from haystack.utils.auth import Secret
from loguru import logger

import config
from prompts import MEMORY_CONTEXT_TEMPLATE, SYSTEM_PROMPT
from tools import analyze_dog_image, get_cat_fact, get_dog_image, get_weather


def _extract_path(tool_result: object) -> str | None:
    """Достаёт путь к файлу из результата инструмента (dict/JSON/строка)."""
    import json

    if isinstance(tool_result, dict):
        value = tool_result.get("result")
        return value if isinstance(value, str) and value.endswith((".jpg", ".png", ".jpeg")) else None
    if isinstance(tool_result, str):
        try:
            return _extract_path(json.loads(tool_result))
        except (json.JSONDecodeError, ValueError):
            return tool_result if tool_result.endswith((".jpg", ".png", ".jpeg")) else None
    return None


class AssistantAgent:
    """Обёртка над Haystack Agent с памятью диалога в Qdrant."""

    def __init__(self) -> None:
        logger.info("Инициализация ассистента (proxyAPI + Qdrant)")

        # --- Инструменты ---
        # Новый инструмент ДЗ: погода
        weather_tool = create_tool_from_function(
            get_weather,
            name="get_weather",
            description=(
                "Узнать текущую погоду в городе по его названию "
                "(температура, ощущается как, влажность, ветер, условия)."
            ),
        )
        cat_fact_tool = create_tool_from_function(
            get_cat_fact,
            name="get_cat_fact",
            description="Получить случайный факт о кошках с catfact.ninja.",
        )
        dog_image_tool = create_tool_from_function(
            get_dog_image,
            name="get_dog_image",
            description=(
                "Получить случайную картинку собаки с dog.ceo. "
                "Возвращает путь к сохранённому файлу."
            ),
        )
        dog_analyzer_tool = create_tool_from_function(
            analyze_dog_image,
            name="analyze_dog_image",
            description=(
                "Проанализировать картинку собаки по пути к файлу: "
                "определить породу и рассказать её историю."
            ),
        )
        self.tools = [weather_tool, cat_fact_tool, dog_image_tool, dog_analyzer_tool]

        # --- Чат-генератор через proxyAPI ---
        self.chat_generator = OpenAIChatGenerator(
            model=config.CHAT_MODEL,
            api_key=Secret.from_token(config.PROXY_API_KEY),
            api_base_url=config.PROXY_API_BASE_URL,
        )

        # --- Хранилище контекста: Qdrant ---
        store_kwargs: dict = {
            "index": config.QDRANT_INDEX,
            "embedding_dim": 1536,  # text-embedding-ada-002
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
        logger.info(f"Qdrant: режим хранилища — {location}")
        self.document_store = QdrantDocumentStore(**store_kwargs)

        self.agent = Agent(
            chat_generator=self.chat_generator,
            system_prompt=SYSTEM_PROMPT,
            tools=self.tools,
        )

    # ------------------------------------------------------------------
    # Память (RAG по Qdrant)
    # ------------------------------------------------------------------
    def _document_embedder(self) -> OpenAIDocumentEmbedder:
        """Эмбеддер документов через proxyAPI."""
        return OpenAIDocumentEmbedder(
            model=config.EMBEDDING_MODEL,
            api_key=Secret.from_token(config.PROXY_API_KEY),
            api_base_url=config.PROXY_API_BASE_URL,
        )

    def _text_embedder(self) -> OpenAITextEmbedder:
        """Эмбеддер запроса через proxyAPI."""
        return OpenAITextEmbedder(
            model=config.EMBEDDING_MODEL,
            api_key=Secret.from_token(config.PROXY_API_KEY),
            api_base_url=config.PROXY_API_BASE_URL,
        )

    def save_user_message(self, user_id: str, text: str) -> None:
        """Сохраняет ТОЛЬКО текст сообщения пользователя в Qdrant.

        В память попадают исключительно текстовые сообщения пользователя:
        - content = сам текст сообщения (без служебных меток и тегов);
        - meta.type = "user_message" — по этому фильтру память ищется и
          чистится, ответы ассистента и служебные сообщения в память не
          пишутся в принципе (вызывается только из chat() для текста
          пользователя);
        - DuplicatePolicy.SKIP — повторная отправка того же текста не
          создаёт дубль в Qdrant.
        """
        text = (text or "").strip()
        if not text:
            logger.debug("Память: пустое сообщение — пропуск сохранения")
            return

        document = Document(
            content=text,
            meta={
                "type": "user_message",
                "user_id": user_id,
                "timestamp": int(time.time()),
            },
            # Детерминированный id: одинаковый текст одного пользователя
            # не задублируется (в паре с DuplicatePolicy.SKIP).
            id=str(uuid5(NAMESPACE_URL, f"{user_id}:{text}")),
        )
        # Эмбеддинги через proxyAPI (эмбеддер возвращает новые документы)
        embedded = self._document_embedder().run(documents=[document])["documents"]
        self.document_store.write_documents(embedded, policy=DuplicatePolicy.SKIP)
        logger.info(f"Память: сообщение пользователя сохранено ({len(text)} симв.)")

    def get_relevant_context(self, user_id: str, query: str, top_k: int = 5) -> str:
        """Достаёт из Qdrant релевантные фрагменты истории диалога."""
        query_embedding = self._text_embedder().run(text=query)["embedding"]

        retriever = QdrantEmbeddingRetriever(
            document_store=self.document_store,
            top_k=top_k,
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.user_id", "operator": "==", "value": user_id},
                    {"field": "meta.type", "operator": "==", "value": "user_message"},
                ],
            },
        )
        result = retriever.run(query_embedding=query_embedding)
        documents = result["documents"]
        if not documents:
            return ""
        logger.info(f"Память: найдено {len(documents)} релевантных фрагментов")
        return "\n".join(f"- {doc.content}" for doc in documents)

    # ------------------------------------------------------------------
    # Основной диалог
    # ------------------------------------------------------------------
    def chat(self, user_id: str, text: str) -> dict:
        """Обрабатывает сообщение пользователя.

        Returns:
            Словарь: {"text": ответ агента, "dog_image_path": путь к
            картинке собаки, если агент её получал, иначе None}.
        """
        # 1. Достаём релевантный контекст из Qdrant (до сохранения текущего
        #    сообщения, чтобы сам вопрос не попадал в «историю»).
        context = self.get_relevant_context(user_id, text)

        # 2. Сохраняем сообщение пользователя в память (только текст!)
        self.save_user_message(user_id, text)

        user_message = text
        if context:
            user_message = MEMORY_CONTEXT_TEMPLATE.format(
                context=context
            ) + f"\n\nСообщение: {text}"

        # 3. Запускаем агента
        result = self.agent.run(messages=[ChatMessage.from_user(user_message)])
        messages = result.get("messages", [])
        logger.info(
            "Агент: шагов — {0}, использованные инструменты — {1}".format(
                len(messages),
                [
                    tc.tool_name
                    for m in messages
                    for tc in (m.tool_calls or [])
                ],
            )
        )

        # 4. Ищем путь к картинке среди результатов инструментов
        dog_image_path = None
        for message in messages:
            for tool_result in message.tool_call_results or []:
                if tool_result.origin.tool_name == "get_dog_image" and not tool_result.error:
                    dog_image_path = _extract_path(tool_result.result)

        return {
            "text": result["last_message"].text or "",
            "dog_image_path": dog_image_path,
        }