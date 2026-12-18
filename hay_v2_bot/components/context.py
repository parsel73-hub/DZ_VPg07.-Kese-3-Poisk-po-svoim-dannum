"""Работа с контекстом диалога в Qdrant (вместо Pinecone).

Храним в Qdrant только текстовые сообщения пользователя. По ним
строится RAG-контекст: перед ответом извлекаются релевантные фрагменты
прошлого диалога (cosine similarity через proxyAPI-эмбеддинги).
"""

import time
from uuid import NAMESPACE_URL, uuid5

from haystack import Document
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils.auth import Secret
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from loguru import logger

from hay_v2_bot import config
from hay_v2_bot.components.storage import create_document_store


class ConversationContext:
    """Память диалога в Qdrant: сохранение и поиск релевантных фрагментов."""

    def __init__(self) -> None:
        self.document_store = create_document_store()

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
        """Сохраняет текст сообщения пользователя в Qdrant.

        В память попадает только текстовое сообщение пользователя:
        - content = сам текст сообщения;
        - meta.type = "user_message" — по нему память ищется и чистится;
        - DuplicatePolicy.SKIP — повторная отправка текста не создаёт дубль.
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
            id=str(uuid5(NAMESPACE_URL, f"{user_id}:{text}")),
        )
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
        documents = retriever.run(query_embedding=query_embedding)["documents"]
        if not documents:
            return ""
        logger.info(f"Память: найдено {len(documents)} релевантных фрагментов")
        return "\n".join(f"- {doc.content}" for doc in documents)

    def get_document_context(self, user_id: str, query: str, top_k: int = 5) -> str:
        """Достаёт из Qdrant релевантные чанки загруженных документов.

        Используется для RAG по содержимому файлов: бот учитывает
        документы пользователя при ответах на вопросы.
        """
        query_embedding = self._text_embedder().run(text=query)["embedding"]
        retriever = QdrantEmbeddingRetriever(
            document_store=self.document_store,
            top_k=top_k,
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.user_id", "operator": "==", "value": user_id},
                    {"field": "meta.type", "operator": "==", "value": "document_chunk"},
                ],
            },
        )
        documents = retriever.run(query_embedding=query_embedding)["documents"]
        if not documents:
            return ""
        logger.info(f"Документы: найдено {len(documents)} релевантных чанков")
        return "\n".join(
            f"- {doc.meta.get('file_name', '')}: {doc.content}" for doc in documents
        )

    def clear_user_memory(self, user_id: str) -> None:
        """Полностью очищает память диалога и документы пользователя."""
        deleted = self.document_store.delete_by_filter(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.user_id", "operator": "==", "value": user_id},
                    {
                        "operator": "OR",
                        "conditions": [
                            {"field": "meta.type", "operator": "==", "value": "user_message"},
                            {"field": "meta.type", "operator": "==", "value": "document_chunk"},
                        ],
                    },
                ],
            },
        )
        logger.info(f"Память: удалено документов пользователя {user_id} — {deleted}")
