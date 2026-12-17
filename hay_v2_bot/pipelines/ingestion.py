"""Пайплайн индексации документов (Docling → чанки → Qdrant).

В текущем пункте ДЗ (пункт 1) реализован каркас ingestion-пайплайна:
- конвертация файла (PDF, DOCX и др.) в Markdown через Docling;
- разбиение текста на чанки;
- подготовка метаданных (имя файла, номер чанка);
- загрузка эмбеддингов в Qdrant через proxyAPI.

Полная интеграция Docling и логика резюме будут доработаны в пункте 2 ДЗ.
Здесь пайплайн готов к расширению и уже выполняет базовую обработку.
"""

from pathlib import Path

from haystack import Document
from haystack.components.embedders import OpenAIDocumentEmbedder
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils.auth import Secret
from loguru import logger

from hay_v2_bot import config

# Поддерживаемые расширения
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".pptx", ".xlsx", ".html", ".md", ".txt"
}

# Размер чанка в символах (простое разбиение; Docling-чанкер — в пункте 2)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


def convert_with_docling(file_path: Path) -> str:
    """Конвертирует документ в Markdown через Docling.

    Импорт Docling ленивый: если библиотека не установлена (пункт 1 —
    архитектурный каркас), выбрасывается понятная ошибка.
    """
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:  # noqa: BLE001
        raise RuntimeError(
            "Библиотека docling не установлена. Она потребуется в пункте 2 ДЗ. "
            "Установите: pip install docling"
        ) from exc

    converter = DocumentConverter()
    result = converter.convert(str(file_path))
    markdown = result.document.export_to_markdown()
    logger.info(f"Docling: {file_path.name} → Markdown ({len(markdown)} симв.)")
    return markdown


def split_into_chunks(text: str) -> list[str]:
    """Простое разбиение текста на перекрывающиеся чанки."""
    text = (text or "").strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + CHUNK_SIZE, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == length:
            break
        start = end - CHUNK_OVERLAP
    return chunks


class IngestionPipeline:
    """Конвейер загрузки документов: файл → чанки → Qdrant."""

    def __init__(self, document_store) -> None:
        self.document_store = document_store
        self.embedder = OpenAIDocumentEmbedder(
            model=config.EMBEDDING_MODEL,
            api_key=Secret.from_token(config.PROXY_API_KEY),
            api_base_url=config.PROXY_API_BASE_URL,
        )
        logger.info("Инициализация IngestionPipeline (Docling + Qdrant)")

    def run(self, file_path: Path, user_id: str) -> dict:
        """Обрабатывает файл и сохраняет его чанки в Qdrant.

        Returns:
            {"file_name": имя, "chunks": количество чанков}
        """
        file_path = Path(file_path)
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Неподдерживаемый формат файла: {file_path.suffix}")

        markdown = convert_with_docling(file_path)
        chunks = split_into_chunks(markdown)
        if not chunks:
            logger.warning(f"Ingestion: файл {file_path.name} пуст после Docling")
            return {"file_name": file_path.name, "chunks": 0}

        documents = [
            Document(
                content=chunk,
                meta={
                    "type": "document_chunk",
                    "user_id": user_id,
                    "file_name": file_path.name,
                    "chunk_index": idx,
                },
            )
            for idx, chunk in enumerate(chunks)
        ]
        embedded = self.embedder.run(documents=documents)["documents"]
        self.document_store.write_documents(embedded, policy=DuplicatePolicy.SKIP)
        logger.info(
            f"Ingestion: {file_path.name} → {len(chunks)} чанков в Qdrant"
        )
        return {"file_name": file_path.name, "chunks": len(chunks)}
