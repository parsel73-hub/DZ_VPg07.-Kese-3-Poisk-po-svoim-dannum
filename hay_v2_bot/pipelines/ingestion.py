"""Пайплайн индексации документов (Docling → чанки → Qdrant).

Шаги обработки:
1. Docling конвертирует файл (PDF, DOCX и др.) в структуру документа.
2. HybridChunker разбивает документ на чанки с учётом заголовков и
   границ страниц (токенизатор — лёгкий, без тяжёлой нагрузки).
3. Каждый чанк эмбеддится через proxyAPI и сохраняется в Qdrant с
   метаданными: имя файла, номер чанка, номер страницы, заголовки.

Пайплайн используется ботом для обработки присланных пользователем
документов и для последующего RAG-поиска по содержимому.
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

# Токенизатор для HybridChunker. По умолчанию лёгкий all-MiniLM-L6-v2,
# который Docling скачивает один раз в кэш HF и дальше работает офлайн.
# Эмбеддинги при этом НЕ считаются локально — они идут через proxyAPI.
CHUNK_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_MAX_TOKENS = 512


def _require_docling():
    """Ленивый импорт Docling с понятной ошибкой при отсутствии."""
    try:
        from docling.chunking import HybridChunker
        from docling.document_converter import DocumentConverter
        from docling_core.transforms.chunker.tokenizer.huggingface import (
            HuggingFaceTokenizer,
        )
    except ImportError as exc:  # noqa: BLE001
        raise RuntimeError(
            "Библиотека docling не установлена. Установите: pip install docling"
        ) from exc
    return DocumentConverter, HybridChunker, HuggingFaceTokenizer


def convert_document(file_path: Path):
    """Конвертирует файл в Docling-структуру через Docling.

    Returns:
        Кортеж (docling_document, markdown_text).
    """
    DocumentConverter, _, _ = _require_docling()
    converter = DocumentConverter()
    result = converter.convert(str(file_path))
    doc = result.document
    markdown = doc.export_to_markdown()
    logger.info(
        f"Docling: {file_path.name} → структура "
        f"({doc.num_pages()} стр., Markdown {len(markdown)} симв.)"
    )
    return doc, markdown


def chunk_document(doc, file_name: str) -> list[dict]:
    """Разбивает Docling-документ на чанки с метаданными.

    Если чанкер Docling отключён (DOCLING_CHUNKER_ENABLED=false) или
    токенизатор недоступен, использует разбиение по символам.

    Возвращает список словарей: {"text", "page_no", "headings"}.
    """
    _, HybridChunker, HuggingFaceTokenizer = _require_docling()

    if not config.DOCLING_CHUNKER_ENABLED:
        return _fallback_char_chunks(doc, file_name)

    try:
        tokenizer = HuggingFaceTokenizer.from_pretrained(
            CHUNK_TOKENIZER, max_tokens=CHUNK_MAX_TOKENS
        )
        chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
        chunks: list[dict] = []
        for chunk in chunker.chunk(dl_doc=doc):
            meta = chunk.meta
            # Номер страницы: минимальный из prov элементов чанка.
            pages = [p.page_no for it in meta.doc_items for p in (it.prov or [])]
            page_no = min(pages) if pages else None
            chunks.append(
                {
                    "text": chunk.text,
                    "page_no": page_no,
                    "headings": list(meta.headings or []),
                    "file_name": file_name,
                }
            )
        logger.info(f"Docling: сформировано {len(chunks)} чанков")
        return chunks
    except Exception as exc:  # noqa: BLE001 — например, нет сети для токенизатора
        logger.warning(
            f"Docling: чанкер недоступен ({exc}), использую разбиение по символам"
        )
        return _fallback_char_chunks(doc, file_name)


def _fallback_char_chunks(doc, file_name: str) -> list[dict]:
    """Резервное разбиение по символам, если чанкер недоступен."""
    markdown = doc.export_to_markdown()
    chunk_size = 1000
    overlap = 100
    chunks: list[dict] = []
    start = 0
    length = len(markdown)
    while start < length:
        end = min(start + chunk_size, length)
        text = markdown[start:end].strip()
        if text:
            chunks.append(
                {"text": text, "page_no": None, "headings": [], "file_name": file_name}
            )
        if end == length:
            break
        start = end - overlap
    logger.info(f"Docling: сформировано {len(chunks)} чанков (резервное)")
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

        doc, markdown = convert_document(file_path)
        chunks = chunk_document(doc, file_path.name)
        if not chunks:
            logger.warning(f"Ingestion: файл {file_path.name} пуст после Docling")
            return {"file_name": file_path.name, "chunks": 0, "markdown": markdown}

        documents = [
            Document(
                content=chunk["text"],
                meta={
                    "type": "document_chunk",
                    "user_id": user_id,
                    "file_name": chunk["file_name"],
                    "chunk_index": idx,
                    "page_no": chunk["page_no"],
                    "headings": chunk["headings"],
                },
            )
            for idx, chunk in enumerate(chunks)
        ]
        embedded = self.embedder.run(documents=documents)["documents"]
        self.document_store.write_documents(embedded, policy=DuplicatePolicy.SKIP)
        logger.info(
            f"Ingestion: {file_path.name} → {len(chunks)} чанков в Qdrant"
        )
        return {
            "file_name": file_path.name,
            "chunks": len(chunks),
            "markdown": markdown,
        }
