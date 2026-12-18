"""Telegram-бота второй версии (модульная архитектура).

Связывает Telegram-интерфейс с пайплайнами:
- GenerationPipeline — обработка текстовых сообщений (RAG + Agent);
- IngestionPipeline  — обработка файлов через Docling (Docling → чанки → Qdrant);
- DocumentSummarizer — краткое резюме файла после обработки;
- ConversationContext — память диалога и документов в Qdrant.
"""

import os
import sys
from pathlib import Path

from loguru import logger
from telebot import TeleBot
from telebot.types import Message

from hay_v2_bot import config
from hay_v2_bot.components.context import ConversationContext
from hay_v2_bot.components.summarizer import DocumentSummarizer
from hay_v2_bot.pipelines.generation import GenerationPipeline
from hay_v2_bot.pipelines.ingestion import SUPPORTED_EXTENSIONS, IngestionPipeline

# --- Настройка логурu ---
logger.remove()
logger.add(sys.stdout, level=config.LOGURU_LEVEL)
logger.add("bot.log", level=config.LOGURU_LEVEL, rotation="5 MB", encoding="utf-8")


class TelegramBot:
    """Обёртка над Telegram-клиентом с пайплайнами Haystack."""

    def __init__(self) -> None:
        self.bot = TeleBot(config.TELEGRAM_BOT_TOKEN, parse_mode=None)
        self.context = ConversationContext()
        self.generation = GenerationPipeline()
        self.ingestion = IngestionPipeline(self.context.document_store)
        self.summarizer = DocumentSummarizer()

        self._register_handlers()

    # ------------------------------------------------------------------
    # Команды
    # ------------------------------------------------------------------
    def _register_handlers(self) -> None:
        self.bot.message_handler(commands=["start"])(self.handle_start)
        self.bot.message_handler(commands=["help"])(self.handle_help)
        self.bot.message_handler(commands=["clear"])(self.handle_clear)
        self.bot.message_handler(content_types=["document"])(self.handle_document)
        self.bot.message_handler(func=lambda m: True)(self.handle_message)

    def handle_start(self, message: Message) -> None:
        self.bot.send_message(
            message.chat.id,
            "Привет! Я Немо — твой персональный ассистент на Haystack Agent.\n\n"
            "Я помню контекст нашего диалога, знаю погоду в любом городе, "
            "расскажу факт о кошках и покажу (и опишу) собаку.\n\n"
            "Команды: /help — справка, /clear — очистить историю.",
        )

    def handle_help(self, message: Message) -> None:
        self.bot.send_message(
            message.chat.id,
            "Чем я могу помочь:\n"
            "• Погода: «какая погода в Сочи?»\n"
            "• Факт о кошках: «расскажи факт о кошках»\n"
            "• Собака: «покажи собаку и расскажи про породу»\n"
            "• Вопросы по нашей истории: «что я спрашивал раньше?»\n"
            "• Файлы: пришли PDF/DOCX — я изучу его и отвечу по содержимому\n\n"
            "/clear — очистить историю диалога и документы.",
        )

    def handle_clear(self, message: Message) -> None:
        try:
            self.context.clear_user_memory(str(message.chat.id))
            self.bot.send_message(message.chat.id, "История диалога очищена. 🧹")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Не удалось очистить историю: {exc}")
            self.bot.send_message(
                message.chat.id, "Не удалось очистить историю. Попробуй позже."
            )

    # ------------------------------------------------------------------
    # Файлы
    # ------------------------------------------------------------------
    def handle_document(self, message: Message) -> None:
        user_id = str(message.chat.id)
        document = message.document
        file_name = document.file_name or "document"
        suffix = Path(file_name).suffix.lower()

        if suffix not in SUPPORTED_EXTENSIONS:
            self.bot.send_message(
                message.chat.id,
                f"Формат {suffix or 'без расширения'} пока не поддерживается.",
            )
            return

        self.bot.send_message(
            message.chat.id,
            "Файл получен. Запускаю анализ и сохранение. "
            "Это может занять немного времени…",
        )

        try:
            file_info = self.bot.get_file(document.file_id)
            downloaded = self.bot.download_file(file_info.file_path)
            local_path = config.DOWNLOADS_DIR / file_name
            local_path.write_bytes(downloaded)

            result = self.ingestion.run(local_path, user_id)
            self.bot.send_message(
                message.chat.id,
                "Готово. Я изучил этот файл, теперь можем его обсудить. "
                f"({result['chunks']} фрагментов)",
            )

            # Краткое резюме содержимого файла (ровно одно предложение),
            # используя уже полученный из Docling markdown (без повторной
            # конвертации файла).
            try:
                summary = self.summarizer.summarize(
                    result.get("markdown", ""), file_name
                )
                self.bot.send_message(message.chat.id, summary)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Резюме недоступно: {exc}")
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"Ошибка обработки файла: {exc}")
            self.bot.send_message(
                message.chat.id, "Не удалось обработать файл. Попробуй позже."
            )

    # ------------------------------------------------------------------
    # Текст
    # ------------------------------------------------------------------
    def handle_message(self, message: Message) -> None:
        user_id = str(message.chat.id)
        self.bot.send_chat_action(message.chat.id, "typing")
        try:
            text = message.text or ""
            # 1. Достаём контекст до сохранения текущего сообщения
            context = self.context.get_relevant_context(user_id, text)
            # 2. Сохраняем сообщение пользователя
            self.context.save_user_message(user_id, text)
            # 3. Релевантные чанки загруженных документов (RAG по файлам)
            document_context = self.context.get_document_context(user_id, text)
            # 4. Генерируем ответ через пайплайн
            reply = self.generation.run(
                text, context=context, document_context=document_context
            )
            answer = reply["text"] or "Не удалось сформировать ответ."
            dog_image_path = reply.get("dog_image_path")

            if dog_image_path and os.path.exists(dog_image_path):
                with open(dog_image_path, "rb") as photo:
                    self.bot.send_photo(
                        message.chat.id, photo, caption=answer[:1024]
                    )
            else:
                self.bot.send_message(message.chat.id, answer)
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"Ошибка обработки сообщения: {exc}")
            self.bot.send_message(
                message.chat.id, "Произошла ошибка. Попробуй ещё раз позже."
            )

    def run(self) -> None:
        logger.info("Бот запущен, ожидаем сообщения...")
        self.bot.infinity_polling(skip_pending=True)
