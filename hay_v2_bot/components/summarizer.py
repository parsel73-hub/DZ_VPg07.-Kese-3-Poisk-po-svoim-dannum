"""Генерация краткого резюме содержимого документа.

После успешной обработки файла бот отправляет пользователю одно
короткое резюме (ровно одно предложение) о содержимом документа.
Резюме формируется через чат-модель proxyAPI.
"""

from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils.auth import Secret
from loguru import logger

from hay_v2_bot import config

SUMMARY_SYSTEM_PROMPT = (
    "Ты составляешь очень краткое резюме документа. Ответь РОВНО ОДНИМ "
    "предложением на русском языке, которое описывает, о чём этот документ "
    "и какие основные темы в нём раскрываются. Не используй списки, не "
    "добавляй вступительных слов."
)


class DocumentSummarizer:
    """Создаёт одно-предложенческое резюме по тексту документа."""

    def __init__(self) -> None:
        self.generator = OpenAIChatGenerator(
            model=config.CHAT_MODEL,
            api_key=Secret.from_token(config.PROXY_API_KEY),
            api_base_url=config.PROXY_API_BASE_URL,
        )

    def summarize(self, text: str, file_name: str = "") -> str:
        """Возвращает одно предложение-резюме по тексту документа."""
        text = (text or "").strip()
        if not text:
            return "Документ обработан, но текст для резюме пуст."

        # Ограничиваем вход, чтобы не раздувать запрос к LLM
        excerpt = text[:4000]
        prompt = (
            f"Файл: {file_name}\n\n" if file_name else ""
        ) + f"Содержимое документа:\n{excerpt}"

        result = self.generator.run(
            messages=[
                ChatMessage.from_system(SUMMARY_SYSTEM_PROMPT),
                ChatMessage.from_user(prompt),
            ]
        )
        reply = result["replies"][0].text.strip() if result.get("replies") else ""
        reply = self._ensure_one_sentence(reply)
        logger.info(f"Резюме сгенерировано ({len(reply)} симв.)")
        return reply or "Документ обработан и сохранён в базу знаний."

    @staticmethod
    def _ensure_one_sentence(text: str) -> str:
        """Оставляет ровно одно предложение из ответа модели.

        Нормализует пробелы/переводы строк, берёт первое предложение
        (до первой точки/восклицательного/вопросительного знака с
        учётом возможных сокращений) и гарантирует завершающую точку.
        """
        import re

        text = " ".join((text or "").split()).strip()
        if not text:
            return ""
        # Берём первое предложение: до знака конца предложения, за которым
        # идёт пробел/конец строки или конец текста.
        match = re.match(r"^(.*?[.!?…])(?:\s|$)", text)
        sentence = match.group(1) if match else text
        sentence = sentence.strip()
        if sentence and sentence[-1] not in ".!?…":
            sentence += "."
        return sentence
