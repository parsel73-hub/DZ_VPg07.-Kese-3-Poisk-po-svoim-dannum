"""Пайплайн генерации ответа (RAG) на Haystack Agent.

Собирает агента:
- OpenAIChatGenerator через proxyAPI (base_url + ключ proxyAPI);
- инструменты (погода, факты о кошках, собаки, анализ картинки собаки);
- системный промпт Немо.

Перед запуском агента в сообщение пользователя подмешивается контекст
диалога из Qdrant (см. ConversationContext).
"""

from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.tools import create_tool_from_function
from haystack.utils.auth import Secret
from loguru import logger

from hay_v2_bot import config
from hay_v2_bot.components.tools import (
    analyze_dog_image,
    get_cat_fact,
    get_dog_image,
    get_weather,
)
from hay_v2_bot.prompts import MEMORY_CONTEXT_TEMPLATE, SYSTEM_PROMPT


class GenerationPipeline:
    """Конвейер генерации ответа: инструменты + агент Haystack."""

    def __init__(self) -> None:
        # --- Инструменты ---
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

        # --- Агент Haystack ---
        logger.info("Инициализация GenerationPipeline (proxyAPI)")
        self.agent = Agent(
            chat_generator=self.chat_generator,
            system_prompt=SYSTEM_PROMPT,
            tools=self.tools,
        )

    def run(self, text: str, context: str = "", document_context: str = "") -> dict:
        """Запускает агента с учётом контекста диалога и документов.

        Args:
            text: сообщение пользователя.
            context: релевантные фрагменты прошлого диалога (может быть пуст).
            document_context: релевантные чанки загруженных документов (может быть пуст).

        Returns:
            {"text": ответ агента, "dog_image_path": путь к картинке или None}
        """
        from haystack.dataclasses import ChatMessage

        context_block = ""
        if context:
            context_block += MEMORY_CONTEXT_TEMPLATE.format(context=context) + "\n\n"
        if document_context:
            context_block += (
                "Содержимое загруженных пользователем документов:\n"
                f"{document_context}\n\n"
                "Используй эти данные, если они релевантны вопросу."
            )

        user_message = text
        if context_block:
            user_message = context_block + f"\n\nСообщение: {text}"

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

        dog_image_path = self._extract_dog_image(messages)
        return {
            "text": result["last_message"].text or "",
            "dog_image_path": dog_image_path,
        }

    @staticmethod
    def _extract_dog_image(messages) -> str | None:
        """Ищет путь к картинке среди результатов get_dog_image."""
        import json

        def _extract_path(tool_result: object) -> str | None:
            if isinstance(tool_result, dict):
                value = tool_result.get("result")
                return (
                    value
                    if isinstance(value, str) and value.endswith((".jpg", ".png", ".jpeg"))
                    else None
                )
            if isinstance(tool_result, str):
                try:
                    return _extract_path(json.loads(tool_result))
                except (json.JSONDecodeError, ValueError):
                    return (
                        tool_result
                        if tool_result.endswith((".jpg", ".png", ".jpeg"))
                        else None
                    )
            return None

        for message in messages:
            for tool_result in message.tool_call_results or []:
                if (
                    tool_result.origin.tool_name == "get_dog_image"
                    and not tool_result.error
                ):
                    return _extract_path(tool_result.result)
        return None
