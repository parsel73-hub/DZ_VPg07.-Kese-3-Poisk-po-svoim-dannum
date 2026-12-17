"""Telegram-бот персонального ассистента на Haystack Agent.

Запуск:  python telegram_bot.py
Команды: /start — приветствие, /help — справка, /clear — очистка истории.
"""

import os
import sys

from loguru import logger
from telebot import TeleBot
from telebot.types import Message

import config
from agent_core import AssistantAgent

# --- Настройка логурu ---
logger.remove()
logger.add(sys.stdout, level=config.LOGURU_LEVEL)
logger.add("bot.log", level=config.LOGURU_LEVEL, rotation="5 MB", encoding="utf-8")

bot = TeleBot(config.TELEGRAM_BOT_TOKEN, parse_mode=None)
assistant = AssistantAgent()


@bot.message_handler(commands=["start"])
def handle_start(message: Message) -> None:
    bot.send_message(
        message.chat.id,
        "Привет! Я Немо — твой персональный ассистент на Haystack Agent.\n\n"
        "Я помню контекст нашего диалога, знаю погоду в любом городе, "
        "расскажу факт о кошках и покажу (и опишу) собаку.\n\n"
        "Команды: /help — справка, /clear — очистить историю.",
    )


@bot.message_handler(commands=["help"])
def handle_help(message: Message) -> None:
    bot.send_message(
        message.chat.id,
        "Чем я могу помочь:\n"
        "• Погода: «какая погода в Сочи?»\n"
        "• Факт о кошках: «расскажи факт о кошках»\n"
        "• Собака: «покажи собаку и расскажи про породу»\n"
        "• Вопросы по нашей истории: «что я спрашивал раньше?»\n\n"
        "/clear — очистить историю диалога.",
    )


@bot.message_handler(commands=["clear"])
def handle_clear(message: Message) -> None:
    # Полная очистка коллекции памяти пользователя
    try:
        assistant.document_store.delete_documents(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.user_id", "operator": "==",
                     "value": str(message.chat.id)},
                    {"field": "meta.type", "operator": "==",
                     "value": "user_message"},
                ],
            },
        )
        bot.send_message(message.chat.id, "История диалога очищена. 🧹")
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Не удалось очистить историю: {exc}")
        bot.send_message(message.chat.id, "Не удалось очистить историю. Попробуй позже.")


@bot.message_handler(func=lambda m: True)
def handle_message(message: Message) -> None:
    user_id = str(message.chat.id)
    bot.send_chat_action(message.chat.id, "typing")
    try:
        reply = assistant.chat(user_id, message.text or "")
        answer = reply["text"] or "Не удалось сформировать ответ."
        dog_image_path = reply.get("dog_image_path")

        # Если агент вызвал get_dog_image — отправляем картинку с подписью
        if dog_image_path and os.path.exists(dog_image_path):
            with open(dog_image_path, "rb") as photo:
                bot.send_photo(message.chat.id, photo, caption=answer[:1024])
        else:
            bot.send_message(message.chat.id, answer)
    except Exception as exc:  # noqa: BLE001
        logger.exception(f"Ошибка обработки сообщения: {exc}")
        bot.send_message(message.chat.id, "Произошла ошибка. Попробуй ещё раз позже.")


if __name__ == "__main__":
    logger.info("Бот запущен, ожидаем сообщения...")
    bot.infinity_polling(skip_pending=True)