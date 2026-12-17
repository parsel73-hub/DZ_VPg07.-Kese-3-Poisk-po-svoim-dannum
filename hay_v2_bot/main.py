"""Точка входа бота hay_v2_bot.

Запуск из корня проекта:
    python -m hay_v2_bot.main
"""

from hay_v2_bot.bot.telegram_bot import TelegramBot


def main() -> None:
    TelegramBot().run()


if __name__ == "__main__":
    main()
