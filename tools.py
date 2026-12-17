"""Инструменты (тулзы) Haystack-агента.

Каждый инструмент — обычная Python-функция с docstring: Haystack сам
превращает её в Tool со схемой параметров и описанием для LLM.
Добавлен логурu-логирование вызовов инструментов.

Инструменты:
- CatFactTool          — случайный факт о кошках (catfact.ninja)
- WeatherTool          — ПОГОДА по городу (open-meteo) — новый инструмент ДЗ
- DogImageTool         — случайная картинка собаки (dog.ceo)
- DogImageAnalyzerTool — отправка картинки в модель через proxyAPI (vision)
"""

import requests
from loguru import logger

from config import CHAT_MODEL, DOWNLOADS_DIR, PROXY_API_BASE_URL, PROXY_API_KEY

REQUEST_TIMEOUT = 30

WEATHER_CODES = {
    0: "ясно", 1: "преимущественно ясно", 2: "переменная облачность",
    3: "пасмурно", 45: "туман", 48: "изморозь",
    51: "легкая морось", 53: "морось", 55: "сильная морось",
    61: "небольшой дождь", 63: "дождь", 65: "ливень",
    71: "небольшой снег", 73: "снег", 75: "сильный снег",
    77: "снежные зёрна", 80: "небольшой ливневой дождь",
    81: "ливневой дождь", 82: "сильный ливень",
    85: "снежные ливни", 86: "сильный снежный ливень",
    95: "гроза", 96: "гроза с градом", 99: "гроза с сильным градом",
}


def get_weather(city: str) -> dict:
    """Текущая погода в городе по названию.

    Использует бесплатный API open-meteo: сначала геокодинг города,
    затем текущие метеоусловия (температура, ощущается как, влажность,
    ветер, описание условий).

    Args:
        city: Название города (например, "Москва" или "London").

    Returns:
        Словарь с ключом "result" (текст для пользователя) или "error".
    """
    logger.info(f"WeatherTool: запрос погоды для города '{city}'")
    try:
        geo_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "ru"},
            timeout=REQUEST_TIMEOUT,
        )
        geo_response.raise_for_status()
        geo = geo_response.json()

        if not geo.get("results"):
            logger.warning(f"WeatherTool: город '{city}' не найден")
            return {"result": f"Город '{city}' не найден. Уточните название."}

        place = geo["results"][0]
        forecast_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,apparent_temperature,"
                    "relative_humidity_2m,wind_speed_10m,weather_code"
                ),
                "timezone": "auto",
            },
            timeout=REQUEST_TIMEOUT,
        )
        forecast_response.raise_for_status()
        forecast = forecast_response.json()

        current = forecast["current"]
        description = WEATHER_CODES.get(current["weather_code"], "нет данных")
        location = ", ".join(
            p for p in (place.get("name"), place.get("country")) if p
        )
        result = (
            f"Погода в {location}: {description}, "
            f"температура {current['temperature_2m']}°C, "
            f"ощущается как {current['apparent_temperature']}°C, "
            f"влажность {current['relative_humidity_2m']}%, "
            f"ветер {current['wind_speed_10m']} м/с."
        )
        logger.info(f"WeatherTool: {result}")
        return {"result": result}
    except requests.RequestException as exc:
        logger.error(f"WeatherTool: ошибка API — {exc}")
        return {"error": f"Сервис погоды недоступен: {exc}"}


def get_cat_fact() -> dict:
    """Случайный факт о кошках с бесплатного API catfact.ninja.

    Returns:
        Словарь с ключом "result" (текст факта) или "error".
    """
    logger.info("CatFactTool: запрос факта о кошках")
    try:
        response = requests.get("https://catfact.ninja/fact", timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        fact = data["fact"]
        logger.info(f"CatFactTool: получен факт ({data.get('length')} симв.)")
        return {"result": fact}
    except requests.RequestException as exc:
        logger.error(f"CatFactTool: ошибка API — {exc}")
        return {"error": f"Сервис фактов о кошках недоступен: {exc}"}


def get_dog_image() -> dict:
    """Случайная картинка собаки с бесплатного API dog.ceo.

    Изображение скачивается и сохраняется локально, чтобы его можно было
    отправить в Telegram и в vision-модель.

    Returns:
        Словарь с ключом "result" (путь к файлу) или "error".
    """
    logger.info("DogImageTool: запрос случайной картинки собаки")
    try:
        dog_response = requests.get(
            "https://dog.ceo/api/breeds/image/random",
            timeout=REQUEST_TIMEOUT,
        )
        dog_response.raise_for_status()
        image_url = dog_response.json()["message"]

        image_response = requests.get(image_url, timeout=REQUEST_TIMEOUT)
        image_response.raise_for_status()
        file_path = DOWNLOADS_DIR / f"dog_{abs(hash(image_url)) % 10**8}.jpg"
        file_path.write_bytes(image_response.content)
        logger.info(f"DogImageTool: картинка сохранена — {file_path}")
        return {"result": str(file_path)}
    except requests.RequestException as exc:
        logger.error(f"DogImageTool: ошибка API — {exc}")
        return {"error": f"Сервис картинок собак недоступен: {exc}"}


def analyze_dog_image(image_path: str) -> dict:
    """Анализ картинки собаки через vision-модель proxyAPI.

    Определяет породу собаки на изображении и кратко рассказывает
    о её происхождении и истории выведения породы.

    Args:
        image_path: Путь к локальному файлу изображения (jpg/png).

    Returns:
        Словарь с ключом "result" (описание модели) или "error".
    """
    logger.info(f"DogImageAnalyzerTool: анализ изображения {image_path}")
    import base64
    from pathlib import Path

    try:
        path = Path(image_path)
        encoded = base64.b64encode(path.read_bytes()).decode()
        suffix = path.suffix.lstrip(".") or "jpeg"
        response = requests.post(
            f"{PROXY_API_BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {PROXY_API_KEY}"},
            json={
                "model": CHAT_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Определи породу собаки на картинке и кратко "
                                    "расскажи её историю: как порода появилась, "
                                    "для чего выводилась и её характерные черты. "
                                    "Ответь на русском языке в 4-6 предложениях."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/{suffix};base64,{encoded}"
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": 500,
            },
            timeout=90,
        ).raise_for_status().json()
        description = response["choices"][0]["message"]["content"]
        logger.info("DogImageAnalyzerTool: описание модели получено")
        return {"result": description}
    except Exception as exc:  # noqa: BLE001 — логируем любую ошибку анализа
        logger.error(f"DogImageAnalyzerTool: ошибка анализа — {exc}")
        return {"error": f"Не удалось проанализировать изображение: {exc}"}