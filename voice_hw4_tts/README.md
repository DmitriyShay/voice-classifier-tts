# Голосовой классификатор приоритета — ДЗ 4

Учебный кейс: английское голосовое сообщение → транскрипция → `urgent` / `not_urgent`. Три обученные модели, единое разбиение, метрики и разбор ошибок находятся в **`voice_priority.ipynb`**. Исходный набор: Pinna et al., [Multilingual speech dataset with urgency tone annotation](https://doi.org/10.5281/zenodo.17502378), CC BY 4.0. Английская часть — синтетическая, 40 примеров; система не предназначена для реальных экстренных сообщений.


## Запуск сервера и бота


```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Терминал 1, из корня проекта:

```bash
export VOICE_API_KEY='замените-на-случайный-секрет'
python -m uvicorn service.server:app --host 127.0.0.1 --port 8000
```

Терминал 2:

```bash
export TELEGRAM_BOT_TOKEN='токен-бота-из-BotFather'
export VOICE_API_KEY='тот-же-секрет'
export SERVER_URL='http://127.0.0.1:8000'
python bot.py
```


Боту отправляется именно Telegram **voice**, а не аудиофайл-документ; до 120 секунд и 20 МБ. Сервер хранит аудио во временном каталоге во время обработки и затем удаляет файлы.

## Пример для проверки без бота

- `data/demo.wav` — голосовой пример из Zenodo (тестовая часть).
- `data/demo_reference.txt` — исходная транскрипция.
- `data/demo_transcript.txt` — фактический результат PocketSphinx.
- `data/demo_server_response.json` — фактический ответ сервера: прогноз `urgent`, хотя правильный класс `not_urgent`. Это показанная ошибка, не пример успешной классификации.

Для повторения при работающем сервере:

```bash
curl -H "X-API-Key: $VOICE_API_KEY" -F "file=@data/demo.wav" http://127.0.0.1:8000/predict
python -m unittest discover -s tests -v
```


Для результатов и ограничений откройте `ОТЧЁТ_TTS.md`, для воспроизводимого эксперимента — `voice_priority_tts.ipynb`.




