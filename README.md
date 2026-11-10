# clip-maker-bot

Личный Telegram-бот. Из ссылки на Twitch VOD и диапазона времени делает вертикальный ролик 1080×1920, 60 fps, с субтитрами.

Бот молчит, пока нет результата или ошибки. Доступ только у `ALLOWED_USER_IDS`.

## Что нужно на Mac mini

- macOS, Apple Silicon или Intel
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python ставит сам, Homebrew не нужен)
- интернет

ffmpeg и шрифт Anton скрипт скачивает сам: статический ffmpeg в `assets/bin/`, Anton (OFL) в `assets/fonts/`.

## Установка

```bash
git clone <этот репозиторий> clip-maker-bot
cd clip-maker-bot
cp .env.example .env
```

В `.env` обязательны только токен и id:

```bash
BOT_TOKEN=123456:abc
ALLOWED_USER_IDS=111111111
```

`ALLOWED_USER_IDS` принимает одно число, список через запятую или JSON: `111`, `111,222`, `[111,222]`.

Дальше:

```bash
bash scripts/macos/install.sh
```

Скрипт создаёт `.venv` командой `uv venv --python 3.12 --managed-python --allow-existing` и при повторном запуске оставляет уже существующее окружение. Дальше ставит зависимости, шрифт и ffmpeg, затем поднимает LaunchAgent `com.mikhailchugaev.clip-maker-bot`. Логи: `~/Library/Logs/ClipMakerBot/`. В логе строка `polling started` значит, что бот слушает Telegram.

Ручной запуск из корня репозитория:

```bash
.venv/bin/python -m clipmaker
```

Обновление:

```bash
bash scripts/macos/update.sh
```

`bootout` дожидается выгрузки агента, `bootstrap` повторяется, если система ещё не отпустила сервис.

## Сообщения боту

Один или несколько фрагментов в том же сообщении или следующим:

```text
https://www.twitch.tv/videos/123456789 1:23:10-1:24:00
12:01-12:40 0:10:02-0:10:40
```

Подходят `m:ss` и `h:mm:ss`, тире `-`, `–`, `—`.

Кроп вебки, если для канала его ещё нет. Бот пришлёт кадр и размер исходника. Ответ — координаты в этом кадре:

```text
0 314 397 223
```

То же самое командой, сразу в пресет:

```text
/crop realkatieb 0 314 397 223
/crop realkatieb x=0..397,y=314..537
```

На 1080p раньше использовались прямоугольники `0,314 397×223` и `0,293 445×251`. Их нужно записать на свой логин канала, бот сам канал не угадывает.

`/nocam` — этот ролик без вебки, игра на весь кадр 1080×1920. `/nocam save` запоминает это для канала.

`/presets` — список. `/cancel` — сбросить незакрытый вопрос. Уже поставленный в очередь рендер доедет.

Оверлей подписки в конце ролика:

```text
+оверлей
-оверлей
/overlay on
/overlay off
```

Флаг в тексте сильнее настройки. Без флага берётся `/overlay`, иначе `SUBSCRIBE_OVERLAY` (по умолчанию выключен).

Без диапазона бот не режет сам. Он предлагает моменты кнопками: время и короткая цитата. Ролик начнётся только после нажатия.

## Как режется видео

Скачивается только запрошенный кусок через `yt-dlp --download-sections`, плюс небольшой запас спереди и сзади. Весь VOD не качается.

У Twitch нарезка часто начинается с предыдущего ключевого кадра, а лишнее прячется в edit list mp4. Декодирование через ffmpeg видит уже запрошенное окно. Если файл всё же длиннее запроса больше чем на 0,35 с, лишнее считается опережением и отрезается. Звук для faster-whisper снимается с этого же окна (`-ss` после `-i`), не со всего VOD, иначе субтитры разъезжаются.

Кадр:

- 1080×1920, 60 fps, `libx264` CRF 18, preset `slow`, AAC 160k
- вебка сверху 1080×720: прямоугольник кропа, растянутый в этот слот
- игра снизу 1080×1200: исходник масштабируется по высоте 1200 и кропается по центру
- без вебки исходник закрывает весь 1080×1920
- размытых полос и 16:9 на выходе нет

Субтитры: faster-whisper, `word_timestamps`, `vad_filter`, язык `WHISPER_LANGUAGE` (по умолчанию `en`). Anton, чёрная обводка, текущее слово жёлтое, фразы по 1–4 слова, строка у стыка вебки и игры. Мат в тексте заменяется на `***`, звук не трогается.

Оверлей `assets/subscribe_default.mp4`: chromakey, despill, обрезка по содержимому, низ кадра, отступ 260 px. Конец анимации совпадает с концом ролика.

Файл больше лимита Bot API (около 48 МБ) пережимается. Свой сервер Bot API:

```bash
LOCAL_BOT_API_URL=http://127.0.0.1:8081
```

Тогда лимит около 1,9 ГБ, пока в `.env` явно не задан `TELEGRAM_MAX_BYTES`.

Очередь одна. Временные файлы удаляются после ролика и при старте, если им больше суток.

## Моменты без автонарезки

Если диапазона нет:

- чат VOD через Twitch GQL `VideoCommentsByOffsetOrCursor`, страницы по `contentOffsetSeconds` (курсор не используется: на нём `IntegrityCheckFailed`)
- аудио целиком, формат `Audio_Only` или самый лёгкий, не видео
- окна по 30 с: скорость чата к своей базе, доля смеха (LOL, LMAO, KEKW, OMEGALUL, ICANT и похожие), всплески RMS через ffmpeg `astats`
- вокруг верхних окон распознаётся только этот кусок звука
- если задан `OPENAI_API_KEY`, порядок и цитата уточняются через OpenAI-совместимый API (`OPENAI_BASE_URL`, по умолчанию `https://polza.ai/api/v1`, модель `openai/gpt-4o-mini`)

Длиннее `ANALYZE_MAX_SECONDS` (по умолчанию 10 часов) бот не разбирает и просит диапазон.

## .env

Смотри `.env.example`.

```bash
BOT_TOKEN=
ALLOWED_USER_IDS=
WHISPER_MODEL=small
WHISPER_LANGUAGE=en
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
OPENAI_BASE_URL=https://polza.ai/api/v1
OPENAI_API_KEY=
OPENAI_MODEL=openai/gpt-4o-mini
LOCAL_BOT_API_URL=
FFMPEG_PATH=
DATA_DIR=
SUBSCRIBE_OVERLAY=0
OVERLAY_MARGIN=260
MAX_CLIP_SECONDS=180
SECTION_PAD_SECONDS=2
VIDEO_CRF=18
VIDEO_PRESET=slow
MAX_CANDIDATES=6
ANALYZE_MAX_SECONDS=36000
```

Секреты только в `.env`. В git его нет.

## Проверки

```bash
uv venv --python 3.12 --managed-python
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest
```

Сквозной рендер локального ролика и короткого куска публичного VOD:

```bash
.venv/bin/python scripts/e2e_render.py
```

## Ограничения

- Один ролик за раз. Пока идёт рендер, следующие стоят в очереди.
- `/cancel` не убивает ffmpeg, который уже стартовал.
- Кроп хранится в пикселях кадра, с которого его снимали. Другое разрешение масштабируется от `ref_width` / `ref_height`.
- Если yt-dlp отдаст сегмент сильно короче запроса, бот остановится с ошибкой, а не сдвинет субтитры наугад.
- Разбор моментов качает всю аудиодорожку и чат. Видео целиком при этом не качается, но длинный VOD всё равно занимает время и место.
- Без `OPENAI_API_KEY` моменты сортируются только по чату и громкости.
- AmneziaVPN отдельно не настраивается: Twitch идёт через VPN, polza.ai — мимо, как у тебя уже настроено.
