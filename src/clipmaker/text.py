ACCESS = "Нет доступа 🔒"
NEED_URL = "Сначала пришли ссылку на VOD 🔗"
BAD_URL = "Не понял ссылку. Нужна twitch.tv/videos/<id> 🔗"
BAD_RANGE = "Не понял диапазон. Пример: 1:23:10-1:24:00 или 8-13 ⏱"
BAD_CROP = "Не понял кроп. Пример: 0 314 397 223 📐"
NO_ACTIVE = "Сейчас нет активного запроса 🤷"
CANCELLED = "Отменено ✋"
STALE = "Кнопка устарела 🕰"
NO_PEAKS = "Явных пиков нет. Пришли диапазон 🔍"
PRESETS_EMPTY = "Пресетов пока нет 📭"
OVERLAY_ON = "Оверлей включён ✅"
OVERLAY_OFF = "Оверлей выключен 🚫"
OVERLAY_USAGE = "Напиши +оверлей или -оверлей 🎬"
HOOKCHECK_ON = "Проверка хука включена ✅"
HOOKCHECK_OFF = "Проверка хука выключена 🚫"
HOOKCHECK_USAGE = "Напиши /hookcheck on или off 🎬"
QAFRAMES_ON = "Кадры проверки включены ✅"
QAFRAMES_OFF = "Кадры проверки выключены 🚫"
QAFRAMES_USAGE = "Напиши /qaframes on или off 🖼"
PICK = "Выбери момент 👇"
NONE_SELECTED = "Ничего не выбрано 🤷"
NO_MORE = "Дальше ничего нет 📭"
BAD_MOMENT = "Нет такого номера 🔢"
NO_WEBCAM = "Без вебки 🎥"
YT_EMPTY = "Название пустое ✏️"
YT_MISSING = "Файла уже нет 🗂"
YT_NOT_CONFIGURED = "YouTube пока не настроен ⚙️"
YT_CONNECTED = "YouTube подключён ✅"
YT_NO_LOGIN = "Входа нет. Запусти scripts/youtube_auth.py 🔑"
YT_BUSY = "Уже грузится ⏳"
YT_NEED_TITLE = "Напиши название ✏️"
YT_NO_LOGIN_ERROR = "Нет входа в YouTube 🔑"
YT_LOGIN_EXPIRED = "Вход YouTube протух 🔑"
YT_NO_ID = "YouTube не вернул id 🤷"
DONE = "Готово ✅"
SHOOT = "Снять ✅"
EDIT_TITLE_BUTTON = "Название ✏️"
EDIT_HOOK_BUTTON = "Хук 🎬"
APPROVE_TITLE = "Напиши название, 3–8 слов ✏️"
APPROVE_HOOK = "Напиши секунду хука внутри куска 🎬"
APPROVE_BAD_TITLE = "Нужно от 3 до 8 слов ✏️"
APPROVE_BAD_HOOK = "Не понял секунду хука 🎬"
APPROVE_TIMEOUT = "Ждал решение слишком долго ⏳"
FRAME_HOOK = "Хук 🎬"
FRAME_MIDDLE = "Середина 👀"
FRAME_END = "Конец 🏁"
RESTART = "🔄 Перезапустить"
RESTARTED = "Запускаю снова 🔄"
ALREADY_RUNNING = "Уже идёт ⏳"
NO_MOMENTS = "Не разобрал моменты 😕"
CROP_OK = "Подходит"
CROP_OFF = "Без вебки"
HELP = (
    "Пришли ссылку и диапазон 🎬\n"
    "twitch.tv/videos/<id> 1:23:10-1:24:00\n"
    "Без диапазона покажу моменты, кнопки 1–10 ✨\n"
    "8-13 — поиск по часам ⏱\n"
    "3 -10 +20 — подвинуть момент ↔️\n"
    "Кроп: x y w h 📐\n"
    "/nocam — без вебки 🎥\n"
    "+оверлей / -оверлей 🔔\n"
    "/hookcheck — проверка хука 🎬\n"
    "/qaframes — кадры проверки 🖼\n"
    "/youtube — вход ▶️"
)


def say(body: str, *, emoji: str = "⚠️") -> str:
    text = " ".join((body or "").split())
    if not text:
        text = "Что-то пошло не так"
    if text[0].isalpha() and text[0].islower():
        text = text[0].upper() + text[1:]
    if _ends_with_emoji(text):
        return text
    return f"{text} {emoji}"


def _ends_with_emoji(value: str) -> bool:
    last = value.rstrip()[-1:]
    return bool(last) and ord(last) > 0x2100


def moments_title(channel: str) -> str:
    name = (channel or "").strip()
    if not name:
        return "Моменты"
    return f"{name[0].upper()}{name[1:]} · моменты"


def presets_text(rows: list[tuple[str, str]]) -> str:
    lines = ["Пресеты 📋"]
    lines.extend(f"{login} {key}" for login, key in rows)
    return "\n".join(lines)


def crop_prompt(channel: str, width: int, height: int, guess: str | None = None) -> str:
    name = (channel or "").strip()
    if name[:1].isalpha():
        name = name[0].upper() + name[1:]
    head = f"{name} {width}×{height}".strip()
    if not guess:
        return f"{head}\nНапиши кроп лица без чата: x y w h 📐"
    return f"{head}\n{guess} 📐"


def crop_saved(channel: str, x: int, y: int, w: int, h: int) -> str:
    return f"Кроп {channel}: {x},{y} {w}×{h} ✅"


def error_text(detail: str) -> str:
    return say(detail, emoji="❌")
