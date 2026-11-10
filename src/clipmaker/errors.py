class ClipError(Exception):
    pass


class ConfigError(Exception):
    pass


def public_error(exc: BaseException) -> str:
    text = str(exc).strip()
    if not isinstance(exc, ClipError):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = lines[-1] if lines else exc.__class__.__name__
    text = " ".join(text.split())
    if len(text) > 200:
        text = text[:200].rstrip()
    return text or "сбой"
