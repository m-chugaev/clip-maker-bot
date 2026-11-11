from clipmaker.download import PROGRESS_TEMPLATE, section_download_command
from clipmaker.progress import (
    ChatEditGate,
    EditThrottle,
    clip_percent,
    format_failure,
    format_status,
    parse_ffmpeg_progress_line,
    parse_ytdlp_percent,
    progress_bar,
)


def test_progress_bar_matches_the_45_percent_example():
    assert progress_bar(0) == "░░░░░░░░ 0%"
    assert progress_bar(45) == "▓▓▓▓░░░░ 45%"
    assert progress_bar(100) == "▓▓▓▓▓▓▓▓ 100%"


def test_status_checklist_highlights_the_current_stage():
    body = format_status(
        index=1,
        total=3,
        channel="real<katieb>",
        start="1:23:10",
        end="1:24:00",
        elapsed=12,
        stage="render",
        percent=45,
    )
    lines = body.splitlines()
    assert lines[0] == "Клип 1/3 · real&lt;katieb&gt; · 1:23:10–1:24:00 · 0:12"
    assert lines[1] == "✅ ⏳ в очереди"
    assert lines[2] == "✅ 📥 скачиваю кусок"
    assert lines[3] == "✅ 🎙 распознаю речь"
    assert lines[4] == "<b>🎬 монтаж ▓▓▓▓░░░░ 45%</b>"
    assert lines[5] == "📤 отправляю"
    assert "✅" not in lines[5]
    speech = format_status(
        index=2,
        total=3,
        channel="kate",
        start="0:10",
        end="0:20",
        elapsed=65,
        stage="speech",
    )
    assert "1:05" in speech.splitlines()[0]
    assert "<b>🎙 распознаю речь</b>" in speech
    assert "▓" not in speech


def test_status_accepts_a_custom_title_and_stages():
    body = format_status(
        index=1,
        total=1,
        channel="kate",
        start="0:00",
        end="1:00:00",
        elapsed=5,
        stage="chat",
        percent=45,
        title="kate · моменты",
        stages=(
            ("clips", "📎 клипы зрителей"),
            ("chat", "💬 чат"),
            ("rank", "🔥 отбор"),
        ),
        percent_keys=frozenset({"clips", "chat"}),
    )
    lines = body.splitlines()
    assert lines[0] == "kate · моменты · 0:05"
    assert lines[1] == "✅ 📎 клипы зрителей"
    assert lines[2] == "<b>💬 чат ▓▓▓▓░░░░ 45%</b>"
    assert lines[3] == "🔥 отбор"
    chat = format_status(
        index=1,
        total=1,
        channel="kate",
        start="0:00",
        end="10:35:00",
        elapsed=9,
        stage="chat",
        title="kate · моменты",
        stages=(
            ("clips", "📎 клипы зрителей"),
            ("chat", "💬 чат"),
            ("rank", "🔥 отбор"),
        ),
        detail="4:12:00 / 10:35:00",
    )
    assert "<b>💬 чат: 4:12:00 / 10:35:00</b>" in chat
    assert "▓" not in chat
    failed = format_failure(
        index=1,
        total=1,
        channel="kate",
        start="0:00",
        end="1:00:00",
        reason="чат недоступен",
        title="kate · моменты",
    )
    assert failed == "kate · моменты\n❌ чат недоступен"


def test_failure_line_is_short():
    body = format_failure(
        index=1,
        total=1,
        channel="a&b",
        start="0:01",
        end="0:08",
        reason="ffmpeg could not be found",
    )
    assert body == "Клип 1/1 · a&amp;b · 0:01–0:08\n❌ ffmpeg could not be found"


def test_chat_edit_gate_is_shared_and_honors_retry_after():
    gate = ChatEditGate(5)
    assert gate.claim(0, 1, "a") == "send"
    assert gate.claim(1, 2, "b") == "wait"
    assert gate.claim(1, 1, "a") == "wait"
    gate.commit(1)
    assert gate.claim(4.9, 1, "a") == "same"
    assert gate.claim(5, 2, "b") == "send"
    gate.block(5, 325)
    assert gate.claim(6, 1, "c") == "blocked"
    assert gate.claim(330, 1, "c") == "send"
    gate.block(100, 10)
    assert gate.blocked_until == 330


def test_edit_throttle_spaces_updates():
    throttle = EditThrottle(2.5)
    assert throttle.allow(0) is True
    assert throttle.allow(1.0) is False
    assert throttle.allow(2.5) is True
    assert throttle.allow(2.6, force=True) is True
    assert throttle.allow(2.7) is False
    assert throttle.allow(5.2) is True


def test_ffmpeg_and_ytdlp_progress_parsers():
    assert parse_ffmpeg_progress_line("out_time=00:00:04.500000") == 4.5
    assert parse_ffmpeg_progress_line("out_time_us=4500000") == 4.5
    assert clip_percent(4.5, 10) == 45
    assert parse_ytdlp_percent("download:  45.2%") == 45.2
    assert parse_ytdlp_percent("[download]  12.0% of 3.00MiB") == 12.0
    assert parse_ytdlp_percent("download: NA%") is None
    cmd, _start, _end = section_download_command(
        "python",
        "https://www.twitch.tv/videos/15",
        1,
        3,
        "out.%(ext)s",
        pad=0,
        tail=0,
        ffmpeg="/opt/ffmpeg",
        progress=True,
    )
    assert cmd[cmd.index("--progress-template") + 1] == PROGRESS_TEMPLATE
    assert "--newline" in cmd
    assert "--no-progress" not in cmd
