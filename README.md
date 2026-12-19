# clip-maker-bot

A personal Telegram bot that turns a Twitch VOD link and a time range into a vertical 1080×1920, 60 fps clip with word-by-word subtitles.

![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-macOS-lightgrey?logo=apple&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-bot-26A5E4?logo=telegram&logoColor=white)

## Features

- **Clips from a VOD link**: send a `twitch.tv/videos/<id>` link with one or more time ranges, for example `1:23:10-1:24:00` or `12:01-12:40`.
- **Moment suggestions**: send a link without a range and the bot proposes up to 10 moments per page, ranked from viewer clips and chat activity spikes (laughter, caps, `!!!`). You pick the ones to render; nothing is cut until you confirm.
- **Partial downloads**: only the requested window is downloaded (HLS segments covering the range, with `yt-dlp --download-sections` as a fallback), not the whole VOD.
- **Vertical layout**: the streamer's webcam on top (1080×720) and the gameplay below (1080×1200). For a new channel the bot detects the webcam overlay, shows the proposed crop, and waits for your approval. Clips can also be rendered without a webcam.
- **Subtitles**: transcribed with faster-whisper using word timestamps. Captions use the Anton font with a black outline, highlight the current word in yellow, and mask profanity in the text with `***`.
- **Smart cuts**: long pauses are shortened, while loud reactions are kept.
- **Optional extras**: a subscribe overlay at the end of the clip, a hook review before rendering, and QA frames after rendering.
- **YouTube upload**: an optional button under a finished clip uploads it through the YouTube Data API.
- **Access control**: only Telegram user IDs listed in `ALLOWED_USER_IDS` can use the bot.
- **Background service**: install and update scripts run the bot as a macOS LaunchAgent.

The bot's chat interface is in Russian.

## Requirements

- macOS (Apple Silicon or Intel)
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.12 itself (Homebrew is not needed)
- Internet access

The install script downloads a static ffmpeg build into `assets/bin/`, the YuNet face-detection model into `assets/models/`, and the Anton font if it is missing. If the face model cannot be downloaded, face detection falls back to OpenCV's Haar cascade.

## Installation

```bash
git clone https://github.com/m-chugaev/clip-maker-bot.git
cd clip-maker-bot
cp .env.example .env
```

Set the two required values in `.env`:

```dotenv
BOT_TOKEN=123456:abc
ALLOWED_USER_IDS=111111111
```

`ALLOWED_USER_IDS` accepts one ID, a comma-separated list, or a JSON array.

Then install and start the service:

```bash
bash scripts/macos/install.sh
```

The script creates `.venv`, installs the package, downloads the assets, and starts the LaunchAgent `com.mikhailchugaev.clip-maker-bot`. Logs are written to `~/Library/Logs/ClipMakerBot/`; a `polling started` line means the bot is listening.

Run it manually from the repository root:

```bash
.venv/bin/python -m clipmaker
```

Update to the latest `main`:

```bash
bash scripts/macos/update.sh
```

## Usage

Send a link with one or more ranges, in the same message or the next one:

```text
https://www.twitch.tv/videos/123456789 1:23:10-1:24:00
12:01-12:40 0:10:02-0:10:40
```

- Times can be `m:ss` or `h:mm:ss`; `-`, `–`, and `—` all work as range separators.
- A range up to `MAX_CLIP_SECONDS` (180 s by default) is cut directly. A longer range is treated as a search window for moment suggestions.
- Ranges written as bare hours, such as `8-13` or `8ч-13ч`, limit the moment search to that part of the VOD.
- When the moment list is open, `3 -10 +20` moves the start and end of moment 3.
- `/start` shows a short help message.

### Webcam crop

When a channel has no saved crop, the bot samples frames, detects the face and overlay, and sends a preview with the proposed rectangle. **Подходит** saves the crop and starts rendering; **Без вебки** renders the gameplay full frame. You can also send a rectangle as text:

```text
0 314 397 223
0,266 400×222
0;266;400;222
```

### Commands

| Command | Description |
| --- | --- |
| `/crop <channel> <x> <y> <w> <h>` | Save a webcam crop for a channel. Also accepts `/crop <channel> x=0..397,y=314..537`. |
| `/nocam` | Render this clip without the webcam. `/nocam save` remembers it for the channel. |
| `/presets` | List saved channel presets. |
| `/overlay on\|off` | Turn the end subscribe overlay on or off. `+оверлей` / `-оверлей` in a message overrides the setting for that clip. |
| `/hookcheck on\|off` | Enable or disable the hook review card before rendering (off by default). |
| `/qaframes on\|off` | Send the three QA frames after each clip (off by default). |
| `/youtube` | Check the YouTube connection. |
| `/cancel` | Cancel the current pending question. A render that already started continues. |

While a clip is being prepared, the bot keeps one status message and edits it (queue, download, transcription, rendering progress). The message disappears when the clip is sent; on error it is replaced with the reason.

## Configuration

Settings are read from `.env` in the repository root.

| Variable | Default | Description |
| --- | --- | --- |
| `BOT_TOKEN` | — | Telegram bot token. Required. |
| `ALLOWED_USER_IDS` | — | Telegram user IDs allowed to use the bot. Required. |
| `WHISPER_MODEL` | `small` | faster-whisper model. |
| `WHISPER_LANGUAGE` | `en` | Transcription language. |
| `WHISPER_DEVICE` | `cpu` | Device for faster-whisper. |
| `WHISPER_COMPUTE_TYPE` | `int8` | Compute type for faster-whisper. |
| `OPENAI_BASE_URL` | `https://polza.ai/api/v1` | OpenAI-compatible chat API used to rank suggested moments and write hook titles. |
| `OPENAI_API_KEY` | empty | API key for that endpoint. Without it, the title falls back to a transcript phrase. |
| `OPENAI_MODEL` | `openai/gpt-4o-mini` | Model name for that endpoint. |
| `LOCAL_BOT_API_URL` | empty | URL of a local Telegram Bot API server, which raises the upload size limit. |
| `TELEGRAM_MAX_BYTES` | ~48 MB (~1.9 GB with a local Bot API server) | Maximum clip size sent to Telegram; larger files are re-encoded. |
| `FFMPEG_PATH` | empty | Custom ffmpeg binary. |
| `DATA_DIR` | `data/` | Directory for presets, cache, jobs, and output. |
| `TEMP_DIR` | `DATA_DIR/tmp` | Directory for temporary files. |
| `SUBSCRIBE_OVERLAY` | `0` | Add the end subscribe overlay by default. |
| `OVERLAY_MARGIN` | `260` | Overlay offset from the bottom, in pixels. |
| `MAX_CLIP_SECONDS` | `180` | Longest range cut as a single clip. |
| `SECTION_PAD_SECONDS` | `2` | Extra seconds downloaded before and after the requested range. |
| `VIDEO_CRF` | `18` | libx264 quality (lower is better). |
| `VIDEO_PRESET` | `slow` | libx264 preset. |
| `MAX_CANDIDATES` | `6` | Number of moment candidates. |
| `ANALYZE_MAX_SECONDS` | `36000` | Maximum VOD length analyzed for moments. |
| `YOUTUBE_CLIENT_SECRETS` | `DATA_DIR/youtube_client_secret.json` | OAuth client secrets for YouTube uploads. |
| `YOUTUBE_PRIVACY` | `private` | Privacy of uploaded videos: `private`, `unlisted`, or `public`. |

Optional settings also read from the environment or `.env`: `FONT_PATH`, `OVERLAY_PATH`, `SECTION_TAIL_SECONDS`, `CLIPMAKER_ROOT`, `ENV_FILE`, and `LOG_LEVEL`.

## YouTube upload

The **📤 На YouTube** button appears under a finished clip only when the OAuth client secrets file exists.

1. In Google Cloud Console, create a project and enable **YouTube Data API v3**.
2. Configure the OAuth consent screen and add yourself as a test user.
3. Create an OAuth client ID of type **Desktop app** and save the JSON as `data/youtube_client_secret.json`.
4. Run `uv run python scripts/youtube_auth.py`. It opens a browser and saves the token to `data/youtube_token.json`.
5. Send `/youtube` to the bot to confirm the connection.

Both JSON files are ignored by git. While the Google app is in testing and has not passed verification, uploads stay private.

## Development

```bash
uv venv --python 3.12 --managed-python
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest
```

End-to-end render of a local video and a short section of a public VOD:

```bash
.venv/bin/python scripts/e2e_render.py
```

```
src/clipmaker/   Bot, download, moment detection, editing, subtitles, rendering, YouTube upload
scripts/         macOS install/update scripts, YouTube auth, end-to-end render
assets/          Fonts, overlay video, and placeholders for downloaded binaries and models
reference/       Reference template files and preview frames
tests/           Test suite
```

## Limitations

- One render runs at a time; further requests wait in the queue.
- `/cancel` does not stop an ffmpeg process that has already started.
- Crops are stored in the pixels of the frame they were taken from and scaled for other resolutions.
- Moment analysis downloads chat messages and the clip list, not video or audio. Results are cached in `data/cache/<vod_id>/`.

## Security

Keep secrets in `.env` and `data/` only; both are ignored by git. Do not commit bot tokens, API keys, or OAuth files.

## Contributing

Issues and pull requests are welcome. Run `.venv/bin/python -m pytest` before submitting a change.

## License

[MIT](LICENSE) © 2026 Mikhail Chugaev
