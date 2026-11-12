# Clip template reference — 12.11.2026

Reference material from the approved clip-generation template of 12.11 (12 November 2026).

Reference clip: `kai_3217.mp4` (1080×1920, 60 fps, 45.9 s). The video itself is not included; use the preview frames and sidecar files below.

## Layout

- Tools and sidecar files live in this folder.
- The chroma-key subscribe overlay is at `assets/overlays/subscribe_default.mp4` (repo root relative).
- Preview frames of the approved reference clip are in `previews/`.

## Files in this folder

| File | Role |
| --- | --- |
| `make_subs.py` | Subtitle generation tool used for the reference clip |
| `add_end_overlay.py` | End-card overlay tool (Python) |
| `add_end_overlay.sh` | Wrapper script for the end overlay |
| `filter_kai3217.txt` | ffmpeg filter graph for the reference edit |
| `kai3217.ass` | Subtitles (ASS) for the reference clip |
| `kai3217_words.json` | Word-level timestamps |
| `kai3217_final_transcript.json` | Final transcript used for the cut |
| `upload_3217.txt` | Title, description, and tags for the reference clip |
| `previews/final_v3_t0p1.jpg` | Preview frame (~0.1 s, hook) |
| `previews/final_v3_t1p6.jpg` | Preview frame (~1.6 s, title card) |
| `previews/final_v3_t2p9.jpg` | Preview frame (~2.9 s) |
| `previews/final_v3_t3p2.jpg` | Preview frame (~3.2 s) |
| `previews/final_v3_t8p5.jpg` | Preview frame (~8.5 s) |
| `previews/final_v3_t40p5.jpg` | Preview frame (~40.5 s, ending) |

## Related asset (outside this folder)

- `assets/overlays/subscribe_default.mp4` — chroma-key subscribe overlay (~254 KB)
