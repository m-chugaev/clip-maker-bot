from clipmaker.subs import (
    Word,
    ass_time,
    build_caption_ass,
    censor_word,
    chunk_words,
    dialogue_spans,
    quote_from_words,
    split_lines,
)

CASES = {
    "fuck": "***",
    "FUCKING": "***",
    "fucked": "***",
    "fucking,": "***,",
    "shit": "***",
    "bitch": "***",
    "ass": "***",
    "asshole": "***",
    "damn": "***",
    "dick": "***",
    "pussy": "***",
    "cunt": "***",
    "motherfucker": "***",
    "bullshit": "***",
    "nigger": "***",
    "nigga": "***",
    "fuck-ass": "***-***",
    "Fuck-Ass!": "***-***!",
    "class": "class",
    "pass": "pass",
    "glass": "glass",
    "assistant": "assistant",
    "assessment": "assessment",
    "hello": "hello",
    '"fuck"': '"***"',
    "what": "what",
}


def test_censor_words():
    for source, expected in CASES.items():
        assert censor_word(source) == expected


def test_chunks_are_one_to_three_words():
    words = []
    for index in range(10):
        start = index * 0.2
        words.append(Word(start, start + 0.15, f"w{index}"))
    chunks = chunk_words(words)
    assert chunks
    assert all(1 <= len(chunk) <= 3 for chunk in chunks)
    assert sum(len(chunk) for chunk in chunks) == 10
    assert [len(chunk) for chunk in chunks] == [3, 3, 3, 1]


def test_gap_and_sentence_split():
    words = [
        Word(0.0, 0.2, "wait."),
        Word(0.3, 0.5, "next"),
        Word(1.2, 1.4, "later"),
    ]
    chunks = chunk_words(words, gap=0.45)
    assert [len(chunk) for chunk in chunks] == [1, 1, 1]


def test_ass_karaoke_censor_and_timing():
    words = [
        Word(0.20, 0.40, "this"),
        Word(0.40, 0.70, "is"),
        Word(0.70, 1.00, "fucking"),
        Word(1.00, 1.30, "rough"),
        Word(2.00, 2.30, "still"),
    ]
    ass = build_caption_ass(words, "demo", 3.0)
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1920" in ass
    assert "Fontname" in ass
    assert "Anton,72" in ass
    assert "Anton" in ass
    assert ",1,6,2,8,48,48,728,1" in ass
    assert ",728,1" in ass
    assert r"{\c&H0000FFFF&\3c&H00000000&}" in ass
    assert "fucking" not in ass.lower()
    assert "***" in ass
    assert r"{\c&H0000FFFF&" in ass
    spans = dialogue_spans(ass)
    assert spans
    times = []
    for start, end, payload in spans:
        assert ass_time(0) == "0:00:00.00"
        times.append((start, end))
        if "***" in payload:
            assert "fucking" not in payload.lower()
    for (start, end), (next_start, _next_end) in zip(times, times[1:]):
        assert start <= end
        assert end <= next_start


def test_hook_lines_sit_lower_and_later_lines_use_the_seam():
    words = [
        Word(0.2, 0.5, "hook"),
        Word(0.5, 0.8, "line"),
        Word(3.4, 3.7, "later"),
        Word(3.7, 4.0, "line"),
    ]
    ass = build_caption_ass(words, "demo", 5.0)
    hook = [line for line in ass.splitlines() if line.startswith("Dialogue:") and ",0,0,816,," in line]
    later = [line for line in ass.splitlines() if line.startswith("Dialogue:") and ",0,0,0,," in line]
    assert hook and later
    assert split_lines(["into", "the", "fire"])[-1][-1] != "the"


def test_quote_is_censored_and_short():
    words = [Word(0, 0.2, "fucking"), Word(0.2, 0.4, "hello"), Word(0.4, 0.6, "there")]
    assert quote_from_words(words, limit=2) == "*** hello"
