import json
import logging

from clipmaker.edit import hook_title
from clipmaker.subs import Word
from clipmaker.titles import SYSTEM, choose_hook_title, llm_hook_title


def _words() -> list[Word]:
    tokens = ["might", "have", "a", "problem", "with", "road", "rage", "I"]
    return [Word(index * 0.2, index * 0.2 + 0.15, token) for index, token in enumerate(tokens)]


def test_prompt_asks_for_three_to_five_words():
    assert "3 to 5 words" in SYSTEM
    assert "3 to 8" not in SYSTEM


def test_title_picker_retries_then_keeps_a_new_line():
    calls: list[str] = []

    def complete(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps(
                {"titles": ["MIGHT HAVE A PROBLEM WITH ROAD RAGE I", "OKAY THIS IS NOT MY FAULT AT THIS"]}
            )
        return json.dumps({"titles": ["HE WALKED INTO THE FIRE", "nobody expected this to work"]})

    title = choose_hook_title(_words(), complete, channel="kai", game="")
    assert title == "HE WALKED INTO THE FIRE"
    assert len(calls) == 2
    assert "kai" in calls[1]
    assert "ROAD RAGE" in calls[1]


def test_title_picker_falls_back_when_the_model_fails(caplog):
    def complete(_prompt: str) -> str:
        raise RuntimeError("down")

    with caplog.at_level(logging.WARNING):
        title = choose_hook_title(_words(), complete)
    assert title == hook_title(_words())
    assert "trimmed fallback" in caplog.text


def test_missing_key_skips_the_model(caplog):
    class _Settings:
        openai_api_key = ""

    with caplog.at_level(logging.WARNING):
        title = llm_hook_title(_words(), _Settings())
    assert title == hook_title(_words())
    assert "no api key" in caplog.text
