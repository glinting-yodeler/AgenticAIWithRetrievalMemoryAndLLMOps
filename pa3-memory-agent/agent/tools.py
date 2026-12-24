from datetime import datetime
import re

from langchain_core.tools import tool


@tool
def get_current_time() -> str:
    """Return the current local date and time in ISO 8601 format."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


@tool
def word_count(text: str) -> dict[str, int]:
    """Return deterministic word, character, and sentence counts for text."""
    words = re.findall(r"\b[\w'-]+\b", text)
    sentence_parts = re.findall(r"[^.!?]+(?:[.!?]+|$)", text)
    sentences = [part.strip() for part in sentence_parts if part.strip()]

    return {
        "word_count": len(words),
        "character_count": len(text),
        "sentence_count": len(sentences),
    }
