import re


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences at ``.``, ``!``, or ``?``, keeping trailing punctuation.

    Whitespace between sentences is dropped; internal runs of whitespace collapse to a single space.
    Empty segments are omitted.
    """
    if not text.strip():
        return []

    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences: list[str] = []
    for part in parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences
