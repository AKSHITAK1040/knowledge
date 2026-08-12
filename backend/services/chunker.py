"""Text cleaning and chunking helpers."""

from __future__ import annotations

import re


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_text(text: str, chunk_size: int = 650, overlap: int = 120) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        window = cleaned[start:end]

        if end < text_length:
            boundary = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if boundary >= int(chunk_size * 0.55):
                end = start + boundary + 1
                window = cleaned[start:end]

        chunk = window.strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(end - overlap, start + 1)
        while (
            next_start < text_length
            and next_start > 0
            and cleaned[next_start - 1].isalnum()
            and cleaned[next_start].isalnum()
        ):
            next_start += 1
        sentence_start = _next_sentence_boundary(
            cleaned, next_start, min(text_length, next_start + overlap)
        )
        if sentence_start is not None:
            next_start = sentence_start
        elif next_start < text_length and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def _next_sentence_boundary(text: str, start: int, end: int) -> int | None:
    candidates = [
        position + 2
        for marker in (". ", "? ", "! ")
        for position in [text.find(marker, start, end)]
        if position != -1
    ]
    return min(candidates) if candidates else None
