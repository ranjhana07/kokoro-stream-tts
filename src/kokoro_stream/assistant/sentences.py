"""Turn a stream of LLM text deltas into pieces that can be spoken as soon as they are complete.

The first piece is cut early (at the first sentence end, or at a clause boundary once it is long
enough) because it decides the time to first audio. Later pieces are allowed to grow to whole
sentences, since synthesis is already running ahead of playback by then.
"""

from __future__ import annotations

import re

SENTENCE_BOUNDARY = re.compile(r"[.!?](?:[\"')\]]+)?(?=\s)|\n\s*\n|\n(?=\s*[-*•]\s)")
CLAUSE_BOUNDARY = re.compile(r"[,;:—–](?=\s)")
ABBREVIATIONS = frozenset(
    "e.g i.e etc vs mr mrs ms dr prof inc ltd jr sr st no fig approx dept est".split()
)
CITATION = re.compile(r"\s*\[(?:\d+(?:\s*[,–-]\s*\d+)*)\]")
MARKDOWN = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-*•]\s+|^\s*\d+[.)]\s+)", re.MULTILINE)
URL = re.compile(r"https?://\S+")
SPACES = re.compile(r"\s+")


def _is_abbreviation(text: str, end: int) -> bool:
    """True when the period at text[end] closes an abbreviation, an initial or a list number."""
    start = end
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "."):
        start -= 1
    word = text[start:end].lower()
    if not word:
        return False
    return word in ABBREVIATIONS or len(word) == 1 or word.isdigit()


class SentenceBuffer:
    def __init__(self, first_piece_chars: int = 40, piece_chars: int = 220) -> None:
        self.first_piece_chars = first_piece_chars
        self.piece_chars = piece_chars
        self._buffer = ""
        self._emitted = 0

    def push(self, text: str) -> list[str]:
        self._buffer += text
        pieces: list[str] = []
        while True:
            piece = self._take()
            if piece is None:
                return pieces
            pieces.append(piece)

    def flush(self) -> list[str]:
        rest = self._buffer.strip()
        self._buffer = ""
        if rest:
            self._emitted += 1
            return [rest]
        return []

    def _take(self) -> str | None:
        text = self._buffer
        cut = self._sentence_cut(text)
        if cut is None and self._emitted == 0 and len(text) >= self.first_piece_chars:
            cut = self._clause_cut(text)
        if cut is None and len(text) > self.piece_chars:
            space = text.rfind(" ", 0, self.piece_chars)
            cut = space if space > 0 else self.piece_chars
        if cut is None:
            return None
        piece, self._buffer = text[:cut].strip(), text[cut:].lstrip()
        if not piece:
            return None
        self._emitted += 1
        return piece

    def _sentence_cut(self, text: str) -> int | None:
        for match in SENTENCE_BOUNDARY.finditer(text):
            if text[match.start()] == "." and _is_abbreviation(text, match.start()):
                continue
            return match.end()
        return None

    def _clause_cut(self, text: str) -> int | None:
        for match in CLAUSE_BOUNDARY.finditer(text):
            if match.end() >= self.first_piece_chars // 2:
                return match.end()
        return None


def speakable(text: str) -> str:
    """Remove what should be shown but not read aloud: citation markers, markdown and URLs."""
    text = CITATION.sub("", text)
    text = URL.sub("the linked page", text)
    text = MARKDOWN.sub("", text)
    text = SPACES.sub(" ", text).strip()
    return text if any(character.isalnum() for character in text) else ""
