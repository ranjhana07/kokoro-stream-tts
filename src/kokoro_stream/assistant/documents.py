"""Load project documentation from disk and split it into passages for retrieval."""

from __future__ import annotations

import importlib.util
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".rst"})
PDF_SUFFIX = ".pdf"
MAX_FILE_BYTES = 5 * 1024 * 1024
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")


@dataclass(frozen=True)
class Passage:
    id: int
    source: str
    title: str
    text: str


def _pdf_supported() -> bool:
    return importlib.util.find_spec("pypdf") is not None


def supported_suffixes() -> frozenset[str]:
    return TEXT_SUFFIXES | {PDF_SUFFIX} if _pdf_supported() else TEXT_SUFFIXES


def find_files(entries: Iterable[str], base: Path) -> list[Path]:
    suffixes = supported_suffixes()
    found: list[Path] = []
    seen: set[Path] = set()
    for entry in entries:
        path = Path(entry)
        if not path.is_absolute():
            path = base / path
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(
                item
                for item in path.rglob("*")
                if item.is_file() and not any(part.startswith(".") for part in item.relative_to(path).parts)
            )
        else:
            logger.info("documentation path %s does not exist, skipping", path)
            continue
        for candidate in candidates:
            resolved = candidate.resolve()
            if candidate.suffix.lower() in suffixes and resolved not in seen:
                seen.add(resolved)
                found.append(candidate)
    return found


def read_document(path: Path) -> str:
    if path.stat().st_size > MAX_FILE_BYTES:
        logger.warning("skipping %s, larger than %d bytes", path, MAX_FILE_BYTES)
        return ""
    if path.suffix.lower() == PDF_SUFFIX:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _sections(text: str) -> Iterable[tuple[str, list[str]]]:
    """Yield (heading, paragraphs) pairs. Headings inside code fences are ignored."""
    heading = ""
    paragraphs: list[str] = []
    current: list[str] = []
    in_fence = False

    def close_paragraph() -> None:
        if current:
            paragraphs.append("\n".join(current).strip())
            current.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            current.append(line)
            continue
        if not in_fence:
            match = HEADING.match(stripped)
            if match:
                close_paragraph()
                if paragraphs:
                    yield heading, paragraphs
                    paragraphs = []
                heading = match.group(2).strip()
                continue
            if not stripped:
                close_paragraph()
                continue
        current.append(line)
    close_paragraph()
    if paragraphs:
        yield heading, paragraphs


def _table_header(lines: list[str]) -> list[str]:
    """The header and separator rows of a Markdown table, or nothing if this is not a table."""
    if len(lines) > 2 and lines[0].lstrip().startswith("|") and TABLE_SEPARATOR.match(lines[1].strip()):
        return lines[:2]
    return []


def _is_block(paragraph: str) -> bool:
    """Code, diagrams and tables, which are split on line breaks, never inside a line."""
    return paragraph.lstrip().startswith(("```", "~~~", "|"))


def _split_lines(paragraph: str, limit: int, first_limit: int | None = None) -> list[str]:
    lines = paragraph.splitlines()
    # Every piece of a long table repeats the header row, so a row read on its own still says
    # what its columns are ("| `PREFETCH_DEPTH` | `3` | ..." under "| Variable | Default | Meaning |").
    header = _table_header(lines)
    header_size = sum(len(line) + 1 for line in header)
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for line in lines:
        budget = first_limit if first_limit is not None and not pieces else limit
        if current and size + len(line) + 1 > budget and len(current) > len(header):
            pieces.append("\n".join(current))
            current, size = list(header), header_size
        current.append(line)
        size += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return pieces


def _split_long(paragraph: str, limit: int) -> list[str]:
    if len(paragraph) <= limit:
        return [paragraph]
    if _is_block(paragraph):
        return _split_lines(paragraph, limit)
    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE_END.split(paragraph):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            pieces.append((current + " " + sentence[:cut]).strip() if current else sentence[:cut])
            current = ""
            sentence = sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def split_document(text: str, source: str, max_chars: int) -> list[tuple[str, str]]:
    """Split a document into (title, text) passages that never cross a heading."""
    name = Path(source).name
    passages: list[tuple[str, str]] = []
    for heading, paragraphs in _sections(text):
        title = f"{name} › {heading}" if heading else name
        current = ""
        for paragraph in paragraphs:
            room = max_chars - len(current) - 2
            if current and len(paragraph) > max_chars and _is_block(paragraph) and room >= max_chars // 4:
                # A long table or code block after a short lead-in ("Everything is read from
                # environment variables.") starts in the lead-in's passage, so the lead-in is
                # not left as a tiny passage of its own that matches many questions weakly.
                pieces = _split_lines(paragraph, max_chars, first_limit=room)
            else:
                pieces = _split_long(paragraph, max_chars)
            for piece in pieces:
                if current and len(current) + len(piece) + 2 > max_chars:
                    passages.append((title, current))
                    current = piece
                else:
                    current = f"{current}\n\n{piece}" if current else piece
        if current:
            passages.append((title, current))
    return passages


def load_passages(entries: Iterable[str], base: Path, max_chars: int) -> tuple[list[Passage], list[str]]:
    passages: list[Passage] = []
    files: list[str] = []
    for path in find_files(entries, base):
        try:
            text = read_document(path)
        except Exception:
            logger.exception("could not read %s", path)
            continue
        try:
            source = str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            source = str(path)
        source = source.replace("\\", "/")
        pieces = split_document(text, source, max_chars)
        if not pieces:
            continue
        files.append(source)
        for title, body in pieces:
            passages.append(Passage(len(passages), source, title, body))
    return passages, files
