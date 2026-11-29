"""Project documents pasted or uploaded by trainees: parsing, on-disk storage and search indexes.

Each project lives in OUTPUT_DIR/projects/<id>/ as doc.txt, meta.json and, once generated,
briefing.json, diagram.json and notes.json. Files are written atomically, so several Gunicorn
workers can share the folder, and projects survive restarts.
"""

from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.documents import Passage, split_document
from kokoro_stream.assistant.retrieval import build_index

logger = logging.getLogger(__name__)

PROJECT_ID = re.compile(r"^[0-9a-f]{12}$")
TEXT_UPLOADS = frozenset({".md", ".markdown", ".txt", ".rst"})
MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
TITLE_CHARS = 80
MAX_HEADINGS = 60
WORDS_PER_MINUTE = 200
ARTIFACTS = ("briefing", "diagram", "notes")


class ProjectError(ValueError):
    """A request about a project that cannot be served; carries the HTTP status."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def is_valid_project_id(value: str) -> bool:
    return isinstance(value, str) and bool(PROJECT_ID.match(value))


def pdf_supported() -> bool:
    return importlib.util.find_spec("pypdf") is not None


def docx_supported() -> bool:
    return importlib.util.find_spec("docx") is not None


def supported_upload_suffixes() -> list[str]:
    suffixes = sorted(TEXT_UPLOADS)
    if pdf_supported():
        suffixes.append(".pdf")
    if docx_supported():
        suffixes.append(".docx")
    return suffixes


def _decode_text(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _docx_text(data: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(data))
    lines: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name if paragraph.style is not None else "") or ""
        level = re.match(r"Heading (\d)", style)
        if style == "Title":
            lines.append(f"# {text}")
        elif level:
            lines.append(f"{'#' * min(6, int(level.group(1)) + 1)} {text}")
        elif "List" in style:
            lines.append(f"- {text}")
        else:
            lines.append(text)
    for table in document.tables:
        for row in table.rows:
            lines.append("| " + " | ".join(cell.text.strip() for cell in row.cells) + " |")
    return "\n\n".join(lines)


PDF_HEADING_RATIO = 1.15
PDF_HEADING_MAX_CHARS = 120


def _pdf_lines(reader: Any) -> list[tuple[str, float]]:
    """Every text line with the largest font size used on it. PDFs carry no heading markup, but
    headings are set in a larger font than the body, which pypdf reports per text run."""
    lines: list[tuple[str, float]] = []
    for page in reader.pages:
        parts: list[str] = []
        size = 0.0

        def finish() -> None:
            nonlocal parts, size
            text = " ".join("".join(parts).split())
            if text:
                lines.append((text, size))
            parts, size = [], 0.0

        def visit(text: str, cm: Any, tm: Any, font_dict: Any, font_size: Any) -> None:
            nonlocal size
            scale = abs(float(tm[3])) if tm and tm[3] else 1.0
            outer = abs(float(cm[3])) if cm and cm[3] else 1.0
            effective = float(font_size or 0) * scale * outer
            for index, piece in enumerate(text.split("\n")):
                if index:
                    finish()
                if piece.strip():
                    parts.append(piece)
                    size = max(size, effective)

        page.extract_text(visitor_text=visit)
        finish()
    return lines


def _pdf_markdown(lines: list[tuple[str, float]]) -> str | None:
    """Turn sized lines into Markdown with # headings, or None when no heading sizes stand out."""
    weights: dict[float, int] = {}
    for text, size in lines:
        weights[round(size, 1)] = weights.get(round(size, 1), 0) + len(text)
    if not weights:
        return None
    body = max(weights, key=weights.get)
    heading_sizes = sorted(
        {round(size, 1) for text, size in lines if size >= body * PDF_HEADING_RATIO and len(text) <= PDF_HEADING_MAX_CHARS},
        reverse=True,
    )[:3]
    if not heading_sizes:
        return None
    level_of = {size: index + 1 for index, size in enumerate(heading_sizes)}
    blocks: list[str] = []
    previous_level = 0
    for text, size in lines:
        level = level_of.get(round(size, 1), 0) if len(text) <= PDF_HEADING_MAX_CHARS else 0
        if level and level == previous_level and blocks:
            blocks[-1] += " " + text  # a heading that wrapped onto a second line
        elif level:
            blocks.append(f"{'#' * level} {text}")
        elif previous_level or not blocks:
            blocks.append(text)
        else:
            blocks[-1] += "\n" + text
        previous_level = level
    return "\n\n".join(blocks)


WORDS_PER_PAGE = 500


def estimate_pages(words: int) -> int:
    """About 500 words to a printed page, for documents that don't record their pages."""
    return max(1, -(-words // WORDS_PER_PAGE))


def upload_page_count(filename: str, data: bytes) -> int | None:
    """The real page count of an uploaded PDF, or None for formats that don't store one."""
    if not filename.lower().endswith(".pdf") or not pdf_supported():
        return None
    try:
        from pypdf import PdfReader

        return len(PdfReader(io.BytesIO(data)).pages)
    except Exception:
        return None


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    try:
        structured = _pdf_markdown(_pdf_lines(reader))
    except Exception:
        logger.warning("could not read font sizes from the PDF; using plain text", exc_info=True)
        structured = None
    return structured or "\n\n".join(page.extract_text() or "" for page in reader.pages)


def extract_upload(filename: str, data: bytes) -> str:
    """Text of an uploaded file. Raises ProjectError(415) for formats this install can't read."""
    suffix = Path(filename or "").suffix.lower()
    if suffix in TEXT_UPLOADS:
        return _decode_text(data)
    if suffix == ".pdf" and pdf_supported():
        try:
            return _pdf_text(data)
        except Exception as error:
            raise ProjectError(f"could not read the PDF: {type(error).__name__}", 400) from error
    if suffix == ".docx" and docx_supported():
        try:
            return _docx_text(data)
        except Exception as error:
            raise ProjectError(f"could not read the Word document: {type(error).__name__}", 400) from error
    hint = ""
    if suffix == ".pdf":
        hint = " PDF support needs the pypdf package (pip install pypdf)."
    elif suffix == ".docx":
        hint = " Word support needs the python-docx package (pip install python-docx)."
    raise ProjectError(
        f"unsupported file type {suffix or '(none)'}; supported: {', '.join(supported_upload_suffixes())}.{hint}",
        415,
    )


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text.strip()


def extract_headings(text: str) -> list[str]:
    headings: list[str] = []
    in_fence = False
    previous = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            previous = ""
            continue
        if in_fence:
            continue
        match = MARKDOWN_HEADING.match(stripped)
        if match:
            headings.append(match.group(2).strip())
        elif previous and RST_UNDERLINE.match(stripped) and len(stripped) >= len(previous) - 1:
            headings.append(previous)
        previous = stripped if stripped and not RST_UNDERLINE.match(stripped) else ""
        if len(headings) >= MAX_HEADINGS:
            break
    return [heading[:120] for heading in headings]


def default_title(text: str, headings: list[str]) -> str:
    if headings:
        title = headings[0]
    else:
        title = next((line.strip() for line in text.splitlines() if line.strip()), "Untitled project")
    title = re.sub(r"[*_`#]+", "", title).strip() or "Untitled project"
    return title[:TITLE_CHARS].rstrip()


def _source_name(title: str) -> str:
    """Passage source label: the title, made safe for split_document, which uses its file name."""
    return re.sub(r"[\\/:*?\"<>|]+", "-", title).strip(" .-") or "document"


def _section_title(heading: str, source: str, title: str) -> str:
    """split_document titles passages "<file name> › <heading path>"; a project has one document,
    so keep only the heading path (the project title when there is none)."""
    for separator in (" › ", " > "):
        if heading.startswith(source + separator):
            return heading[len(source) + len(separator) :] or title
    return title if heading == source else heading


def build_passages(text: str, title: str, passage_chars: int) -> list[Passage]:
    source = _source_name(title)
    return [
        Passage(number, title, _section_title(heading, source, title), body)
        for number, (heading, body) in enumerate(split_document(text, source, passage_chars))
    ]


def _atomic_write(path: Path, data: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


class ProjectStore:
    def __init__(
        self,
        root: Path,
        *,
        settings: AssistantSettings | None = None,
        passage_chars: int | None = None,
        max_projects: int | None = None,
        index_cache: int = 16,
    ) -> None:
        settings = settings or AssistantSettings()
        self.settings = settings
        passage_chars = passage_chars or settings.passage_chars
        max_projects = max_projects or settings.max_projects
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.passage_chars = passage_chars
        self.max_projects = max_projects
        self.index_cache = index_cache
        self._indexes: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def _dir(self, project_id: str) -> Path:
        if not is_valid_project_id(project_id):
            raise ProjectError("project not found", 404)
        return self.root / project_id

    def exists(self, project_id: str) -> bool:
        try:
            return (self._dir(project_id) / "meta.json").is_file()
        except ProjectError:
            return False

    def create(self, text: str, title: str | None = None, pages: int | None = None) -> dict[str, Any]:
        """`pages` is the real page count when the upload has one (PDF); otherwise it is
        estimated from the word count."""
        text = normalize_text(text)
        if not text:
            raise ProjectError("the document is empty", 400)
        headings = extract_headings(text)
        title = (title or "").strip()[:TITLE_CHARS].rstrip() or default_title(text, headings)
        passages = build_passages(text, title, self.passage_chars)
        words = len(text.split())
        meta = {
            "project_id": uuid.uuid4().hex[:12],
            "title": title,
            "chars": len(text),
            "words": words,
            "passages": len(passages),
            "headings": headings,
            "pages": pages if pages and pages > 0 else estimate_pages(words),
            "reading_minutes": max(1, round(words / WORDS_PER_MINUTE)),
            "created_at": round(time.time(), 3),
        }
        folder = self.root / meta["project_id"]
        folder.mkdir(parents=True, exist_ok=False)
        _atomic_write(folder / "doc.txt", text.encode("utf-8"))
        _atomic_write(folder / "meta.json", json.dumps(meta, ensure_ascii=False).encode("utf-8"))
        # Built once at upload (it may embed the passages) and kept in the LRU, not per request.
        index = build_index(passages, self.settings)
        with self._lock:
            self._remember(meta["project_id"], index)
        self._evict()
        return meta

    def _evict(self) -> None:
        projects = self.list()
        for meta in projects[self.max_projects :]:
            self.delete(meta["project_id"])

    def list(self) -> list[dict[str, Any]]:
        projects = []
        for folder in self.root.iterdir():
            if not folder.is_dir() or not is_valid_project_id(folder.name):
                continue
            meta = self._read_json(folder / "meta.json")
            if not isinstance(meta, dict):
                continue
            meta["has_briefing"] = (folder / "briefing.json").is_file()
            meta["has_diagram"] = (folder / "diagram.json").is_file()
            projects.append(meta)
        projects.sort(key=lambda meta: meta.get("created_at", 0), reverse=True)
        return projects

    def meta(self, project_id: str) -> dict[str, Any]:
        meta = self._read_json(self._dir(project_id) / "meta.json")
        if not isinstance(meta, dict):
            raise ProjectError("project not found", 404)
        return meta

    def text(self, project_id: str) -> str:
        try:
            return (self._dir(project_id) / "doc.txt").read_text(encoding="utf-8")
        except FileNotFoundError as error:
            raise ProjectError("project not found", 404) from error

    def load(self, project_id: str, artifact: str) -> Any:
        assert artifact in ARTIFACTS
        return self._read_json(self._dir(project_id) / f"{artifact}.json")

    def save(self, project_id: str, artifact: str, value: Any) -> None:
        assert artifact in ARTIFACTS
        folder = self._dir(project_id)
        if not folder.is_dir():
            raise ProjectError("project not found", 404)
        _atomic_write(folder / f"{artifact}.json", json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def delete(self, project_id: str) -> bool:
        folder = self._dir(project_id)
        with self._lock:
            self._indexes.pop(project_id, None)
        if not folder.is_dir():
            return False
        shutil.rmtree(folder, ignore_errors=True)
        return True

    def index(self, project_id: str) -> Any:
        """The project's search index (anything with .search(query, k)), from the LRU when built."""
        with self._lock:
            index = self._indexes.get(project_id)
            if index is not None:
                self._indexes.move_to_end(project_id)
                return index
        meta = self.meta(project_id)
        index = build_index(build_passages(self.text(project_id), meta["title"], self.passage_chars), self.settings)
        with self._lock:
            self._remember(project_id, index)
        return index

    def _remember(self, project_id: str, index: Any) -> None:
        self._indexes[project_id] = index
        self._indexes.move_to_end(project_id)
        while len(self._indexes) > self.index_cache:
            self._indexes.popitem(last=False)

    @staticmethod
    def _read_json(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None
