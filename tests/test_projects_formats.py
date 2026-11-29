import io

import pytest

from kokoro_stream.assistant.projects import _pdf_markdown, extract_upload


def test_pdf_lines_become_headings_by_font_size():
    lines = [
        ("OrderFlow Platform: Engineering", 24.0),
        ("Overview", 24.0),  # the title wrapped onto a second line
        ("OrderFlow takes orders from the web shop and the app.", 12.0),
        ("It reserves stock and charges the customer.", 12.0),
        ("Goals and scope", 18.0),
        ("Orders are confirmed within two seconds.", 12.0),
        ("Data stores", 14.4),
        ("Orders live in Postgres.", 12.0),
    ]
    markdown = _pdf_markdown(lines)
    assert markdown.splitlines()[0] == "# OrderFlow Platform: Engineering Overview"
    assert "## Goals and scope" in markdown
    assert "### Data stores" in markdown
    assert "OrderFlow takes orders from the web shop and the app.\nIt reserves stock" in markdown


def test_pdf_without_bigger_fonts_falls_back_to_plain_text():
    assert _pdf_markdown([("one line", 12.0), ("another line", 12.0)]) is None
    assert _pdf_markdown([]) is None


def test_long_lines_in_a_big_font_are_not_headings():
    long_line = "x " * 80
    body = [("Body text that makes up most of the document, as body text does.", 12.0)] * 5
    markdown = _pdf_markdown([("Title", 20.0), (long_line.strip(), 20.0), *body])
    assert markdown.startswith("# Title")
    assert not any(line.startswith("#") and "x x" in line for line in markdown.splitlines())


def test_word_headings_lists_and_tables_are_kept():
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_heading("Payments Service", level=0)
    document.add_heading("Architecture", level=1)
    document.add_paragraph("The service calls PayWave over REST.")
    document.add_paragraph("Retries failed captures", style="List Bullet")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Setting"
    table.rows[0].cells[1].text = "RETRY_LIMIT"
    buffer = io.BytesIO()
    document.save(buffer)
    text = extract_upload("payments.docx", buffer.getvalue())
    assert "# Payments Service" in text
    assert "Architecture" in text and "PayWave" in text
    assert "- Retries failed captures" in text
    assert "RETRY_LIMIT" in text


def test_old_word_files_are_rejected_clearly():
    from kokoro_stream.assistant.projects import ProjectError

    with pytest.raises(ProjectError) as raised:
        extract_upload("legacy.doc", b"\xd0\xcf\x11\xe0")
    assert ".doc" in str(raised.value)
