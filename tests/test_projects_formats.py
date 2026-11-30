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


def test_page_counts_are_estimated_without_a_pdf():
    from kokoro_stream.assistant.projects import estimate_pages, upload_page_count

    assert estimate_pages(0) == 1 and estimate_pages(500) == 1 and estimate_pages(501) == 2 and estimate_pages(1571) == 4
    assert upload_page_count("notes.docx", b"anything") is None
    assert upload_page_count("broken.pdf", b"not a pdf") is None


def test_repeating_lines_are_detected_and_removed():
    from kokoro_stream.assistant.briefing import NOT_COVERED, finalize_section_text, is_looping

    loop = "- Python: services\n" + "- Docker: Not covered in the document.\n" * 3
    assert is_looping(loop)
    assert not is_looping("- Python: services\n- Docker: containers")
    assert is_looping("- Python: services\n- Docker: containers\n- Python: services")  # once is enough
    assert finalize_section_text(loop + "- Docker: Not covered in the document.") == "- Python: services"
    assert finalize_section_text("- Docker: Not covered in the document.\n" * 40) == NOT_COVERED
    assert finalize_section_text("") == NOT_COVERED
    assert finalize_section_text("First paragraph.\n\nSecond paragraph.") == "First paragraph.\n\nSecond paragraph."


def test_risks_are_grouped_under_one_topic_and_glossary_terms_appear_once():
    from kokoro_stream.assistant.briefing import LineGate, finalize_section_text

    risks = "\n".join([
        "- Docker Desktop may not be running.",
        "- FastAPI may not be installed.",
        "- The FastAPI REST API may not be running.",
        "- The dashboard may not be accessible.",
        "- The dashboard values may not update.",
        "- The FastAPI REST API may not be running.",
    ])
    assert finalize_section_text(risks, "risks").splitlines() == [
        "- Docker Desktop may not be running.",
        "- FastAPI: may not be installed; REST API may not be running.",
        "- Dashboard: may not be accessible; values may not update.",
    ]
    glossary = "- Docker: An open platform.\n- Docker: An open platform for apps.\n- MQTT: A messaging protocol."
    assert finalize_section_text(glossary, "glossary").splitlines() == ["- Docker: An open platform.", "- MQTT: A messaging protocol."]
    # Architecture items that share a first word stay separate components.
    architecture = "- Order API: takes orders.\n- Order State Tracker: records state."
    assert finalize_section_text(architecture, "architecture") == architecture

    gate = LineGate()
    shown = gate.push("- a\n- b\n- a\n") + gate.finish()
    assert shown == "- a\n- b\n" and gate.repeated


def test_cut_off_duplicates_and_nothing_here_lines_are_dropped():
    from kokoro_stream.assistant.briefing import finalize_section_text

    purpose = "- The project is not for production use; it is for a development environment.\n- The project is not for production use; it is for"
    assert finalize_section_text(purpose, "purpose") == "- The project is not for production use; it is for a development environment."
    risks = "- Docker Desktop not running.\n- FastAPI backend not running.\n- Open or undecided questions not listed in the document."
    assert finalize_section_text(risks, "risks").splitlines() == ["- Docker Desktop not running.", "- FastAPI backend not running."]


def test_tech_stack_and_data_list_each_name_once():
    from kokoro_stream.assistant.briefing import finalize_section_text

    tech = "\n".join([
        "- Docker: for containerization",
        "- Docker compose: for managing Docker containers",
        "- Docker Desktop: for local development",
        "- Docker ps: for listing running containers",
        "- Docker compose down: for stopping containers",
        "- PostgreSQL: PostgreSQL",
        "- Infrastructure: Docker, PostgreSQL",
        "- Argo CD: GitOps",
        "- Kubernetes: control plane",
        "- Kubernetes: Service mesh for observability",
        "- Docker: for containerization",
    ])
    assert finalize_section_text(tech, "tech_stack").splitlines() == [
        "- Docker: for containerization; compose — for managing Docker containers; Desktop — for local development",
        "- PostgreSQL",
        "- Argo CD: GitOps",
        "- Kubernetes: control plane",
    ]
    data = "- MQTT\n- MQTT WebSocket\n- TimescaleDB (on Postgres) - Time-series storage\n- MQTT"
    assert finalize_section_text(data, "data").splitlines() == [
        "- MQTT: WebSocket",
        "- TimescaleDB (on Postgres): Time-series storage",
    ]


@pytest.mark.parametrize("key", ["architecture", "setup", "workflow", "glossary", "first_week", "purpose"])
def test_no_title_appears_twice_in_any_section(key):
    from kokoro_stream.assistant.briefing import finalize_section_text

    text = "- Order API: takes orders\n- Notifier: sends mail\n- **Order API**: something else\n- order api: and again\n- A plain step without a title"
    lines = finalize_section_text(text, key).splitlines()
    titles = [line.split(":", 1)[0].lstrip("-* ").replace("*", "").strip().lower() for line in lines if ":" in line]
    assert titles.count("order api") == 1 and lines[0] == "- Order API: takes orders"
    assert "- A plain step without a title" in lines


def test_stream_never_shows_a_title_twice():
    from kokoro_stream.assistant.briefing import LineGate

    gate = LineGate()
    shown = gate.push("- Docker: containers\n- MQTT: messages\n- Docker: something else\n- Kafka: events\n") + gate.finish()
    assert shown == "- Docker: containers\n- MQTT: messages\n- Kafka: events\n"
    assert not gate.repeated  # one slip is allowed
    gate.push("- MQTT: again\n")
    assert gate.repeated  # the second repeated title stops the model


def test_variants_of_one_sentence_become_one_line():
    from kokoro_stream.assistant.briefing import LineGate, finalize_section_text

    lines = ["- The model outputs are correctly validated against expected " + word + "." for word in ("metrics", "shapes", "ranges", "means")]
    text = "\n".join(["- Not covered in the document.", "- Bit-error rate (BER) is transformed using log10.", *lines, "- -"])
    assert finalize_section_text(text, "risks").splitlines() == [
        "- Bit-error rate (BER) is transformed using log10.",
        "- The model outputs are correctly validated against expected metrics, shapes, ranges and means.",
    ]
    gate = LineGate()
    shown = gate.push("\n".join(lines) + "\n")
    assert shown.count("\n") == 2 and gate.repeated  # the third variant stops the model


def test_empty_titles_go_but_headings_stay():
    from kokoro_stream.assistant.briefing import NOT_COVERED, finalize_section_text

    assert finalize_section_text("- Ownership:\n- Platform Engineering:\n- Platform Engineering:", "workflow") == NOT_COVERED
    assert finalize_section_text("Local:\n- make up", "setup") == "Local:\n- make up"


def test_saved_briefings_say_they_are_cached(tmp_path):
    from kokoro_stream.assistant.briefing import BriefingWriter
    from kokoro_stream.assistant.config import AssistantSettings
    from kokoro_stream.assistant.projects import ProjectStore

    store = ProjectStore(tmp_path, settings=AssistantSettings(search="bm25"))
    project = store.create("# Orders\n\nThe order service takes orders and stores them in Postgres.")["project_id"]
    writer = BriefingWriter(store, lambda: None)
    first = list(writer.run(project))
    assert first[0]["type"] == "start" and not first[0].get("cached")  # freshly written: speak it
    again = list(writer.run(project))
    assert again[0]["cached"] is True  # replayed: stay quiet
