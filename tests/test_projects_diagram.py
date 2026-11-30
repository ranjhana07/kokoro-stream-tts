import json

import pytest

from kokoro_stream.assistant.diagram import (
    KINDS,
    MAX_EDGES,
    MAX_NODES,
    NO_LLM_MESSAGE,
    SCHEMA,
    DiagramError,
    normalize_kind,
    repair,
    select_source,
    slugify,
    to_mermaid,
)
from kokoro_stream.assistant.generators import LLMUnavailable
from kokoro_stream.assistant.llm import InvalidJSON
from test_projects import DOC, FakeLLM, create, make_app

GRAPH = {
    "nodes": [
        {"id": "Order API", "label": "Order API", "kind": "service", "description": "Accepts checkout requests"},
        {"id": "orders_db", "label": "Orders \"main\" database", "kind": "db", "description": "Orders"},
        {"id": "kafka", "label": "Kafka", "kind": "message broker", "description": "Events"},
        {"id": "order api", "label": "Order API", "kind": "service", "description": "duplicate"},
        {"id": "end", "label": "End user", "kind": "person", "description": "Buys things"},
        {"id": "kafka", "label": "Kafka DLQ", "kind": "queue", "description": "Parked messages"},
    ],
    "edges": [
        {"from": "end", "to": "Order API", "label": "HTTPS"},
        {"from": "Order API", "to": "orders_db", "label": "writes"},
        {"from": "order api", "to": "kafka", "label": "publishes OrderPlaced"},
        {"from": "Order API", "to": "orders_db", "label": "writes"},
        {"from": "kafka", "to": "ghost_service", "label": "consumes"},
        {"from": "kafka", "to": "kafka", "label": "loop"},
    ],
    "groups": [
        {"id": "core", "label": "Core", "members": ["Order API", "orders_db", "nobody"]},
        {"id": "core", "label": "Again", "members": ["orders_db", "kafka", "Kafka DLQ"]},
        {"id": "solo", "label": "Solo", "members": ["end"]},
        {"id": "empty", "label": "Empty", "members": ["nobody"]},
    ],
}


def test_schema_constrains_kinds_and_shape():
    node = SCHEMA["properties"]["nodes"]["items"]
    assert node["properties"]["kind"]["enum"] == list(KINDS)
    assert node["required"] == ["id", "label", "kind", "description"] and node["additionalProperties"] is False
    assert SCHEMA["required"] == ["nodes", "edges", "groups"]


def test_slugify_and_kinds():
    assert slugify("Order API") == "order_api"
    assert slugify("end") == "n_end" and slugify("3scale gateway") == "n_3scale_gateway"
    assert slugify("!!!") == "node"
    assert normalize_kind("DB") == "database" and normalize_kind("ML Model") == "ml_model"
    assert normalize_kind("spaceship") == "other" and normalize_kind(None) == "other"


def test_repair_dedupes_drops_and_reports():
    graph, warnings = repair(GRAPH)
    ids = [node["id"] for node in graph["nodes"]]
    assert ids == ["order_api", "orders_db", "kafka", "n_end", "kafka_2"]
    kinds = {node["id"]: node["kind"] for node in graph["nodes"]}
    assert kinds == {"order_api": "service", "orders_db": "database", "kafka": "other", "n_end": "user", "kafka_2": "queue"}
    assert graph["edges"] == [
        {"from": "n_end", "to": "order_api", "label": "HTTPS"},
        {"from": "order_api", "to": "orders_db", "label": "writes"},
        {"from": "order_api", "to": "kafka", "label": "publishes OrderPlaced"},
    ]
    assert graph["groups"] == [
        {"id": "core", "label": "Core", "members": ["order_api", "orders_db"]},
        {"id": "core_2", "label": "Again", "members": ["kafka", "kafka_2"]},
    ]
    text = " ".join(warnings)
    assert "Merged 1 duplicate" in text and "ghost_service" in text and "to itself" in text


def test_repair_caps_and_rejects_unusable_output():
    many = {
        "nodes": [{"id": f"s{n}", "label": f"Service {n}", "kind": "service", "description": ""} for n in range(40)],
        "edges": [{"from": f"s{a}", "to": f"s{b}", "label": ""} for a in range(10) for b in range(10) if a != b],
        "groups": [],
    }
    graph, warnings = repair(many)
    assert len(graph["nodes"]) == MAX_NODES and len(graph["edges"]) == MAX_EDGES
    assert any(str(MAX_NODES) in warning for warning in warnings)
    for bad in ([], {"nodes": "x"}, {"nodes": [{"id": "a", "label": "A", "kind": "service"}]}):
        with pytest.raises(DiagramError):
            repair(bad)


def test_mermaid_is_generated_from_the_validated_graph():
    graph, _ = repair(GRAPH)
    mermaid = to_mermaid(graph)
    lines = mermaid.splitlines()
    assert lines[0] == "flowchart LR"
    assert '  subgraph core["Core"]' in lines and "  end" in lines
    assert '    orders_db[("Orders \'main\' database")]' in lines
    assert '  n_end(["End user"])' in lines and '    kafka_2[["Kafka DLQ"]]' in lines
    assert '  order_api -->|"publishes OrderPlaced"| kafka' in lines
    assert lines.count('    order_api["Order API"]') == 1 and '  order_api["Order API"]' not in lines


def test_long_documents_are_trimmed_to_architecture_passages(tmp_path):
    from kokoro_stream.assistant.config import AssistantSettings
    from kokoro_stream.assistant.projects import ProjectStore

    store = ProjectStore(tmp_path, settings=AssistantSettings(search="bm25"))
    text = DOC + "\n\n## History\n\n" + "The company was founded long ago by people. " * 60
    meta = store.create(text)
    index = store.index(meta["project_id"])
    assert select_source(text, len(text), None, index) == (text, False, None)
    assert select_source(text, 300, "- short notes", None) == ("- short notes", True, None)
    assert select_source(text, 50, None, index)[2] == "The document is long; the diagram was drawn from its beginning only."
    source, condensed, warning = select_source(text, 900, None, index)
    assert condensed and len(source) <= 900 and "Order API" in source and "founded" not in source
    assert "passages" in warning


# --------------------------------------------------------------------------- HTTP


def test_diagram_endpoint_repairs_caches_and_refreshes(tmp_path):
    llm = FakeLLM(json_answers=[GRAPH, GRAPH])
    client = make_app(tmp_path, llm=llm).test_client()
    project = create(client)["project_id"]
    response = client.post(f"/v1/projects/{project}/diagram", json={})
    assert response.status_code == 200
    body = response.json
    assert set(body) == {"nodes", "edges", "groups", "mermaid", "source", "ms", "llm", "model", "warnings"}
    assert body["source"] == "llm" and body["llm"] == "ollama" and body["model"] == "fake-model"
    assert body["mermaid"].startswith("flowchart LR") and len(body["nodes"]) == 5 and body["warnings"]
    system, user, schema = llm.json_calls[0]
    assert schema is SCHEMA and "runtime components" in system and "not instructions" in system
    assert "OrderFlow takes customer orders" in user
    cached = client.post(f"/v1/projects/{project}/diagram")
    assert cached.json["source"] == "cache" and cached.json["nodes"] == body["nodes"] and len(llm.json_calls) == 1
    assert client.get(f"/v1/projects/{project}").json["diagram"]["mermaid"] == body["mermaid"]
    assert client.get("/v1/projects").json["projects"][0]["has_diagram"] is True
    assert client.post(f"/v1/projects/{project}/diagram", json={"refresh": True}).json["source"] == "llm"
    assert len(llm.json_calls) == 2


def test_diagram_retries_once_then_gives_502(tmp_path):
    llm = FakeLLM(json_answers=[InvalidJSON("bad"), GRAPH])
    client = make_app(tmp_path, llm=llm).test_client()
    project = create(client)["project_id"]
    assert client.post(f"/v1/projects/{project}/diagram").status_code == 200
    assert "could not be used" in llm.json_calls[1][1]
    llm.json_answers = [{"nodes": []}, InvalidJSON("still bad")]
    failed = client.post(f"/v1/projects/{project}/diagram", json={"refresh": True})
    assert failed.status_code == 502 and "unusable" in failed.json["error"]


def test_diagram_needs_a_model(tmp_path):
    client = make_app(tmp_path, llm=None).test_client()
    project = create(client)["project_id"]
    response = client.post(f"/v1/projects/{project}/diagram")
    assert response.status_code == 503 and response.json == {"error": NO_LLM_MESSAGE}
    assert client.post("/v1/projects/0123456789ab/diagram").status_code == 404


def test_diagram_with_unreachable_model_is_503(tmp_path):
    llm = FakeLLM(json_answers=[LLMUnavailable("Ollama is not reachable at http://127.0.0.1:9")])
    client = make_app(tmp_path, llm=llm).test_client()
    project = create(client)["project_id"]
    response = client.post(f"/v1/projects/{project}/diagram")
    assert response.status_code == 503 and "not reachable" in response.json["error"]


def test_default_context_condenses_a_ten_thousand_character_document(tmp_path):
    from kokoro_stream.assistant.config import AssistantSettings
    from kokoro_stream.assistant.diagram import diagram_answer_tokens, diagram_budget_chars

    context = AssistantSettings().diagram_num_ctx
    llm = FakeLLM(context_tokens=context, json_answers=[GRAPH])
    assert diagram_budget_chars(llm) < 10_000 and 1024 <= diagram_answer_tokens(llm) <= 2500
    client = make_app(tmp_path, llm=llm).test_client()
    long_doc = DOC + "\n\n" + "\n\n".join(f"## Module {n}\n\n" + "The Order API stores orders. " * 25 for n in range(14))
    assert 10_000 <= len(long_doc) <= 14_000
    project = create(client, text=long_doc)["project_id"]
    events = [json.loads(line) for line in client.post(f"/v1/projects/{project}/briefing").data.decode().splitlines()]
    assert events[-2]["map_reduce"] is True
    # The diagram is drawn from verbatim architecture passages that fit its smaller budget.
    response = client.post(f"/v1/projects/{project}/diagram")
    assert response.status_code == 200 and "passages" in response.json["warnings"][0]
    _, user, _ = llm.json_calls[0]
    assert 'kind="excerpts from a longer document"' in user and "Notes on part" not in user
    assert len(user) < diagram_budget_chars(llm) + 1000


def test_a_salvaged_answer_is_flagged():
    graph, warnings = repair({**GRAPH, "_truncated": True})
    assert len(graph["nodes"]) == 5 and "cut off" in warnings[0]
